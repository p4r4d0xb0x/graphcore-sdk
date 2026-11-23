//! Non-blocking flock reservations on existing lock inodes (IPU SAFETY rules 3-4).
//! Semantics match the host's Python lock helper (`ipu_lock.py`): no-follow open, owner and mode
//! checks, no `O_CREAT`, and the same inode before and after locking. Missing or unsafe
//! lock files fail closed. Error text never echoes raw paths.
//!
//! The compile-slot directory defaults to [`COMPILE_SLOT_DIR`] and can be overridden with the
//! [`COMPILE_SLOT_DIR_ENV`] environment variable (an absolute path). Every process on a host must
//! use the same directory, because the reservation is only meaningful on the shared lock inodes.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

/// Directory holding the pre-created `ipu{0..7}.lock` files.
pub const IPU_LOCK_DIR: &str = "/tmp/looped-ssm-ipu-locks";
/// Default directory holding the pre-created `slot{0..3}.lock` files (the reference IPU host).
pub const COMPILE_SLOT_DIR: &str = "/home/work/data/gdn2-ipu/results/memory_edit/compile_slots";
/// Environment variable that overrides [`COMPILE_SLOT_DIR`]; it must be an absolute path.
pub const COMPILE_SLOT_DIR_ENV: &str = "POPLAR_TESTKIT_COMPILE_SLOT_DIR";
pub const NUM_IPUS: u8 = 8;
pub const COMPILE_SLOTS: u8 = 4;

// x86_64 Linux values of O_DIRECTORY and O_NOFOLLOW.
const O_DIRECTORY: i32 = 0o200000;
const O_NOFOLLOW: i32 = 0o400000;
const LOCK_EX: i32 = 2;
const LOCK_NB: i32 = 4;
const EWOULDBLOCK: i32 = 11;

extern "C" {
    fn flock(fd: i32, operation: i32) -> i32;
    fn geteuid() -> u32;
}

#[derive(Debug)]
pub enum LockError {
    /// A lock directory or file is missing, not owned by this uid, or has the wrong mode.
    Unsafe(&'static str),
    /// The reservation is held by another process.
    Busy,
    /// Unexpected system error while reserving.
    Io(io::ErrorKind),
}

impl fmt::Display for LockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsafe(what) => write!(f, "IPU lock unsafe: {what}"),
            Self::Busy => f.write_str("IPU reservation busy"),
            Self::Io(kind) => write!(f, "IPU reservation failed: {kind:?}"),
        }
    }
}

impl std::error::Error for LockError {}

/// Held IPU reservation. Dropping it releases the flock.
pub struct IpuReservation {
    _file: File,
    pub ipu: u8,
}

/// Held compile slot. Dropping it releases the flock.
pub struct CompileSlot {
    _file: File,
    pub slot: u8,
}

pub fn reserve_ipu(ipu: u8) -> Result<IpuReservation, LockError> {
    if ipu >= NUM_IPUS {
        return Err(LockError::Unsafe("IPU id out of range"));
    }
    let file = reserve(Path::new(IPU_LOCK_DIR), &format!("ipu{ipu}.lock"))?;
    Ok(IpuReservation { _file: file, ipu })
}

/// Compile-slot directory: `$POPLAR_TESTKIT_COMPILE_SLOT_DIR` when set and non-empty, otherwise
/// [`COMPILE_SLOT_DIR`]. A relative override is rejected (fail closed).
pub fn compile_slot_dir() -> Result<PathBuf, LockError> {
    match std::env::var_os(COMPILE_SLOT_DIR_ENV) {
        Some(value) if !value.is_empty() => {
            let dir = PathBuf::from(value);
            if dir.is_absolute() {
                Ok(dir)
            } else {
                Err(LockError::Unsafe("compile slot directory override is not absolute"))
            }
        }
        _ => Ok(PathBuf::from(COMPILE_SLOT_DIR)),
    }
}

/// Takes the first free compile slot without waiting (at most four concurrent compiles).
pub fn reserve_compile_slot() -> Result<CompileSlot, LockError> {
    let dir = compile_slot_dir()?;
    let mut busy = false;
    for slot in 0..COMPILE_SLOTS {
        match reserve(&dir, &format!("slot{slot}.lock")) {
            Ok(file) => return Ok(CompileSlot { _file: file, slot }),
            Err(LockError::Busy) => busy = true,
            Err(other) => return Err(other),
        }
    }
    Err(if busy {
        LockError::Busy
    } else {
        LockError::Unsafe("no compile slot available")
    })
}

fn reserve(dir: &Path, name: &str) -> Result<File, LockError> {
    check_dir(dir)?;
    let path = dir.join(name);
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(O_NOFOLLOW)
        .open(&path)
        .map_err(|_| LockError::Unsafe("lock file missing or not openable"))?;
    check_owned(&file.metadata().map_err(|e| LockError::Io(e.kind()))?, false)?;
    lock_nb(&file)?;
    // The inode we locked must still be the one at the path (no replacement race).
    let linked = fs::symlink_metadata(&path).map_err(|_| LockError::Unsafe("lock file vanished"))?;
    let opened = file.metadata().map_err(|e| LockError::Io(e.kind()))?;
    if (linked.dev(), linked.ino()) != (opened.dev(), opened.ino()) {
        return Err(LockError::Unsafe("lock file replaced"));
    }
    Ok(file)
}

fn check_dir(dir: &Path) -> Result<(), LockError> {
    let handle = OpenOptions::new()
        .read(true)
        .custom_flags(O_DIRECTORY | O_NOFOLLOW)
        .open(dir)
        .map_err(|_| LockError::Unsafe("lock directory missing"))?;
    let meta = handle.metadata().map_err(|e| LockError::Io(e.kind()))?;
    if !meta.is_dir() {
        return Err(LockError::Unsafe("lock directory is not a directory"));
    }
    check_owned(&meta, true)
}

fn check_owned(meta: &fs::Metadata, directory: bool) -> Result<(), LockError> {
    // SAFETY: geteuid has no preconditions and cannot fail.
    let uid = unsafe { geteuid() };
    let want_mode = if directory { 0o700 } else { 0o600 };
    let kind_ok = if directory { meta.is_dir() } else { meta.is_file() };
    if !kind_ok || meta.uid() != uid || meta.mode() & 0o777 != want_mode {
        return Err(LockError::Unsafe("owner, type or mode mismatch"));
    }
    Ok(())
}

fn lock_nb(file: &File) -> Result<(), LockError> {
    // SAFETY: the fd is valid for the lifetime of `file`; flock has no memory effects.
    let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) };
    if rc == 0 {
        return Ok(());
    }
    let err = io::Error::last_os_error();
    if err.raw_os_error() == Some(EWOULDBLOCK) {
        Err(LockError::Busy)
    } else {
        Err(LockError::Io(err.kind()))
    }
}
