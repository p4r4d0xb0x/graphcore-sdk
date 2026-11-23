//! Runs one IPU command under the IPU safety procedure (IPU SAFETY rules 1-8).
//!
//! Usage: `ipu-guard --device N -- <command> [args...]`
//! `N` is a Poplar device id from `gc-info -l`. Ids 0-7 lock one single IPU. Ids 8-16 are
//! multi-IPU devices and lock every member id (all must be free). Every member's
//! `/tmp/looped-ssm-ipu-locks/ipu{ID}.lock` is held for the whole run, together with one
//! compile slot. gc-monitor is checked before and after. Exit code is the child's.

use std::process::{Command, ExitCode};

use poplar_testkit::{gcmon, lock};

const TIMEOUT_SECS: &str = "3600";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(code) => ExitCode::from(code),
        Err(message) => {
            eprintln!("ipu-guard: {message}");
            ExitCode::from(2)
        }
    }
}

fn run(args: &[String]) -> Result<u8, String> {
    const USAGE: &str = "usage: ipu-guard --device N -- <command> [args...]";
    let [flag, device_arg, separator, command, rest @ ..] = args else {
        return Err(USAGE.to_owned());
    };
    if flag != "--device" || separator != "--" {
        return Err(USAGE.to_owned());
    }
    let device: u8 = device_arg
        .parse()
        .map_err(|_| "device id invalid".to_owned())?;

    // Rule 2 and gc-info: resolve the member IDs before anything is reserved.
    let members = gcmon::device_members(device).map_err(|e| e.to_string())?;

    // Rule 3: every member's lock, non-blocking. Dropping the vector releases all on error.
    let mut reservations = Vec::with_capacity(members.len());
    for &id in &members {
        reservations.push(lock::reserve_ipu(id).map_err(|e| e.to_string())?);
    }
    // Rule 4: one compile slot, no waiting.
    let slot = lock::reserve_compile_slot().map_err(|e| e.to_string())?;

    // Rule 2: all member IDs must be idle before we start.
    let pre = gcmon::snapshot().map_err(|e| e.to_string())?;
    eprintln!(
        "ipu-guard: gc-monitor preflight device={device} members={members:?} slot={} attached_ids={:?}",
        slot.slot, pre.attached_ipu_ids
    );
    eprintln!("{}", pre.excerpt);
    if let Some(busy) = pre.attached_ipu_ids.iter().find(|id| members.contains(id)) {
        return Err(format!("member IPU {busy} is occupied; not running"));
    }

    // Rule 5: timeout 3600 wraps the command.
    let status = Command::new("timeout")
        .arg(TIMEOUT_SECS)
        .arg(command)
        .args(rest)
        .status()
        .map_err(|_| "could not start timeout wrapper".to_owned())?;

    // Rule 7: postflight, none of our member IDs may remain attached. The child's exit code is kept:
    // a postflight error after a failed child is reported with the child code first.
    let child = status.code().map_or(1, |c| u8::try_from(c).unwrap_or(1));
    let post = gcmon::snapshot().map_err(|e| e.to_string()).and_then(|post| {
        eprintln!(
            "ipu-guard: gc-monitor postflight device={device} attached_ids={:?}",
            post.attached_ipu_ids
        );
        eprintln!("{}", post.excerpt);
        match post.attached_ipu_ids.iter().find(|id| members.contains(id)) {
            Some(still) => Err(format!("member IPU {still} still attached after the run")),
            None => Ok(()),
        }
    });
    drop(reservations);
    match post {
        Ok(()) => Ok(child),
        Err(error) if child != 0 => {
            eprintln!("ipu-guard: child exit code {child} (child rc first); postflight error: {error}");
            Ok(child)
        }
        Err(error) => Err(error),
    }
}
