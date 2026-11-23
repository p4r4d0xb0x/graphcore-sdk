//! IPU reservation helpers for running Poplar tests on a shared IPU host.
//!
//! - [`lock`]: non-blocking `flock` reservations of one IPU (`ipu{N}.lock`) and one of four compile
//!   slots (`slot{0..3}.lock`) on pre-created lock files. Lock files are never created, replaced,
//!   unlinked or chmod-ed here; missing or unsafe lock files fail closed.
//! - [`gcmon`]: `gc-monitor` / `gc-info` parsing to check that the reserved IPUs are idle before a
//!   run and released after it.
//! - The `ipu-guard` binary combines both: `ipu-guard --device N -- <command> [args...]` holds the
//!   reservations, checks `gc-monitor` before and after, and runs the command under `timeout 3600`.
//!   `scripts/run_ipu_tests.sh` uses it for every IPU integration test.
//!
//! The procedure follows the IPU safety rules of the host this workspace was developed on: one job
//! per IPU, at most four concurrent compiles, a `gc-monitor` preflight and a 3600 s timeout. The
//! lock directories are [`lock::IPU_LOCK_DIR`] and [`lock::COMPILE_SLOT_DIR`] (overridable with
//! `POPLAR_TESTKIT_COMPILE_SLOT_DIR`).

pub mod gcmon;
pub mod lock;
