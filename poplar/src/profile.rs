//! Profile report helpers (`poplar::printGraphSummary`): print a graph summary from a `profile.pop`
//! database. Host-only; no device is attached.

use poplar_sys::ffi;

use crate::error::Error;
use crate::options::OptionFlags;

/// Prints the Poplar graph-profile summary of `database_path` to the process stdout
/// (`poplar::printGraphSummary`). Host-only: reads the profile database, no device access.
pub fn print_graph_summary_stdout(database_path: &str, flags: &OptionFlags) -> Result<(), Error> {
    Ok(ffi::print_graph_summary_stdout(database_path, flags.raw())?)
}
