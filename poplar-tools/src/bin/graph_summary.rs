//! Replaces both C++ `graph_summary.cpp` copies: per-IPU memory graph summary of one
//! `profile.pop`. Host-only; never creates an Engine or touches a device.

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    if args.len() != 2 {
        eprintln!("usage: graph_summary <profile.pop>");
        return ExitCode::from(2);
    }
    let Some(path) = args[1].to_str() else {
        eprintln!("graph summary failed: profile path is not valid UTF-8");
        return ExitCode::FAILURE;
    };
    let mut flags = poplar::OptionFlags::new();
    let set = flags
        .set("showPerIpuMemoryUsage", "true")
        .and_then(|()| flags.set("colours", "false"));
    let result = set.and_then(|()| poplar::profile::print_graph_summary_stdout(path, &flags));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("graph summary failed: {}", error.message());
            ExitCode::FAILURE
        }
    }
}
