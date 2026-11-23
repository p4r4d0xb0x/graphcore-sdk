//! Host-side Poplar utilities built on the [`poplar`] crate.
//!
//! This crate is binaries-first; the library target is empty. Binaries:
//!
//! - `target_info`: read-only target metadata of device 0.
//! - `all_targets`: read-only target metadata of device ids 0..8.
//! - `graph_summary <profile.pop>`: per-IPU memory summary of a Poplar profile database.
//!
//! None of the tools attaches a device or compiles a graph.
