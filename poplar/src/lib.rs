//! Safe Rust API for the Graphcore Poplar SDK 3.3.0.
//!
//! This crate wraps the Poplar graph library and the seven PopLibs libraries it ships with
//! (`popops`, `poplin`, `popnn`, `poprand`, `poputil`, `popsparse`) on top of the raw
//! [`poplar_sys`] cxx bridge. Every C++ exception becomes an [`Error`]; no exception or panic
//! crosses the FFI boundary.
//!
//! # Requirements
//!
//! - Poplar SDK **3.3.0** installed (default root `/opt/poplar`, or `$POPLAR_SDK_ENABLED` as set by
//!   the SDK's `enable.sh`). The `graphcore-poplar-sys` build script checks `popc --version`.
//! - A Graphcore IPU (developed and tested on Bow IPUs) for compiling and running graphs.
//! - Executables that link Poplar need two linker flags (an rpath to the SDK and an empty-export
//!   version script). Inside this workspace the build scripts add them automatically; see the
//!   repository README ("Link flags") for downstream crates.
//!
//! # Example
//!
//! Copy four floats into the IPU, copy them to a second tensor on another tile and read them back:
//!
//! ```no_run
//! use poplar::{get_device, Engine, Graph, Sequence};
//!
//! fn main() -> Result<(), poplar::Error> {
//!     let device = get_device(0)?;
//!     assert!(device.attach()?, "device 0 is busy");
//!
//!     let graph = Graph::new(&device)?;
//!     let src = graph.add_variable_f32("src", &[4])?;
//!     let dst = graph.add_variable_f32("dst", &[4])?;
//!     graph.set_tile_mapping(&src, 0)?;
//!     graph.set_tile_mapping(&dst, 1)?;
//!     graph.create_host_write("src", &src)?;
//!     graph.create_host_read("dst", &dst)?;
//!
//!     let mut program = Sequence::new(&graph)?;
//!     program.copy(&src, &dst)?;
//!
//!     let mut engine = Engine::compile(&graph, &program)?;
//!     engine.load(&device)?;
//!     engine.write_f32("src", &[1.0, 2.0, 3.0, 4.0])?;
//!     engine.run(0)?;
//!     let mut out = [0.0_f32; 4];
//!     engine.read_f32("dst", &mut out)?;
//!     assert_eq!(out, [1.0, 2.0, 3.0, 4.0]);
//!
//!     drop(engine);
//!     device.detach()
//! }
//! ```
//!
//! # Object model
//!
//! - [`Device`] is reference counted and cheap to clone; an [`Engine`] keeps a clone after `load`.
//! - [`Graph`] is a shared, single-threaded root handle (`Clone`, `!Send`). [`Tensor`],
//!   [`ComputeSet`], [`Vertex`], [`DataStream`] and [`Sequence`] remember their root graph.
//! - Combining objects of different root graphs fails with [`ErrorKind::ForeignGraph`] before any
//!   C++ call is made.
//! - Host read/write handles and streams must be registered on the graph before
//!   [`Engine::compile`].
//!
//! # Errors
//!
//! The C++ shim encodes every exception as `POPLAR|<C++ type>|<RecoveryAction or ->|<what()>`.
//! [`Error`] parses it into [`Error::kind`] (an [`ErrorKind`] named after the Poplar exception
//! type), [`Error::recovery`] (a [`RecoveryAction`] for recoverable runtime errors) and
//! [`Error::message`].
//!
//! # Features
//!
//! - `non-ipu-targets` (off): IPUModel, CPU and simulator devices and offline `Target::create*`.
//!   They are not used by any test or tool in this workspace.
//! - `ipu-tests` (off): enables the integration tests in `tests/`. They are `#[ignore]`d and must
//!   be run through `scripts/run_ipu_tests.sh`, which applies the IPU reservation procedure.
//!
//! # Modules
//!
//! Core Poplar: [`device`], [`graph`], [`program`], [`engine`], [`element`], [`error`],
//! [`options`], [`profile`], [`interval`], [`tile_mapping`], [`tensor_list`], [`quarter`],
//! [`callback`], [`core_graph`], [`core_types`], [`core_runtime`], [`core_misc`].
//! PopLibs: [`popops`], [`poplin`], [`popnn`], [`poprand`], [`poputil`], [`popsparse`].
//!
//! Ownership and bridge rules for contributors are in `poplar/CORE_INTERFACES.md`.

// Lints whose fix would change the public API, which mirrors the C++ API one to one:
// - too_many_arguments: wrappers take the same parameters as the C++ functions.
// - inherent_to_string(_shadow_display), wrong_self_convention, len_without_is_empty,
//   new_without_default: method names and sets follow the C++ classes.
// - partialeq_ne_impl: `ne` forwards to the C++ `operator!=`, which is not required to be `!(==)`.
// - arc_with_non_send_sync: `Device` is a cheaply clonable `Arc` handle by design
//   (`poplar/CORE_INTERFACES.md`); it is intentionally neither `Send` nor `Sync`.
// - type_complexity: callback signatures mirror `std::function` parameters.
#![allow(
    clippy::too_many_arguments,
    clippy::inherent_to_string,
    clippy::inherent_to_string_shadow_display,
    clippy::wrong_self_convention,
    clippy::len_without_is_empty,
    clippy::new_without_default,
    clippy::partialeq_ne_impl,
    clippy::arc_with_non_send_sync,
    clippy::type_complexity
)]

pub mod callback;
pub mod device;
pub mod element;
pub mod engine;
pub mod error;
pub mod interval;
pub mod graph;
pub mod options;
pub mod profile;
pub mod quarter;
pub mod tensor_list;
pub mod tile_mapping;

// Per-library safe wrappers.
pub mod poplin;
pub mod popnn;
pub mod popops;
pub mod poprand;
pub mod popsparse;
pub mod core_runtime;
pub mod core_graph;
pub mod core_misc;
pub mod core_types;
pub mod poputil;
pub mod program;

pub use device::{device_count, get_device, Device, Target};
pub use element::{Element, Half};
pub use engine::Engine;
pub use interval::{Interval, IntervalList};
pub use error::{Error, ErrorKind, RecoveryAction};
pub use graph::{ComputeSet, DataStream, Graph, Tensor, Vertex};
pub use options::OptionFlags;
pub use program::Sequence;
pub use quarter::QuarterMetadata;
pub use tensor_list::TensorList;
pub use tile_mapping::TileMapping;
