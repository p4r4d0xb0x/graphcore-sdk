//! PopSparse: sparse tensors and operations (`popsparse/*.hpp`).
//!
//! Root items are the `popsparse::dynamic` API (planning, sparse tensors, fully connected layers and
//! matmul); [`static_`] and
//! [`experimental`] mirror the C++ namespaces. Host-side value types
//! (storage formats, sparsity parameters) are plain Rust; C++ objects stay behind `UniquePtr`.

pub mod experimental;
mod convert;
pub mod dynamic;
mod partitioner;
pub mod static_;
mod sparsity;
mod storage;

pub use dynamic::*;
pub use partitioner::Partitioner;
pub use sparsity::*;
pub use storage::*;

use std::cmp::Ordering;
use std::fmt;
use std::ptr;
use std::rc::Rc;

use poplar_sys::bridge::popsparse::ffi;

use crate::error::Error;
use crate::graph::{Graph, GraphCell};
use crate::poplin;

/// Registers popsparse codelets with `graph` (`popsparse::addCodelets`). Call once per graph.
pub fn add_codelets(graph: &Graph) -> Result<(), Error> {
    let mut raw = graph.cell.borrow_mut();
    Ok(ffi::add_codelets(raw.pin_mut())?)
}

/// Every owner must belong to the same root graph as `cell`; checked before any FFI call.
fn check_graph(cell: &GraphCell, owners: &[&GraphCell]) -> Result<(), Error> {
    if owners.iter().all(|owner| Rc::ptr_eq(cell, owner)) {
        Ok(())
    } else {
        Err(Error::foreign_graph())
    }
}

/// Raw pointer for an optional dynamic planning cache, used only as a call argument. `make_unique` never
/// yields null, so `as_ref` is `None` only when no cache was given.
fn cache_ptr(cache: Option<&PlanningCache>) -> *const ffi::PlanningCache {
    cache
        .and_then(|c| c.raw.as_ref())
        .map_or(ptr::null(), |raw| raw as *const ffi::PlanningCache)
}

/// Raw pointer for an optional poplin planning cache. Same rule as `cache_ptr`.
fn poplin_cache_ptr(cache: Option<&poplin::PlanningCache>) -> *const ffi::PoplinPlanningCache {
    cache
        .and_then(|c| c.raw.as_ref())
        .map_or(ptr::null(), |raw| raw as *const ffi::PoplinPlanningCache)
}

/// Maps a C++ `operator==` / `operator<` pair to `PartialOrd`. Both comparisons are total for these types.
fn cpp_ordering(equal: bool, less: bool) -> Option<Ordering> {
    Some(if equal {
        Ordering::Equal
    } else if less {
        Ordering::Less
    } else {
        Ordering::Greater
    })
}

/// Writes C++ `operator<<` text. A failed conversion is written as an explicit error marker, not dropped.
fn write_cpp_text(f: &mut fmt::Formatter<'_>, text: Result<String, Error>) -> fmt::Result {
    match text {
        Ok(text) => f.write_str(&text),
        Err(error) => write!(f, "<popsparse operator<< failed: {error}>"),
    }
}
