//! PopLin: linear algebra (`poplin/*.hpp`).
//!
//! Matrix multiplication and its layout helpers, convolution and multi-convolution with planning and
//! reports, convolution parameter utilities, Cholesky and triangular solve, experimental LU/QR
//! factorisation, norm statistics and normalisation helpers, and mesh grids.

pub mod conv;
pub mod conv_params;
pub mod experimental;
pub mod linalg_ext;
pub mod norm_ops;
pub mod conv_report;
pub mod conv_util;
pub mod linalg;
pub mod matmul;
pub mod plan;
pub use norms::DistributedNormReduceFn;
pub use plan::{fc_get_matmul_preplan_parameters, get_cholesky_matmul_preplan_parameters, get_triangular_solve_matmul_preplan_parameters, mat_mul_get_conv_plan_params, preplan, ConvPlanSet, FullyConnectedParams, MatMulParams, MatMulPlanSet, MatMulPrePlanList, MatMulToConvOptions};
pub mod matmul_layout;
pub mod mesh;
pub mod multiconv;
pub mod norms;

use std::rc::Rc;

use poplar_sys::bridge::poplin::ffi;
use poplar_sys::UniquePtr;

use crate::error::Error;
use crate::graph::{Graph, Tensor};
use crate::program::Sequence;

/// Planning memoization cache. Create once and reuse across poplin calls. Poplar accepts a null
/// cache; this wrapper always passes one, so the argument is never optional.
pub struct PlanningCache {
    pub(crate) raw: UniquePtr<ffi::PlanningCache>,
}

impl PlanningCache {
    pub fn new() -> Result<Self, Error> {
        Ok(Self {
            raw: ffi::planning_cache_new()?,
        })
    }
}

/// Registers poplin codelets. Popops codelets are registered first, as poplin requires.
pub fn add_codelets(graph: &Graph) -> Result<(), Error> {
    crate::popops::add_codelets(graph)?;
    let mut raw = graph.cell.borrow_mut();
    Ok(ffi::add_codelets(raw.pin_mut())?)
}

/// Rejects any tensor or sequence that belongs to another graph, before any FFI call.
fn check_owned(graph: &Graph, tensors: &[&Tensor], seq: &Sequence) -> Result<(), Error> {
    let owned = tensors.iter().all(|t| Rc::ptr_eq(&graph.cell, &t.graph))
        && Rc::ptr_eq(&graph.cell, &seq.graph);
    if owned {
        Ok(())
    } else {
        Err(Error::foreign_graph())
    }
}

/// The caller's planning cache, or a fresh one when `None`. A fresh cache only memoises plans for
/// this call (Poplar accepts a null cache; this is the same planning result without reuse).
fn call_cache<'a>(
    cache: Option<&'a mut PlanningCache>,
    fresh: &'a mut Option<PlanningCache>,
) -> Result<&'a mut PlanningCache, Error> {
    match cache {
        Some(cache) => Ok(cache),
        None => Ok(fresh.insert(PlanningCache::new()?)),
    }
}

/// Wraps a tensor returned by poplin into the given graph.
fn owned_tensor(graph: &Graph, raw: UniquePtr<poplar_sys::ffi::Tensor>) -> Tensor {
    Tensor {
        graph: graph.cell.clone(),
        raw,
    }
}
