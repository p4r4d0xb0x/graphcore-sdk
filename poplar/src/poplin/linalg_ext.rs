//! TriangularSolve and Cholesky helpers (`poplin/TriangularSolve.hpp`, `poplin/Cholesky.hpp`).
//! The plan-parameter functions (`getTriangularSolveMatMulPrePlanParameters`,
//! `getCholeskyMatMulPrePlanParameters`) depend on the MatMul plan set and are not here.

use poplar_sys::bridge::poplin::ffi;

use super::{check_owned, owned_tensor, PlanningCache};
use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, Tensor};
use crate::options::OptionFlags;
use crate::program::Sequence;

/// Left-hand-side input of a triangular solve with input element type `I` and output type `O`.
pub fn create_triangular_solve_input_lhs<I: Element, O: Element>(
    graph: &Graph,
    a_shape: &[usize],
    b_shape: &[usize],
    left_side: bool,
    debug: &str,
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::create_triangular_solve_input_lhs(
        raw_graph.pin_mut(),
        I::CODE,
        O::CODE,
        a_shape,
        b_shape,
        left_side,
        debug,
        options.raw(),
        cache.raw.pin_mut(),
    )?;
    Ok(owned_tensor(graph, raw))
}

/// Right-hand-side input of a triangular solve with input element type `I` and output type `O`.
pub fn create_triangular_solve_input_rhs<I: Element, O: Element>(
    graph: &Graph,
    a_shape: &[usize],
    b_shape: &[usize],
    left_side: bool,
    debug: &str,
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::create_triangular_solve_input_rhs(
        raw_graph.pin_mut(),
        I::CODE,
        O::CODE,
        a_shape,
        b_shape,
        left_side,
        debug,
        options.raw(),
        cache.raw.pin_mut(),
    )?;
    Ok(owned_tensor(graph, raw))
}

/// Mask of the lower or upper triangle of `a` appended to `seq` (`triangularMask`).
pub fn triangular_mask(
    graph: &Graph,
    a: &Tensor,
    lower: bool,
    unit_diagonal: bool,
    seq: &mut Sequence,
    debug: &str,
) -> Result<Tensor, Error> {
    check_owned(graph, &[a], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::triangular_mask(
        raw_graph.pin_mut(),
        &a.raw,
        lower,
        unit_diagonal,
        seq.raw.pin_mut(),
        debug,
    )?;
    Ok(owned_tensor(graph, raw))
}

/// Input tensor for a Cholesky factorisation of element type `T` (`createCholeskyInput`).
pub fn create_cholesky_input<T: Element>(
    graph: &Graph,
    shape: &[usize],
    lower: bool,
    debug: &str,
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::create_cholesky_input(
        raw_graph.pin_mut(),
        T::CODE,
        shape,
        lower,
        debug,
        options.raw(),
        cache.raw.pin_mut(),
    )?;
    Ok(owned_tensor(graph, raw))
}
