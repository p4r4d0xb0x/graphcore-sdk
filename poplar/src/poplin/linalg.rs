//! TriangularSolve and Cholesky (`poplin/TriangularSolve.hpp`, `poplin/Cholesky.hpp`).

use poplar_sys::bridge::poplin::ffi;

use super::{check_owned, owned_tensor, PlanningCache};
use crate::error::Error;
use crate::graph::{Graph, Tensor};
use crate::options::OptionFlags;
use crate::program::Sequence;

/// Solves `A X = B` (`left_side`) or `X A = B` for triangular `a`; returns `X` with the shape of `b`.
pub fn triangular_solve(
    graph: &Graph,
    a: &Tensor,
    b: &Tensor,
    left_side: bool,
    lower: bool,
    unit_diagonal: bool,
    seq: &mut Sequence,
    cache: Option<&mut PlanningCache>,
    options: &OptionFlags,
    debug: &str,
) -> Result<Tensor, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[a, b], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::triangular_solve(
        raw_graph.pin_mut(),
        &a.raw,
        &b.raw,
        left_side,
        lower,
        unit_diagonal,
        seq.raw.pin_mut(),
        cache.raw.pin_mut(),
        options.raw(),
        debug,
    )?;
    Ok(owned_tensor(graph, raw))
}

/// Cholesky factor of symmetric positive-definite `a`, lower or upper triangular.
pub fn cholesky(
    graph: &Graph,
    a: &Tensor,
    lower: bool,
    seq: &mut Sequence,
    cache: Option<&mut PlanningCache>,
    options: &OptionFlags,
    debug: &str,
) -> Result<Tensor, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[a], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::cholesky(
        raw_graph.pin_mut(),
        &a.raw,
        lower,
        seq.raw.pin_mut(),
        cache.raw.pin_mut(),
        options.raw(),
        debug,
    )?;
    Ok(owned_tensor(graph, raw))
}

/// Overwrites `a` with its Cholesky factor.
pub fn cholesky_in_place(
    graph: &Graph,
    a: &Tensor,
    lower: bool,
    seq: &mut Sequence,
    cache: Option<&mut PlanningCache>,
    options: &OptionFlags,
    debug: &str,
) -> Result<(), Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[a], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::cholesky_in_place(
        raw_graph.pin_mut(),
        &a.raw,
        lower,
        seq.raw.pin_mut(),
        cache.raw.pin_mut(),
        options.raw(),
        debug,
    )?;
    Ok(())
}
