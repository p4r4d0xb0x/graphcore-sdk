//! Experimental LU and QR factorisation (`poplin/experimental/LuFactorization.hpp`,
//! `poplin/experimental/QRFactorization.hpp`). LU and QR update their inputs in place.

use poplar_sys::bridge::poplin::ffi;

use super::{check_owned, owned_tensor};
use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, Tensor};
use crate::options::OptionFlags;
use crate::program::Sequence;

/// LU factorisation of `input` (updated in place), appended to `seq`. Returns Poplar's pair.
pub fn lu_factorization(
    graph: &Graph,
    input: &mut Tensor,
    seq: &mut Sequence,
    debug: &str,
) -> Result<(Tensor, Tensor), Error> {
    check_owned(graph, &[&*input], seq)?;
    let mut first = owned_tensor(graph, ffi::tensor_empty()?);
    let mut second = owned_tensor(graph, ffi::tensor_empty()?);
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::lu_factorization(
        raw_graph.pin_mut(),
        input.raw.pin_mut(),
        seq.raw.pin_mut(),
        debug,
        first.raw.pin_mut(),
        second.raw.pin_mut(),
    )?;
    Ok((first, second))
}

/// Allocates the two QR factorisation matrices for `m x n` input of element type `T`.
pub fn create_qr_factorization_matrices<T: Element>(
    graph: &Graph,
    m: usize,
    n: usize,
    debug: &str,
) -> Result<(Tensor, Tensor), Error> {
    let mut first = owned_tensor(graph, ffi::tensor_empty()?);
    let mut second = owned_tensor(graph, ffi::tensor_empty()?);
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::create_qr_factorization_matrices(
        raw_graph.pin_mut(),
        T::CODE,
        m,
        n,
        debug,
        first.raw.pin_mut(),
        second.raw.pin_mut(),
    )?;
    Ok((first, second))
}

/// QR factorisation of `a` into `q`, both updated in place, appended to `seq`.
pub fn qr_factorization(
    graph: &Graph,
    a: &mut Tensor,
    q: &mut Tensor,
    seq: &mut Sequence,
    debug: &str,
    options: &OptionFlags,
) -> Result<(), Error> {
    check_owned(graph, &[&*a, &*q], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::qr_factorization(
        raw_graph.pin_mut(),
        a.raw.pin_mut(),
        q.raw.pin_mut(),
        seq.raw.pin_mut(),
        debug,
        options.raw(),
    )?;
    Ok(())
}
