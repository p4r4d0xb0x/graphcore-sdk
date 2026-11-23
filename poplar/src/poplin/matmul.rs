//! MatMul (`poplin/MatMul.hpp`). Overloads are distinct names: `_to_type` takes an explicit output
//! element type, `_with_output` writes into a caller tensor, `_scalar`/`_tensor` select the `k` kind.

use poplar_sys::bridge::poplin::ffi;

use super::{check_owned, owned_tensor, PlanningCache};
use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, Tensor};
use crate::options::OptionFlags;
use crate::program::Sequence;

/// `A x B` appended to `seq`; the output type is the type of `a`.
pub fn mat_mul(
    graph: &Graph,
    a: &Tensor,
    b: &Tensor,
    seq: &mut Sequence,
    cache: Option<&mut PlanningCache>,
    options: &OptionFlags,
    debug: &str,
) -> Result<Tensor, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[a, b], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::mat_mul(
        raw_graph.pin_mut(),
        &a.raw,
        &b.raw,
        seq.raw.pin_mut(),
        cache.raw.pin_mut(),
        options.raw(),
        debug,
    )?;
    Ok(owned_tensor(graph, raw))
}

/// `A x B` appended to `seq` with output element type `T`.
pub fn mat_mul_to_type<T: Element>(
    graph: &Graph,
    a: &Tensor,
    b: &Tensor,
    seq: &mut Sequence,
    cache: Option<&mut PlanningCache>,
    options: &OptionFlags,
    debug: &str,
) -> Result<Tensor, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[a, b], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::mat_mul_to_type(
        raw_graph.pin_mut(),
        &a.raw,
        &b.raw,
        seq.raw.pin_mut(),
        T::CODE,
        cache.raw.pin_mut(),
        options.raw(),
        debug,
    )?;
    Ok(owned_tensor(graph, raw))
}

/// `A x B` written into the existing tensor `out`.
pub fn mat_mul_with_output(
    graph: &Graph,
    a: &Tensor,
    b: &Tensor,
    out: &mut Tensor,
    seq: &mut Sequence,
    cache: Option<&mut PlanningCache>,
    options: &OptionFlags,
    debug: &str,
) -> Result<(), Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[a, b, &*out], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::mat_mul_with_output(
        raw_graph.pin_mut(),
        &a.raw,
        &b.raw,
        out.raw.pin_mut(),
        seq.raw.pin_mut(),
        cache.raw.pin_mut(),
        options.raw(),
        debug,
    )?;
    Ok(())
}

/// Grouped `A x B` with output element type `T`. Inputs have shape `[G, M, K]` and `[G, K, N]`.
pub fn mat_mul_grouped_to_type<T: Element>(
    graph: &Graph,
    a: &Tensor,
    b: &Tensor,
    seq: &mut Sequence,
    cache: Option<&mut PlanningCache>,
    options: &OptionFlags,
    debug: &str,
) -> Result<Tensor, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[a, b], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::mat_mul_grouped_to_type(
        raw_graph.pin_mut(),
        &a.raw,
        &b.raw,
        seq.raw.pin_mut(),
        T::CODE,
        cache.raw.pin_mut(),
        options.raw(),
        debug,
    )?;
    Ok(owned_tensor(graph, raw))
}

/// Grouped `A x B` written into the existing tensor `out`.
pub fn mat_mul_grouped_with_output(
    graph: &Graph,
    a: &Tensor,
    b: &Tensor,
    out: &mut Tensor,
    seq: &mut Sequence,
    cache: Option<&mut PlanningCache>,
    options: &OptionFlags,
    debug: &str,
) -> Result<(), Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[a, b, &*out], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::mat_mul_grouped_with_output(
        raw_graph.pin_mut(),
        &a.raw,
        &b.raw,
        out.raw.pin_mut(),
        seq.raw.pin_mut(),
        cache.raw.pin_mut(),
        options.raw(),
        debug,
    )?;
    Ok(())
}

/// `C += k * A x B` with a scalar `k`.
pub fn mat_mul_acc_scalar(
    graph: &Graph,
    c: &Tensor,
    k: f32,
    a: &Tensor,
    b: &Tensor,
    seq: &mut Sequence,
    cache: Option<&mut PlanningCache>,
    options: &OptionFlags,
    debug: &str,
) -> Result<(), Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[c, a, b], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::mat_mul_acc_scalar(
        raw_graph.pin_mut(),
        &c.raw,
        k,
        &a.raw,
        &b.raw,
        seq.raw.pin_mut(),
        cache.raw.pin_mut(),
        options.raw(),
        debug,
    )?;
    Ok(())
}

/// `C += k * A x B` where `k` is a single-element tensor.
pub fn mat_mul_acc_tensor(
    graph: &Graph,
    c: &Tensor,
    k: &Tensor,
    a: &Tensor,
    b: &Tensor,
    seq: &mut Sequence,
    cache: Option<&mut PlanningCache>,
    options: &OptionFlags,
    debug: &str,
) -> Result<(), Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[c, k, a, b], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::mat_mul_acc_tensor(
        raw_graph.pin_mut(),
        &c.raw,
        &k.raw,
        &a.raw,
        &b.raw,
        seq.raw.pin_mut(),
        cache.raw.pin_mut(),
        options.raw(),
        debug,
    )?;
    Ok(())
}

/// Grouped `C += k * A x B` with a scalar `k`.
pub fn mat_mul_grouped_acc_scalar(
    graph: &Graph,
    c: &Tensor,
    k: f32,
    a: &Tensor,
    b: &Tensor,
    seq: &mut Sequence,
    cache: Option<&mut PlanningCache>,
    options: &OptionFlags,
    debug: &str,
) -> Result<(), Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[c, a, b], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::mat_mul_grouped_acc_scalar(
        raw_graph.pin_mut(),
        &c.raw,
        k,
        &a.raw,
        &b.raw,
        seq.raw.pin_mut(),
        cache.raw.pin_mut(),
        options.raw(),
        debug,
    )?;
    Ok(())
}

/// Grouped `C += k * A x B` where `k` is a single-element tensor.
pub fn mat_mul_grouped_acc_tensor(
    graph: &Graph,
    c: &Tensor,
    k: &Tensor,
    a: &Tensor,
    b: &Tensor,
    seq: &mut Sequence,
    cache: Option<&mut PlanningCache>,
    options: &OptionFlags,
    debug: &str,
) -> Result<(), Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[c, k, a, b], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::mat_mul_grouped_acc_tensor(
        raw_graph.pin_mut(),
        &c.raw,
        &k.raw,
        &a.raw,
        &b.raw,
        seq.raw.pin_mut(),
        cache.raw.pin_mut(),
        options.raw(),
        debug,
    )?;
    Ok(())
}
