//! Norm helpers (`poplin/Norms.hpp`): gamma/beta/params creation, whitening, normalisation, and
//! parameter/statistics gradients. The distributed-callback variants are not here (needs core, see
//! the wrap table). Pairs are returned as Poplar's pair order.

use std::rc::Rc;

use poplar_sys::bridge::poplin::ffi;

use super::{check_owned, owned_tensor};
use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, Tensor};
use crate::program::Sequence;

fn check_graph(graph: &Graph, tensors: &[&Tensor]) -> Result<(), Error> {
    if tensors.iter().all(|t| Rc::ptr_eq(&graph.cell, &t.graph)) {
        Ok(())
    } else {
        Err(Error::foreign_graph())
    }
}

/// Gamma tensor with the type of `acts` (`createNormGamma`, default type).
pub fn create_norm_gamma(graph: &Graph, acts: &Tensor, debug: &str) -> Result<Tensor, Error> {
    check_graph(graph, &[acts])?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::create_norm_gamma(raw_graph.pin_mut(), &acts.raw, debug)?;
    Ok(owned_tensor(graph, raw))
}

/// Gamma tensor with element type `T` (`createNormGamma`, typed overload).
pub fn create_norm_gamma_typed<T: Element>(
    graph: &Graph,
    acts: &Tensor,
    debug: &str,
) -> Result<Tensor, Error> {
    check_graph(graph, &[acts])?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::create_norm_gamma_typed(raw_graph.pin_mut(), &acts.raw, T::CODE, debug)?;
    Ok(owned_tensor(graph, raw))
}

/// Beta tensor with the type of `acts` (`createNormBeta`, default type).
pub fn create_norm_beta(graph: &Graph, acts: &Tensor, debug: &str) -> Result<Tensor, Error> {
    check_graph(graph, &[acts])?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::create_norm_beta(raw_graph.pin_mut(), &acts.raw, debug)?;
    Ok(owned_tensor(graph, raw))
}

/// Beta tensor with element type `T` (`createNormBeta`, typed overload).
pub fn create_norm_beta_typed<T: Element>(
    graph: &Graph,
    acts: &Tensor,
    debug: &str,
) -> Result<Tensor, Error> {
    check_graph(graph, &[acts])?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::create_norm_beta_typed(raw_graph.pin_mut(), &acts.raw, T::CODE, debug)?;
    Ok(owned_tensor(graph, raw))
}

/// Gamma and beta tensors for `acts` (`createNormParams`), in Poplar's pair order.
pub fn create_norm_params(
    graph: &Graph,
    acts: &Tensor,
    debug: &str,
) -> Result<(Tensor, Tensor), Error> {
    check_graph(graph, &[acts])?;
    let mut first = owned_tensor(graph, ffi::tensor_empty()?);
    let mut second = owned_tensor(graph, ffi::tensor_empty()?);
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::create_norm_params(
        raw_graph.pin_mut(),
        &acts.raw,
        debug,
        first.raw.pin_mut(),
        second.raw.pin_mut(),
    )?;
    Ok((first, second))
}

/// `(acts - mean) * inv_std_dev` appended to `seq` (`normWhiten`).
pub fn norm_whiten(
    graph: &Graph,
    acts: &Tensor,
    mean: &Tensor,
    inv_std_dev: &Tensor,
    seq: &mut Sequence,
    debug: &str,
) -> Result<Tensor, Error> {
    check_owned(graph, &[acts, mean, inv_std_dev], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::norm_whiten(
        raw_graph.pin_mut(),
        &acts.raw,
        &mean.raw,
        &inv_std_dev.raw,
        seq.raw.pin_mut(),
        debug,
    )?;
    Ok(owned_tensor(graph, raw))
}

/// `acts_whitened * gamma + beta` appended to `seq` (`normalise`).
pub fn normalise(
    graph: &Graph,
    acts_whitened: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    seq: &mut Sequence,
    debug: &str,
) -> Result<Tensor, Error> {
    check_owned(graph, &[acts_whitened, gamma, beta], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::normalise(
        raw_graph.pin_mut(),
        &acts_whitened.raw,
        &gamma.raw,
        &beta.raw,
        seq.raw.pin_mut(),
        debug,
    )?;
    Ok(owned_tensor(graph, raw))
}

/// Gamma and beta gradients with partials type `T` (`normParamGradients`), in Poplar's pair order.
pub fn norm_param_gradients<T: Element>(
    graph: &Graph,
    acts_whitened: &Tensor,
    grads_in: &Tensor,
    seq: &mut Sequence,
    debug: &str,
) -> Result<(Tensor, Tensor), Error> {
    check_owned(graph, &[acts_whitened, grads_in], seq)?;
    let mut first = owned_tensor(graph, ffi::tensor_empty()?);
    let mut second = owned_tensor(graph, ffi::tensor_empty()?);
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::norm_param_gradients(
        raw_graph.pin_mut(),
        &acts_whitened.raw,
        &grads_in.raw,
        seq.raw.pin_mut(),
        T::CODE,
        debug,
        first.raw.pin_mut(),
        second.raw.pin_mut(),
    )?;
    Ok((first, second))
}

/// Input gradients from output gradients and gamma (`normGradients`).
pub fn norm_gradients(
    graph: &Graph,
    grads_in: &Tensor,
    gamma: &Tensor,
    seq: &mut Sequence,
    debug: &str,
) -> Result<Tensor, Error> {
    check_owned(graph, &[grads_in, gamma], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::norm_gradients(
        raw_graph.pin_mut(),
        &grads_in.raw,
        &gamma.raw,
        seq.raw.pin_mut(),
        debug,
    )?;
    Ok(owned_tensor(graph, raw))
}

/// Gradients of the statistics with partials type `T` (`normStatisticsGradients`).
pub fn norm_statistics_gradients<T: Element>(
    graph: &Graph,
    acts_whitened: &Tensor,
    grads_in: &Tensor,
    inv_std_dev: &Tensor,
    seq: &mut Sequence,
    debug: &str,
) -> Result<Tensor, Error> {
    check_owned(graph, &[acts_whitened, grads_in, inv_std_dev], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::norm_statistics_gradients(
        raw_graph.pin_mut(),
        &acts_whitened.raw,
        &grads_in.raw,
        &inv_std_dev.raw,
        seq.raw.pin_mut(),
        T::CODE,
        debug,
    )?;
    Ok(owned_tensor(graph, raw))
}
