//! LayerNorm (`popnn/LayerNorm.hpp`).
//! Each entry checks graph ownership before the FFI call. Partials type comes from `T::CODE`.

use std::rc::Rc;

use poplar_sys::bridge::popnn::ffi;
use poplar_sys::UniquePtr;

use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, GraphCell, Tensor};
use crate::options::OptionFlags;
use crate::program::Sequence;

fn check_owner(graph: &Graph, tensors: &[&Tensor], seq: &Sequence) -> Result<(), Error> {
    let tensors_ok = tensors.iter().all(|t| Rc::ptr_eq(&graph.cell, &t.graph));
    if tensors_ok && Rc::ptr_eq(&graph.cell, &seq.graph) {
        Ok(())
    } else {
        Err(Error::foreign_graph())
    }
}

fn pair(graph: &GraphCell, raw: &UniquePtr<ffi::TensorPairHandle>) -> (Tensor, Tensor) {
    (
        Tensor { graph: graph.clone(), raw: ffi::tensor_pair_first(raw) },
        Tensor { graph: graph.clone(), raw: ffi::tensor_pair_second(raw) },
    )
}

/// `popnn::ln::layerNormStatistics`: returns `(mean, invStdDev)`.
pub fn layer_norm_statistics<T: Element>(graph: &Graph, acts: &Tensor, eps: f32, unbiased_var_estimate: bool, stable_algo: bool, options: &OptionFlags, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[acts], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::layer_norm_statistics(raw_graph.pin_mut(), &acts.raw, eps, unbiased_var_estimate, stable_algo, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(pair(&graph.cell, &raw))
}

/// `popnn::ln::layerNormWhiten`.
pub fn layer_norm_whiten(graph: &Graph, acts: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[acts, mean, inv_std_dev], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::layer_norm_whiten(raw_graph.pin_mut(), &acts.raw, &mean.raw, &inv_std_dev.raw, options.raw(), seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `popnn::ln::layerNormalise`: returns `(normActs, ...)` as the C++ pair.
pub fn layer_norm_normalise(graph: &Graph, acts: &Tensor, gamma: &Tensor, beta: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[acts, gamma, beta, mean, inv_std_dev], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::layer_norm_normalise(raw_graph.pin_mut(), &acts.raw, &gamma.raw, &beta.raw, &mean.raw, &inv_std_dev.raw, options.raw(), seq.raw.pin_mut())?;
    Ok(pair(&graph.cell, &raw))
}

/// `popnn::ln::layerNormParamGradients` (activations, mean, invStdDev): returns `(gammaDelta, betaDelta)`.
pub fn layer_norm_param_gradients<T: Element>(graph: &Graph, acts: &Tensor, grads_in: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[acts, grads_in, mean, inv_std_dev], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::layer_norm_param_gradients(raw_graph.pin_mut(), &acts.raw, &grads_in.raw, &mean.raw, &inv_std_dev.raw, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(pair(&graph.cell, &raw))
}

/// `popnn::ln::layerNormParamGradients` (whitened activations): returns `(gammaDelta, betaDelta)`.
pub fn layer_norm_param_gradients_whitened<T: Element>(graph: &Graph, acts_whitened: &Tensor, grads_in: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[acts_whitened, grads_in], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::layer_norm_param_gradients_whitened(raw_graph.pin_mut(), &acts_whitened.raw, &grads_in.raw, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(pair(&graph.cell, &raw))
}

/// `popnn::ln::layerNormGradients` (activations, mean, invStdDev, gamma).
pub fn layer_norm_gradients<T: Element>(graph: &Graph, acts: &Tensor, grads_in: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, gamma: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[acts, grads_in, mean, inv_std_dev, gamma], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::layer_norm_gradients(raw_graph.pin_mut(), &acts.raw, &grads_in.raw, &mean.raw, &inv_std_dev.raw, &gamma.raw, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `popnn::ln::layerNormGradients` (whitened activations, invStdDev, gamma).
pub fn layer_norm_gradients_whitened<T: Element>(graph: &Graph, acts_whitened: &Tensor, grads_in: &Tensor, inv_std_dev: &Tensor, gamma: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[acts_whitened, grads_in, inv_std_dev, gamma], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::layer_norm_gradients_whitened(raw_graph.pin_mut(), &acts_whitened.raw, &grads_in.raw, &inv_std_dev.raw, &gamma.raw, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `popnn::ln::layerNormParamUpdate` with a float scale; updates `gamma` and `beta` in place.
pub fn layer_norm_param_update(graph: &Graph, gamma_delta: &Tensor, beta_delta: &Tensor, scale: f32, gamma: &mut Tensor, beta: &mut Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(), Error> {
    check_owner(graph, &[gamma_delta, beta_delta, gamma, beta], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::layer_norm_param_update(raw_graph.pin_mut(), &gamma_delta.raw, &beta_delta.raw, scale, gamma.raw.pin_mut(), beta.raw.pin_mut(), options.raw(), seq.raw.pin_mut())?)
}

/// `popnn::ln::layerNormParamUpdate` with a tensor scale; updates `gamma` and `beta` in place.
pub fn layer_norm_param_update_tensor_scale(graph: &Graph, gamma_delta: &Tensor, beta_delta: &Tensor, scale: &Tensor, gamma: &mut Tensor, beta: &mut Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(), Error> {
    check_owner(graph, &[gamma_delta, beta_delta, scale, gamma, beta], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::layer_norm_param_update_tensor_scale(raw_graph.pin_mut(), &gamma_delta.raw, &beta_delta.raw, &scale.raw, gamma.raw.pin_mut(), beta.raw.pin_mut(), options.raw(), seq.raw.pin_mut())?)
}
