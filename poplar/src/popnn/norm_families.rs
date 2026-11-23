//! BatchNorm, GroupNorm, InstanceNorm and Norms helpers (`popnn/BatchNorm.hpp`, `GroupNorm.hpp`,
//! `InstanceNorm.hpp`, `Norms.hpp`). Each entry checks graph ownership before the FFI call. The
//! distributed BatchNorm overloads are in [`rnn`](super::rnn) and re-exported from [`popnn`](super).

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


/// BatchNorm statistics: returns `(mean, invStdDev)`.
pub fn batch_norm_statistics<T: Element>(graph: &Graph, acts: &Tensor, eps: f32, unbiased_var_estimate: bool, stable_algo: bool, options: &OptionFlags, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[acts], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::bn_statistics(raw_graph.pin_mut(), &acts.raw, eps, unbiased_var_estimate, stable_algo, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(pair(&graph.cell, &raw))
}

/// BatchNorm whitening with precomputed mean and invStdDev.
pub fn batch_norm_whiten(graph: &Graph, acts: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[acts, mean, inv_std_dev], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::bn_whiten(raw_graph.pin_mut(), &acts.raw, &mean.raw, &inv_std_dev.raw, options.raw(), seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// BatchNorm normalise: returns the normalised activations and a second output of the C++ pair.
pub fn batch_norm_normalise(graph: &Graph, acts: &Tensor, gamma: &Tensor, beta: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[acts, gamma, beta, mean, inv_std_dev], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::bn_normalise(raw_graph.pin_mut(), &acts.raw, &gamma.raw, &beta.raw, &mean.raw, &inv_std_dev.raw, options.raw(), seq.raw.pin_mut())?;
    Ok(pair(&graph.cell, &raw))
}

/// BatchNorm parameter gradients (activations, mean, invStdDev): returns `(gammaDelta, betaDelta)`.
pub fn batch_norm_param_gradients<T: Element>(graph: &Graph, acts: &Tensor, grads_in: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[acts, grads_in, mean, inv_std_dev], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::bn_param_gradients(raw_graph.pin_mut(), &acts.raw, &grads_in.raw, &mean.raw, &inv_std_dev.raw, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(pair(&graph.cell, &raw))
}

/// BatchNorm parameter gradients (whitened activations): returns `(gammaDelta, betaDelta)`.
pub fn batch_norm_param_gradients_whitened<T: Element>(graph: &Graph, acts_whitened: &Tensor, grads_in: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[acts_whitened, grads_in], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::bn_param_gradients_whitened(raw_graph.pin_mut(), &acts_whitened.raw, &grads_in.raw, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(pair(&graph.cell, &raw))
}

/// BatchNorm input gradients (activations, mean, invStdDev, gamma).
pub fn batch_norm_gradients<T: Element>(graph: &Graph, acts: &Tensor, grads_in: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, gamma: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[acts, grads_in, mean, inv_std_dev, gamma], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::bn_gradients(raw_graph.pin_mut(), &acts.raw, &grads_in.raw, &mean.raw, &inv_std_dev.raw, &gamma.raw, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// BatchNorm input gradients (whitened activations, invStdDev, gamma).
pub fn batch_norm_gradients_whitened<T: Element>(graph: &Graph, acts_whitened: &Tensor, grads_in: &Tensor, inv_std_dev: &Tensor, gamma: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[acts_whitened, grads_in, inv_std_dev, gamma], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::bn_gradients_whitened(raw_graph.pin_mut(), &acts_whitened.raw, &grads_in.raw, &inv_std_dev.raw, &gamma.raw, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// BatchNorm parameter update with a float scale; updates `gamma` and `beta` in place.
pub fn batch_norm_param_update(graph: &Graph, gamma_delta: &Tensor, beta_delta: &Tensor, scale: f32, gamma: &mut Tensor, beta: &mut Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(), Error> {
    check_owner(graph, &[gamma_delta, beta_delta, gamma, beta], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::bn_param_update(raw_graph.pin_mut(), &gamma_delta.raw, &beta_delta.raw, scale, gamma.raw.pin_mut(), beta.raw.pin_mut(), options.raw(), seq.raw.pin_mut())?)
}

/// BatchNorm parameter update with a tensor scale; updates `gamma` and `beta` in place.
pub fn batch_norm_param_update_tensor_scale(graph: &Graph, gamma_delta: &Tensor, beta_delta: &Tensor, scale: &Tensor, gamma: &mut Tensor, beta: &mut Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(), Error> {
    check_owner(graph, &[gamma_delta, beta_delta, scale, gamma, beta], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::bn_param_update_tensor_scale(raw_graph.pin_mut(), &gamma_delta.raw, &beta_delta.raw, &scale.raw, gamma.raw.pin_mut(), beta.raw.pin_mut(), options.raw(), seq.raw.pin_mut())?)
}

/// GroupNorm statistics: returns `(mean, invStdDev)`.
pub fn group_norm_statistics<T: Element>(graph: &Graph, acts: &Tensor, eps: f32, num_groups: u32, unbiased_var_estimate: bool, stable_algo: bool, options: &OptionFlags, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[acts], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::gn_statistics(raw_graph.pin_mut(), &acts.raw, eps, num_groups, unbiased_var_estimate, stable_algo, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(pair(&graph.cell, &raw))
}

/// GroupNorm whitening with precomputed mean and invStdDev.
pub fn group_norm_whiten(graph: &Graph, acts: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[acts, mean, inv_std_dev], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::gn_whiten(raw_graph.pin_mut(), &acts.raw, &mean.raw, &inv_std_dev.raw, options.raw(), seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// GroupNorm normalise: returns the normalised activations and a second output of the C++ pair.
pub fn group_norm_normalise(graph: &Graph, acts: &Tensor, gamma: &Tensor, beta: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[acts, gamma, beta, mean, inv_std_dev], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::gn_normalise(raw_graph.pin_mut(), &acts.raw, &gamma.raw, &beta.raw, &mean.raw, &inv_std_dev.raw, options.raw(), seq.raw.pin_mut())?;
    Ok(pair(&graph.cell, &raw))
}

/// GroupNorm parameter gradients (activations, mean, invStdDev): returns `(gammaDelta, betaDelta)`.
pub fn group_norm_param_gradients<T: Element>(graph: &Graph, acts: &Tensor, grads_in: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[acts, grads_in, mean, inv_std_dev], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::gn_param_gradients(raw_graph.pin_mut(), &acts.raw, &grads_in.raw, &mean.raw, &inv_std_dev.raw, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(pair(&graph.cell, &raw))
}

/// GroupNorm parameter gradients (whitened activations): returns `(gammaDelta, betaDelta)`.
pub fn group_norm_param_gradients_whitened<T: Element>(graph: &Graph, acts_whitened: &Tensor, grads_in: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[acts_whitened, grads_in], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::gn_param_gradients_whitened(raw_graph.pin_mut(), &acts_whitened.raw, &grads_in.raw, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(pair(&graph.cell, &raw))
}

/// GroupNorm input gradients (activations, mean, invStdDev, gamma).
pub fn group_norm_gradients<T: Element>(graph: &Graph, acts: &Tensor, grads_in: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, gamma: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[acts, grads_in, mean, inv_std_dev, gamma], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::gn_gradients(raw_graph.pin_mut(), &acts.raw, &grads_in.raw, &mean.raw, &inv_std_dev.raw, &gamma.raw, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// GroupNorm input gradients (whitened activations, invStdDev, gamma).
pub fn group_norm_gradients_whitened<T: Element>(graph: &Graph, acts_whitened: &Tensor, grads_in: &Tensor, inv_std_dev: &Tensor, gamma: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[acts_whitened, grads_in, inv_std_dev, gamma], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::gn_gradients_whitened(raw_graph.pin_mut(), &acts_whitened.raw, &grads_in.raw, &inv_std_dev.raw, &gamma.raw, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// GroupNorm parameter update with a float scale; updates `gamma` and `beta` in place.
pub fn group_norm_param_update(graph: &Graph, gamma_delta: &Tensor, beta_delta: &Tensor, scale: f32, gamma: &mut Tensor, beta: &mut Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(), Error> {
    check_owner(graph, &[gamma_delta, beta_delta, gamma, beta], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::gn_param_update(raw_graph.pin_mut(), &gamma_delta.raw, &beta_delta.raw, scale, gamma.raw.pin_mut(), beta.raw.pin_mut(), options.raw(), seq.raw.pin_mut())?)
}

/// GroupNorm parameter update with a tensor scale; updates `gamma` and `beta` in place.
pub fn group_norm_param_update_tensor_scale(graph: &Graph, gamma_delta: &Tensor, beta_delta: &Tensor, scale: &Tensor, gamma: &mut Tensor, beta: &mut Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(), Error> {
    check_owner(graph, &[gamma_delta, beta_delta, scale, gamma, beta], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::gn_param_update_tensor_scale(raw_graph.pin_mut(), &gamma_delta.raw, &beta_delta.raw, &scale.raw, gamma.raw.pin_mut(), beta.raw.pin_mut(), options.raw(), seq.raw.pin_mut())?)
}

/// InstanceNorm statistics: returns `(mean, invStdDev)`.
pub fn instance_norm_statistics<T: Element>(graph: &Graph, acts: &Tensor, eps: f32, unbiased_var_estimate: bool, stable_algo: bool, options: &OptionFlags, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[acts], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::in_statistics(raw_graph.pin_mut(), &acts.raw, eps, unbiased_var_estimate, stable_algo, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(pair(&graph.cell, &raw))
}

/// InstanceNorm whitening with precomputed mean and invStdDev.
pub fn instance_norm_whiten(graph: &Graph, acts: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[acts, mean, inv_std_dev], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::in_whiten(raw_graph.pin_mut(), &acts.raw, &mean.raw, &inv_std_dev.raw, options.raw(), seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// InstanceNorm normalise: returns the normalised activations and a second output of the C++ pair.
pub fn instance_norm_normalise(graph: &Graph, acts: &Tensor, gamma: &Tensor, beta: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[acts, gamma, beta, mean, inv_std_dev], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::in_normalise(raw_graph.pin_mut(), &acts.raw, &gamma.raw, &beta.raw, &mean.raw, &inv_std_dev.raw, options.raw(), seq.raw.pin_mut())?;
    Ok(pair(&graph.cell, &raw))
}

/// InstanceNorm parameter gradients (activations, mean, invStdDev): returns `(gammaDelta, betaDelta)`.
pub fn instance_norm_param_gradients<T: Element>(graph: &Graph, acts: &Tensor, grads_in: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[acts, grads_in, mean, inv_std_dev], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::in_param_gradients(raw_graph.pin_mut(), &acts.raw, &grads_in.raw, &mean.raw, &inv_std_dev.raw, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(pair(&graph.cell, &raw))
}

/// InstanceNorm parameter gradients (whitened activations): returns `(gammaDelta, betaDelta)`.
pub fn instance_norm_param_gradients_whitened<T: Element>(graph: &Graph, acts_whitened: &Tensor, grads_in: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[acts_whitened, grads_in], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::in_param_gradients_whitened(raw_graph.pin_mut(), &acts_whitened.raw, &grads_in.raw, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(pair(&graph.cell, &raw))
}

/// InstanceNorm input gradients (activations, mean, invStdDev, gamma).
pub fn instance_norm_gradients<T: Element>(graph: &Graph, acts: &Tensor, grads_in: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, gamma: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[acts, grads_in, mean, inv_std_dev, gamma], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::in_gradients(raw_graph.pin_mut(), &acts.raw, &grads_in.raw, &mean.raw, &inv_std_dev.raw, &gamma.raw, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// InstanceNorm input gradients (whitened activations, invStdDev, gamma).
pub fn instance_norm_gradients_whitened<T: Element>(graph: &Graph, acts_whitened: &Tensor, grads_in: &Tensor, inv_std_dev: &Tensor, gamma: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[acts_whitened, grads_in, inv_std_dev, gamma], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::in_gradients_whitened(raw_graph.pin_mut(), &acts_whitened.raw, &grads_in.raw, &inv_std_dev.raw, &gamma.raw, T::CODE, options.raw(), seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// InstanceNorm parameter update with a float scale; updates `gamma` and `beta` in place.
pub fn instance_norm_param_update(graph: &Graph, gamma_delta: &Tensor, beta_delta: &Tensor, scale: f32, gamma: &mut Tensor, beta: &mut Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(), Error> {
    check_owner(graph, &[gamma_delta, beta_delta, gamma, beta], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::in_param_update(raw_graph.pin_mut(), &gamma_delta.raw, &beta_delta.raw, scale, gamma.raw.pin_mut(), beta.raw.pin_mut(), options.raw(), seq.raw.pin_mut())?)
}

/// InstanceNorm parameter update with a tensor scale; updates `gamma` and `beta` in place.
pub fn instance_norm_param_update_tensor_scale(graph: &Graph, gamma_delta: &Tensor, beta_delta: &Tensor, scale: &Tensor, gamma: &mut Tensor, beta: &mut Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<(), Error> {
    check_owner(graph, &[gamma_delta, beta_delta, scale, gamma, beta], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::in_param_update_tensor_scale(raw_graph.pin_mut(), &gamma_delta.raw, &beta_delta.raw, &scale.raw, gamma.raw.pin_mut(), beta.raw.pin_mut(), options.raw(), seq.raw.pin_mut())?)
}

/// `popnn::bn::batchNormalise` with combined multiplicand and addend (affine form).
pub fn batch_norm_normalise_affine(graph: &Graph, acts: &Tensor, combined_multiplicand: &Tensor, addend: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[acts, combined_multiplicand, addend], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::bn_normalise_affine(raw_graph.pin_mut(), &acts.raw, &combined_multiplicand.raw, &addend.raw, options.raw(), seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `popnn::in::getFwdFlops`.
pub fn instance_norm_fwd_flops(num_channels: u64, acts_per_channel: u64, compute_stats: bool) -> u64 {
    ffi::in_fwd_flops(num_channels, acts_per_channel, compute_stats)
}

/// `popnn::in::getBwdFlops`.
pub fn instance_norm_bwd_flops(num_channels: u64, acts_per_channel: u64) -> u64 {
    ffi::in_bwd_flops(num_channels, acts_per_channel)
}

/// `popnn::in::getWuFlops`.
pub fn instance_norm_wu_flops(num_channels: u64, acts_per_channel: u64) -> u64 {
    ffi::in_wu_flops(num_channels, acts_per_channel)
}

/// `popnn::getNormFwdFlops`.
pub fn norm_fwd_flops(statistics_size: usize, num_acts_elements: usize, compute_stats: bool) -> u64 {
    ffi::norm_fwd_flops(statistics_size, num_acts_elements, compute_stats)
}

/// `popnn::getNormBwdFlops`.
pub fn norm_bwd_flops(statistics_size: usize, num_acts_elements: usize) -> u64 {
    ffi::norm_bwd_flops(statistics_size, num_acts_elements)
}

/// `popnn::getNormWuFlops`.
pub fn norm_wu_flops(params_size: usize, num_acts_elements: usize) -> u64 {
    ffi::norm_wu_flops(params_size, num_acts_elements)
}

/// `popnn::createNormGamma`.
pub fn norm_create_gamma(graph: &Graph, acts: &Tensor) -> Result<Tensor, Error> {
    check_owner_tensor(graph, acts)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::norm_create_gamma(raw_graph.pin_mut(), &acts.raw)?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `popnn::createNormBeta`.
pub fn norm_create_beta(graph: &Graph, acts: &Tensor) -> Result<Tensor, Error> {
    check_owner_tensor(graph, acts)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::norm_create_beta(raw_graph.pin_mut(), &acts.raw)?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `popnn::createNormParams`: returns `(gamma, beta)`.
pub fn norm_create_params(graph: &Graph, acts: &Tensor) -> Result<(Tensor, Tensor), Error> {
    check_owner_tensor(graph, acts)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::norm_create_params(raw_graph.pin_mut(), &acts.raw)?;
    Ok(pair(&graph.cell, &raw))
}

fn check_owner_tensor(graph: &Graph, acts: &Tensor) -> Result<(), Error> {
    if Rc::ptr_eq(&graph.cell, &acts.graph) {
        Ok(())
    } else {
        Err(Error::foreign_graph())
    }
}
