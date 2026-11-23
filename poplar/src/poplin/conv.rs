//! Convolution (`poplin/Convolution.hpp`) with the `ConvParams` struct from `conv_params`.
//! Overloads are distinct names: `create_biases` (no params) vs `create_biases_for_params`.

use std::rc::Rc;

use poplar_sys::bridge::poplin::ffi;

use super::conv_params::ConvParams;
use super::{check_owned, owned_tensor, PlanningCache};
use crate::error::Error;
use crate::graph::{Graph, Tensor};
use crate::options::OptionFlags;
use crate::program::Sequence;

/// Forward-pass FLOPs (`getFwdFlops`).
pub fn fwd_flops(params: &ConvParams) -> Result<u64, Error> {
    Ok(ffi::conv_fwd_flops(params)?)
}

/// Backward-pass FLOPs (`getBwdFlops`).
pub fn bwd_flops(params: &ConvParams) -> Result<u64, Error> {
    Ok(ffi::conv_bwd_flops(params)?)
}

/// Weight-update FLOPs (`getWuFlops`).
pub fn wu_flops(params: &ConvParams) -> Result<u64, Error> {
    Ok(ffi::conv_wu_flops(params)?)
}

/// Ideal forward cycle count on the graph's target (`getFwdPerfectCycleCount`).
pub fn fwd_perfect_cycle_count(graph: &Graph, params: &ConvParams) -> Result<f64, Error> {
    let raw = graph.cell.borrow();
    Ok(ffi::conv_fwd_perfect_cycle_count(&raw, params)?)
}

/// Ideal backward cycle count (`getBwdPerfectCycleCount`).
pub fn bwd_perfect_cycle_count(graph: &Graph, params: &ConvParams) -> Result<f64, Error> {
    let raw = graph.cell.borrow();
    Ok(ffi::conv_bwd_perfect_cycle_count(&raw, params)?)
}

/// Ideal weight-update cycle count (`getWuPerfectCycleCount`).
pub fn wu_perfect_cycle_count(graph: &Graph, params: &ConvParams) -> Result<f64, Error> {
    let raw = graph.cell.borrow();
    Ok(ffi::conv_wu_perfect_cycle_count(&raw, params)?)
}

/// Weight tensor for `params` (`createWeights`).
pub fn create_weights(
    graph: &Graph,
    params: &ConvParams,
    debug: &str,
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::create_conv_weights(
        raw_graph.pin_mut(),
        params,
        debug,
        options.raw(),
        cache.raw.pin_mut(),
    )?;
    Ok(owned_tensor(graph, raw))
}

/// Bias tensor matching `activations` (`createBiases`, no params overload).
pub fn create_biases(graph: &Graph, activations: &Tensor, debug: &str) -> Result<Tensor, Error> {
    if !Rc::ptr_eq(&graph.cell, &activations.graph) {
        return Err(Error::foreign_graph());
    }
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::create_conv_biases(raw_graph.pin_mut(), &activations.raw, debug)?;
    Ok(owned_tensor(graph, raw))
}

/// Bias tensor for `params` and `activations` (`createBiases` with params overload).
pub fn create_biases_for_params(
    graph: &Graph,
    activations: &Tensor,
    params: &ConvParams,
    debug: &str,
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    if !Rc::ptr_eq(&graph.cell, &activations.graph) {
        return Err(Error::foreign_graph());
    }
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::create_conv_biases_for_params(
        raw_graph.pin_mut(),
        &activations.raw,
        params,
        debug,
        options.raw(),
        cache.raw.pin_mut(),
    )?;
    Ok(owned_tensor(graph, raw))
}

/// Input tensor layout for `params` (`createInput`).
pub fn create_input(
    graph: &Graph,
    params: &ConvParams,
    debug: &str,
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::create_conv_input(
        raw_graph.pin_mut(),
        params,
        debug,
        options.raw(),
        cache.raw.pin_mut(),
    )?;
    Ok(owned_tensor(graph, raw))
}

/// Output tensor layout for `params` (`createConvOutput`).
pub fn create_conv_output(
    graph: &Graph,
    params: &ConvParams,
    debug: &str,
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::create_conv_output(
        raw_graph.pin_mut(),
        params,
        debug,
        options.raw(),
        cache.raw.pin_mut(),
    )?;
    Ok(owned_tensor(graph, raw))
}

/// Convolution of `input` with `weights`, appended to `seq` (`convolution`).
#[allow(clippy::too_many_arguments)]
pub fn convolution(
    graph: &Graph,
    input: &Tensor,
    weights: &Tensor,
    params: &ConvParams,
    transpose_and_flip_weights: bool,
    seq: &mut Sequence,
    debug: &str,
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[input, weights], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::convolution(
        raw_graph.pin_mut(),
        &input.raw,
        &weights.raw,
        params,
        transpose_and_flip_weights,
        seq.raw.pin_mut(),
        debug,
        options.raw(),
        cache.raw.pin_mut(),
    )?;
    Ok(owned_tensor(graph, raw))
}

/// Convolution written into the existing tensor `out` (`convolutionWithOutput`).
#[allow(clippy::too_many_arguments)]
pub fn convolution_with_output(
    graph: &Graph,
    input: &Tensor,
    weights: &Tensor,
    out: &Tensor,
    params: &ConvParams,
    transpose_and_flip_weights: bool,
    seq: &mut Sequence,
    debug: &str,
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<(), Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[input, weights, out], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::convolution_with_output(
        raw_graph.pin_mut(),
        &input.raw,
        &weights.raw,
        &out.raw,
        params,
        transpose_and_flip_weights,
        seq.raw.pin_mut(),
        debug,
        options.raw(),
        cache.raw.pin_mut(),
    )?;
    Ok(())
}

/// Adds `biases` to `input` in place, appended to `seq` (`addBias`).
pub fn add_bias(
    graph: &Graph,
    input: &Tensor,
    biases: &Tensor,
    seq: &mut Sequence,
    debug: &str,
) -> Result<(), Error> {
    check_owned(graph, &[input, biases], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::conv_add_bias(
        raw_graph.pin_mut(),
        &input.raw,
        &biases.raw,
        seq.raw.pin_mut(),
        debug,
    )?;
    Ok(())
}

/// Rejects convolution option names or values that Poplin does not accept.
pub fn validate_options(options: &OptionFlags) -> Result<(), Error> {
    Ok(ffi::conv_validate_options(options.raw())?)
}

/// Transposes fully connected weights for a convolution of `params` (`fullyConnectedWeightTranspose`).
pub fn fully_connected_weight_transpose(
    graph: &Graph,
    weights: &Tensor,
    params: &ConvParams,
    seq: &mut Sequence,
    debug: &str,
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[weights], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::fully_connected_weight_transpose(
        raw_graph.pin_mut(),
        &weights.raw,
        params,
        seq.raw.pin_mut(),
        debug,
        options.raw(),
        cache.raw.pin_mut(),
    )?;
    Ok(owned_tensor(graph, raw))
}
