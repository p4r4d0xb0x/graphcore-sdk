use std::rc::Rc;

use poplar_sys::bridge::popnn::recurrent_ffi::ffi;
use poplar_sys::UniquePtr;

use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, Tensor};
use crate::poplin::PlanningCache;
use crate::program::Sequence;

pub fn get_fwd_flops(sequence: u32, batch: u32, input: u32, output: u32, has_feedforward: bool) -> u64 {
    ffi::recurrent_fwd_flops(sequence, batch, input, output, has_feedforward)
}
pub fn get_bwd_flops(sequence: u32, batch: u32, input: u32, output: u32, has_feedforward: bool) -> u64 {
    ffi::recurrent_bwd_flops(sequence, batch, input, output, has_feedforward)
}
pub fn get_wu_flops(sequence: u32, batch: u32, input: u32, output: u32) -> u64 {
    ffi::recurrent_wu_flops(sequence, batch, input, output)
}

fn cache_addr(cache: Option<&mut PlanningCache>) -> usize {
    cache.map_or(0, |cache| cache.raw.as_mut_ptr() as usize)
}
fn check(graph: &Graph, tensors: &[&Tensor], seq: Option<&Sequence>) -> Result<(), Error> {
    if tensors.iter().all(|tensor| Rc::ptr_eq(&graph.cell, &tensor.graph))
        && seq.is_none_or(|seq| Rc::ptr_eq(&graph.cell, &seq.graph)) {
        Ok(())
    } else {
        Err(Error::foreign_graph())
    }
}
fn own(graph: &Graph, raw: UniquePtr<poplar_sys::ffi::Tensor>) -> Tensor {
    Tensor { graph: graph.cell.clone(), raw }
}
fn own_pair(graph: &Graph, raw: &ffi::TensorPairHandle) -> (Tensor, Tensor) {
    (
        own(graph, ffi::recurrent_pair_first(raw)),
        own(graph, ffi::recurrent_pair_second(raw)),
    )
}

pub fn create_input<T: Element, P: Element>(
    graph: &Graph, steps: u32, batch: u32, input: u32, output: u32, inference_only: bool,
    cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    let mut graph_raw = graph.cell.borrow_mut();
    Ok(own(graph, ffi::recurrent_create_input(
        graph_raw.pin_mut(), steps, batch, input, output, T::CODE, P::CODE,
        inference_only, cache_addr(cache),
    )?))
}
pub fn create_fwd_state<T: Element>(
    graph: &Graph, batch: u32, output: u32, seq: &mut Sequence,
    init_state: bool, inference_only: bool, cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    check(graph, &[], Some(seq))?;
    let mut graph_raw = graph.cell.borrow_mut();
    Ok(own(graph, ffi::recurrent_create_fwd_state(
        graph_raw.pin_mut(), T::CODE, batch, output, seq.raw.pin_mut(),
        init_state, inference_only, cache_addr(cache),
    )?))
}
pub fn get_output_from_fwd_state(graph: &Graph, state: &Tensor) -> Result<Tensor, Error> {
    check(graph, &[state], None)?;
    Ok(own(graph, ffi::recurrent_get_output(&state.raw)?))
}
pub fn create_weights_input<T: Element, P: Element>(
    graph: &Graph, steps: u32, batch: u32, input: u32, output: u32,
    inference_only: bool, cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    let mut graph_raw = graph.cell.borrow_mut();
    Ok(own(graph, ffi::recurrent_create_weights_input(
        graph_raw.pin_mut(), steps, batch, input, output, T::CODE, P::CODE,
        inference_only, cache_addr(cache),
    )?))
}
pub fn create_weights_feedback<T: Element, P: Element>(
    graph: &Graph, batch: u32, output: u32, inference_only: bool,
    cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    let mut graph_raw = graph.cell.borrow_mut();
    Ok(own(graph, ffi::recurrent_create_weights_feedback(
        graph_raw.pin_mut(), batch, output, T::CODE, P::CODE, inference_only, cache_addr(cache),
    )?))
}
pub fn forward_weight_input<P: Element>(
    graph: &Graph, input: &Tensor, weights: &Tensor, seq: &mut Sequence,
    inference_only: bool, cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    check(graph, &[input, weights], Some(seq))?;
    let mut graph_raw = graph.cell.borrow_mut();
    Ok(own(graph, ffi::recurrent_forward_weight_input(
        graph_raw.pin_mut(), &input.raw, &weights.raw, seq.raw.pin_mut(),
        P::CODE, inference_only, cache_addr(cache),
    )?))
}
pub fn forward_iterate<P: Element>(
    graph: &Graph, feedforward: &Tensor, initial_state: &Tensor,
    feedback: &Tensor, biases: &Tensor, seq: &mut Sequence,
    nonlinearity: u8, inference_only: bool, cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    check(graph, &[feedforward, initial_state, feedback, biases], Some(seq))?;
    let mut graph_raw = graph.cell.borrow_mut();
    Ok(own(graph, ffi::recurrent_forward_iterate(
        graph_raw.pin_mut(), &feedforward.raw, &initial_state.raw, &feedback.raw,
        &biases.raw, seq.raw.pin_mut(), nonlinearity, P::CODE, inference_only, cache_addr(cache),
    )?))
}
pub fn create_bwd_state<T: Element>(
    graph: &Graph, batch: u32, output: u32, seq: &mut Sequence,
    cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    check(graph, &[], Some(seq))?;
    let mut graph_raw = graph.cell.borrow_mut();
    Ok(own(graph, ffi::recurrent_create_bwd_state(
        graph_raw.pin_mut(), T::CODE, batch, output, seq.raw.pin_mut(), cache_addr(cache),
    )?))
}
pub fn backward_gradient_step<P: Element>(
    graph: &Graph, next_grad: &Tensor, bwd_state: &Tensor, activation: &Tensor,
    input_weights: &Tensor, feedback_weights: &Tensor, seq: &mut Sequence,
    nonlinearity: u8, cache: Option<&mut PlanningCache>,
) -> Result<(Tensor, Tensor), Error> {
    check(graph, &[next_grad, bwd_state, activation, input_weights, feedback_weights], Some(seq))?;
    let mut graph_raw = graph.cell.borrow_mut();
    let pair = ffi::recurrent_backward_gradient_step(
        graph_raw.pin_mut(), &next_grad.raw, &bwd_state.raw, &activation.raw,
        &input_weights.raw, &feedback_weights.raw, seq.raw.pin_mut(),
        nonlinearity, P::CODE, cache_addr(cache),
    )?;
    Ok(own_pair(graph, &pair))
}
pub fn backward_gradient_step_no_input<P: Element>(
    graph: &Graph, next_grad: &Tensor, bwd_state: &Tensor, activation: &Tensor,
    feedback_weights: &Tensor, seq: &mut Sequence, nonlinearity: u8,
    cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    check(graph, &[next_grad, bwd_state, activation, feedback_weights], Some(seq))?;
    let mut graph_raw = graph.cell.borrow_mut();
    Ok(own(graph, ffi::recurrent_backward_gradient_step_no_input(
        graph_raw.pin_mut(), &next_grad.raw, &bwd_state.raw, &activation.raw,
        &feedback_weights.raw, seq.raw.pin_mut(), nonlinearity, P::CODE, cache_addr(cache),
    )?))
}
pub fn param_delta_update<P: Element>(
    graph: &Graph, bwd_state: &Tensor, input: &Tensor, previous_output: &Tensor,
    input_delta: &mut Tensor, feedback_delta: &mut Tensor, bias_delta: &mut Tensor,
    seq: &mut Sequence, cache: Option<&mut PlanningCache>,
) -> Result<(), Error> {
    check(graph, &[bwd_state, input, previous_output, input_delta, feedback_delta, bias_delta], Some(seq))?;
    let mut graph_raw = graph.cell.borrow_mut();
    Ok(ffi::recurrent_param_delta_update(
        graph_raw.pin_mut(), &bwd_state.raw, &input.raw, &previous_output.raw,
        input_delta.raw.pin_mut(), feedback_delta.raw.pin_mut(), bias_delta.raw.pin_mut(),
        seq.raw.pin_mut(), P::CODE, cache_addr(cache),
    )?)
}


/// Returns the RNN matmul preplan parameters from .
pub fn get_matmul_preplan_parameters<T: Element, P: Element>(steps: usize, batch: usize, input: usize, output: usize, inference_only: bool, has_feedforward_weights: bool) -> Result<crate::poplin::MatMulPrePlanList, Error> {
    let raw = ffi::rnn_get_matmul_preplan_parameters(steps, batch, input, output, T::CODE, P::CODE, inference_only, has_feedforward_weights)?;
    Ok(crate::poplin::MatMulPrePlanList::from_raw(raw))
}

/// Runs ;  may be absent.
pub fn rnn_fwd_sequence<P: Element>(graph: &Graph, seq: &mut Sequence, init: &Tensor, weighted_in: Option<&Tensor>, biases: &Tensor, feedforward_weights: &Tensor, feedback_weights: &Tensor, previous_activations: &Tensor, nonlinearity: crate::popnn::NonLinearity, inference_only: bool, cache: Option<&mut PlanningCache>) -> Result<Tensor, Error> {
    let mut tensors = vec![init, biases, feedforward_weights, feedback_weights, previous_activations];
    if let Some(t) = weighted_in { tensors.push(t); }
    check(graph, &tensors, Some(&*seq))?;
    let weighted = weighted_in.unwrap_or(init);
    let cache_ptr = cache.map_or(std::ptr::null_mut(), |c| c.raw.as_mut_ptr());
    let mut raw_graph = graph.cell.borrow_mut();
    // SAFETY: the optional pointer is either null or points to the checked tensor; cache is a valid borrowed PlanningCache or null.
    let raw = unsafe { ffi::rnn_fwd_sequence(raw_graph.pin_mut(), seq.raw.pin_mut(), &init.raw, if weighted_in.is_some() { &*weighted.raw } else { std::ptr::null() }, &biases.raw, &feedforward_weights.raw, &feedback_weights.raw, &previous_activations.raw, nonlinearity as u8, P::CODE, inference_only, cache_ptr) }?;
    Ok(own(graph, raw))
}

/// Runs  and returns input, input-weight, feedback-weight, and bias gradients.
pub fn rnn_bwd_sequence<P: Element>(graph: &Graph, do_weight_update: bool, ignore_input_gradient: bool, seq: &mut Sequence, init: &Tensor, forward: &Tensor, biases: &Tensor, feedforward_weights: &Tensor, feedback_weights: &Tensor, output_gradient: &Tensor, activations: &Tensor, nonlinearity: crate::popnn::NonLinearity, cache: Option<&mut PlanningCache>) -> Result<(Tensor, Tensor, Tensor, Tensor), Error> {
    check(graph, &[init, forward, biases, feedforward_weights, feedback_weights, output_gradient, activations], Some(&*seq))?;
    let cache_ptr = cache.map_or(std::ptr::null_mut(), |c| c.raw.as_mut_ptr());
    let mut raw_graph = graph.cell.borrow_mut();
    // SAFETY: every tensor and sequence was checked for graph ownership; cache is a valid borrowed cache or null.
    let raw = unsafe { ffi::rnn_bwd_sequence(raw_graph.pin_mut(), do_weight_update, ignore_input_gradient, seq.raw.pin_mut(), &init.raw, &forward.raw, &biases.raw, &feedforward_weights.raw, &feedback_weights.raw, &output_gradient.raw, &activations.raw, nonlinearity as u8, P::CODE, cache_ptr) }?;
    Ok((own(graph, ffi::rnn_bwd_input_grad(&raw)), own(graph, ffi::rnn_bwd_input_delta(&raw)), own(graph, ffi::rnn_bwd_feedback_delta(&raw)), own(graph, ffi::rnn_bwd_bias_delta(&raw))))
}
