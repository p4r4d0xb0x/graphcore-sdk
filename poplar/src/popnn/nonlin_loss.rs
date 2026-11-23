//! NonLinearity aliases (DEF_NONLINEARITY families), accuracy-carrying calcLoss overloads,
//! calcAccuracy, arg-max/min, top-k, and enum strings (`popnn/NonLinearity.hpp`, `popnn/Loss.hpp`).
//! Each entry checks graph ownership before the FFI call.

use std::rc::Rc;

use poplar_sys::bridge::popnn::ffi;
use poplar_sys::UniquePtr;

use super::{LossType, NonLinearity};
use crate::error::Error;
use crate::graph::{Graph, GraphCell, Tensor};
use crate::program::Sequence;

fn check_owner(graph: &Graph, tensors: &[&Tensor], seq: Option<&Sequence>) -> Result<(), Error> {
    let tensors_ok = tensors.iter().all(|t| Rc::ptr_eq(&graph.cell, &t.graph));
    let seq_ok = seq.is_none_or(|s| Rc::ptr_eq(&graph.cell, &s.graph));
    if tensors_ok && seq_ok {
        Ok(())
    } else {
        Err(Error::foreign_graph())
    }
}

fn split_pair(graph: &GraphCell, pair: &UniquePtr<ffi::TensorPairHandle>) -> (Tensor, Tensor) {
    (
        Tensor { graph: graph.clone(), raw: ffi::tensor_pair_first(pair) },
        Tensor { graph: graph.clone(), raw: ffi::tensor_pair_second(pair) },
    )
}

pub fn sigmoid(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::nl_sigmoid(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn sigmoid_in_place(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::nl_sigmoid_in_place(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?)
}

pub fn relu(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::nl_relu(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn relu_in_place(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::nl_relu_in_place(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?)
}

pub fn tanh(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::nl_tanh(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn tanh_in_place(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::nl_tanh_in_place(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?)
}

pub fn gelu(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::nl_gelu(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn gelu_in_place(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::nl_gelu_in_place(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?)
}

pub fn gelu_erf(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::nl_gelu_erf(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn gelu_erf_in_place(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::nl_gelu_erf_in_place(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?)
}

pub fn swish(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::nl_swish(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn swish_in_place(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::nl_swish_in_place(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?)
}

pub fn softmax(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::nl_softmax(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn softmax_in_place(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::nl_softmax_in_place(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?)
}

pub fn softmax_stable(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::nl_softmax_stable(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn softmax_stable_in_place(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::nl_softmax_stable_in_place(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?)
}

pub fn scaled_softmax_stable(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::nl_scaled_softmax_stable(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn scaled_softmax_stable_in_place(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::nl_scaled_softmax_stable_in_place(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?)
}

/// Enum name through `popnn::asString`.
pub fn nonlinearity_as_string(kind: NonLinearity) -> Result<String, Error> {
    Ok(ffi::nonlinearity_as_string(kind as u8)?)
}

/// Enum text through `operator<<` (`std::ostringstream` in the shim).
pub fn nonlinearity_to_string(kind: NonLinearity) -> Result<String, Error> {
    Ok(ffi::nonlinearity_to_string(kind as u8)?)
}

/// `popnn::calcLoss` overload with numCorrect, deltas scale, and model output scaling.
pub fn calc_loss_accuracy_scaled(
    graph: &Graph,
    model_outputs: &Tensor,
    expected: &Tensor,
    loss: &Tensor,
    deltas: &Tensor,
    deltas_scale: &Tensor,
    model_output_scaling: &Tensor,
    num_correct: &Tensor,
    loss_type: LossType,
    seq: &mut Sequence,
) -> Result<(), Error> {
    check_owner(
        graph,
        &[model_outputs, expected, loss, deltas, deltas_scale, model_output_scaling, num_correct],
        Some(&*seq),
    )?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::calc_loss_accuracy_scaled(
        raw_graph.pin_mut(),
        &model_outputs.raw,
        &expected.raw,
        &loss.raw,
        &deltas.raw,
        &deltas_scale.raw,
        &model_output_scaling.raw,
        &num_correct.raw,
        loss_type as u8,
        seq.raw.pin_mut(),
    )?)
}

/// `popnn::calcLoss` overload with numCorrect and no deltas scaling.
pub fn calc_loss_accuracy(
    graph: &Graph,
    model_outputs: &Tensor,
    expected: &Tensor,
    loss: &Tensor,
    deltas: &Tensor,
    num_correct: &Tensor,
    loss_type: LossType,
    seq: &mut Sequence,
) -> Result<(), Error> {
    check_owner(graph, &[model_outputs, expected, loss, deltas, num_correct], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::calc_loss_accuracy(
        raw_graph.pin_mut(),
        &model_outputs.raw,
        &expected.raw,
        &loss.raw,
        &deltas.raw,
        &num_correct.raw,
        loss_type as u8,
        seq.raw.pin_mut(),
    )?)
}

/// `popnn::calcAccuracy`: writes the per-batch count of correct classifications.
pub fn calc_accuracy(
    graph: &Graph,
    model_outputs: &Tensor,
    expected: &Tensor,
    num_correct: &Tensor,
    seq: &mut Sequence,
) -> Result<(), Error> {
    check_owner(graph, &[model_outputs, expected, num_correct], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::calc_accuracy(
        raw_graph.pin_mut(),
        &model_outputs.raw,
        &expected.raw,
        &num_correct.raw,
        seq.raw.pin_mut(),
    )?)
}

/// `popnn::argMax` over the innermost dimension.
pub fn arg_max(graph: &Graph, input: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[input], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::arg_max(raw_graph.pin_mut(), &input.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `popnn::argMin` over the innermost dimension.
pub fn arg_min(graph: &Graph, input: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[input], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::arg_min(raw_graph.pin_mut(), &input.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `popnn::maxAndArgMax`: returns `(max, argmax)`.
pub fn max_and_arg_max(graph: &Graph, input: &Tensor, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[input], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let pair = ffi::max_and_arg_max(raw_graph.pin_mut(), &input.raw, seq.raw.pin_mut())?;
    Ok(split_pair(&graph.cell, &pair))
}

/// `popnn::minAndArgMin`: returns `(min, argmin)`.
pub fn min_and_arg_min(graph: &Graph, input: &Tensor, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[input], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let pair = ffi::min_and_arg_min(raw_graph.pin_mut(), &input.raw, seq.raw.pin_mut())?;
    Ok(split_pair(&graph.cell, &pair))
}

/// `popnn::topK`: returns `(values, indices)` for the `k` largest (or smallest) entries.
pub fn top_k(graph: &Graph, input: &Tensor, k: u32, sort: bool, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[input], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let pair = ffi::top_k(raw_graph.pin_mut(), &input.raw, k, sort, seq.raw.pin_mut())?;
    Ok(split_pair(&graph.cell, &pair))
}

use crate::graph::ComputeSet;

fn check_set(graph: &Graph, t: &Tensor, cs: &ComputeSet) -> Result<(), Error> {
    if Rc::ptr_eq(&graph.cell, &t.graph) && Rc::ptr_eq(&graph.cell, &cs.graph) {
        Ok(())
    } else {
        Err(Error::foreign_graph())
    }
}

/// Output of `nonLinearity(..., float &scaling, ...)`: the tensor and its scaling factor.
pub struct ScaledTensor {
    graph: GraphCell,
    raw: UniquePtr<ffi::ScaledTensorHandle>,
}

impl ScaledTensor {
    pub fn tensor(&self) -> Tensor {
        Tensor { graph: self.graph.clone(), raw: ffi::scaled_tensor(&self.raw) }
    }

    pub fn scaling(&self) -> f32 {
        ffi::scaled_scaling(&self.raw)
    }
}

/// `popnn::nonLinearityInPlace` with a ComputeSet.
pub fn nonlinearity_in_place_on_set(graph: &Graph, kind: NonLinearity, t: &Tensor, cs: &mut ComputeSet) -> Result<(), Error> {
    check_set(graph, t, cs)?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::nonlinearity_in_place_on_set(raw_graph.pin_mut(), kind as u8, &t.raw, cs.raw.pin_mut())?)
}

/// `popnn::nonLinearityInPlace` with a Sequence and a scaling output; returns the scaling factor.
pub fn nonlinearity_in_place_scaled(graph: &Graph, kind: NonLinearity, t: &Tensor, seq: &mut Sequence) -> Result<f32, Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::nonlinearity_in_place_scaled(raw_graph.pin_mut(), kind as u8, &t.raw, seq.raw.pin_mut())?)
}

/// `popnn::nonLinearityInPlace` with a ComputeSet and a scaling output; returns the scaling factor.
pub fn nonlinearity_in_place_scaled_on_set(graph: &Graph, kind: NonLinearity, t: &Tensor, cs: &mut ComputeSet) -> Result<f32, Error> {
    check_set(graph, t, cs)?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::nonlinearity_in_place_scaled_on_set(raw_graph.pin_mut(), kind as u8, &t.raw, cs.raw.pin_mut())?)
}

/// `popnn::nonLinearity` returning the tensor and its scaling factor.
pub fn nonlinearity_scaled(graph: &Graph, kind: NonLinearity, t: &Tensor, seq: &mut Sequence) -> Result<ScaledTensor, Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::nonlinearity_scaled(raw_graph.pin_mut(), kind as u8, &t.raw, seq.raw.pin_mut())?;
    Ok(ScaledTensor { graph: graph.cell.clone(), raw })
}

/// `popnn::nonLinearityInputGradient` with a ComputeSet.
pub fn nonlinearity_input_gradient_on_set(graph: &Graph, kind: NonLinearity, act: &Tensor, out_gradient: &Tensor, cs: &mut ComputeSet) -> Result<Tensor, Error> {
    check_set(graph, act, cs)?;
    if !Rc::ptr_eq(&graph.cell, &out_gradient.graph) {
        return Err(Error::foreign_graph());
    }
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::nonlinearity_input_gradient_on_set(raw_graph.pin_mut(), kind as u8, &act.raw, &out_gradient.raw, cs.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `popnn::nonLinearityInputGradient` with a Sequence.
pub fn nonlinearity_input_gradient(graph: &Graph, kind: NonLinearity, act: &Tensor, out_gradient: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[act, out_gradient], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::nonlinearity_input_gradient(raw_graph.pin_mut(), kind as u8, &act.raw, &out_gradient.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// Vertex-template string of a NonLinearityType (`poputil::VertexTemplateToString`).
pub fn nonlinearity_vertex_template_string(kind: NonLinearity) -> Result<String, Error> {
    Ok(ffi::nonlinearity_vertex_template_string(kind as u8)?)
}
