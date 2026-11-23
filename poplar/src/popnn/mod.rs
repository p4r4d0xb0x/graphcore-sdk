//! PopNN: neural-network layers (`popnn/*.hpp`).
//!
//! Non-linearities and losses, batch/group/instance/layer normalisation, pooling, LSTM and GRU
//! (including AUGRU), generic recurrent loops, CTC loss and inference, and ROI align. Every entry point
//! checks graph ownership before calling into C++.

use std::rc::Rc;

use poplar_sys::bridge::popnn::ffi;

use crate::error::Error;
use crate::graph::{Graph, Tensor};
use crate::program::Sequence;

/// Element-wise non-linearity (`popnn::NonLinearityType`). Discriminants are the shim codes.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NonLinearity {
    Sigmoid = 0,
    HardSigmoid = 1,
    Relu = 2,
    Tanh = 3,
    Gelu = 4,
    GeluErf = 5,
    Swish = 6,
    Softmax = 7,
    SoftmaxStable = 8,
    SoftmaxScaled = 9,
}

/// Loss function for `calc_loss` (`popnn::LossType`). Discriminants are the shim codes.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LossType {
    SumSquared = 0,
    CrossEntropy = 1,
}

fn check_owner(graph: &Graph, tensors: &[&Tensor], seq: Option<&Sequence>) -> Result<(), Error> {
    let tensors_ok = tensors.iter().all(|t| Rc::ptr_eq(&graph.cell, &t.graph));
    let seq_ok = seq.is_none_or(|s| Rc::ptr_eq(&graph.cell, &s.graph));
    if tensors_ok && seq_ok {
        Ok(())
    } else {
        Err(Error::foreign_graph())
    }
}

/// Registers popnn vertex codelets with `graph`. Call once per graph before using popnn ops.
pub fn add_codelets(graph: &Graph) -> Result<(), Error> {
    let mut raw = graph.cell.borrow_mut();
    Ok(ffi::add_codelets(raw.pin_mut())?)
}

/// Applies `kind` to `t` and returns a new tensor appended to `seq`.
pub fn nonlinearity(
    graph: &Graph,
    kind: NonLinearity,
    t: &Tensor,
    seq: &mut Sequence,
) -> Result<Tensor, Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::nonlinearity(raw_graph.pin_mut(), kind as u8, &t.raw, seq.raw.pin_mut())?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// Applies `kind` to `t` in place, appended to `seq`.
pub fn nonlinearity_in_place(
    graph: &Graph,
    kind: NonLinearity,
    t: &Tensor,
    seq: &mut Sequence,
) -> Result<(), Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::nonlinearity_in_place(
        raw_graph.pin_mut(),
        kind as u8,
        &t.raw,
        seq.raw.pin_mut(),
    )?)
}

/// Computes `log(softmax(t))` over the innermost dimension into a new tensor.
pub fn log_softmax(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::log_softmax(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// Replaces `t` with `log(softmax(t))`, appended to `seq`.
pub fn log_softmax_in_place(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check_owner(graph, &[t], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::log_softmax_in_place(
        raw_graph.pin_mut(),
        &t.raw,
        seq.raw.pin_mut(),
    )?)
}

/// `popnn::calcLoss` overload without deltas scaling: writes per-batch `loss` and `deltas`.
pub fn calc_loss(
    graph: &Graph,
    model_outputs: &Tensor,
    expected: &Tensor,
    loss: &Tensor,
    deltas: &Tensor,
    loss_type: LossType,
    seq: &mut Sequence,
) -> Result<(), Error> {
    check_owner(graph, &[model_outputs, expected, loss, deltas], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::calc_loss(
        raw_graph.pin_mut(),
        &model_outputs.raw,
        &expected.raw,
        &loss.raw,
        &deltas.raw,
        loss_type as u8,
        seq.raw.pin_mut(),
    )?)
}

/// `popnn::calcLoss` overload with explicit deltas scale and model output scaling tensors.
pub fn calc_loss_scaled(
    graph: &Graph,
    model_outputs: &Tensor,
    expected: &Tensor,
    loss: &Tensor,
    deltas: &Tensor,
    deltas_scale: &Tensor,
    model_output_scaling: &Tensor,
    loss_type: LossType,
    seq: &mut Sequence,
) -> Result<(), Error> {
    check_owner(
        graph,
        &[model_outputs, expected, loss, deltas, deltas_scale, model_output_scaling],
        Some(&*seq),
    )?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::calc_loss_scaled(
        raw_graph.pin_mut(),
        &model_outputs.raw,
        &expected.raw,
        &loss.raw,
        &deltas.raw,
        &deltas_scale.raw,
        &model_output_scaling.raw,
        loss_type as u8,
        seq.raw.pin_mut(),
    )?)
}

#[cfg(test)]
mod tests {
    use super::{LossType, NonLinearity};

    // These codes must match the switch tables in poplar-sys/shim/popnn.cc.
    #[test]
    fn codes_match_shim_tables() {
        assert_eq!(NonLinearity::Sigmoid as u8, 0);
        assert_eq!(NonLinearity::Relu as u8, 2);
        assert_eq!(NonLinearity::SoftmaxScaled as u8, 9);
        assert_eq!(LossType::SumSquared as u8, 0);
        assert_eq!(LossType::CrossEntropy as u8, 1);
    }
}

pub mod rnn;
pub use rnn::{gru_create_initial_state, gru_create_input, gru_create_weights, gru_fwd, lstm_create_initial_state, lstm_create_input, lstm_create_weights, lstm_fwd, lstm_get_matmul_preplan_parameters, lstm_params_with_tensor_shape, gru_params_with_tensor_shape, LstmTensorShapeParams, GruTensorShapeParams, RnnFwd, RnnParams, RnnState, RnnWeights, BasicLstmCellUnit, BasicGruCellUnit, lstm_default_basic_cell_order, gru_default_basic_cell_order, lstm_basic_cell_fwd_flops, lstm_basic_cell_bwd_flops, lstm_basic_cell_wu_flops, gru_basic_cell_fwd_flops, gru_basic_cell_bwd_flops, gru_basic_cell_wu_flops, lstm_create_initial_output, lstm_create_initial_cell_state, lstm_create_weights_kernel, lstm_create_weights_biases, lstm_bwd_with_wu, lstm_bwd, lstm_wu, gru_create_weights_kernel, gru_create_weights_biases, gru_create_attention, au_gru_fwd, au_gru_fwd_with_steps, gru_bwd, gru_bwd_with_steps, au_gru_bwd, au_gru_bwd_with_steps, au_gru_wu, gru_bwd_with_wu, gru_bwd_with_wu_steps, au_gru_bwd_with_wu, au_gru_bwd_with_wu_steps, GruBwdResult, GruBwdWithWuResult, LstmParams, GruParams, LstmState, LstmWeights, GruWeights, lstm_zero_initial_state, distributed_batch_norm_statistics, distributed_batch_norm_gradients, distributed_batch_norm_gradients_with_mean};

pub mod nonlin_loss;
pub use nonlin_loss::*;

pub mod layer_norm;
pub use layer_norm::*;

pub mod norm_families;
pub use norm_families::*;

pub mod pooling;
pub use pooling::*;

pub mod ctc;
pub use ctc::{CtcPlan, create_data_input as ctc_create_data_input, create_labels_input as ctc_create_labels_input, inference_plan as ctc_inference_plan, loss as ctc_loss, loss_plan as ctc_loss_plan, decode as ctc_decode};

pub mod roi_align;
pub use roi_align::{roi_align_fwd, roi_align_input_gradient, RoiAlignParams};

pub mod recurrent;
pub use recurrent::*;


pub mod rnn_loop;
