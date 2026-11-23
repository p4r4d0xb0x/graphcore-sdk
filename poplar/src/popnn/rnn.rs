//! LSTM and GRU layers (`popnn/Lstm.hpp`, `popnn/Gru.hpp`). Weights, states, and forward results are opaque handles over
//! the C++ values built in `shim/popnn.cc`; graph ownership is checked before each FFI call.

use std::rc::Rc;

use poplar_sys::bridge::popnn::ffi;
use poplar_sys::UniquePtr;

use super::NonLinearity;
use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, GraphCell, Tensor};
use crate::options::OptionFlags;
use crate::program::Sequence;

/// Parameters shared by LSTM and GRU layers (`popnn::LstmParams` / `popnn::GruParams`).
/// `layer_sizes[0]` is the input size; the defaults are tanh activation and sigmoid gates.
#[derive(Clone, Debug, PartialEq)]
pub struct RnnParams {
    data_type: u8,
    batch_size: usize,
    time_steps: usize,
    layer_sizes: Vec<usize>,
    activation: NonLinearity,
    recurrent_activation: NonLinearity,
    reset_after: bool,
}

impl RnnParams {
    /// Parameters for element type `T`.
    pub fn new<T: Element>(batch_size: usize, time_steps: usize, layer_sizes: &[usize]) -> Self {
        Self {
            data_type: T::CODE,
            batch_size,
            time_steps,
            layer_sizes: layer_sizes.to_vec(),
            activation: NonLinearity::Tanh,
            recurrent_activation: NonLinearity::Sigmoid,
            reset_after: false,
        }
    }

    pub fn with_activations(mut self, activation: NonLinearity, recurrent_activation: NonLinearity) -> Self {
        self.activation = activation;
        self.recurrent_activation = recurrent_activation;
        self
    }

    /// GRU only: selects the reset-after variant.
    pub fn with_reset_after(mut self, reset_after: bool) -> Self {
        self.reset_after = reset_after;
        self
    }

    fn spec(&self) -> ffi::RnnParamsSpec {
        ffi::RnnParamsSpec {
            data_type: self.data_type,
            batch_size: self.batch_size,
            time_steps: self.time_steps,
            layer_sizes: self.layer_sizes.clone(),
            activation: self.activation as u8,
            recurrent_activation: self.recurrent_activation as u8,
            reset_after: self.reset_after,
        }
    }
}

/// Input-to-gate and recurrent weights plus biases (`LstmWeights` / `GruWeights`).
pub struct RnnWeights {
    graph: GraphCell,
    raw: UniquePtr<ffi::RnnWeightsHandle>,
}

impl RnnWeights {
    pub fn input(&self) -> Tensor {
        Tensor { graph: self.graph.clone(), raw: ffi::rnn_weights_input(&self.raw) }
    }

    pub fn output(&self) -> Tensor {
        Tensor { graph: self.graph.clone(), raw: ffi::rnn_weights_output(&self.raw) }
    }

    pub fn biases(&self) -> Tensor {
        Tensor { graph: self.graph.clone(), raw: ffi::rnn_weights_biases(&self.raw) }
    }
}

/// LSTM state pair (`popnn::LstmState`): output and cell state.
pub struct RnnState {
    graph: GraphCell,
    raw: UniquePtr<ffi::RnnStateHandle>,
}

impl RnnState {
    pub fn output(&self) -> Tensor {
        Tensor { graph: self.graph.clone(), raw: ffi::rnn_state_output(&self.raw) }
    }

    pub fn cell_state(&self) -> Tensor {
        Tensor { graph: self.graph.clone(), raw: ffi::rnn_state_cell(&self.raw) }
    }
}

/// Forward-pass result. `cell_state` exists for LSTM, `intermediates` only when kept.
pub struct RnnFwd {
    graph: GraphCell,
    raw: UniquePtr<ffi::RnnFwdHandle>,
}

impl RnnFwd {
    pub fn output(&self) -> Tensor {
        Tensor { graph: self.graph.clone(), raw: ffi::rnn_fwd_output(&self.raw) }
    }

    pub fn cell_state(&self) -> Option<Tensor> {
        ffi::rnn_fwd_has_cell_state(&self.raw).then(|| Tensor {
            graph: self.graph.clone(),
            raw: ffi::rnn_fwd_cell_state(&self.raw),
        })
    }

    pub fn intermediates(&self) -> Option<Tensor> {
        ffi::rnn_fwd_has_intermediates(&self.raw).then(|| Tensor {
            graph: self.graph.clone(),
            raw: ffi::rnn_fwd_intermediates(&self.raw),
        })
    }
}

fn check_graph(
    graph: &Graph,
    cells: &[&GraphCell],
    tensors: &[&Tensor],
    seq: Option<&Sequence>,
) -> Result<(), Error> {
    let cells_ok = cells.iter().all(|cell| Rc::ptr_eq(&graph.cell, cell));
    let tensors_ok = tensors.iter().all(|t| Rc::ptr_eq(&graph.cell, &t.graph));
    let seq_ok = seq.is_none_or(|s| Rc::ptr_eq(&graph.cell, &s.graph));
    if cells_ok && tensors_ok && seq_ok {
        Ok(())
    } else {
        Err(Error::foreign_graph())
    }
}

/// `popnn::createInput` for an LSTM: shape `[time_steps, batch_size, input_size]`.
pub fn lstm_create_input(graph: &Graph, params: &RnnParams, options: &OptionFlags) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::lstm_create_input(raw_graph.pin_mut(), &params.spec(), options.raw())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `popnn::createInitialState` for an LSTM.
pub fn lstm_create_initial_state(graph: &Graph, params: &RnnParams, options: &OptionFlags) -> Result<RnnState, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::lstm_create_initial_state(raw_graph.pin_mut(), &params.spec(), options.raw())?;
    Ok(RnnState { graph: graph.cell.clone(), raw })
}

/// `popnn::createWeights` for an LSTM.
pub fn lstm_create_weights(graph: &Graph, params: &RnnParams, options: &OptionFlags) -> Result<RnnWeights, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::lstm_create_weights(raw_graph.pin_mut(), &params.spec(), options.raw())?;
    Ok(RnnWeights { graph: graph.cell.clone(), raw })
}

/// `popnn::lstmFwd` with default planning. `keep_intermediates` retains the training
/// intermediates (`RnnFwd::intermediates`).
pub fn lstm_fwd(
    graph: &Graph,
    params: &RnnParams,
    state_init: &RnnState,
    input: &Tensor,
    weights: &RnnWeights,
    keep_intermediates: bool,
    seq: &mut Sequence,
    options: &OptionFlags,
) -> Result<RnnFwd, Error> {
    check_graph(graph, &[&state_init.graph, &weights.graph], &[input], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::lstm_fwd(
        raw_graph.pin_mut(),
        &params.spec(),
        &state_init.raw,
        &input.raw,
        &weights.raw,
        keep_intermediates,
        seq.raw.pin_mut(),
        options.raw(),
    )?;
    Ok(RnnFwd { graph: graph.cell.clone(), raw })
}

/// `popnn::createInput` for a GRU.
pub fn gru_create_input(graph: &Graph, params: &RnnParams, options: &OptionFlags) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::gru_create_input(raw_graph.pin_mut(), &params.spec(), options.raw())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `popnn::createInitialState` for a GRU (a single state tensor).
pub fn gru_create_initial_state(graph: &Graph, params: &RnnParams, options: &OptionFlags) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::gru_create_initial_state(raw_graph.pin_mut(), &params.spec(), options.raw())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `popnn::createWeights` for a GRU.
pub fn gru_create_weights(graph: &Graph, params: &RnnParams, options: &OptionFlags) -> Result<RnnWeights, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::gru_create_weights(raw_graph.pin_mut(), &params.spec(), options.raw())?;
    Ok(RnnWeights { graph: graph.cell.clone(), raw })
}

/// `popnn::gruFwd` (stateInit overload) with default planning.
pub fn gru_fwd(
    graph: &Graph,
    params: &RnnParams,
    state_init: &Tensor,
    input: &Tensor,
    weights: &RnnWeights,
    keep_intermediates: bool,
    seq: &mut Sequence,
    options: &OptionFlags,
) -> Result<RnnFwd, Error> {
    check_graph(graph, &[&weights.graph], &[state_init, input], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::gru_fwd(
        raw_graph.pin_mut(),
        &params.spec(),
        &state_init.raw,
        &input.raw,
        &weights.raw,
        keep_intermediates,
        seq.raw.pin_mut(),
        options.raw(),
    )?;
    Ok(RnnFwd { graph: graph.cell.clone(), raw })
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BasicLstmCellUnit {
    ForgetGate = 0,
    InputGate = 1,
    Candidate = 2,
    OutputGate = 3,
    NumUnits = 4,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BasicGruCellUnit {
    ResetGate = 0,
    UpdateGate = 1,
    Candidate = 2,
    NumUnits = 3,
}

pub fn lstm_default_basic_cell_order() -> Vec<BasicLstmCellUnit> {
    ffi::lstm_default_cell_order().into_iter().map(|code| match code {
        0 => BasicLstmCellUnit::ForgetGate,
        1 => BasicLstmCellUnit::InputGate,
        2 => BasicLstmCellUnit::Candidate,
        3 => BasicLstmCellUnit::OutputGate,
        _ => BasicLstmCellUnit::NumUnits,
    }).collect()
}

pub fn gru_default_basic_cell_order() -> Vec<BasicGruCellUnit> {
    ffi::gru_default_cell_order().into_iter().map(|code| match code {
        0 => BasicGruCellUnit::ResetGate,
        1 => BasicGruCellUnit::UpdateGate,
        2 => BasicGruCellUnit::Candidate,
        _ => BasicGruCellUnit::NumUnits,
    }).collect()
}

pub fn lstm_basic_cell_fwd_flops(params: &RnnParams) -> u64 {
    ffi::lstm_basic_cell_flops(&params.spec(), 0)
}
pub fn lstm_basic_cell_bwd_flops(params: &RnnParams) -> u64 {
    ffi::lstm_basic_cell_flops(&params.spec(), 1)
}
pub fn lstm_basic_cell_wu_flops(params: &RnnParams) -> u64 {
    ffi::lstm_basic_cell_flops(&params.spec(), 2)
}
pub fn gru_basic_cell_fwd_flops(params: &RnnParams) -> u64 {
    ffi::gru_basic_cell_flops(&params.spec(), 0)
}
pub fn gru_basic_cell_bwd_flops(params: &RnnParams) -> u64 {
    ffi::gru_basic_cell_flops(&params.spec(), 1)
}
pub fn gru_basic_cell_wu_flops(params: &RnnParams) -> u64 {
    ffi::gru_basic_cell_flops(&params.spec(), 2)
}

fn take_pair(pair: &poplar_sys::UniquePtr<ffi::TensorPairHandle>, graph: &GraphCell) -> (Tensor, Tensor) {
    (
        Tensor { graph: graph.clone(), raw: ffi::tensor_pair_first(pair) },
        Tensor { graph: graph.clone(), raw: ffi::tensor_pair_second(pair) },
    )
}

fn planning_cache_address(cache: Option<&mut crate::poplin::PlanningCache>) -> usize {
    cache.map_or(0, |cache| cache.raw.as_mut_ptr() as usize)
}

pub fn lstm_create_initial_output(
    graph: &Graph, params: &RnnParams, options: &OptionFlags,
    cache: Option<&mut crate::poplin::PlanningCache>,
) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::lstm_create_initial_output(raw_graph.pin_mut(), &params.spec(), options.raw(),
        planning_cache_address(cache))?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn lstm_create_initial_cell_state(
    graph: &Graph, params: &RnnParams, options: &OptionFlags,
    cache: Option<&mut crate::poplin::PlanningCache>,
) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::lstm_create_initial_cell_state(raw_graph.pin_mut(), &params.spec(), options.raw(),
        planning_cache_address(cache))?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn lstm_create_weights_kernel(
    graph: &Graph, params: &RnnParams, options: &OptionFlags,
    cache: Option<&mut crate::poplin::PlanningCache>,
) -> Result<(Tensor, Tensor), Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let pair = ffi::lstm_create_weights_kernel(raw_graph.pin_mut(), &params.spec(), options.raw(),
        planning_cache_address(cache))?;
    Ok(take_pair(&pair, &graph.cell))
}

pub fn lstm_create_weights_biases(
    graph: &Graph, params: &RnnParams, options: &OptionFlags,
    cache: Option<&mut crate::poplin::PlanningCache>,
) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::lstm_create_weights_biases(raw_graph.pin_mut(), &params.spec(), options.raw(),
        planning_cache_address(cache))?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn gru_create_weights_kernel(
    graph: &Graph, params: &RnnParams, options: &OptionFlags,
    cache: Option<&mut crate::poplin::PlanningCache>,
) -> Result<(Tensor, Tensor), Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let pair = ffi::gru_create_weights_kernel(raw_graph.pin_mut(), &params.spec(), options.raw(),
        planning_cache_address(cache))?;
    Ok(take_pair(&pair, &graph.cell))
}

pub fn gru_create_weights_biases(
    graph: &Graph, params: &RnnParams, options: &OptionFlags,
    cache: Option<&mut crate::poplin::PlanningCache>,
) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::gru_create_weights_biases(raw_graph.pin_mut(), &params.spec(), options.raw(),
        planning_cache_address(cache))?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn gru_create_attention(
    graph: &Graph, params: &RnnParams, options: &OptionFlags,
) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::gru_create_attention(raw_graph.pin_mut(), &params.spec(), options.raw())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// Runs LSTM backward propagation and weight update, optionally writing input gradients.
pub fn lstm_bwd_with_wu(
    graph: &Graph,
    params: &RnnParams,
    seq: &mut Sequence,
    fwd_state_init: &RnnState,
    fwd_intermediates: &Tensor,
    weights: &RnnWeights,
    input: &Tensor,
    output: &Tensor,
    output_grad: &Tensor,
    last_step_state_grad: Option<&RnnState>,
    input_grad: Option<&mut Tensor>,
    weights_grad: &mut RnnWeights,
    options: &OptionFlags,
    cache: Option<&mut crate::poplin::PlanningCache>,
) -> Result<RnnState, Error> {
    let mut tensors = vec![fwd_intermediates, input, output, output_grad];
    if let Some(input_grad) = input_grad.as_deref() {
        tensors.push(input_grad);
    }
    check_graph(
        graph,
        &[&fwd_state_init.graph, &weights.graph, &weights_grad.graph],
        &tensors,
        Some(&*seq),
    )?;
    if last_step_state_grad.is_some_and(|state| !Rc::ptr_eq(&graph.cell, &state.graph)) {
        return Err(Error::foreign_graph());
    }
    let last_state_addr = last_step_state_grad.map_or(0, |state| state.raw.as_ptr() as usize);
    let input_grad_addr = input_grad.map_or(0, |tensor| tensor.raw.as_mut_ptr() as usize);
    let cache_addr = planning_cache_address(cache);
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::lstm_bwd_with_wu(
        raw_graph.pin_mut(),
        &params.spec(),
        seq.raw.pin_mut(),
        &fwd_state_init.raw,
        &fwd_intermediates.raw,
        &weights.raw,
        &input.raw,
        &output.raw,
        &output_grad.raw,
        last_state_addr,
        input_grad_addr,
        weights_grad.raw.pin_mut(),
        options.raw(),
        cache_addr,
    )?;
    Ok(RnnState { graph: graph.cell.clone(), raw })
}

pub fn lstm_get_matmul_preplan_parameters(params: &RnnParams, options: &OptionFlags) -> Result<crate::poplin::MatMulPrePlanList, Error> { Ok(crate::poplin::MatMulPrePlanList::from_raw(ffi::lstm_get_matmul_preplan_parameters(&params.spec(), options.raw())?)) }

/// LSTM parameters bound to a per-sequence time-steps tensor (C++ `LstmParams` with `timeSteps`).
pub struct LstmTensorShapeParams {
    // Keeps the root graph alive for as long as the C++ value that references its tensor.
    #[allow(dead_code)]
    graph: GraphCell,
    raw: UniquePtr<ffi::LstmTensorShapeParamsHandle>,
}
impl LstmTensorShapeParams { pub fn get_matmul_preplan_parameters(&self, options: &OptionFlags) -> Result<crate::poplin::MatMulPrePlanList, Error> { Ok(crate::poplin::MatMulPrePlanList::from_raw(ffi::lstm_tensor_shape_get_matmul_preplan_parameters(&self.raw, options.raw())?)) } }
/// GRU parameters bound to a per-sequence time-steps tensor (C++ `GruParams` with `timeSteps`).
pub struct GruTensorShapeParams {
    // Keeps the root graph alive for as long as the C++ value that references its tensor.
    #[allow(dead_code)]
    graph: GraphCell,
    // Owns the C++ value; no Poplar 3.3.0 API takes a time-step-shaped `GruParams` back.
    #[allow(dead_code)]
    raw: UniquePtr<ffi::GruTensorShapeParamsHandle>,
}
pub fn lstm_params_with_tensor_shape(graph: &Graph, params: &RnnParams, time_steps: &Tensor) -> Result<LstmTensorShapeParams, Error> { check_graph(graph, &[], &[time_steps], None)?; let raw=ffi::lstm_params_with_tensor_shape(&params.spec(), &time_steps.raw)?; Ok(LstmTensorShapeParams{graph:graph.cell.clone(),raw}) }
pub fn gru_params_with_tensor_shape(graph: &Graph, params: &RnnParams, time_steps: &Tensor) -> Result<GruTensorShapeParams, Error> { check_graph(graph, &[], &[time_steps], None)?; let raw=ffi::gru_params_with_tensor_shape(&params.spec(), &time_steps.raw)?; Ok(GruTensorShapeParams{graph:graph.cell.clone(),raw}) }
pub type LstmParams = RnnParams;
pub type GruParams = RnnParams;
pub type LstmState = RnnState;
pub type LstmWeights = RnnWeights;
pub type GruWeights = RnnWeights;

impl RnnState {
    pub fn get_as_tensor(&self) -> Tensor {
        Tensor { graph: self.graph.clone(), raw: ffi::lstm_state_get_as_tensor(&self.raw) }
    }
}

pub fn lstm_zero_initial_state(
    graph: &Graph,
    state: &RnnState,
    seq: &mut Sequence,
) -> Result<(), Error> {
    check_graph(graph, &[&state.graph], &[], Some(&*seq))?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::lstm_zero_initial_state(raw_graph.pin_mut(), &state.raw, seq.raw.pin_mut())?)
}

pub fn lstm_bwd(
    graph: &Graph, params: &RnnParams, seq: &mut Sequence,
    fwd_state_init: &RnnState, fwd_intermediates: &Tensor,
    weights: &RnnWeights, input: &Tensor, output: &Tensor, output_grad: &Tensor,
    last_step_state_grad: Option<&RnnState>, input_grad: Option<&mut Tensor>,
    bwd_intermediates: Option<&mut Tensor>, options: &OptionFlags,
    cache: Option<&mut crate::poplin::PlanningCache>,
) -> Result<RnnState, Error> {
    let mut tensors = vec![fwd_intermediates, input, output, output_grad];
    if let Some(tensor) = input_grad.as_deref() { tensors.push(tensor); }
    if let Some(tensor) = bwd_intermediates.as_deref() { tensors.push(tensor); }
    check_graph(graph, &[&fwd_state_init.graph, &weights.graph], &tensors, Some(&*seq))?;
    if last_step_state_grad.is_some_and(|state| !Rc::ptr_eq(&graph.cell, &state.graph)) {
        return Err(Error::foreign_graph());
    }
    let last_addr = last_step_state_grad.map_or(0, |state| state.raw.as_ptr() as usize);
    let input_grad_addr = input_grad.map_or(0, |tensor| tensor.raw.as_mut_ptr() as usize);
    let intermediates_addr = bwd_intermediates.map_or(0, |tensor| tensor.raw.as_mut_ptr() as usize);
    let cache_addr = planning_cache_address(cache);
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::lstm_bwd(
        raw_graph.pin_mut(), &params.spec(), seq.raw.pin_mut(), &fwd_state_init.raw,
        &fwd_intermediates.raw, &weights.raw, &input.raw, &output.raw, &output_grad.raw,
        last_addr, input_grad_addr, intermediates_addr, options.raw(), cache_addr,
    )?;
    Ok(RnnState { graph: graph.cell.clone(), raw })
}

pub fn lstm_wu(
    graph: &Graph, params: &RnnParams, seq: &mut Sequence,
    fwd_state_init: &RnnState, fwd_intermediates: &Tensor,
    bwd_intermediates: &Tensor, weights: &RnnWeights, input: &Tensor,
    output: &Tensor, options: &OptionFlags,
    cache: Option<&mut crate::poplin::PlanningCache>,
) -> Result<RnnWeights, Error> {
    check_graph(
        graph,
        &[&fwd_state_init.graph, &weights.graph],
        &[fwd_intermediates, bwd_intermediates, input, output],
        Some(&*seq),
    )?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::lstm_wu(
        raw_graph.pin_mut(), &params.spec(), seq.raw.pin_mut(), &fwd_state_init.raw,
        &fwd_intermediates.raw, &bwd_intermediates.raw, &weights.raw, &input.raw,
        &output.raw, options.raw(), planning_cache_address(cache),
    )?;
    Ok(RnnWeights { graph: graph.cell.clone(), raw })
}

pub fn gru_wu(
    graph: &Graph, params: &RnnParams, seq: &mut Sequence,
    fwd_output_init: &Tensor, fwd_intermediates: &Tensor, bwd_intermediates: &Tensor,
    weights: &RnnWeights, input: &Tensor, output: &Tensor, options: &OptionFlags,
    cache: Option<&mut crate::poplin::PlanningCache>,
) -> Result<RnnWeights, Error> {
    check_graph(
        graph,
        &[&weights.graph],
        &[fwd_output_init, fwd_intermediates, bwd_intermediates, input, output],
        Some(&*seq),
    )?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::gru_wu(
        raw_graph.pin_mut(), &params.spec(), seq.raw.pin_mut(), &fwd_output_init.raw,
        &fwd_intermediates.raw, &bwd_intermediates.raw, &weights.raw, &input.raw,
        &output.raw, options.raw(), planning_cache_address(cache),
    )?;
    Ok(RnnWeights { graph: graph.cell.clone(), raw })
}


/// Result of a GRU/AUGRU backward pass; absent outputs were not requested.
pub struct GruBwdResult { graph: GraphCell, raw: UniquePtr<ffi::GruBwdHandle> }
impl GruBwdResult {
    pub fn output_gradient(&self) -> Tensor { Tensor { graph: self.graph.clone(), raw: ffi::gru_bwd_output_gradient(&self.raw) } }
    pub fn input_gradient(&self) -> Option<Tensor> { ffi::gru_bwd_has_input_gradient(&self.raw).then(|| Tensor { graph: self.graph.clone(), raw: ffi::gru_bwd_input_gradient(&self.raw) }) }
    pub fn intermediates(&self) -> Option<Tensor> { ffi::gru_bwd_has_intermediates(&self.raw).then(|| Tensor { graph: self.graph.clone(), raw: ffi::gru_bwd_intermediates(&self.raw) }) }
    pub fn attention_gradient(&self) -> Option<Tensor> { ffi::gru_bwd_has_attention_gradient(&self.raw).then(|| Tensor { graph: self.graph.clone(), raw: ffi::gru_bwd_attention_gradient(&self.raw) }) }
}

/// Result of a combined GRU/AUGRU backward and weight-update pass.
pub struct GruBwdWithWuResult { graph: GraphCell, raw: UniquePtr<ffi::GruBwdWithWuHandle> }
impl GruBwdWithWuResult {
    pub fn output_gradient(&self) -> Tensor { Tensor { graph: self.graph.clone(), raw: ffi::gru_bwd_wu_output_gradient(&self.raw) } }
    pub fn input_gradient(&self) -> Option<Tensor> { ffi::gru_bwd_wu_has_input_gradient(&self.raw).then(|| Tensor { graph: self.graph.clone(), raw: ffi::gru_bwd_wu_input_gradient(&self.raw) }) }
    pub fn attention_gradient(&self) -> Option<Tensor> { ffi::gru_bwd_wu_has_attention_gradient(&self.raw).then(|| Tensor { graph: self.graph.clone(), raw: ffi::gru_bwd_wu_attention_gradient(&self.raw) }) }
    pub fn weights(&self) -> RnnWeights { RnnWeights { graph: self.graph.clone(), raw: ffi::gru_bwd_wu_weights(&self.raw) } }
}

pub fn au_gru_fwd(graph:&Graph,params:&RnnParams,state_init:&Tensor,input:&Tensor,weights:&RnnWeights,att_scores:&Tensor,keep_intermediates:bool,seq:&mut Sequence,options:&OptionFlags,cache:Option<&mut crate::poplin::PlanningCache>)->Result<RnnFwd,Error>{
 check_graph(graph,&[&weights.graph],&[state_init,input,att_scores],Some(&*seq))?; let mut g=graph.cell.borrow_mut(); let raw=ffi::au_gru_fwd(g.pin_mut(),&params.spec(),&state_init.raw,&input.raw,&weights.raw,keep_intermediates,&att_scores.raw,seq.raw.pin_mut(),options.raw(),planning_cache_address(cache))?; Ok(RnnFwd{graph:graph.cell.clone(),raw})
}
pub fn au_gru_fwd_with_steps(graph:&Graph,params:&RnnParams,state_init:&Tensor,input:&Tensor,real_time_steps:&Tensor,weights:&RnnWeights,att_scores:&Tensor,keep_intermediates:bool,seq:&mut Sequence,options:&OptionFlags,cache:Option<&mut crate::poplin::PlanningCache>)->Result<RnnFwd,Error>{
 check_graph(graph,&[&weights.graph],&[state_init,input,real_time_steps,att_scores],Some(&*seq))?; let mut g=graph.cell.borrow_mut(); let raw=ffi::au_gru_fwd_with_steps(g.pin_mut(),&params.spec(),&state_init.raw,&input.raw,&real_time_steps.raw,&weights.raw,keep_intermediates,&att_scores.raw,seq.raw.pin_mut(),options.raw(),planning_cache_address(cache))?; Ok(RnnFwd{graph:graph.cell.clone(),raw})
}
pub fn gru_bwd(graph:&Graph,params:&RnnParams,seq:&mut Sequence,fwd_output_init:&Tensor,fwd_intermediates:&Tensor,weights:&RnnWeights,input:&Tensor,output:&Tensor,grad_layer_next:&Tensor,need_input_gradient:bool,need_intermediates:bool,options:&OptionFlags,cache:Option<&mut crate::poplin::PlanningCache>)->Result<GruBwdResult,Error>{
 check_graph(graph,&[&weights.graph],&[fwd_output_init,fwd_intermediates,input,output,grad_layer_next],Some(&*seq))?; let mut g=graph.cell.borrow_mut(); let raw=ffi::gru_bwd(g.pin_mut(),&params.spec(),seq.raw.pin_mut(),&fwd_output_init.raw,&fwd_intermediates.raw,&weights.raw,&input.raw,&output.raw,&grad_layer_next.raw,need_input_gradient,need_intermediates,options.raw(),planning_cache_address(cache))?; Ok(GruBwdResult{graph:graph.cell.clone(),raw})
}
pub fn gru_bwd_with_steps(graph:&Graph,params:&RnnParams,seq:&mut Sequence,fwd_output_init:&Tensor,fwd_intermediates:&Tensor,weights:&RnnWeights,input:&Tensor,real_time_steps:&Tensor,output:&Tensor,grad_layer_next:&Tensor,need_input_gradient:bool,need_intermediates:bool,options:&OptionFlags,cache:Option<&mut crate::poplin::PlanningCache>)->Result<GruBwdResult,Error>{
 check_graph(graph,&[&weights.graph],&[fwd_output_init,fwd_intermediates,input,real_time_steps,output,grad_layer_next],Some(&*seq))?; let mut g=graph.cell.borrow_mut(); let raw=ffi::gru_bwd_with_steps(g.pin_mut(),&params.spec(),seq.raw.pin_mut(),&fwd_output_init.raw,&fwd_intermediates.raw,&weights.raw,&input.raw,&real_time_steps.raw,&output.raw,&grad_layer_next.raw,need_input_gradient,need_intermediates,options.raw(),planning_cache_address(cache))?; Ok(GruBwdResult{graph:graph.cell.clone(),raw})
}
pub fn au_gru_bwd(graph:&Graph,params:&RnnParams,seq:&mut Sequence,fwd_output_init:&Tensor,fwd_intermediates:&Tensor,weights:&RnnWeights,input:&Tensor,output:&Tensor,grad_layer_next:&Tensor,need_input_gradient:bool,need_intermediates:bool,attentions:&Tensor,need_attention_gradient:bool,options:&OptionFlags,cache:Option<&mut crate::poplin::PlanningCache>)->Result<GruBwdResult,Error>{
 check_graph(graph,&[&weights.graph],&[fwd_output_init,fwd_intermediates,input,output,grad_layer_next,attentions],Some(&*seq))?; let mut g=graph.cell.borrow_mut(); let raw=ffi::au_gru_bwd(g.pin_mut(),&params.spec(),seq.raw.pin_mut(),&fwd_output_init.raw,&fwd_intermediates.raw,&weights.raw,&input.raw,&output.raw,&grad_layer_next.raw,need_input_gradient,need_intermediates,&attentions.raw,need_attention_gradient,options.raw(),planning_cache_address(cache))?; Ok(GruBwdResult{graph:graph.cell.clone(),raw})
}
pub fn au_gru_bwd_with_steps(graph:&Graph,params:&RnnParams,seq:&mut Sequence,fwd_output_init:&Tensor,fwd_intermediates:&Tensor,weights:&RnnWeights,input:&Tensor,real_time_steps:&Tensor,output:&Tensor,grad_layer_next:&Tensor,need_input_gradient:bool,need_intermediates:bool,attentions:&Tensor,need_attention_gradient:bool,options:&OptionFlags,cache:Option<&mut crate::poplin::PlanningCache>)->Result<GruBwdResult,Error>{
 check_graph(graph,&[&weights.graph],&[fwd_output_init,fwd_intermediates,input,real_time_steps,output,grad_layer_next,attentions],Some(&*seq))?; let mut g=graph.cell.borrow_mut(); let raw=ffi::au_gru_bwd_with_steps(g.pin_mut(),&params.spec(),seq.raw.pin_mut(),&fwd_output_init.raw,&fwd_intermediates.raw,&weights.raw,&input.raw,&real_time_steps.raw,&output.raw,&grad_layer_next.raw,need_input_gradient,need_intermediates,&attentions.raw,need_attention_gradient,options.raw(),planning_cache_address(cache))?; Ok(GruBwdResult{graph:graph.cell.clone(),raw})
}
pub fn au_gru_wu(graph:&Graph,params:&RnnParams,seq:&mut Sequence,fwd_output_init:&Tensor,fwd_intermediates:&Tensor,bwd_intermediates:&Tensor,weights:&RnnWeights,input:&Tensor,output:&Tensor,options:&OptionFlags,cache:Option<&mut crate::poplin::PlanningCache>)->Result<RnnWeights,Error>{
 check_graph(graph,&[&weights.graph],&[fwd_output_init,fwd_intermediates,bwd_intermediates,input,output],Some(&*seq))?; let mut g=graph.cell.borrow_mut(); let raw=ffi::au_gru_wu(g.pin_mut(),&params.spec(),seq.raw.pin_mut(),&fwd_output_init.raw,&fwd_intermediates.raw,&bwd_intermediates.raw,&weights.raw,&input.raw,&output.raw,options.raw(),planning_cache_address(cache))?; Ok(RnnWeights{graph:graph.cell.clone(),raw})
}
pub fn gru_bwd_with_wu(graph:&Graph,params:&RnnParams,seq:&mut Sequence,fwd_output_init:&Tensor,fwd_intermediates:&Tensor,weights:&RnnWeights,input:&Tensor,output:&Tensor,output_grad:&Tensor,need_input_gradient:bool,options:&OptionFlags,cache:Option<&mut crate::poplin::PlanningCache>)->Result<GruBwdWithWuResult,Error>{
 check_graph(graph,&[&weights.graph],&[fwd_output_init,fwd_intermediates,input,output,output_grad],Some(&*seq))?; let mut g=graph.cell.borrow_mut(); let raw=ffi::gru_bwd_with_wu(g.pin_mut(),&params.spec(),seq.raw.pin_mut(),&fwd_output_init.raw,&fwd_intermediates.raw,&weights.raw,&input.raw,&output.raw,&output_grad.raw,need_input_gradient,options.raw(),planning_cache_address(cache))?; Ok(GruBwdWithWuResult{graph:graph.cell.clone(),raw})
}
pub fn gru_bwd_with_wu_steps(graph:&Graph,params:&RnnParams,seq:&mut Sequence,fwd_output_init:&Tensor,fwd_intermediates:&Tensor,weights:&RnnWeights,input:&Tensor,real_time_steps:&Tensor,output:&Tensor,output_grad:&Tensor,need_input_gradient:bool,options:&OptionFlags,cache:Option<&mut crate::poplin::PlanningCache>)->Result<GruBwdWithWuResult,Error>{
 check_graph(graph,&[&weights.graph],&[fwd_output_init,fwd_intermediates,input,real_time_steps,output,output_grad],Some(&*seq))?; let mut g=graph.cell.borrow_mut(); let raw=ffi::gru_bwd_with_wu_steps(g.pin_mut(),&params.spec(),seq.raw.pin_mut(),&fwd_output_init.raw,&fwd_intermediates.raw,&weights.raw,&input.raw,&real_time_steps.raw,&output.raw,&output_grad.raw,need_input_gradient,options.raw(),planning_cache_address(cache))?; Ok(GruBwdWithWuResult{graph:graph.cell.clone(),raw})
}
pub fn au_gru_bwd_with_wu(graph:&Graph,params:&RnnParams,seq:&mut Sequence,fwd_output_init:&Tensor,fwd_intermediates:&Tensor,weights:&RnnWeights,input:&Tensor,output:&Tensor,output_grad:&Tensor,need_input_gradient:bool,weights_grad:&mut RnnWeights,attentions:&Tensor,need_attention_gradient:bool,options:&OptionFlags,cache:Option<&mut crate::poplin::PlanningCache>)->Result<GruBwdWithWuResult,Error>{
 check_graph(graph,&[&weights.graph,&weights_grad.graph],&[fwd_output_init,fwd_intermediates,input,output,output_grad,attentions],Some(&*seq))?; let mut g=graph.cell.borrow_mut(); let raw=ffi::au_gru_bwd_with_wu(g.pin_mut(),&params.spec(),seq.raw.pin_mut(),&fwd_output_init.raw,&fwd_intermediates.raw,&weights.raw,&input.raw,&output.raw,&output_grad.raw,need_input_gradient,weights_grad.raw.pin_mut(),&attentions.raw,need_attention_gradient,options.raw(),planning_cache_address(cache))?; Ok(GruBwdWithWuResult{graph:graph.cell.clone(),raw})
}
pub fn au_gru_bwd_with_wu_steps(graph:&Graph,params:&RnnParams,seq:&mut Sequence,fwd_output_init:&Tensor,fwd_intermediates:&Tensor,weights:&RnnWeights,input:&Tensor,real_time_steps:&Tensor,output:&Tensor,output_grad:&Tensor,need_input_gradient:bool,weights_grad:&mut RnnWeights,attentions:&Tensor,need_attention_gradient:bool,options:&OptionFlags,cache:Option<&mut crate::poplin::PlanningCache>)->Result<GruBwdWithWuResult,Error>{
 check_graph(graph,&[&weights.graph,&weights_grad.graph],&[fwd_output_init,fwd_intermediates,input,real_time_steps,output,output_grad,attentions],Some(&*seq))?; let mut g=graph.cell.borrow_mut(); let raw=ffi::au_gru_bwd_with_wu_steps(g.pin_mut(),&params.spec(),seq.raw.pin_mut(),&fwd_output_init.raw,&fwd_intermediates.raw,&weights.raw,&input.raw,&real_time_steps.raw,&output.raw,&output_grad.raw,need_input_gradient,weights_grad.raw.pin_mut(),&attentions.raw,need_attention_gradient,options.raw(),planning_cache_address(cache))?; Ok(GruBwdWithWuResult{graph:graph.cell.clone(),raw})
}


fn invoke_batch_norm_reduce(root:&GraphCell, callback:&mut crate::poplin::DistributedNormReduceFn, graph_address:usize, inputs_address:usize, sequence_address:usize, group:u32, debug:&str, options_address:usize)->Result<usize,String>{
 let mut graph=unsafe{crate::callback::GraphRef::from_root_address(graph_address,root)}.map_err(|e|e.to_string())?;
 let raw=poplar_sys::bridge::poplin::ffi::poplin_callback_inputs(inputs_address).map_err(|e|e.what().to_owned())?;
 let inputs=crate::tensor_list::TensorList::from_raw(raw,Some(root.clone()));
 let mut seq=unsafe{crate::callback::SequenceRef::from_address(sequence_address,root)}.map_err(|e|e.to_string())?;
 let opts=crate::options::OptionFlags{raw:poplar_sys::bridge::poplin::ffi::poplin_callback_options(options_address).map_err(|e|e.what().to_owned())?};
 let output=callback(&mut graph,&inputs,&mut seq,group,debug,&opts).map_err(|e|e.to_string())?;
 Ok(output.into_raw().into_raw() as usize)
}
pub fn distributed_batch_norm_statistics<T:Element>(graph:&Graph,acts:&Tensor,eps:f32,seq:&mut Sequence,unbiased:bool,mut callback:crate::poplin::DistributedNormReduceFn,norm_batch_size:u32,stable:bool,options:&OptionFlags)->Result<(Tensor,Tensor),Error>{
 check_graph(graph,&[],&[acts],Some(&*seq))?;let address=crate::callback::root_address(&graph.cell)?;let root=graph.cell.clone();let state=poplar_sys::bridge::poplin::leak_poplin_norm_state(Box::new(move|g,i,s,n,d,o|invoke_batch_norm_reduce(&root,&mut callback,g,i,s,n,d,o)));let pair=ffi::batch_norm_distributed_statistics(address,&acts.raw,eps,seq.raw.pin_mut(),unbiased,state,norm_batch_size,stable,T::CODE,options.raw())?;Ok((Tensor{graph:graph.cell.clone(),raw:ffi::tensor_pair_first(&pair)},Tensor{graph:graph.cell.clone(),raw:ffi::tensor_pair_second(&pair)}))
}
pub fn distributed_batch_norm_gradients<T:Element>(graph:&Graph,acts:&Tensor,grads:&Tensor,inv_std:&Tensor,gamma:&Tensor,seq:&mut Sequence,mut callback:crate::poplin::DistributedNormReduceFn,norm_batch_size:u32,options:&OptionFlags)->Result<Tensor,Error>{
 check_graph(graph,&[],&[acts,grads,inv_std,gamma],Some(&*seq))?;let address=crate::callback::root_address(&graph.cell)?;let root=graph.cell.clone();let state=poplar_sys::bridge::poplin::leak_poplin_norm_state(Box::new(move|g,i,s,n,d,o|invoke_batch_norm_reduce(&root,&mut callback,g,i,s,n,d,o)));Ok(Tensor{graph:graph.cell.clone(),raw:ffi::batch_norm_distributed_gradients(address,&acts.raw,&grads.raw,&inv_std.raw,&gamma.raw,seq.raw.pin_mut(),state,norm_batch_size,T::CODE,options.raw())?})
}
pub fn distributed_batch_norm_gradients_with_mean<T:Element>(graph:&Graph,acts:&Tensor,grads:&Tensor,mean:&Tensor,inv_std:&Tensor,gamma:&Tensor,seq:&mut Sequence,mut callback:crate::poplin::DistributedNormReduceFn,norm_batch_size:u32,options:&OptionFlags)->Result<Tensor,Error>{
 check_graph(graph,&[],&[acts,grads,mean,inv_std,gamma],Some(&*seq))?;let address=crate::callback::root_address(&graph.cell)?;let root=graph.cell.clone();let state=poplar_sys::bridge::poplin::leak_poplin_norm_state(Box::new(move|g,i,s,n,d,o|invoke_batch_norm_reduce(&root,&mut callback,g,i,s,n,d,o)));Ok(Tensor{graph:graph.cell.clone(),raw:ffi::batch_norm_distributed_gradients_with_mean(address,&acts.raw,&grads.raw,&mean.raw,&inv_std.raw,&gamma.raw,seq.raw.pin_mut(),state,norm_batch_size,T::CODE,options.raw())?})
}
