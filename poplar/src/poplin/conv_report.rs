//! Convolution plan reports and cost estimates, weight/bias updates, and the weight transpose
//! (`poplin/Convolution.hpp`). Reports go through `std::ostringstream` on the C++ side.

use poplar_sys::bridge::poplin::ffi;

use super::conv_params::ConvParams;
use super::{check_owned, PlanningCache};
use crate::error::Error;
use crate::graph::{Graph, Tensor};
use crate::options::OptionFlags;
use crate::program::Sequence;

/// Plan cost of one phase (`PlanCosts`); `cycles`/`memory` equal `UNKNOWN_COST` when Poplar cannot estimate.
pub use poplar_sys::bridge::poplin::ffi::{
    DetailedPlanCostsRs as DetailedPlanCosts, PlanCostsRs as PlanCosts,
};

/// Poplin's `PlanCosts::unknown` sentinel (`std::numeric_limits<std::size_t>::max()`).
pub const UNKNOWN_COST: usize = usize::MAX;

/// Estimated costs of the forward plan (`reportPlanEstimatedCosts`).
pub fn report_plan_estimated_costs(
    graph: &Graph,
    params: &ConvParams,
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<PlanCosts, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    let raw_graph = graph.cell.borrow();
    Ok(ffi::report_plan_estimated_costs(
        &raw_graph,
        params,
        options.raw(),
        cache.raw.pin_mut(),
    )?)
}

/// Per-phase costs of the forward plan (`reportDetailedPlanEstimatedCosts`).
pub fn report_detailed_plan_estimated_costs(
    graph: &Graph,
    params: &ConvParams,
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<DetailedPlanCosts, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    let raw_graph = graph.cell.borrow();
    Ok(ffi::report_detailed_plan_estimated_costs(
        &raw_graph,
        params,
        options.raw(),
        cache.raw.pin_mut(),
    )?)
}

/// Text form of detailed costs (`operator<<` through `std::ostringstream`).
pub fn detailed_plan_costs_to_string(costs: &DetailedPlanCosts) -> Result<String, Error> {
    Ok(ffi::detailed_plan_costs_to_string(costs)?)
}

/// Visits the phases of `costs` in Poplin's `apply` order; `serial_split_only` skips the
/// broadcast/rearrangement/addInPlace/outputCast phases and `include_total` controls the total.
/// Both C++ `apply` overloads (const and non-const) map to this one function.
pub fn apply_detailed(
    costs: &DetailedPlanCosts,
    include_total: bool,
    serial_split_only: bool,
    mut visit: impl FnMut(PlanCosts),
) {
    let copy = |c: &PlanCosts| PlanCosts {
        cycles: c.cycles,
        memory: c.memory,
    };
    if !serial_split_only {
        visit(copy(&costs.broadcast));
        visit(copy(&costs.rearrangement));
    }
    visit(copy(&costs.dynamic_slice));
    visit(copy(&costs.transform));
    visit(copy(&costs.exchange));
    visit(copy(&costs.tile_level_transform));
    visit(copy(&costs.inputs_cast));
    visit(copy(&costs.compute));
    visit(copy(&costs.reduction));
    visit(copy(&costs.dynamic_update));
    if !serial_split_only {
        visit(copy(&costs.add_in_place));
        visit(copy(&costs.output_cast));
    }
    if include_total {
        visit(copy(&costs.total));
    }
}

/// Plan description of the forward convolution (`reportPlanInfo`).
pub fn report_plan_info(
    graph: &Graph,
    params: &ConvParams,
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<String, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    let raw_graph = graph.cell.borrow();
    Ok(ffi::report_plan_info(
        &raw_graph,
        params,
        options.raw(),
        cache.raw.pin_mut(),
    )?)
}

/// Plan description of the weight update for the forward parameters (`reportWeightUpdatePlanInfo`).
pub fn report_weight_update_plan_info(
    graph: &Graph,
    fwd_params: &ConvParams,
    fwd_options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<String, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    let raw_graph = graph.cell.borrow();
    Ok(ffi::report_weight_update_plan_info(
        &raw_graph,
        fwd_params,
        fwd_options.raw(),
        cache.raw.pin_mut(),
    )?)
}

/// Number of entries stored in the planning cache (`PlanningCache::size`).
pub fn planning_cache_size(cache: &PlanningCache) -> Result<usize, Error> {
    Ok(ffi::planning_cache_size(&cache.raw)?)
}

/// Weight deltas from output deltas and activations (`calculateWeightDeltas`).
pub fn calculate_weight_deltas(
    graph: &Graph,
    z_deltas: &Tensor,
    activations: &Tensor,
    params: &ConvParams,
    seq: &mut Sequence,
    debug: &str,
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[z_deltas, activations], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::calculate_weight_deltas(
        raw_graph.pin_mut(),
        &z_deltas.raw,
        &activations.raw,
        params,
        seq.raw.pin_mut(),
        debug,
        options.raw(),
        cache.raw.pin_mut(),
    )?;
    Ok(super::owned_tensor(graph, raw))
}

/// `weights += scale * (dL/dW)` with a tensor scale (`convolutionWeightUpdate`, tensor overload).
#[allow(clippy::too_many_arguments)]
pub fn convolution_weight_update_tensor_scale(
    graph: &Graph,
    z_deltas: &Tensor,
    weights: &Tensor,
    activations: &Tensor,
    params: &ConvParams,
    scale: &Tensor,
    seq: &mut Sequence,
    debug: &str,
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<(), Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[z_deltas, weights, activations, scale], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::convolution_weight_update_tensor_scale(
        raw_graph.pin_mut(),
        &z_deltas.raw,
        &weights.raw,
        &activations.raw,
        params,
        &scale.raw,
        seq.raw.pin_mut(),
        debug,
        options.raw(),
        cache.raw.pin_mut(),
    )?;
    Ok(())
}

/// `weights += scale * (dL/dW)` with a host scalar (`convolutionWeightUpdate`, float overload).
#[allow(clippy::too_many_arguments)]
pub fn convolution_weight_update_f32_scale(
    graph: &Graph,
    z_deltas: &Tensor,
    weights: &Tensor,
    activations: &Tensor,
    params: &ConvParams,
    scale: f32,
    seq: &mut Sequence,
    debug: &str,
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<(), Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[z_deltas, weights, activations], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::convolution_weight_update_f32_scale(
        raw_graph.pin_mut(),
        &z_deltas.raw,
        &weights.raw,
        &activations.raw,
        params,
        scale,
        seq.raw.pin_mut(),
        debug,
        options.raw(),
        cache.raw.pin_mut(),
    )?;
    Ok(())
}

/// `biases += scale * sum(dL/dz)` with a tensor scale (`convolutionBiasUpdate`, tensor overload).
pub fn convolution_bias_update_tensor_scale(
    graph: &Graph,
    z_deltas: &Tensor,
    biases: &Tensor,
    scale: &Tensor,
    options: &OptionFlags,
    seq: &mut Sequence,
    debug: &str,
) -> Result<(), Error> {
    check_owned(graph, &[z_deltas, biases, scale], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::convolution_bias_update_tensor_scale(
        raw_graph.pin_mut(),
        &z_deltas.raw,
        &biases.raw,
        &scale.raw,
        options.raw(),
        seq.raw.pin_mut(),
        debug,
    )?;
    Ok(())
}

/// `biases += scale * sum(dL/dz)` with a host scalar (`convolutionBiasUpdate`, float overload).
pub fn convolution_bias_update_f32_scale(
    graph: &Graph,
    z_deltas: &Tensor,
    biases: &Tensor,
    scale: f32,
    options: &OptionFlags,
    seq: &mut Sequence,
    debug: &str,
) -> Result<(), Error> {
    check_owned(graph, &[z_deltas, biases], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::convolution_bias_update_f32_scale(
        raw_graph.pin_mut(),
        &z_deltas.raw,
        &biases.raw,
        scale,
        options.raw(),
        seq.raw.pin_mut(),
        debug,
    )?;
    Ok(())
}

/// Transposes and flips the channel and spatial axes of `weights_in` into `weights_out`.
pub fn weights_transpose_chans_flip_xy(
    graph: &Graph,
    weights_in: &Tensor,
    weights_out: &Tensor,
    seq: &mut Sequence,
    debug: &str,
    options: &OptionFlags,
) -> Result<(), Error> {
    check_owned(graph, &[weights_in, weights_out], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::weights_transpose_chans_flip_xy(
        raw_graph.pin_mut(),
        &weights_in.raw,
        &weights_out.raw,
        seq.raw.pin_mut(),
        debug,
        options.raw(),
    )?;
    Ok(())
}
