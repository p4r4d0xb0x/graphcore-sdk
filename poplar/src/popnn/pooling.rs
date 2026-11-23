//! Pooling, `PoolingType` and `SpatialSoftMax` (`popnn/Pooling.hpp`, `popnn/SpatialSoftMax.hpp`).
//! Entries check graph ownership before the FFI call.

use std::rc::Rc;

use poplar_sys::bridge::popnn::ffi;
use poplar_sys::UniquePtr;

use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, GraphCell, Tensor};
use crate::options::OptionFlags;
use crate::program::Sequence;

/// `popnn::PoolingType` (PoolingDef.hpp:12). Discriminants are the shim codes.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolingType {
    Max = 0,
    Avg = 1,
    Sum = 2,
}

/// `popnn::pooling::PoolParams`. Fields mirror the C++ struct; `T` fixes the element type.
#[derive(Clone, Debug, PartialEq)]
pub struct PoolParams {
    pooling_type: PoolingType,
    input_field_shape: Vec<usize>,
    kernel_shape: Vec<usize>,
    stride: Vec<u32>,
    lower: Vec<i32>,
    upper: Vec<i32>,
    num_channels: usize,
    batch_size: usize,
    data_type: u8,
}

impl PoolParams {
    /// Constructor (`PoolParams::PoolParams`) for element type `T`.
    pub fn new<T: Element>(
        pooling_type: PoolingType,
        input_field_shape: &[usize],
        kernel_shape: &[usize],
        stride: &[u32],
        lower: &[i32],
        upper: &[i32],
        num_channels: usize,
        batch_size: usize,
    ) -> Self {
        Self {
            pooling_type,
            input_field_shape: input_field_shape.to_vec(),
            kernel_shape: kernel_shape.to_vec(),
            stride: stride.to_vec(),
            lower: lower.to_vec(),
            upper: upper.to_vec(),
            num_channels,
            batch_size,
            data_type: T::CODE,
        }
    }

    /// `PoolParams::getNumFieldDims`.
    pub fn num_field_dims(&self) -> usize {
        self.input_field_shape.len()
    }

    /// `PoolParams::getOutputFieldShape` (member form of `pool_output_field_shape`).
    pub fn output_field_shape(&self) -> Result<Vec<usize>, Error> {
        pool_output_field_shape(self)
    }

    fn spec(&self) -> ffi::PoolParamsSpec {
        ffi::PoolParamsSpec {
            pooling_type: self.pooling_type as u8,
            input_field_shape: self.input_field_shape.clone(),
            kernel_shape: self.kernel_shape.clone(),
            stride: self.stride.clone(),
            lower: self.lower.clone(),
            upper: self.upper.clone(),
            num_channels: self.num_channels,
            batch_size: self.batch_size,
            data_type: self.data_type,
        }
    }
}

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

/// `popnn::pooling::asString`.
pub fn pooling_as_string(kind: PoolingType) -> Result<String, Error> {
    Ok(ffi::pooling_as_string(kind as u8)?)
}

/// `operator<<` for PoolParams (text via `std::ostringstream`).
pub fn pool_params_to_string(params: &PoolParams) -> Result<String, Error> {
    Ok(ffi::pool_params_to_string(&params.spec())?)
}

/// `popnn::pooling::getOutputFieldShape`.
pub fn pool_output_field_shape(params: &PoolParams) -> Result<Vec<usize>, Error> {
    Ok(ffi::pool_output_field_shape(&params.spec())?)
}

/// `popnn::pooling::getFwdFlops`.
pub fn pool_fwd_flops(params: &PoolParams) -> Result<u64, Error> {
    Ok(ffi::pool_fwd_flops(&params.spec())?)
}

/// `popnn::pooling::getBwdFlops`.
pub fn pool_bwd_flops(params: &PoolParams) -> Result<u64, Error> {
    Ok(ffi::pool_bwd_flops(&params.spec())?)
}

/// `popnn::pooling::getFwdPerfectCycleCount`.
pub fn pool_fwd_perfect_cycle_count(graph: &Graph, params: &PoolParams) -> Result<f64, Error> {
    let raw_graph = graph.cell.borrow();
    Ok(ffi::pool_fwd_perfect_cycle_count(&raw_graph, &params.spec())?)
}

/// `popnn::pooling::getBwdPerfectCycleCount`.
pub fn pool_bwd_perfect_cycle_count(graph: &Graph, params: &PoolParams) -> Result<f64, Error> {
    let raw_graph = graph.cell.borrow();
    Ok(ffi::pool_bwd_perfect_cycle_count(&raw_graph, &params.spec())?)
}

/// `popnn::pooling::pool`: pooled output of `input`, shaped `[batch, channels, output fields]`.
pub fn pool(graph: &Graph, params: &PoolParams, input: &Tensor, options: &OptionFlags, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[input], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::pool(raw_graph.pin_mut(), &params.spec(), &input.raw, options.raw(), seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `popnn::pooling::poolInputGradient` (input, pooled output, pooled gradient).
pub fn pool_input_gradient(graph: &Graph, params: &PoolParams, input: &Tensor, pooled: &Tensor, pooled_gradient: &Tensor, use_scaled_gradient: bool, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[input, pooled, pooled_gradient], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::pool_input_gradient(raw_graph.pin_mut(), &params.spec(), &input.raw, &pooled.raw, &pooled_gradient.raw, use_scaled_gradient, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `popnn::pooling::poolInputGradient` (channels per group of the forward pass).
pub fn pool_input_gradient_chans(graph: &Graph, params: &PoolParams, fwd_chans_per_group: u32, pooled_gradient: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[pooled_gradient], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::pool_input_gradient_chans(raw_graph.pin_mut(), &params.spec(), fwd_chans_per_group, &pooled_gradient.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `popnn::spatialSoftMax2D`: returns the pair the C++ function returns.
pub fn spatial_soft_max_2d(graph: &Graph, fields: &Tensor, temperature: f32, disable_softmax: bool, seq: &mut Sequence) -> Result<(Tensor, Tensor), Error> {
    check_owner(graph, &[fields], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::spatial_soft_max_2d(raw_graph.pin_mut(), &fields.raw, temperature, disable_softmax, seq.raw.pin_mut())?;
    Ok(pair(&graph.cell, &raw))
}
