//! ConvParams (`poplin/ConvParams.hpp`). The parameters are the cxx shared structs of the bridge:
//! element types are `Element` generics, and transforms are built with the `*Transform` types.
//! Poplin's C++ constructors are distinct functions here; `operator>>`/`hash_value`/`std::hash`
//! are excluded (see the wrap table).

use poplar_sys::bridge::poplin::ffi;

use crate::element::Element;
use crate::error::Error;

pub use poplar_sys::bridge::poplin::ffi::{
    ConvParamsRs as ConvParams, InputTransformRs as InputTransform,
    OutputTransformRs as OutputTransform,
};

/// Parameters with one data type (`ConvParams(dataType, ...)`).
pub fn new_data<T: Element>(
    batch_size: usize,
    input_field_shape: &[usize],
    kernel_shape: &[usize],
    input_channels: usize,
    output_channels: usize,
    num_conv_groups: usize,
) -> Result<ConvParams, Error> {
    Ok(ffi::conv_params_new_data(
        T::CODE,
        batch_size,
        input_field_shape,
        kernel_shape,
        input_channels,
        output_channels,
        num_conv_groups,
    )?)
}

/// Parameters with separate input and output types (`ConvParams(inputType, outputType, ...)`).
pub fn new_io<I: Element, O: Element>(
    batch_size: usize,
    input_field_shape: &[usize],
    kernel_shape: &[usize],
    input_channels: usize,
    output_channels: usize,
    num_conv_groups: usize,
) -> Result<ConvParams, Error> {
    Ok(ffi::conv_params_new_io(
        I::CODE,
        O::CODE,
        batch_size,
        input_field_shape,
        kernel_shape,
        input_channels,
        output_channels,
        num_conv_groups,
    )?)
}

/// Parameters with explicit input, kernel and output transforms.
#[allow(clippy::too_many_arguments)]
pub fn new_full<I: Element, O: Element>(
    batch_size: usize,
    input_field_shape: &[usize],
    kernel_shape: &[usize],
    input_channels: usize,
    output_channels: usize,
    num_conv_groups: usize,
    input_transform: InputTransform,
    kernel_transform: InputTransform,
    output_transform: OutputTransform,
) -> Result<ConvParams, Error> {
    Ok(ffi::conv_params_new_full(
        I::CODE,
        O::CODE,
        batch_size,
        input_field_shape,
        kernel_shape,
        input_channels,
        output_channels,
        num_conv_groups,
        &input_transform,
        &kernel_transform,
        &output_transform,
    )?)
}

/// Checks the parameters; Poplin reports invalid combinations as errors.
pub fn validate(params: &ConvParams) -> Result<(), Error> {
    Ok(ffi::conv_params_validate(params)?)
}

/// Canonical form of the parameters (`ConvParams::canonicalize`).
pub fn canonicalize(params: &ConvParams) -> Result<ConvParams, Error> {
    Ok(ffi::conv_params_canonicalize(params)?)
}

/// Output size of `dim` before transforms (`getUntransformedOutputSize`).
pub fn untransformed_output_size(params: &ConvParams, dim: u32) -> Result<usize, Error> {
    Ok(ffi::conv_params_untransformed_output_size(params, dim)?)
}

/// Output size of `dim` after transforms (`getOutputSize`).
pub fn output_size(params: &ConvParams, dim: u32) -> Result<usize, Error> {
    Ok(ffi::conv_params_output_size(params, dim)?)
}

/// Output channels per convolution group (`getNumOutputChansPerConvGroup`).
pub fn num_output_chans_per_conv_group(params: &ConvParams) -> Result<usize, Error> {
    Ok(ffi::conv_params_num_output_chans_per_conv_group(params)?)
}

/// Total output channels (`getNumOutputChans`).
pub fn num_output_chans(params: &ConvParams) -> Result<usize, Error> {
    Ok(ffi::conv_params_num_output_chans(params)?)
}

/// Input field size of `dim` (`getInputSize`).
pub fn input_size(params: &ConvParams, dim: u32) -> Result<usize, Error> {
    Ok(ffi::conv_params_input_size(params, dim)?)
}

/// Input channels per convolution group (`getNumInputChansPerConvGroup`).
pub fn num_input_chans_per_conv_group(params: &ConvParams) -> Result<usize, Error> {
    Ok(ffi::conv_params_num_input_chans_per_conv_group(params)?)
}

/// Total input channels (`getNumInputChans`).
pub fn num_input_chans(params: &ConvParams) -> Result<usize, Error> {
    Ok(ffi::conv_params_num_input_chans(params)?)
}

/// Convolution group count (`getNumConvGroups`).
pub fn num_conv_groups(params: &ConvParams) -> Result<usize, Error> {
    Ok(ffi::conv_params_num_conv_groups(params)?)
}

/// Number of field dimensions (`getNumFieldDims`).
pub fn num_field_dims(params: &ConvParams) -> Result<usize, Error> {
    Ok(ffi::conv_params_num_field_dims(params)?)
}

/// Input field shape (`getInputFieldShape`).
pub fn input_field_shape(params: &ConvParams) -> Result<Vec<usize>, Error> {
    Ok(ffi::conv_params_input_field_shape(params)?.into_iter().collect())
}

/// Kernel shape (`getKernelShape`).
pub fn kernel_shape(params: &ConvParams) -> Result<Vec<usize>, Error> {
    Ok(ffi::conv_params_kernel_shape(params)?.into_iter().collect())
}

/// Batch size (`getBatchSize`).
pub fn batch_size(params: &ConvParams) -> Result<usize, Error> {
    Ok(ffi::conv_params_batch_size(params)?)
}

/// Truncated input size of `dim` (`getTruncatedInputSize`).
pub fn truncated_input_size(params: &ConvParams, dim: u32) -> Result<u32, Error> {
    Ok(ffi::conv_params_truncated_input_size(params, dim)?)
}

/// Truncated kernel size of `dim` (`getTruncatedKernelSize`).
pub fn truncated_kernel_size(params: &ConvParams, dim: u32) -> Result<u32, Error> {
    Ok(ffi::conv_params_truncated_kernel_size(params, dim)?)
}

/// Transformed input size of `dim` (`getTransformedInputSize`).
pub fn transformed_input_size(params: &ConvParams, dim: u32) -> Result<u32, Error> {
    Ok(ffi::conv_params_transformed_input_size(params, dim)?)
}

/// Transformed kernel size of `dim` (`getTransformedKernelSize`).
pub fn transformed_kernel_size(params: &ConvParams, dim: u32) -> Result<u32, Error> {
    Ok(ffi::conv_params_transformed_kernel_size(params, dim)?)
}

/// Output field shape (`getOutputFieldShape`).
pub fn output_field_shape(params: &ConvParams) -> Result<Vec<usize>, Error> {
    Ok(ffi::conv_params_output_field_shape(params)?.into_iter().collect())
}

/// `a == b` (`operator==`).
pub fn eq(a: &ConvParams, b: &ConvParams) -> Result<bool, Error> {
    Ok(ffi::conv_params_eq(a, b)?)
}

/// `a != b` (`operator!=`).
pub fn ne(a: &ConvParams, b: &ConvParams) -> Result<bool, Error> {
    Ok(ffi::conv_params_ne(a, b)?)
}

/// `a < b` (`operator<`).
pub fn lt(a: &ConvParams, b: &ConvParams) -> Result<bool, Error> {
    Ok(ffi::conv_params_lt(a, b)?)
}

/// Poplin's text form of the parameters (`operator<<` through `std::ostringstream`).
pub fn to_display_string(params: &ConvParams) -> Result<String, Error> {
    Ok(ffi::conv_params_to_string(params)?)
}

/// Input transform with `size` dimensions and identity defaults (`InputTransform(size)`).
pub fn input_transform_new(size: usize) -> Result<InputTransform, Error> {
    Ok(ffi::input_transform_new(size)?)
}

/// `a == b` for input transforms (`operator==`).
pub fn input_transform_eq(a: &InputTransform, b: &InputTransform) -> Result<bool, Error> {
    Ok(ffi::input_transform_eq(a, b)?)
}

/// `a != b` for input transforms (`operator!=`).
pub fn input_transform_ne(a: &InputTransform, b: &InputTransform) -> Result<bool, Error> {
    Ok(ffi::input_transform_ne(a, b)?)
}

/// `a < b` for input transforms (`operator<`).
pub fn input_transform_lt(a: &InputTransform, b: &InputTransform) -> Result<bool, Error> {
    Ok(ffi::input_transform_lt(a, b)?)
}

/// Output transform with `size` dimensions and identity defaults (`OutputTransform(size)`).
pub fn output_transform_new(size: usize) -> Result<OutputTransform, Error> {
    Ok(ffi::output_transform_new(size)?)
}

/// `a == b` for output transforms (`operator==`).
pub fn output_transform_eq(a: &OutputTransform, b: &OutputTransform) -> Result<bool, Error> {
    Ok(ffi::output_transform_eq(a, b)?)
}

/// `a != b` for output transforms (`operator!=`).
pub fn output_transform_ne(a: &OutputTransform, b: &OutputTransform) -> Result<bool, Error> {
    Ok(ffi::output_transform_ne(a, b)?)
}

/// Zero-initialised parameters: the Rust-side start state for the C++ default constructor
/// (`ConvParams() = default`). Element codes are 0 and every vector is empty, so `validate`
/// rejects it until the fields are set. Unlike the C++ default, no field is indeterminate.
pub fn empty() -> ConvParams {
    ConvParams {
        input_type: 0,
        output_type: 0,
        batch_size: 0,
        input_field_shape: Vec::new(),
        kernel_shape: Vec::new(),
        input_channels_per_conv_group: 0,
        output_channels_per_conv_group: 0,
        num_conv_groups: 0,
        input_transform: empty_input_transform(),
        kernel_transform: empty_input_transform(),
        output_transform: empty_output_transform(),
    }
}

/// Zero-initialised input transform (`InputTransform() = default`); see `empty`.
pub fn empty_input_transform() -> InputTransform {
    InputTransform {
        truncation_lower: Vec::new(),
        truncation_upper: Vec::new(),
        dilation: Vec::new(),
        padding_lower: Vec::new(),
        padding_upper: Vec::new(),
        flip: Vec::new(),
    }
}

/// Zero-initialised output transform (`OutputTransform() = default`); see `empty`.
pub fn empty_output_transform() -> OutputTransform {
    OutputTransform {
        truncation_lower: Vec::new(),
        truncation_upper: Vec::new(),
        stride: Vec::new(),
        padding_lower: Vec::new(),
        padding_upper: Vec::new(),
    }
}

/// `a < b` for output transforms (`operator<`).
pub fn output_transform_lt(a: &OutputTransform, b: &OutputTransform) -> Result<bool, Error> {
    Ok(ffi::output_transform_lt(a, b)?)
}
