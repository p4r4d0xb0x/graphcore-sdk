//! ConvUtil (`poplin/ConvUtil.hpp`): index and range helpers for convolution parameters.
//! Ranges are half-open `(begin, end)` pairs, matching Poplin's `std::pair<unsigned, unsigned>`.

use poplar_sys::bridge::poplin::ffi;

use super::conv_params::ConvParams;
use crate::error::Error;

/// Half-open range `(begin, end)`.
pub type Range = (u32, u32);

fn range(r: Range) -> ffi::RangeRs {
    ffi::RangeRs {
        begin: r.0,
        end: r.1,
    }
}

fn pair(r: ffi::RangeRs) -> Range {
    (r.begin, r.end)
}

/// Dilated size of a dimension: `(size - 1) * dilation + 1`, as Poplin defines it.
pub fn get_dilated_size(size: u32, dilation: u32) -> Result<u32, Error> {
    Ok(ffi::conv_util_dilated_size(size, dilation)?)
}

/// Input index read by output `output_index` through kernel tap `kernel_index`.
pub fn get_input_index(
    dim: u32,
    output_index: u32,
    kernel_index: u32,
    params: &ConvParams,
) -> Result<u32, Error> {
    Ok(ffi::conv_util_input_index(dim, output_index, kernel_index, params)?)
}

/// Kernel index that reads `input_index` for output `output_index`.
pub fn get_kernel_index(
    dim: u32,
    output_index: u32,
    input_index: u32,
    params: &ConvParams,
) -> Result<u32, Error> {
    Ok(ffi::conv_util_kernel_index(dim, output_index, input_index, params)?)
}

/// Output range that uses kernel tap `kernel_index` within `output_range`.
pub fn get_output_range_for_kernel_index(
    dim: u32,
    output_range: Range,
    kernel_index: u32,
    params: &ConvParams,
) -> Result<Range, Error> {
    Ok(pair(ffi::conv_util_output_range_for_kernel_index(
        dim,
        range(output_range),
        kernel_index,
        params,
    )?))
}

/// Output range that reads `input_index` within `output_range`.
pub fn get_output_range_for_input_index(
    dim: u32,
    output_range: Range,
    input_index: u32,
    params: &ConvParams,
) -> Result<Range, Error> {
    Ok(pair(ffi::conv_util_output_range_for_input_index(
        dim,
        range(output_range),
        input_index,
        params,
    )?))
}

/// Output range that uses the kernel taps in `kernel_range`.
pub fn get_output_range_for_kernel_range(
    dim: u32,
    output_range: Range,
    kernel_range: Range,
    params: &ConvParams,
) -> Result<Range, Error> {
    Ok(pair(ffi::conv_util_output_range_for_kernel_range(
        dim,
        range(output_range),
        range(kernel_range),
        params,
    )?))
}

/// Output range that reads the input elements in `input_range`.
pub fn get_output_range_for_input_range(
    dim: u32,
    output_range: Range,
    input_range: Range,
    params: &ConvParams,
) -> Result<Range, Error> {
    Ok(pair(ffi::conv_util_output_range_for_input_range(
        dim,
        range(output_range),
        range(input_range),
        params,
    )?))
}

/// Input range read through kernel tap `kernel_index` by `output_range`.
pub fn get_input_range_for_kernel_index(
    dim: u32,
    output_range: Range,
    kernel_index: u32,
    params: &ConvParams,
) -> Result<Range, Error> {
    Ok(pair(ffi::conv_util_input_range_for_kernel_index(
        dim,
        range(output_range),
        kernel_index,
        params,
    )?))
}

/// Kernel range that reads `input_index` for `output_range`.
pub fn get_kernel_range_for_input_index(
    dim: u32,
    output_range: Range,
    input_index: u32,
    params: &ConvParams,
) -> Result<Range, Error> {
    Ok(pair(ffi::conv_util_kernel_range_for_input_index(
        dim,
        range(output_range),
        input_index,
        params,
    )?))
}

/// Input range read through the kernel taps in `kernel_range` by `output_range`.
pub fn get_input_range_for_kernel_range(
    dim: u32,
    output_range: Range,
    kernel_range: Range,
    params: &ConvParams,
) -> Result<Range, Error> {
    Ok(pair(ffi::conv_util_input_range_for_kernel_range(
        dim,
        range(output_range),
        range(kernel_range),
        params,
    )?))
}

/// Kernel range that reads the inputs in `input_range` for `output_range`.
pub fn get_kernel_range_for_input_range(
    dim: u32,
    output_range: Range,
    input_range: Range,
    params: &ConvParams,
) -> Result<Range, Error> {
    Ok(pair(ffi::conv_util_kernel_range_for_input_range(
        dim,
        range(output_range),
        range(input_range),
        params,
    )?))
}

/// Input range read by one output index through the kernel taps in `kernel_range`.
pub fn get_input_range_at_output_kernel_range(
    dim: u32,
    output_index: u32,
    kernel_range: Range,
    params: &ConvParams,
) -> Result<Range, Error> {
    Ok(pair(ffi::conv_util_input_range_at_output_kernel_range(
        dim,
        output_index,
        range(kernel_range),
        params,
    )?))
}

/// Input range read by one output index through all kernel taps.
pub fn get_input_range_at_output_index(
    dim: u32,
    output_index: u32,
    params: &ConvParams,
) -> Result<Range, Error> {
    Ok(pair(ffi::conv_util_input_range_at_output_index(
        dim,
        output_index,
        params,
    )?))
}

/// Input range read by `output_range` through all kernel taps.
pub fn get_input_range_for_output_range(
    dim: u32,
    output_range: Range,
    params: &ConvParams,
) -> Result<Range, Error> {
    Ok(pair(ffi::conv_util_input_range_for_output_range(
        dim,
        range(output_range),
        params,
    )?))
}

/// Parameters of the gradient (transposed) convolution.
pub fn get_gradient_params(params: &ConvParams) -> Result<ConvParams, Error> {
    Ok(ffi::conv_util_gradient_params(params)?)
}

/// Parameters of the weight-update convolution.
pub fn get_weight_update_params(params: &ConvParams) -> Result<ConvParams, Error> {
    Ok(ffi::conv_util_weight_update_params(params)?)
}
