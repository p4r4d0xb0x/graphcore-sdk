//! MatMul operand layout helpers (`poplin/MatMul.hpp`): create*/preArrange* tensors,
//! transposeGroupedMatrix, plan reports, and option validation. Overloads with an explicit
//! input/output pair take `<I, O>`; overloads with one data type take `<T>`.

use poplar_sys::bridge::poplin::ffi;

use super::{check_owned, owned_tensor, PlanningCache};
use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, Tensor};
use crate::options::OptionFlags;
use crate::program::Sequence;

/// Typed (`<I, O>`) and single-type (`<T>`) create functions over one shared FFI pair.
macro_rules! create_pair {
    ($typed:ident, $data:ident, $ffi_typed:ident, $ffi_data:ident) => {
        pub fn $typed<I: Element, O: Element>(
            graph: &Graph,
            a_shape: &[usize],
            b_shape: &[usize],
            debug: &str,
            options: &OptionFlags,
            cache: Option<&mut PlanningCache>,
        ) -> Result<Tensor, Error> {
            let mut fresh_cache = None;
            let cache = super::call_cache(cache, &mut fresh_cache)?;
            let mut raw_graph = graph.cell.borrow_mut();
            let raw = ffi::$ffi_typed(
                raw_graph.pin_mut(),
                I::CODE,
                O::CODE,
                a_shape,
                b_shape,
                debug,
                options.raw(),
                cache.raw.pin_mut(),
            )?;
            Ok(owned_tensor(graph, raw))
        }

        pub fn $data<T: Element>(
            graph: &Graph,
            a_shape: &[usize],
            b_shape: &[usize],
            debug: &str,
            options: &OptionFlags,
            cache: Option<&mut PlanningCache>,
        ) -> Result<Tensor, Error> {
            let mut fresh_cache = None;
            let cache = super::call_cache(cache, &mut fresh_cache)?;
            let mut raw_graph = graph.cell.borrow_mut();
            let raw = ffi::$ffi_data(
                raw_graph.pin_mut(),
                T::CODE,
                a_shape,
                b_shape,
                debug,
                options.raw(),
                cache.raw.pin_mut(),
            )?;
            Ok(owned_tensor(graph, raw))
        }
    };
}

/// Typed-only create functions (the grouped overloads have no single-type form in Poplin).
macro_rules! create_typed {
    ($typed:ident, $ffi_typed:ident) => {
        pub fn $typed<I: Element, O: Element>(
            graph: &Graph,
            a_shape: &[usize],
            b_shape: &[usize],
            debug: &str,
            options: &OptionFlags,
            cache: Option<&mut PlanningCache>,
        ) -> Result<Tensor, Error> {
            let mut fresh_cache = None;
            let cache = super::call_cache(cache, &mut fresh_cache)?;
            let mut raw_graph = graph.cell.borrow_mut();
            let raw = ffi::$ffi_typed(
                raw_graph.pin_mut(),
                I::CODE,
                O::CODE,
                a_shape,
                b_shape,
                debug,
                options.raw(),
                cache.raw.pin_mut(),
            )?;
            Ok(owned_tensor(graph, raw))
        }
    };
}

create_pair!(
    create_mat_mul_input_lhs,
    create_mat_mul_input_lhs_data,
    create_mat_mul_input_lhs,
    create_mat_mul_input_lhs_data
);
create_pair!(
    create_mat_mul_input_rhs,
    create_mat_mul_input_rhs_data,
    create_mat_mul_input_rhs,
    create_mat_mul_input_rhs_data
);
create_pair!(
    create_mat_mul_output,
    create_mat_mul_output_data,
    create_mat_mul_output,
    create_mat_mul_output_data
);
create_typed!(create_mat_mul_grouped_input_lhs, create_mat_mul_grouped_input_lhs);
create_typed!(create_mat_mul_grouped_input_rhs, create_mat_mul_grouped_input_rhs);
create_typed!(create_mat_mul_grouped_output, create_mat_mul_grouped_output);

/// Pre-arranges `b` for a matmul with output element type `O`, appended to `seq`.
pub fn pre_arrange_mat_mul_input_rhs<O: Element>(
    graph: &Graph,
    a_shape: &[usize],
    b: &Tensor,
    seq: &mut Sequence,
    debug: &str,
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[b], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::pre_arrange_mat_mul_input_rhs(
        raw_graph.pin_mut(),
        a_shape,
        &b.raw,
        seq.raw.pin_mut(),
        O::CODE,
        debug,
        options.raw(),
        cache.raw.pin_mut(),
    )?;
    Ok(owned_tensor(graph, raw))
}

/// Pre-arranges `b` for a matmul whose output type follows `b`, appended to `seq`.
pub fn pre_arrange_mat_mul_input_rhs_default(
    graph: &Graph,
    a_shape: &[usize],
    b: &Tensor,
    seq: &mut Sequence,
    debug: &str,
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[b], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::pre_arrange_mat_mul_input_rhs_default(
        raw_graph.pin_mut(),
        a_shape,
        &b.raw,
        seq.raw.pin_mut(),
        debug,
        options.raw(),
        cache.raw.pin_mut(),
    )?;
    Ok(owned_tensor(graph, raw))
}

/// Grouped pre-arrangement of `b` with output element type `O`, appended to `seq`.
pub fn pre_arrange_mat_mul_grouped_input_rhs<O: Element>(
    graph: &Graph,
    a_shape: &[usize],
    b: &Tensor,
    seq: &mut Sequence,
    debug: &str,
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<Tensor, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    check_owned(graph, &[b], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::pre_arrange_mat_mul_grouped_input_rhs(
        raw_graph.pin_mut(),
        a_shape,
        &b.raw,
        seq.raw.pin_mut(),
        O::CODE,
        debug,
        options.raw(),
        cache.raw.pin_mut(),
    )?;
    Ok(owned_tensor(graph, raw))
}

/// Transposes the matrices of a grouped tensor; the result lives in the same graph as `a`.
pub fn transpose_grouped_matrix(a: &Tensor) -> Result<Tensor, Error> {
    Ok(Tensor {
        graph: a.graph.clone(),
        raw: ffi::transpose_grouped_matrix(&a.raw)?,
    })
}

/// Human-readable plan for a matmul with the given operand types and shapes.
pub fn mat_mul_report_plan<I: Element, O: Element>(
    graph: &Graph,
    a_shape: &[usize],
    b_shape: &[usize],
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<String, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    let raw_graph = graph.cell.borrow();
    Ok(ffi::matmul_report_plan(
        &raw_graph,
        I::CODE,
        O::CODE,
        a_shape,
        b_shape,
        options.raw(),
        cache.raw.pin_mut(),
    )?)
}

/// Human-readable plan for a grouped matmul with the given operand types and shapes.
pub fn mat_mul_grouped_report_plan<I: Element, O: Element>(
    graph: &Graph,
    a_shape: &[usize],
    b_shape: &[usize],
    options: &OptionFlags,
    cache: Option<&mut PlanningCache>,
) -> Result<String, Error> {
    let mut fresh_cache = None;
    let cache = super::call_cache(cache, &mut fresh_cache)?;
    let raw_graph = graph.cell.borrow();
    Ok(ffi::matmul_grouped_report_plan(
        &raw_graph,
        I::CODE,
        O::CODE,
        a_shape,
        b_shape,
        options.raw(),
        cache.raw.pin_mut(),
    )?)
}

/// Rejects matmul option names or values that Poplin does not accept.
pub fn matmul_validate_options(options: &OptionFlags) -> Result<(), Error> {
    Ok(ffi::matmul_validate_options(options.raw())?)
}
