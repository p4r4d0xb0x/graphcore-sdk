use std::rc::Rc;
use poplar_sys::{bridge::popops::ops::ffi, UniquePtr};
use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, Tensor};
use crate::program::Sequence;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaddingType { Edge = 0, Reflect = 1 }

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaddingMappingMethod { None = 0, Zero = 1, Edge = 2 }

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortOrder { None = 0, Ascending = 1, Descending = 2 }

impl SortOrder {
    pub fn to_cpp_string(self) -> Result<String, Error> {
        Ok(ffi::sort_order_to_string(self as u8)?)
    }
}

fn check(graph: &Graph, tensors: &[&Tensor], seq: &Sequence) -> Result<(), Error> {
    if tensors.iter().any(|t| !Rc::ptr_eq(&graph.cell, &t.graph)) || !Rc::ptr_eq(&graph.cell, &seq.graph) {
        return Err(Error::foreign_graph());
    }
    Ok(())
}

fn output(graph: &Graph, raw: UniquePtr<ffi::Tensor>) -> Tensor {
    Tensor { graph: graph.cell.clone(), raw }
}

pub fn pad_i32(graph: &Graph, t: &Tensor, lower: &[isize], upper: &[isize], value: i32, mapping: PaddingMappingMethod) -> Result<Tensor, Error> {
    if !Rc::ptr_eq(&graph.cell, &t.graph) { return Err(Error::foreign_graph()); }
    Ok(output(graph, ffi::pad_i32(graph.cell.borrow_mut().pin_mut(), &t.raw, lower, upper, value, mapping as u8)?))
}
pub fn pad_tensor(graph: &Graph, t: &Tensor, lower: &[isize], upper: &[isize], value: &Tensor, mapping: PaddingMappingMethod) -> Result<Tensor, Error> {
    if !Rc::ptr_eq(&graph.cell, &t.graph) || !Rc::ptr_eq(&graph.cell, &value.graph) { return Err(Error::foreign_graph()); }
    Ok(output(graph, ffi::pad_tensor(graph.cell.borrow_mut().pin_mut(), &t.raw, lower, upper, &value.raw, mapping as u8)?))
}
pub fn pad_1d_f32(graph: &Graph, t: &Tensor, lower: isize, upper: isize, dim: u32, value: f32, mapping: PaddingMappingMethod) -> Result<Tensor, Error> {
    if !Rc::ptr_eq(&graph.cell, &t.graph) { return Err(Error::foreign_graph()); }
    Ok(output(graph, ffi::pad_1d_f32(graph.cell.borrow_mut().pin_mut(), &t.raw, lower, upper, dim, value, mapping as u8)?))
}
pub fn pad_1d_i32(graph: &Graph, t: &Tensor, lower: isize, upper: isize, dim: u32, value: i32, mapping: PaddingMappingMethod) -> Result<Tensor, Error> {
    if !Rc::ptr_eq(&graph.cell, &t.graph) { return Err(Error::foreign_graph()); }
    Ok(output(graph, ffi::pad_1d_i32(graph.cell.borrow_mut().pin_mut(), &t.raw, lower, upper, dim, value, mapping as u8)?))
}
pub fn pad_1d_tensor(graph: &Graph, t: &Tensor, lower: isize, upper: isize, dim: u32, value: &Tensor, mapping: PaddingMappingMethod) -> Result<Tensor, Error> {
    if !Rc::ptr_eq(&graph.cell, &t.graph) || !Rc::ptr_eq(&graph.cell, &value.graph) { return Err(Error::foreign_graph()); }
    Ok(output(graph, ffi::pad_1d_tensor(graph.cell.borrow_mut().pin_mut(), &t.raw, lower, upper, dim, &value.raw, mapping as u8)?))
}
pub fn pad_numpy(t: &Tensor, lower: &[isize], upper: &[isize], pad_type: PaddingType) -> Result<Tensor, Error> {
    let raw = ffi::pad_numpy(&t.raw, lower, upper, pad_type as u8)?;
    Ok(Tensor { graph: t.graph.clone(), raw })
}
pub fn pad_numpy_1d(t: &Tensor, lower: isize, upper: isize, dim: u32, pad_type: PaddingType) -> Result<Tensor, Error> {
    let raw = ffi::pad_numpy_1d(&t.raw, lower, upper, dim, pad_type as u8)?;
    Ok(Tensor { graph: t.graph.clone(), raw })
}

pub struct SingleReduceOp { raw: UniquePtr<ffi::SingleReduceOp>, graph: Rc<std::cell::RefCell<UniquePtr<ffi::Graph>>> }
impl SingleReduceOp {
    pub fn new(input: &Tensor, dims: &[usize], params: &super::ReduceParams, debug_name: &str) -> Result<Self, Error> {
        let raw = ffi::single_reduce_op_new(&input.raw, dims, params, 0, false, debug_name)?;
        Ok(Self { raw, graph: input.graph.clone() })
    }
    pub fn with_output_type<T: Element>(input: &Tensor, dims: &[usize], params: &super::ReduceParams, debug_name: &str) -> Result<Self, Error> {
        let raw = ffi::single_reduce_op_new(&input.raw, dims, params, T::CODE, true, debug_name)?;
        Ok(Self { raw, graph: input.graph.clone() })
    }
    pub(crate) fn raw(&self) -> &ffi::SingleReduceOp { self.raw.as_ref().expect("opaque SingleReduceOp") }
    pub(crate) fn graph(&self) -> &Rc<std::cell::RefCell<UniquePtr<ffi::Graph>>> { &self.graph }
}

impl super::GatherParams {
    pub fn default_params() -> Result<Self, Error> {
        Self::new(65_535)
    }
}

pub fn top_k(graph: &Graph, t: &Tensor, params: &super::TopKParams, seq: &mut Sequence) -> Result<Tensor, Error> {
    check(graph, &[t], seq)?;
    Ok(output(graph, ffi::top_k(graph.cell.borrow_mut().pin_mut(), &t.raw, params, seq.raw.pin_mut())?))
}
pub fn create_top_k_input<T: Element>(graph: &Graph, shape: &[usize], params: &super::TopKParams) -> Result<Tensor, Error> {
    Ok(output(graph, ffi::create_top_k_input(graph.cell.borrow_mut().pin_mut(), T::CODE, shape, params)?))
}
pub fn sequence_slice(graph: &Graph, input: &Tensor, output_tensor: &Tensor, n: &Tensor, input_offset: &Tensor, output_offset: &Tensor, zero_unused: bool, seq: &mut Sequence) -> Result<(), Error> {
    check(graph, &[input, output_tensor, n, input_offset, output_offset], seq)?;
    Ok(ffi::sequence_slice(graph.cell.borrow_mut().pin_mut(), &input.raw, &output_tensor.raw, &n.raw, &input_offset.raw, &output_offset.raw, zero_unused, seq.raw.pin_mut())?)
}
pub fn spline_basis(graph: &Graph, pseudo: &Tensor, kernel_size: &Tensor, is_open_spline: &Tensor, basis: &Tensor, weight_index: &Tensor, degree: u32, seq: &mut Sequence) -> Result<(), Error> {
    check(graph, &[pseudo, kernel_size, is_open_spline, basis, weight_index], seq)?;
    Ok(ffi::spline_basis(graph.cell.borrow_mut().pin_mut(), &pseudo.raw, &kernel_size.raw, &is_open_spline.raw, &basis.raw, &weight_index.raw, degree, seq.raw.pin_mut())?)
}
pub fn spline_weighting(graph: &Graph, input: &Tensor, weight: &Tensor, basis: &Tensor, weight_index: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check(graph, &[input, weight, basis, weight_index], seq)?;
    Ok(output(graph, ffi::spline_weighting(graph.cell.borrow_mut().pin_mut(), &input.raw, &weight.raw, &basis.raw, &weight_index.raw, seq.raw.pin_mut())?))
}
