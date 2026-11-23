use std::rc::Rc;
use poplar_sys::{bridge::popops::ops::ffi, UniquePtr};
use crate::{element::Element, error::Error, graph::{Graph, GraphCell, Tensor}, options::OptionFlags, program::Sequence, tile_mapping::TileMapping};

fn check(graph: &Graph, tensors: &[&Tensor], seq: Option<&Sequence>) -> Result<(), Error> {
    if tensors.iter().any(|t| !Rc::ptr_eq(&graph.cell, &t.graph))
        || seq.is_some_and(|s| !Rc::ptr_eq(&graph.cell, &s.graph))
    {
        return Err(Error::foreign_graph());
    }
    Ok(())
}

fn wrap(graph: &Graph, raw: UniquePtr<ffi::Tensor>) -> Tensor {
    Tensor { graph: graph.cell.clone(), raw }
}

pub struct CircBuf { raw: UniquePtr<ffi::CircBuf>, graph: GraphCell }

impl CircBuf {
    pub fn new<T: Element>(graph: &Graph, size: u32, shape: &[usize]) -> Result<Self, Error> {
        let raw = ffi::circ_buf_new(graph.cell.borrow_mut().pin_mut(), T::CODE, size, shape)?;
        Ok(Self { raw, graph: graph.cell.clone() })
    }
    pub fn prev(&mut self, index: u32, seq: &mut Sequence) -> Result<Tensor, Error> {
        if !Rc::ptr_eq(&self.graph, &seq.graph) { return Err(Error::foreign_graph()); }
        let raw = ffi::circ_buf_prev(self.raw.pin_mut(), index, seq.raw.pin_mut())?;
        Ok(Tensor { graph: self.graph.clone(), raw })
    }
    pub fn add(&mut self, tensor: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.graph, &tensor.graph) || !Rc::ptr_eq(&self.graph, &seq.graph) { return Err(Error::foreign_graph()); }
        Ok(ffi::circ_buf_add(self.raw.pin_mut(), &tensor.raw, seq.raw.pin_mut())?)
    }
    pub fn index(&self) -> Result<Tensor, Error> {
        let raw = ffi::circ_buf_index(&self.raw)?;
        Ok(Tensor { graph: self.graph.clone(), raw })
    }
    pub fn size(&self) -> u32 { ffi::circ_buf_size(&self.raw) }
    pub fn tile_mapping(&mut self) -> Result<TileMapping, Error> {
        let mut mapping = TileMapping::new()?;
        ffi::circ_buf_tile_mapping(self.raw.pin_mut(), mapping.raw.pin_mut())?;
        Ok(mapping)
    }
}

pub fn embedding_plan_full<T: Element>(graph: &Graph, group_size: usize, entries: usize, output_size: usize, lookups: &[usize], options: &OptionFlags) -> Result<super::SlicePlan, Error> {
    let raw = ffi::embedding_plan_full(&graph.cell.borrow(), T::CODE, group_size, entries, output_size, lookups, options.raw())?;
    Ok(super::SlicePlan { raw, graph: graph.cell.clone() })
}

pub fn create_sliceable_tensor<T: Element>(graph: &Graph, shape: &[usize], dims: &[usize], sizes: &[usize], min_grain_size: usize) -> Result<Tensor, Error> {
    Ok(wrap(graph, ffi::create_sliceable_tensor(graph.cell.borrow_mut().pin_mut(), T::CODE, shape, dims, sizes, min_grain_size)?))
}
pub fn create_sliceable_tensor_with_plan<T: Element>(graph: &Graph, shape: &[usize], dims: &[usize], sizes: &[usize], plan: &super::SlicePlan, options: &OptionFlags) -> Result<Tensor, Error> {
    if !Rc::ptr_eq(&graph.cell, &plan.graph) { return Err(Error::foreign_graph()); }
    Ok(wrap(graph, ffi::create_sliceable_tensor_with_plan(graph.cell.borrow_mut().pin_mut(), T::CODE, shape, dims, sizes, plan.raw.as_ref().ok_or_else(Error::foreign_graph)?, options.raw())?))
}
pub fn create_grouped_sliceable_tensor<T: Element>(graph: &Graph, group_size: usize, shape: &[usize], dims: &[usize], sizes: &[usize], plan: &super::SlicePlan, options: &OptionFlags) -> Result<Tensor, Error> {
    if !Rc::ptr_eq(&graph.cell, &plan.graph) { return Err(Error::foreign_graph()); }
    Ok(wrap(graph, ffi::create_grouped_sliceable_tensor(graph.cell.borrow_mut().pin_mut(), T::CODE, group_size, shape, dims, sizes, plan.raw.as_ref().ok_or_else(Error::foreign_graph)?, options.raw())?))
}
pub fn create_grouped_slice_tensor<T: Element>(graph: &Graph, group_size: usize, shape: &[usize], dims: &[usize], sizes: &[usize], slice_dim: usize, plan: &super::SlicePlan, options: &OptionFlags) -> Result<Tensor, Error> {
    if !Rc::ptr_eq(&graph.cell, &plan.graph) { return Err(Error::foreign_graph()); }
    Ok(wrap(graph, ffi::create_grouped_slice_tensor(graph.cell.borrow_mut().pin_mut(), T::CODE, group_size, shape, dims, sizes, slice_dim, plan.raw.as_ref().ok_or_else(Error::foreign_graph)?, options.raw())?))
}
pub fn create_grouped_indices_tensor(graph: &Graph, group_size: usize, shape: &[usize], num_indices: usize, plan: &super::SlicePlan, options: &OptionFlags) -> Result<Tensor, Error> {
    if !Rc::ptr_eq(&graph.cell, &plan.graph) { return Err(Error::foreign_graph()); }
    Ok(wrap(graph, ffi::create_grouped_indices_tensor(graph.cell.borrow_mut().pin_mut(), group_size, shape, num_indices, plan.raw.as_ref().ok_or_else(Error::foreign_graph)?, options.raw())?))
}
pub fn grouped_multi_slice(graph: &Graph, input: &Tensor, indices: &Tensor, dims: &[usize], sizes: &[usize], seq: &mut Sequence, plan: &super::SlicePlan, options: &OptionFlags) -> Result<Tensor, Error> {
    check(graph, &[input, indices], Some(seq))?;
    if !Rc::ptr_eq(&graph.cell, &plan.graph) { return Err(Error::foreign_graph()); }
    Ok(wrap(graph, ffi::grouped_multi_slice(graph.cell.borrow_mut().pin_mut(), &input.raw, &indices.raw, dims, sizes, seq.raw.pin_mut(), plan.raw.as_ref().ok_or_else(Error::foreign_graph)?, options.raw())?))
}
pub fn multi_slice_array(graph: &Graph, input: &Tensor, indices: &[u32], dim: usize, seq: &mut Sequence, options: &OptionFlags) -> Result<Tensor, Error> {
    check(graph, &[input], Some(seq))?;
    Ok(wrap(graph, ffi::multi_slice_array(graph.cell.borrow_mut().pin_mut(), &input.raw, indices, dim, seq.raw.pin_mut(), options.raw())?))
}
pub fn grouped_multi_update(graph: &Graph, input: &Tensor, updates: &Tensor, indices: &Tensor, dims: &[usize], sizes: &[usize], seq: &mut Sequence, plan: &super::SlicePlan, options: &OptionFlags) -> Result<(), Error> {
    check(graph, &[input, updates, indices], Some(seq))?;
    if !Rc::ptr_eq(&graph.cell, &plan.graph) { return Err(Error::foreign_graph()); }
    Ok(ffi::grouped_multi_update(graph.cell.borrow_mut().pin_mut(), &input.raw, &updates.raw, &indices.raw, dims, sizes, seq.raw.pin_mut(), plan.raw.as_ref().ok_or_else(Error::foreign_graph)?, options.raw())?)
}
pub fn multi_update_add(graph: &Graph, input: &Tensor, updates: &Tensor, indices: &Tensor, scale: &Tensor, dims: &[usize], sizes: &[usize], seq: &mut Sequence, plan: &super::SlicePlan, options: &OptionFlags) -> Result<(), Error> {
    check(graph, &[input, updates, indices, scale], Some(seq))?;
    if !Rc::ptr_eq(&graph.cell, &plan.graph) { return Err(Error::foreign_graph()); }
    Ok(ffi::multi_update_add(graph.cell.borrow_mut().pin_mut(), &input.raw, &updates.raw, &indices.raw, &scale.raw, dims, sizes, seq.raw.pin_mut(), plan.raw.as_ref().ok_or_else(Error::foreign_graph)?, options.raw())?)
}
pub fn grouped_multi_update_add(graph: &Graph, input: &Tensor, updates: &Tensor, indices: &Tensor, scale: &Tensor, dims: &[usize], sizes: &[usize], seq: &mut Sequence, plan: &super::SlicePlan, options: &OptionFlags) -> Result<(), Error> {
    check(graph, &[input, updates, indices, scale], Some(seq))?;
    if !Rc::ptr_eq(&graph.cell, &plan.graph) { return Err(Error::foreign_graph()); }
    Ok(ffi::grouped_multi_update_add(graph.cell.borrow_mut().pin_mut(), &input.raw, &updates.raw, &indices.raw, &scale.raw, dims, sizes, seq.raw.pin_mut(), plan.raw.as_ref().ok_or_else(Error::foreign_graph)?, options.raw())?)
}
pub fn multi_update_add_array(graph: &Graph, input: &Tensor, updates: &Tensor, indices: &[u32], scale: &Tensor, dim: usize, seq: &mut Sequence, options: &OptionFlags) -> Result<(), Error> {
    check(graph, &[input, updates, scale], Some(seq))?;
    Ok(ffi::multi_update_add_array(graph.cell.borrow_mut().pin_mut(), &input.raw, &updates.raw, indices, &scale.raw, dim, seq.raw.pin_mut(), options.raw())?)
}
pub fn multi_update_max(graph: &Graph, input: &Tensor, updates: &Tensor, indices: &Tensor, dims: &[usize], sizes: &[usize], seq: &mut Sequence, plan: &super::SlicePlan, options: &OptionFlags) -> Result<(), Error> {
    check(graph, &[input, updates, indices], Some(seq))?;
    if !Rc::ptr_eq(&graph.cell, &plan.graph) { return Err(Error::foreign_graph()); }
    Ok(ffi::multi_update_max(graph.cell.borrow_mut().pin_mut(), &input.raw, &updates.raw, &indices.raw, dims, sizes, seq.raw.pin_mut(), plan.raw.as_ref().ok_or_else(Error::foreign_graph)?, options.raw())?)
}
pub fn grouped_multi_update_max(graph: &Graph, input: &Tensor, updates: &Tensor, indices: &Tensor, dims: &[usize], sizes: &[usize], seq: &mut Sequence, plan: &super::SlicePlan, options: &OptionFlags) -> Result<(), Error> {
    check(graph, &[input, updates, indices], Some(seq))?;
    if !Rc::ptr_eq(&graph.cell, &plan.graph) { return Err(Error::foreign_graph()); }
    Ok(ffi::grouped_multi_update_max(graph.cell.borrow_mut().pin_mut(), &input.raw, &updates.raw, &indices.raw, dims, sizes, seq.raw.pin_mut(), plan.raw.as_ref().ok_or_else(Error::foreign_graph)?, options.raw())?)
}
pub fn multi_update_mul(graph: &Graph, input: &Tensor, updates: &Tensor, indices: &Tensor, dims: &[usize], sizes: &[usize], seq: &mut Sequence, plan: &super::SlicePlan, options: &OptionFlags) -> Result<(), Error> {
    check(graph, &[input, updates, indices], Some(seq))?;
    if !Rc::ptr_eq(&graph.cell, &plan.graph) { return Err(Error::foreign_graph()); }
    Ok(ffi::multi_update_mul(graph.cell.borrow_mut().pin_mut(), &input.raw, &updates.raw, &indices.raw, dims, sizes, seq.raw.pin_mut(), plan.raw.as_ref().ok_or_else(Error::foreign_graph)?, options.raw())?)
}

#[derive(Clone, Copy, Debug)]
pub struct GroupingInfo { pub group_size: u32, pub stride: u32 }

pub fn can_use_fast_transpose<T: Element>(graph: &Graph, rows: u32, cols: u32, count: u32) -> bool {
    ffi::can_use_fast_transpose(&graph.cell.borrow(), T::CODE, rows, cols, count)
}
pub fn partial_transpose(graph: &Graph, input: &Tensor, cs: &crate::graph::ComputeSet) -> Result<Tensor, Error> {
    check(graph, &[input], None)?;
    Ok(wrap(graph, ffi::partial_transpose(graph.cell.borrow_mut().pin_mut(), &input.raw, &cs.raw)?))
}
pub fn minimum_regroup_grain_size<T: Element>() -> u32 { ffi::minimum_regroup_grain_size(T::CODE) }
pub fn regroup_tensor(graph: &Graph, input: &Tensor, seq: &mut Sequence, cs: &crate::graph::ComputeSet, from: GroupingInfo, to: GroupingInfo) -> Result<Tensor, Error> {
    check(graph, &[input], Some(seq))?;
    Ok(wrap(graph, ffi::regroup_tensor(graph.cell.borrow_mut().pin_mut(), &input.raw, seq.raw.pin_mut(), &cs.raw, from.group_size, from.stride, to.group_size, to.stride)?))
}
pub fn regroup_if_possible(graph: &Graph, input: &Tensor, seq: &mut Sequence, to: GroupingInfo) -> Result<Tensor, Error> {
    check(graph, &[input], Some(seq))?;
    Ok(wrap(graph, ffi::regroup_if_possible(graph.cell.borrow_mut().pin_mut(), &input.raw, seq.raw.pin_mut(), to.group_size, to.stride)?))
}
pub fn regroup_if_beneficial(graph: &Graph, input: &Tensor, reference: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check(graph, &[input, reference], Some(seq))?;
    Ok(wrap(graph, ffi::regroup_if_beneficial(graph.cell.borrow_mut().pin_mut(), &input.raw, &reference.raw, seq.raw.pin_mut())?))
}
pub fn regroup_if_beneficial_size(graph: &Graph, input: &Tensor, group_size: usize, seq: &mut Sequence) -> Result<Tensor, Error> {
    check(graph, &[input], Some(seq))?;
    Ok(wrap(graph, ffi::regroup_if_beneficial_size(graph.cell.borrow_mut().pin_mut(), &input.raw, group_size, seq.raw.pin_mut())?))
}
