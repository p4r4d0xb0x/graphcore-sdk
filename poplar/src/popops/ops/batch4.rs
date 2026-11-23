use std::rc::Rc;
use poplar_sys::{bridge::popops::ops::ffi, UniquePtr};
use crate::{element::Element, error::Error, graph::{Graph, Tensor}, options::OptionFlags, program::Sequence};
use super::GroupingInfo;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaledAddSpecialisation { Default = 0, XMinusAxPlusBy = 1 }

pub struct SlicePlanningParameters { raw: UniquePtr<ffi::SlicePlanningParameters>, graph: crate::graph::GraphCell }

impl SlicePlanningParameters {
    pub fn new<T: Element>(graph: &Graph, group_size: usize, entries: usize, output_size: usize, lookups: &[usize], options: &OptionFlags) -> Result<Self, Error> {
        let raw = ffi::slice_planning_params_new(&graph.cell.borrow(), T::CODE, group_size, entries, output_size, lookups, options.raw())?;
        Ok(Self { raw, graph: graph.cell.clone() })
    }
    pub fn ungrouped<T: Element>(graph: &Graph, entries: usize, output_size: usize, lookups: &[usize], options: &OptionFlags) -> Result<Self, Error> {
        let raw = ffi::slice_planning_params_ungrouped(&graph.cell.borrow(), T::CODE, entries, output_size, lookups, options.raw())?;
        Ok(Self { raw, graph: graph.cell.clone() })
    }
    pub(crate) fn raw(&self) -> &ffi::SlicePlanningParameters { self.raw.as_ref().expect("opaque slice planning parameters") }
}

pub struct CopyList { raw: UniquePtr<ffi::CopyList>, graph: Option<crate::graph::GraphCell> }
impl CopyList {
    pub fn new() -> Result<Self, Error> { Ok(Self { raw: ffi::copy_list_new()?, graph: None }) }
    pub fn len(&self) -> usize { ffi::copy_list_len(&self.raw) }
    pub fn append_to(&self, graph: &Graph, seq: &mut Sequence) -> Result<(), Error> {
        if !Rc::ptr_eq(&graph.cell, &seq.graph) || self.graph.as_ref().is_some_and(|g| !Rc::ptr_eq(g, &graph.cell)) { return Err(Error::foreign_graph()); }
        Ok(ffi::copy_list_append_to(&self.raw, seq.raw.pin_mut())?)
    }
}

pub fn regroup_tensor_with_copies(graph: &Graph, input: &Tensor, copies: &mut CopyList, cs: &crate::graph::ComputeSet, from: GroupingInfo, to: GroupingInfo) -> Result<Tensor, Error> {
    if !Rc::ptr_eq(&graph.cell, &input.graph) || !Rc::ptr_eq(&graph.cell, &cs.graph) { return Err(Error::foreign_graph()); }
    if copies.graph.as_ref().is_some_and(|g| !Rc::ptr_eq(g, &graph.cell)) { return Err(Error::foreign_graph()); }
    let raw = ffi::regroup_tensor_copies(graph.cell.borrow_mut().pin_mut(), &input.raw, copies.raw.pin_mut(), &cs.raw, from.group_size, from.stride, to.group_size, to.stride)?;
    copies.graph = Some(graph.cell.clone());
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn regroup_if_beneficial_with_copies(graph: &Graph, input: &Tensor, reference: &Tensor, copies: &mut CopyList, cs: crate::graph::ComputeSet) -> Result<Tensor, Error> {
    if !Rc::ptr_eq(&graph.cell, &input.graph) || !Rc::ptr_eq(&graph.cell, &reference.graph) || !Rc::ptr_eq(&graph.cell, &cs.graph) { return Err(Error::foreign_graph()); }
    if copies.graph.as_ref().is_some_and(|g| !Rc::ptr_eq(g, &graph.cell)) { return Err(Error::foreign_graph()); }
    let raw = ffi::regroup_if_beneficial_copies(graph.cell.borrow_mut().pin_mut(), &input.raw, &reference.raw, copies.raw.pin_mut(), &cs.raw)?;
    copies.graph = Some(graph.cell.clone());
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn add_for_loop_counter_vertex(graph: &Graph, input: &Tensor, output: &Tensor, initial: i32, increment: u32, seq: &mut Sequence) -> Result<Tensor, Error> {
    if !Rc::ptr_eq(&graph.cell, &input.graph) || !Rc::ptr_eq(&graph.cell, &output.graph) || !Rc::ptr_eq(&graph.cell, &seq.graph) { return Err(Error::foreign_graph()); }
    let raw = ffi::add_for_loop_counter_vertex(graph.cell.borrow_mut().pin_mut(), &input.raw, &output.raw, initial, increment, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn plan_multiple(params: &[&SlicePlanningParameters]) -> Result<Vec<super::SlicePlan>, Error> {
    let ptrs = params.iter().map(|p| p.raw() as *const _ as usize).collect::<Vec<_>>();
    let list = ffi::slice_planning_plan_multiple(&ptrs)?;
    let graph = params.first().map(|p| p.graph.clone()).ok_or_else(|| Error::invalid_input("plan_multiple requires at least one parameter"))?;
    if params.iter().any(|p| !Rc::ptr_eq(&graph, &p.graph)) { return Err(Error::foreign_graph()); }
    (0..ffi::slice_plan_list_len(&list)).map(|i| {
        Ok(super::SlicePlan { raw: ffi::slice_plan_list_get(&list, i)?, graph: graph.clone() })
    }).collect()
}

pub fn grouped_multi_update_mul(graph: &Graph, input: &Tensor, updates: &Tensor, indices: &Tensor, dims: &[usize], sizes: &[usize], seq: &mut Sequence, plan: &super::SlicePlan, options: &OptionFlags) -> Result<(), Error> {
    if !Rc::ptr_eq(&graph.cell, &input.graph) || !Rc::ptr_eq(&graph.cell, &updates.graph) || !Rc::ptr_eq(&graph.cell, &indices.graph) || !Rc::ptr_eq(&graph.cell, &seq.graph) || !Rc::ptr_eq(&graph.cell, &plan.graph) { return Err(Error::foreign_graph()); }
    Ok(ffi::grouped_multi_update_mul(graph.cell.borrow_mut().pin_mut(), &input.raw, &updates.raw, &indices.raw, dims, sizes, seq.raw.pin_mut(), plan.raw.as_ref().ok_or_else(Error::foreign_graph)?, options.raw())?)
}

pub fn get_slice_mapping(graph: &Graph, input: &Tensor, dims: &[usize], sizes: &[usize]) -> Result<crate::tile_mapping::TileMapping, Error> {
    if !Rc::ptr_eq(&graph.cell, &input.graph) { return Err(Error::foreign_graph()); }
    let mut mapping = crate::tile_mapping::TileMapping::new()?;
    ffi::get_slice_mapping(graph.cell.borrow_mut().pin_mut(), &input.raw, dims, sizes, mapping.raw.pin_mut())?;
    Ok(mapping)
}
