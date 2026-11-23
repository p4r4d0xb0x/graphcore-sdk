use std::rc::Rc;
use std::cmp::Ordering;
use poplar_sys::{bridge::popops::ops::ffi, UniquePtr};
use crate::{element::Element, error::Error, graph::{Graph, GraphCell, Tensor}, program::Sequence};

/// Opaque plan produced by PopOps embedding slice planning.
pub struct SlicePlan { pub(crate) raw: UniquePtr<ffi::SlicePlan>, pub(crate) graph: GraphCell }

impl SlicePlan {
    pub fn empty(graph: &Graph) -> Result<Self, Error> {
        Ok(Self { raw: ffi::slice_plan_new()?, graph: graph.cell.clone() })
    }
    pub fn try_clone(&self) -> Result<Self, Error> {
        Ok(Self { raw: ffi::slice_plan_clone(self.raw.as_ref().ok_or_else(Error::foreign_graph)?)?, graph: self.graph.clone() })
    }
    pub fn to_cpp_string(&self) -> Result<String, Error> {
        Ok(ffi::slice_plan_to_string(self.raw.as_ref().ok_or_else(Error::foreign_graph)?)?)
    }
    pub fn profile_value(&self) -> Result<crate::poputil::ProfileValue, Error> {
        Ok(crate::poputil::ProfileValue { raw: ffi::slice_plan_profile_value(self.raw.as_ref().ok_or_else(Error::foreign_graph)?)? })
    }
    pub fn move_construct(mut self) -> Result<Self, Error> {
        let raw = ffi::slice_plan_move(self.raw.pin_mut())?;
        Ok(Self { raw, graph: self.graph.clone() })
    }
    pub fn copy_assign_from(&mut self, other: &Self) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.graph, &other.graph) { return Err(Error::foreign_graph()); }
        Ok(ffi::slice_plan_copy_assign(self.raw.pin_mut(), other.raw.as_ref().ok_or_else(Error::foreign_graph)?)?)
    }
    pub fn move_assign_from(&mut self, other: &mut Self) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.graph, &other.graph) { return Err(Error::foreign_graph()); }
        Ok(ffi::slice_plan_move_assign(self.raw.pin_mut(), other.raw.pin_mut())?)
    }
}

impl PartialEq for SlicePlan {
    fn eq(&self, other: &Self) -> bool {
        match (self.raw.as_ref(), other.raw.as_ref()) { (Some(a), Some(b)) => ffi::slice_plan_equal(a,b), _ => false }
    }
}
impl Eq for SlicePlan {}
impl PartialOrd for SlicePlan {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match (self.raw.as_ref(), other.raw.as_ref()) {
            (Some(a), Some(b)) if ffi::slice_plan_equal(a,b) => Some(Ordering::Equal),
            (Some(a), Some(b)) if ffi::slice_plan_less(a,b) => Some(Ordering::Less),
            (Some(a), Some(b)) if ffi::slice_plan_less(b,a) => Some(Ordering::Greater),
            _ => None,
        }
    }
}
impl std::fmt::Display for SlicePlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_cpp_string().map_err(|_| std::fmt::Error)?)
    }
}

pub fn embedding_plan<T: Element>(graph: &Graph, num_slices: usize, slice_size: usize, shape: &[usize]) -> Result<SlicePlan, Error> {
    let raw = ffi::embedding_plan(&graph.cell.borrow(), T::CODE, num_slices, slice_size, shape)?;
    Ok(SlicePlan { raw, graph: graph.cell.clone() })
}

pub fn multi_slice(graph: &Graph, t: &Tensor, indices: &Tensor, dims: &[usize], sizes: &[usize], seq: &mut Sequence, plan: &SlicePlan) -> Result<Tensor, Error> {
    check(graph, &[&t.graph, &indices.graph, &plan.graph], &seq.graph)?;
    let raw = ffi::multi_slice(graph.cell.borrow_mut().pin_mut(), &t.raw, &indices.raw, dims, sizes, seq.raw.pin_mut(), plan.raw.as_ref().ok_or_else(Error::foreign_graph)?)?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn multi_update(graph: &Graph, t: &Tensor, updates: &Tensor, indices: &Tensor, dims: &[usize], sizes: &[usize], seq: &mut Sequence, plan: &SlicePlan) -> Result<(), Error> {
    check(graph, &[&t.graph, &updates.graph, &indices.graph, &plan.graph], &seq.graph)?;
    Ok(ffi::multi_update(graph.cell.borrow_mut().pin_mut(), &t.raw, &updates.raw, &indices.raw, dims, sizes, seq.raw.pin_mut(), plan.raw.as_ref().ok_or_else(Error::foreign_graph)?)?)
}

fn check(graph: &Graph, owners: &[&GraphCell], sequence: &GraphCell) -> Result<(), Error> {
    if owners.iter().all(|owner| Rc::ptr_eq(&graph.cell, owner)) && Rc::ptr_eq(&graph.cell, sequence) { Ok(()) } else { Err(Error::foreign_graph()) }
}

/// Adds constant f32 padding to each tensor dimension; padded values map to tile zero.
pub fn pad_f32(graph: &Graph, t: &Tensor, lower: &[isize], upper: &[isize], value: f32) -> Result<Tensor, Error> {
    if !Rc::ptr_eq(&graph.cell, &t.graph) { return Err(Error::foreign_graph()); }
    let raw = ffi::pad_f32(graph.cell.borrow_mut().pin_mut(), &t.raw, lower, upper, value)?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// Sorts a tensor along one dimension in ascending order.
pub fn sort(graph: &Graph, t: &Tensor, dimension: u32, seq: &mut Sequence) -> Result<Tensor, Error> {
    check(graph, &[&t.graph], &seq.graph)?;
    let raw = ffi::sort(graph.cell.borrow_mut().pin_mut(), &t.raw, dimension, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}
pub fn gather(graph: &Graph, data: &Tensor, indices: &Tensor, axis: u32, seq: &mut Sequence, max_lookback: usize) -> Result<Tensor, Error> { if !Rc::ptr_eq(&graph.cell, &data.graph) || !Rc::ptr_eq(&graph.cell, &indices.graph) || !Rc::ptr_eq(&graph.cell, &seq.graph) { return Err(Error::foreign_graph()); } let raw=ffi::gather(graph.cell.borrow_mut().pin_mut(), &data.raw, &indices.raw, axis, seq.raw.pin_mut(), max_lookback)?; Ok(Tensor { graph: graph.cell.clone(), raw }) }
pub fn sort_in_place(graph: &Graph, t: &Tensor, dimension: u32, seq: &mut Sequence) -> Result<(), Error> { if !Rc::ptr_eq(&graph.cell, &t.graph) || !Rc::ptr_eq(&graph.cell, &seq.graph) { return Err(Error::foreign_graph()); } Ok(ffi::sort_in_place(graph.cell.borrow_mut().pin_mut(), &t.raw, dimension, seq.raw.pin_mut())?) }
pub fn sort_key_value(graph: &Graph, keys: &Tensor, values: &Tensor, dimension: u32, seq: &mut Sequence) -> Result<Tensor, Error> { if !Rc::ptr_eq(&graph.cell, &keys.graph) || !Rc::ptr_eq(&graph.cell, &values.graph) || !Rc::ptr_eq(&graph.cell, &seq.graph) { return Err(Error::foreign_graph()); } let raw=ffi::sort_key_value(graph.cell.borrow_mut().pin_mut(), &keys.raw, &values.raw, dimension, seq.raw.pin_mut())?; Ok(Tensor { graph: graph.cell.clone(), raw }) }
pub fn sort_key_value_in_place(graph: &Graph, keys: &Tensor, values: &Tensor, dimension: u32, seq: &mut Sequence) -> Result<(), Error> { if !Rc::ptr_eq(&graph.cell, &keys.graph) || !Rc::ptr_eq(&graph.cell, &values.graph) || !Rc::ptr_eq(&graph.cell, &seq.graph) { return Err(Error::foreign_graph()); } Ok(ffi::sort_key_value_in_place(graph.cell.borrow_mut().pin_mut(), &keys.raw, &values.raw, dimension, seq.raw.pin_mut())?) }
