use std::rc::Rc;
use poplar_sys::bridge::popops::ops::ffi;
use crate::{error::Error, graph::{ComputeSet, Graph, Tensor}};
pub fn zero_on_tile(graph: &Graph, t: &Tensor, tile: u32, set: &ComputeSet) -> Result<(), Error> {
    if !Rc::ptr_eq(&graph.cell, &t.graph) || !Rc::ptr_eq(&graph.cell, &set.graph) { return Err(Error::foreign_graph()); }
    Ok(ffi::zero_on_tile(graph.cell.borrow_mut().pin_mut(), &t.raw, tile, &set.raw)?)
}
