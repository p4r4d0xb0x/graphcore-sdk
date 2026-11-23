use std::rc::Rc;
use poplar_sys::bridge::popops::ops::ffi;
use crate::{error::Error, graph::{Graph, Tensor}, program::Sequence};
fn check(graph: &Graph, operands: &[&Tensor], seq: &Sequence) -> Result<(), Error> {
    if operands.iter().all(|t| Rc::ptr_eq(&graph.cell, &t.graph)) && Rc::ptr_eq(&graph.cell, &seq.graph) { Ok(()) } else { Err(Error::foreign_graph()) }
}
pub fn scaled_add_to_value(graph: &Graph, a: &Tensor, b: &Tensor, scale: f32, seq: &mut Sequence) -> Result<(), Error> {
    check(graph, &[a,b], seq)?;
    Ok(ffi::scaled_add_to_value(graph.cell.borrow_mut().pin_mut(), &a.raw, &b.raw, scale, seq.raw.pin_mut())?)
}
pub fn scaled_subtract_from_value(graph: &Graph, a: &Tensor, b: &Tensor, scale: f32, seq: &mut Sequence) -> Result<(), Error> {
    check(graph, &[a,b], seq)?;
    Ok(ffi::scaled_subtract_from_value(graph.cell.borrow_mut().pin_mut(), &a.raw, &b.raw, scale, seq.raw.pin_mut())?)
}
pub fn scaled_add_to_tensor_scale(graph: &Graph, a: &Tensor, b: &Tensor, scale: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check(graph, &[a,b,scale], seq)?;
    Ok(ffi::scaled_add_to_tensor_scale(graph.cell.borrow_mut().pin_mut(), &a.raw, &b.raw, &scale.raw, seq.raw.pin_mut())?)
}
pub fn scaled_subtract_from_tensor_scale(graph: &Graph, a: &Tensor, b: &Tensor, scale: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check(graph, &[a,b,scale], seq)?;
    Ok(ffi::scaled_subtract_from_tensor_scale(graph.cell.borrow_mut().pin_mut(), &a.raw, &b.raw, &scale.raw, seq.raw.pin_mut())?)
}
pub fn scaled_add_to_two_tensor_scales(graph: &Graph, a: &Tensor, scale_a: &Tensor, b: &Tensor, scale_b: &Tensor, seq: &mut Sequence) -> Result<(), Error> { if ![a, scale_a, b, scale_b].iter().all(|t| Rc::ptr_eq(&graph.cell, &t.graph)) || !Rc::ptr_eq(&graph.cell, &seq.graph) { return Err(Error::foreign_graph()); } Ok(ffi::scaled_add_to_two_tensor_scales(graph.cell.borrow_mut().pin_mut(), &a.raw, &scale_a.raw, &b.raw, &scale_b.raw, seq.raw.pin_mut())?) }
pub fn scaled_subtract_from_two_tensor_scales(graph: &Graph, a: &Tensor, scale_a: &Tensor, b: &Tensor, scale_b: &Tensor, seq: &mut Sequence) -> Result<(), Error> { if ![a, scale_a, b, scale_b].iter().all(|t| Rc::ptr_eq(&graph.cell, &t.graph)) || !Rc::ptr_eq(&graph.cell, &seq.graph) { return Err(Error::foreign_graph()); } Ok(ffi::scaled_subtract_from_two_tensor_scales(graph.cell.borrow_mut().pin_mut(), &a.raw, &scale_a.raw, &b.raw, &scale_b.raw, seq.raw.pin_mut())?) }
pub fn scaled_subtract_from_two_float_scales(graph: &Graph, a: &Tensor, scale_a: f32, b: &Tensor, scale_b: f32, seq: &mut Sequence) -> Result<(), Error> { if !Rc::ptr_eq(&graph.cell, &a.graph) || !Rc::ptr_eq(&graph.cell, &b.graph) || !Rc::ptr_eq(&graph.cell, &seq.graph) { return Err(Error::foreign_graph()); } Ok(ffi::scaled_subtract_from_two_float_scales(graph.cell.borrow_mut().pin_mut(), &a.raw, scale_a, &b.raw, scale_b, seq.raw.pin_mut())?) }
