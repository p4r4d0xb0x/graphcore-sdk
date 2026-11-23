use std::rc::Rc;
use poplar_sys::bridge::popops::ops::ffi;
use crate::{element::Element, error::Error, graph::{Graph, Tensor}, program::Sequence};
fn check(graph: &Graph, a: &Tensor, b: &Tensor, seq: &Sequence) -> Result<(), Error> {
    if Rc::ptr_eq(&graph.cell, &a.graph) && Rc::ptr_eq(&graph.cell, &b.graph) && Rc::ptr_eq(&graph.cell, &seq.graph) { Ok(()) } else { Err(Error::foreign_graph()) }
}
pub fn cast_into<T: Element>(graph: &Graph, src: &Tensor, out: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check(graph, src, out, seq)?;
    let raw=ffi::cast_into(graph.cell.borrow_mut().pin_mut(), &src.raw, T::CODE, &out.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}
pub fn cast_with_output(graph: &Graph, src: &Tensor, out: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check(graph, src, out, seq)?;
    Ok(ffi::cast_with_output(graph.cell.borrow_mut().pin_mut(), &src.raw, &out.raw, seq.raw.pin_mut())?)
}
