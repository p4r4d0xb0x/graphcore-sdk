//! Linspace and MeshGrid (`poplin/MeshGrid.hpp`).

use std::rc::Rc;

use poplar_sys::bridge::poplin::ffi;

use super::owned_tensor;
use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, Tensor};

/// Constant rank-1 tensor of `count` values from `left` to `right`. `T` must be `f32` or `Half`.
pub fn linspace<T: Element>(
    graph: &Graph,
    left: f32,
    right: f32,
    count: usize,
    debug: &str,
) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::linspace(raw_graph.pin_mut(), T::CODE, left, right, count, debug)?;
    Ok(owned_tensor(graph, raw))
}

/// Coordinate grids `(X, Y)` broadcast from two rank-1 inputs. Outputs are rank-2 views.
pub fn meshgrid2d(graph: &Graph, x: &Tensor, y: &Tensor) -> Result<(Tensor, Tensor), Error> {
    if !Rc::ptr_eq(&graph.cell, &x.graph) || !Rc::ptr_eq(&graph.cell, &y.graph) {
        return Err(Error::foreign_graph());
    }
    let mut out_x = owned_tensor(graph, ffi::tensor_empty()?);
    let mut out_y = owned_tensor(graph, ffi::tensor_empty()?);
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::meshgrid2d(
        raw_graph.pin_mut(),
        &x.raw,
        &y.raw,
        out_x.raw.pin_mut(),
        out_y.raw.pin_mut(),
    )?;
    Ok((out_x, out_y))
}
