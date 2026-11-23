//! Callback-taking PopOps APIs: `addTransposeVertices` (Rearrange.hpp:60), `countedLoop` /
//! `countedForLoop` (Loop.hpp:18-138) and the user-defined-update `scatter` (Scatter.hpp:64-105).
//! Closures run synchronously inside the Poplar call on the building thread. The root graph is
//! passed to Poplar by address with no Rust borrow held (callback invariant 1 in `crate::callback`).
use std::rc::Rc;

use poplar_sys::bridge::popops::ops::{self as sys, ffi};

use crate::callback::{root_address, GraphRef, SequenceRef};
use crate::element::Element;
use crate::error::Error;
use crate::graph::{ComputeSet, Graph, GraphCell, Tensor};
use crate::program::Sequence;
use crate::tensor_list::TensorList;
use crate::tile_mapping::TileMapping;

/// `getInOut` of `addTransposeVertices`: transposition index -> flattened (in, out) matrices.
pub type TransposeInOutFn = Box<dyn FnMut(usize) -> Result<(Tensor, Tensor), Error> + 'static>;

/// `popops::CountedLoopBodyType` (Loop.hpp:18): loop index tensor -> loop body program.
pub type CountedLoopBodyType = Box<dyn FnMut(&Tensor) -> Result<Sequence, Error> + 'static>;

/// `popops::UpdateComputationFunc` (Scatter.hpp:64): (graph, current operand value, update value,
/// program) -> combined value. The tensor arguments are views of the operand/update slices.
pub type UpdateComputationFunc = Box<dyn for<'g, 's> FnMut(
    &mut GraphRef<'g>, &Tensor, &Tensor, &mut SequenceRef<'s>,
) -> Result<Tensor, Error> + 'static>;

fn owned_by(root: &GraphCell, tensors: &[&Tensor]) -> Result<(), Error> {
    if tensors.iter().all(|t| Rc::ptr_eq(root, &t.graph)) { Ok(()) } else { Err(Error::foreign_graph()) }
}

fn callback_tensor(root: &GraphCell, address: usize) -> Result<Tensor, String> {
    let raw = ffi::popops_callback_tensor(address).map_err(|e| e.what().to_owned())?;
    Ok(Tensor { graph: root.clone(), raw })
}

/// `popops::rearrange::addTransposeVertices`: adds transpose vertices for each tile in `mapping`.
/// `T` is the element type of the matrices returned by `get_in_out`.
pub fn add_transpose_vertices<T: Element>(
    graph: &Graph, cs: &ComputeSet, rows: u32, cols: u32, mapping: &TileMapping,
    mut get_in_out: TransposeInOutFn, debug: &str,
) -> Result<(), Error> {
    if !Rc::ptr_eq(&graph.cell, &cs.graph) { return Err(Error::foreign_graph()); }
    let address = root_address(&graph.cell)?;
    let root = graph.cell.clone();
    let state = sys::leak_popops_transpose_state(Box::new(move |index| {
        let (input, output) = get_in_out(index).map_err(|e| e.to_string())?;
        owned_by(&root, &[&input, &output]).map_err(|e| e.to_string())?;
        let mut list = TensorList::new().map_err(|e| e.to_string())?;
        list.push(&input).map_err(|e| e.to_string())?;
        list.push(&output).map_err(|e| e.to_string())?;
        Ok(list.into_raw().into_raw() as usize)
    }));
    Ok(ffi::add_transpose_vertices(address, &cs.raw, T::CODE, rows, cols, &mapping.raw, state, debug)?)
}

fn loop_body(root: &GraphCell, mut body: CountedLoopBodyType) -> sys::PopopsLoopBodyCallback {
    let root = root.clone();
    Box::new(move |index_address| {
        let index = callback_tensor(&root, index_address)?;
        let program = body(&index).map_err(|e| e.to_string())?;
        if !Rc::ptr_eq(&root, &program.graph) { return Err(Error::foreign_graph().to_string()); }
        Ok(program.raw.into_raw() as usize)
    })
}

/// `popops::countedLoop(graph, begin, end, step, body)` (Loop.hpp:41).
pub fn counted_loop(graph: &Graph, begin: usize, end: usize, step: usize, body: CountedLoopBodyType, debug: &str) -> Result<Sequence, Error> {
    let address = root_address(&graph.cell)?;
    let state = sys::leak_popops_loop_body_state(loop_body(&graph.cell, body));
    let raw = ffi::counted_loop_range(address, begin, end, step, state, debug)?;
    Ok(Sequence { graph: graph.cell.clone(), raw })
}

/// `popops::countedLoop(graph, count, body)` (Loop.hpp:67).
pub fn counted_loop_simple(graph: &Graph, count: usize, body: CountedLoopBodyType, debug: &str) -> Result<Sequence, Error> {
    let address = root_address(&graph.cell)?;
    let state = sys::leak_popops_loop_body_state(loop_body(&graph.cell, body));
    let raw = ffi::counted_loop_count(address, count, state, debug)?;
    Ok(Sequence { graph: graph.cell.clone(), raw })
}

/// `popops::countedForLoop(graph, count, initialCount, countLimit, countStep, body)` (Loop.hpp:107).
pub fn counted_for_loop(
    graph: &Graph, count: &Tensor, initial_count: i32, count_limit: &Tensor, count_step: i32,
    body: &Sequence, debug: &str,
) -> Result<Sequence, Error> {
    owned_by(&graph.cell, &[count, count_limit])?;
    if !Rc::ptr_eq(&graph.cell, &body.graph) { return Err(Error::foreign_graph()); }
    let raw = ffi::counted_for_loop(graph.cell.borrow_mut().pin_mut(), &count.raw, initial_count, &count_limit.raw, count_step, &body.raw, debug)?;
    Ok(Sequence { graph: graph.cell.clone(), raw })
}

/// `popops::countedForLoop(graph, initialCount, countLimit, countStep, body)` (Loop.hpp:138).
pub fn counted_for_loop_scalar(
    graph: &Graph, initial_count: i32, count_limit: &Tensor, count_step: i32, body: &Sequence, debug: &str,
) -> Result<Sequence, Error> {
    owned_by(&graph.cell, &[count_limit])?;
    if !Rc::ptr_eq(&graph.cell, &body.graph) { return Err(Error::foreign_graph()); }
    let raw = ffi::counted_for_loop_scalar(graph.cell.borrow_mut().pin_mut(), initial_count, &count_limit.raw, count_step, &body.raw, debug)?;
    Ok(Sequence { graph: graph.cell.clone(), raw })
}

/// `popops::scatter` with a user-defined update computation (Scatter.hpp:105).
#[allow(clippy::too_many_arguments)]
pub fn scatter_with_update_computation(
    graph: &Graph, operand: &Tensor, indices: &Tensor, updates: &Tensor, index_vector_dim: usize,
    update_window_dims: &[u32], insert_window_dims: &[usize], scatter_dims_to_operand_dims: &[u32],
    mut update_computation: UpdateComputationFunc, seq: &mut Sequence, debug: &str,
) -> Result<(), Error> {
    owned_by(&graph.cell, &[operand, indices, updates])?;
    if !Rc::ptr_eq(&graph.cell, &seq.graph) { return Err(Error::foreign_graph()); }
    let address = root_address(&graph.cell)?;
    let root = graph.cell.clone();
    let state = sys::leak_popops_scatter_update_state(Box::new(move |graph_address, current, update, sequence| {
        // SAFETY: Poplar invokes this synchronously with its callback arguments; the constructor checks root
        // identity, and the C++ adapter guarantees the Graph borrow expires on return.
        let mut graph = unsafe { GraphRef::from_root_address(graph_address, &root) }.map_err(|e| e.to_string())?;
        let current = callback_tensor(&root, current)?;
        let update = callback_tensor(&root, update)?;
        // SAFETY: C++ passes the active Sequence address for this synchronous invocation only.
        let mut sequence = unsafe { SequenceRef::from_address(sequence, &root) }.map_err(|e| e.to_string())?;
        let result = update_computation(&mut graph, &current, &update, &mut sequence).map_err(|e| e.to_string())?;
        owned_by(&root, &[&result]).map_err(|e| e.to_string())?;
        Ok(result.raw.into_raw() as usize)
    }));
    Ok(ffi::scatter_with_update_computation(address, &operand.raw, &indices.raw, &updates.raw, index_vector_dim,
        update_window_dims, insert_window_dims, scatter_dims_to_operand_dims, state, seq.raw.pin_mut(), debug)?)
}
