use std::rc::Rc;
use poplar_sys::bridge::popops::ops::ffi;
use crate::error::Error;
use crate::graph::{Graph, Tensor};
use crate::program::Sequence;

fn check(graph: &Graph, ts: &[&Tensor], seq: &Sequence) -> Result<(), Error> {
    if ts.iter().any(|t| !Rc::ptr_eq(&graph.cell, &t.graph)) || !Rc::ptr_eq(&graph.cell, &seq.graph) {
        return Err(Error::foreign_graph());
    }
    Ok(())
}

pub fn encode_one_hot(graph: &Graph, indices: &Tensor, encoded: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check(graph, &[indices, encoded], seq)?;
    Ok(ffi::encode_one_hot(graph.cell.borrow_mut().pin_mut(), &indices.raw, &encoded.raw, seq.raw.pin_mut())?)
}
pub fn encode_one_hot_with_values(graph: &Graph, indices: &Tensor, encoded: &Tensor, seq: &mut Sequence, on: &Tensor, off: &Tensor) -> Result<(), Error> {
    check(graph, &[indices, encoded, on, off], seq)?;
    Ok(ffi::encode_one_hot_with_values(graph.cell.borrow_mut().pin_mut(), &indices.raw, &encoded.raw, seq.raw.pin_mut(), &on.raw, &off.raw)?)
}
pub fn iota_u32(graph: &Graph, t: &Tensor, start: u32, seq: &mut Sequence) -> Result<(), Error> {
    check(graph, &[t], seq)?;
    Ok(ffi::iota_u32(graph.cell.borrow_mut().pin_mut(), &t.raw, start, seq.raw.pin_mut())?)
}
pub fn iota_i32(graph: &Graph, t: &Tensor, start: i32, seq: &mut Sequence) -> Result<(), Error> {
    check(graph, &[t], seq)?;
    Ok(ffi::iota_i32(graph.cell.borrow_mut().pin_mut(), &t.raw, start, seq.raw.pin_mut())?)
}
pub fn all_true(graph: &Graph, a: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check(graph, &[a], seq)?;
    let raw = ffi::all_true(graph.cell.borrow_mut().pin_mut(), &a.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}
pub fn has_nan(graph: &Graph, src: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check(graph, &[src], seq)?;
    let raw = ffi::has_nan(graph.cell.borrow_mut().pin_mut(), &src.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}
pub fn has_nan_or_inf(graph: &Graph, src: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check(graph, &[src], seq)?;
    let raw = ffi::has_nan_or_inf(graph.cell.borrow_mut().pin_mut(), &src.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}
pub fn select_scalar_from_rows(graph: &Graph, params: &Tensor, indices: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check(graph, &[params, indices], seq)?;
    let raw = ffi::select_scalar_from_rows(graph.cell.borrow_mut().pin_mut(), &params.raw, &indices.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}
pub fn update_scalar_in_rows(graph: &Graph, params: &Tensor, indices: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check(graph, &[params, indices], seq)?;
    Ok(ffi::update_scalar_in_rows(graph.cell.borrow_mut().pin_mut(), &params.raw, &indices.raw, seq.raw.pin_mut())?)
}

pub fn histogram(graph: &Graph, input: &Tensor, levels: &Tensor, absolute_of_input: bool, seq: &mut Sequence, options: &crate::options::OptionFlags) -> Result<Tensor, Error> {
    check(graph, &[input, levels], seq)?;
    let raw = ffi::histogram(graph.cell.borrow_mut().pin_mut(), &input.raw, &levels.raw, absolute_of_input, seq.raw.pin_mut(), &options.raw)?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn histogram_into(graph: &Graph, input: &Tensor, output: &Tensor, update_output: bool, levels: &Tensor, absolute_of_input: bool, seq: &mut Sequence, options: &crate::options::OptionFlags) -> Result<(), Error> {
    check(graph, &[input, output, levels], seq)?;
    Ok(ffi::histogram_into(graph.cell.borrow_mut().pin_mut(), &input.raw, &output.raw, update_output, &levels.raw, absolute_of_input, seq.raw.pin_mut(), &options.raw)?)
}

pub fn create_normalise_image_input<T: crate::element::Element>(graph: &Graph, shape: &[usize]) -> Result<Tensor, Error> {
    let raw = ffi::create_normalise_image_input(graph.cell.borrow_mut().pin_mut(), T::CODE, shape)?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn normalise_image(graph: &Graph, seq: &mut Sequence, input: &Tensor, in_scale: f32, offsets: &Tensor, scales: &Tensor) -> Result<Tensor, Error> {
    check(graph, &[input, offsets, scales], seq)?;
    let raw = ffi::normalise_image(graph.cell.borrow_mut().pin_mut(), seq.raw.pin_mut(), &input.raw, in_scale, &offsets.raw, &scales.raw)?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// Returns (indices, tensor), matching popops::IndicesAndTensor.
pub fn create_host_sliceable_tensor<T: crate::element::Element>(graph: &Graph, shape: &[usize], is_read: bool) -> Result<(Tensor, Tensor), Error> {
    let pair = ffi::create_host_sliceable_tensor(graph.cell.borrow_mut().pin_mut(), T::CODE, shape, is_read)?;
    Ok((
        Tensor { graph: graph.cell.clone(), raw: pair.first()? },
        Tensor { graph: graph.cell.clone(), raw: pair.second()? },
    ))
}

pub fn create_host_transferable_tensor<T: crate::element::Element>(graph: &Graph, shape: &[usize], is_read: bool) -> Result<Tensor, Error> {
    let raw = ffi::create_host_transferable_tensor(graph.cell.borrow_mut().pin_mut(), T::CODE, shape, is_read)?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}
