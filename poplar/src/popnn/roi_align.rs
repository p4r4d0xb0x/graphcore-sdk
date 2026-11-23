use std::rc::Rc;
use poplar_sys::bridge::popnn::ctc_ffi::ffi;
use poplar_sys::UniquePtr;
use crate::error::Error;
use crate::graph::{Graph, Tensor};
use crate::program::Sequence;

/// Parameters for experimental PopNN ROIAlign.
pub struct RoiAlignParams { raw: UniquePtr<ffi::RoiAlignParams> }

impl RoiAlignParams {
    pub fn new(sampling_ratio: usize, pooled_height: usize, pooled_width: usize,
               aligned: bool, spatial_scale: f32) -> Result<Self, Error> {
        Ok(Self { raw: ffi::roi_params_new(sampling_ratio, pooled_height,
            pooled_width, aligned, spatial_scale)? })
    }
}

fn check(graph: &Graph, tensors: &[&Tensor], seq: &Sequence) -> Result<(), Error> {
    if tensors.iter().all(|t| Rc::ptr_eq(&graph.cell, &t.graph))
        && Rc::ptr_eq(&graph.cell, &seq.graph) { Ok(()) } else { Err(Error::foreign_graph()) }
}

pub fn roi_align_fwd(graph: &Graph, seq: &mut Sequence, data: &mut Tensor,
                     rois: &mut Tensor, batch_indices: &mut Tensor,
                     params: &RoiAlignParams) -> Result<Tensor, Error> {
    check(graph, &[data, rois, batch_indices], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::roi_align_fwd(raw_graph.pin_mut(), seq.raw.pin_mut(),
        data.raw.pin_mut(), rois.raw.pin_mut(), batch_indices.raw.pin_mut(), &params.raw)?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

pub fn roi_align_input_gradient(graph: &Graph, seq: &mut Sequence,
                                data: &mut Tensor, rois: &mut Tensor,
                                batch_indices: &mut Tensor, output_gradient: &mut Tensor,
                                params: &RoiAlignParams) -> Result<Tensor, Error> {
    check(graph, &[data, rois, batch_indices, output_gradient], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::roi_align_grad(raw_graph.pin_mut(), seq.raw.pin_mut(),
        data.raw.pin_mut(), rois.raw.pin_mut(), batch_indices.raw.pin_mut(),
        output_gradient.raw.pin_mut(), &params.raw)?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}
