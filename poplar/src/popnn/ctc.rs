use std::rc::Rc;
use poplar_sys::bridge::popnn::ctc_ffi::ffi;
use poplar_sys::UniquePtr;
use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, Tensor};
use crate::options::OptionFlags;
use crate::program::Sequence;

/// CTC execution plan shared by loss and beam-search operations.
pub struct CtcPlan { raw: UniquePtr<ffi::CtcPlan> }

/// Create a loss plan for the selected input and output element types.
pub fn loss_plan<I: Element, O: Element>(graph: &Graph,
                 batch: u32, max_time: u32, max_label_length: u32,
                 classes: u32, options: &OptionFlags) -> Result<CtcPlan, Error> {
    let raw_graph = graph.cell.borrow();
    Ok(CtcPlan { raw: ffi::ctc_loss_plan(&raw_graph, I::CODE, O::CODE,
        batch, max_time, max_label_length, classes, options.raw())? })
}

/// Create an inference plan for CTC beam search.
pub fn inference_plan<T: Element>(graph: &Graph, batch: u32,
                      max_time: u32, classes: u32, beam_width: u32,
                      options: &OptionFlags) -> Result<CtcPlan, Error> {
    let raw_graph = graph.cell.borrow();
    Ok(CtcPlan { raw: ffi::ctc_inference_plan(&raw_graph, T::CODE,
        batch, max_time, classes, beam_width, options.raw())? })
}

/// Create a plan-mapped CTC data input.
pub fn create_data_input<T: Element>(graph: &Graph, batch: usize,
                         time: usize, classes: usize,
                         plan: &CtcPlan) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::ctc_create_data(raw_graph.pin_mut(), T::CODE, batch, time, classes, &plan.raw)?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// Create a plan-mapped CTC labels input.
pub fn create_labels_input<T: Element>(graph: &Graph, batch: usize,
                           labels: usize, plan: &CtcPlan) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::ctc_create_labels(raw_graph.pin_mut(), T::CODE, batch, labels, &plan.raw)?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

fn check(graph: &Graph, tensors: &[&Tensor], seq: &Sequence) -> Result<(), Error> {
    if tensors.iter().all(|t| Rc::ptr_eq(&graph.cell, &t.graph))
        && Rc::ptr_eq(&graph.cell, &seq.graph) { Ok(()) } else { Err(Error::foreign_graph()) }
}

/// Compute CTC loss and optional gradient; inputs are logits or log probabilities.
pub fn loss<T: Element>(graph: &Graph, data: &Tensor, labels: &Tensor,
            data_lengths: &Tensor, label_lengths: &Tensor, seq: &mut Sequence,
            blank: u32, plan: &CtcPlan, logits: bool, gradient: bool,
            options: &OptionFlags) -> Result<(Tensor, Tensor), Error> {
    check(graph, &[data, labels, data_lengths, label_lengths], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::ctc_loss(raw_graph.pin_mut(), T::CODE, &data.raw, &labels.raw,
        &data_lengths.raw, &label_lengths.raw, seq.raw.pin_mut(), blank, &plan.raw,
        logits, gradient, options.raw())?;
    Ok((Tensor { graph: graph.cell.clone(), raw: ffi::tensor_pair_first(&raw) },
        Tensor { graph: graph.cell.clone(), raw: ffi::tensor_pair_second(&raw) }))
}


/// Decode the most likely CTC paths with beam search. The result contains scores, sequence lengths, and decoded labels.
pub fn decode(graph: &Graph, data: &Tensor, lengths: &Tensor, seq: &mut Sequence,
              blank: u32, beam_width: u32, top_paths: u32, plan: &CtcPlan,
              logits: bool, options: &OptionFlags) -> Result<(Tensor, Tensor, Tensor), Error> {
    check(graph, &[data, lengths], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::ctc_decode(raw_graph.pin_mut(), &data.raw, &lengths.raw,
        seq.raw.pin_mut(), blank, beam_width, top_paths, &plan.raw, logits, options.raw())?;
    Ok((Tensor { graph: graph.cell.clone(), raw: ffi::tensor_triple_first(&raw) },
        Tensor { graph: graph.cell.clone(), raw: ffi::tensor_triple_second(&raw) },
        Tensor { graph: graph.cell.clone(), raw: ffi::tensor_triple_third(&raw) }))
}

impl CtcPlan {
    /// Clones the opaque PopNN plan.
    pub fn try_clone(&self) -> Result<Self, Error> {
        Ok(Self { raw: ffi::ctc_plan_clone(&self.raw)? })
    }

    pub fn is_less_than(&self, other: &Self) -> bool {
        ffi::ctc_plan_less(&self.raw, &other.raw)
    }

    pub fn is_equal_to(&self, other: &Self) -> bool {
        ffi::ctc_plan_equal(&self.raw, &other.raw)
    }

    pub fn is_not_equal_to(&self, other: &Self) -> bool {
        ffi::ctc_plan_not_equal(&self.raw, &other.raw)
    }

    pub fn to_string(&self) -> Result<String, Error> {
        Ok(ffi::ctc_plan_to_string(&self.raw)?)
    }
}

impl CtcPlan {
    pub fn new() -> Result<Self, Error> {
        Ok(Self { raw: ffi::ctc_plan_new()? })
    }

    pub fn into_moved(self) -> Result<Self, Error> {
        Ok(Self { raw: ffi::ctc_plan_move(self.raw)? })
    }

    pub fn assign_from(&mut self, other: &Self) -> Result<(), Error> {
        Ok(ffi::ctc_plan_assign(self.raw.pin_mut(), &other.raw)?)
    }

    pub fn move_assign_from(&mut self, other: Self) -> Result<(), Error> {
        Ok(ffi::ctc_plan_move_assign(self.raw.pin_mut(), other.raw)?)
    }

    pub fn to_profile_value(&self) -> Result<crate::poputil::ProfileValue, Error> {
        Ok(crate::poputil::ProfileValue { raw: ffi::ctc_plan_profile_value(&self.raw)? })
    }
}
