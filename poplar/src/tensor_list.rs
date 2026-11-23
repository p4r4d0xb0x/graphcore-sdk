//! [`TensorList`]: an ordered list of tensors for APIs that take
//! `std::vector<poplar::Tensor>`.

use std::rc::Rc;

use poplar_sys::{ffi, UniquePtr};

use crate::error::Error;
use crate::graph::{GraphCell, Tensor};

/// Ordered tensors for vertex fields that take an `ArrayRef<Tensor>`. All members share one graph.
pub struct TensorList {
    graph: Option<GraphCell>,
    pub(crate) raw: UniquePtr<ffi::TensorList>,
}

impl TensorList {
    pub(crate) fn from_raw(raw: UniquePtr<ffi::TensorList>, graph: Option<GraphCell>) -> Self { Self { graph, raw } }
    pub(crate) fn into_raw(self) -> UniquePtr<ffi::TensorList> { self.raw }

    pub fn new() -> Result<Self, Error> {
        Ok(Self {
            graph: None,
            raw: ffi::tensor_list_new()?,
        })
    }

    pub fn push(&mut self, tensor: &Tensor) -> Result<(), Error> {
        match &self.graph {
            Some(cell) if !Rc::ptr_eq(cell, &tensor.graph) => return Err(Error::foreign_graph()),
            Some(_) => {}
            None => self.graph = Some(tensor.graph.clone()),
        }
        Ok(ffi::tensor_list_push(self.raw.pin_mut(), &tensor.raw)?)
    }

    pub fn get(&self, index: usize) -> Result<Tensor, Error> { crate::poplin::norms::tensor_list_get(self, self.graph.clone(), index) }

    pub fn len(&self) -> Result<usize, Error> {
        Ok(ffi::tensor_list_len(&self.raw)?)
    }

    pub fn is_empty(&self) -> Result<bool, Error> {
        Ok(self.len()? == 0)
    }
}

impl TensorList {
    /// Concatenates the tensors along `dimension` (Poplar free function `concat`).
    pub fn concat(&self, dimension: u32) -> Result<Tensor, Error> {
        let graph = self
            .graph
            .clone()
            .ok_or_else(|| Error::invalid_input("concat of an empty TensorList"))?;
        Ok(Tensor {
            graph,
            raw: ffi::tensor_list_concat(&self.raw, dimension)?,
        })
    }
}
