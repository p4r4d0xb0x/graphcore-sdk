//! Control programs. [`Sequence`] is the program passed to
//! [`Engine::compile`](crate::Engine::compile); further program kinds are in
//! [`core_types`](crate::core_types).

use std::rc::Rc;

use poplar_sys::{ffi, UniquePtr};

use crate::error::Error;
use crate::graph::{ComputeSet, DataStream, Graph, GraphCell, Tensor};

/// `poplar::program::Sequence` built against one graph.
pub struct Sequence {
    pub(crate) graph: GraphCell,
    pub(crate) raw: UniquePtr<ffi::Sequence>,
}

impl Sequence {
    pub fn new(graph: &Graph) -> Result<Self, Error> {
        Ok(Self {
            graph: graph.cell.clone(),
            raw: ffi::sequence_new()?,
        })
    }

    /// Appends a tensor-to-tensor copy.
    pub fn copy(&mut self, src: &Tensor, dst: &Tensor) -> Result<(), Error> {
        self.check_tensor(src)?;
        self.check_tensor(dst)?;
        Ok(ffi::sequence_add_copy(self.raw.pin_mut(), &src.raw, &dst.raw)?)
    }

    /// Appends execution of a compute set.
    pub fn execute(&mut self, set: &ComputeSet) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.graph, &set.graph) {
            return Err(Error::foreign_graph());
        }
        Ok(ffi::sequence_add_execute(self.raw.pin_mut(), &set.raw)?)
    }

    /// Appends a copy from a host-to-device stream into `dst`.
    pub fn copy_from_stream(&mut self, stream: &DataStream, dst: &Tensor) -> Result<(), Error> {
        self.check_tensor(dst)?;
        if !Rc::ptr_eq(&self.graph, &stream.graph) {
            return Err(Error::foreign_graph());
        }
        Ok(ffi::sequence_copy_from_stream(self.raw.pin_mut(), &stream.raw, &dst.raw)?)
    }

    /// Appends a copy from `src` into a device-to-host stream.
    pub fn copy_to_stream(&mut self, src: &Tensor, stream: &DataStream) -> Result<(), Error> {
        self.check_tensor(src)?;
        if !Rc::ptr_eq(&self.graph, &stream.graph) {
            return Err(Error::foreign_graph());
        }
        Ok(ffi::sequence_copy_to_stream(self.raw.pin_mut(), &src.raw, &stream.raw)?)
    }

    fn check_tensor(&self, tensor: &Tensor) -> Result<(), Error> {
        if Rc::ptr_eq(&self.graph, &tensor.graph) {
            Ok(())
        } else {
            Err(Error::foreign_graph())
        }
    }
}
