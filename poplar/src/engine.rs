//! Graph compilation and execution.
//!
//! [`Engine::compile`](crate::Engine::compile) compiles a [`Graph`] with its control
//! program, [`Engine::load`](crate::Engine::load) loads it onto an attached [`Device`],
//! and [`Engine::run`](crate::Engine::run) executes it. Host reads/writes and stream connections use
//! the handles registered on the graph before compilation.

use std::sync::Arc;

use poplar_sys::{ffi, CallbackError, UniquePtr};

use crate::device::{Device, DeviceInner};
use crate::element::Element;
use crate::error::Error;
use crate::graph::Graph;
use crate::program::Sequence;

/// Compiled Poplar engine. Holds a device clone once loaded.
pub struct Engine {
    pub(crate) raw: UniquePtr<ffi::Engine>,
    pub(crate) device: Option<Arc<DeviceInner>>,
    pub(crate) callback_errors: Vec<CallbackError>,
}

impl Engine {
    /// Compiles `program` for `graph`. Compilation runs on the IPU toolchain; call only under IPU SAFETY.
    pub fn compile(graph: &Graph, program: &Sequence) -> Result<Self, Error> {
        if !std::rc::Rc::ptr_eq(&graph.cell, &program.graph) {
            return Err(Error::foreign_graph());
        }
        let graph_ref = graph.cell.borrow();
        Ok(Self {
            raw: ffi::engine_compile(&graph_ref, &program.raw)?,
            device: None,
            callback_errors: Vec::new(),
        })
    }

    pub fn load(&mut self, device: &Device) -> Result<(), Error> {
        ffi::engine_load(self.raw.pin_mut(), &device.inner.raw)?;
        self.device = Some(device.inner.clone());
        Ok(())
    }

    /// Runs `program`. A stream callback that panicked during the run is returned as an error.
    pub fn run(&mut self, program: u32) -> Result<(), Error> {
        ffi::engine_run(self.raw.pin_mut(), program)?;
        self.take_callback_error()
    }

    pub fn write_f32(&mut self, handle: &str, data: &[f32]) -> Result<(), Error> {
        Ok(ffi::engine_write_f32(self.raw.pin_mut(), handle, data)?)
    }

    pub fn read_f32(&mut self, handle: &str, data: &mut [f32]) -> Result<(), Error> {
        Ok(ffi::engine_read_f32(self.raw.pin_mut(), handle, data)?)
    }

    /// Binds host memory to a FIFO stream. Call before `load`.
    pub fn connect_stream_f32(&mut self, handle: &str, data: &mut [f32]) -> Result<(), Error> {
        Ok(ffi::engine_connect_stream_f32(self.raw.pin_mut(), handle, data)?)
    }

    /// Writes `data` to the tensor registered under `handle` (see `Graph::create_host_write`).
    pub fn write<T: Element>(&mut self, handle: &str, data: &[T]) -> Result<(), Error> {
        let bytes = T::encode(data);
        Ok(ffi::engine_write_bytes(self.raw.pin_mut(), handle, &bytes)?)
    }

    /// Reads the tensor registered under `handle` into `out`.
    pub fn read<T: Element>(&mut self, handle: &str, out: &mut [T]) -> Result<(), Error> {
        let mut bytes = vec![0u8; out.len() * T::SIZE];
        ffi::engine_read_bytes(self.raw.pin_mut(), handle, &mut bytes)?;
        T::decode(&bytes, out);
        Ok(())
    }

    /// Binds a raw host byte buffer to a FIFO stream. The buffer must stay alive and unmoved
    /// until `run` returns. Use `Element::encode` / `Element::decode` for typed data.
    pub fn connect_stream_bytes(&mut self, handle: &str, buffer: &mut [u8]) -> Result<(), Error> {
        Ok(ffi::engine_connect_stream_bytes(self.raw.pin_mut(), handle, buffer)?)
    }

    /// Connects a host-to-device stream to a Rust closure. The closure fills `nbytes` per transfer.
    /// A panic inside the closure is reported by the next `run` as `ErrorKind::CallbackFailed`.
    pub fn connect_stream_callback<F>(&mut self, handle: &str, nbytes: usize, fill: F) -> Result<(), Error>
    where
        F: FnMut(&mut [u8]) + Send + 'static,
    {
        let error = poplar_sys::new_callback_error();
        // Ownership of the leaked state moves to C++ with this call (freed by its destructor).
        let state = poplar_sys::leak_callback(Box::new(fill), error.clone());
        ffi::engine_connect_stream_callback(self.raw.pin_mut(), handle, nbytes, state)?;
        self.callback_errors.push(error);
        Ok(())
    }

    fn take_callback_error(&self) -> Result<(), Error> {
        for slot in &self.callback_errors {
            let guard = slot
                .lock()
                .map_err(|_| Error::callback_failed("stream callback state poisoned".to_owned()))?;
            if let Some(message) = guard.as_ref() {
                return Err(Error::callback_failed(message.clone()));
            }
        }
        Ok(())
    }
}
