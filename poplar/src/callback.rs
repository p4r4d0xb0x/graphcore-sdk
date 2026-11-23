//! Callback argument primitives used by PopLibs APIs that call back into Rust
//! (PopNN loop and gather bodies, PopLin reduce callbacks, `popops` counted loops).
//!
//! Rust closures run synchronously inside a Poplar call on the building thread. A borrowed handle is
//! valid only for the duration of its closure and never outlives the call.
//!
//! Ownership: the caller builds the callback with the root [`Graph`]; the closure gets a
//! `SequenceRef` that carries that graph identity, so tensor and compute-set checks apply exactly as for
//! owned objects.
use std::pin::Pin;
use std::rc::Rc;

use poplar_sys::ffi;

use crate::error::Error;
use crate::graph::{ComputeSet, DataStream, Graph, GraphCell, Tensor, Vertex};

/// Borrowed, non-owning view of a caller-owned `poplar::program::Sequence`. Valid only inside the callback.
pub struct SequenceRef<'a> {
    raw: &'a mut ffi::Sequence,
    graph: GraphCell,
}

impl<'a> SequenceRef<'a> {
    /// # Safety
    /// The caller must guarantee `address` is a live, exclusively borrowed `poplar::program::Sequence`
    /// for `'a`, and that no competing Rust borrow exists during the callback. The view must not escape
    /// the synchronous callback invocation.
    pub(crate) unsafe fn from_address(address: usize, graph: &GraphCell) -> Result<SequenceRef<'a>, Error> {
        if address == 0 { return Err(Error::invalid_input("sequence callback received a null sequence")); }
        // SAFETY: upheld by the caller contract above; this constructor only forms the synchronous borrowed view.
        let raw = unsafe { &mut *(address as *mut ffi::Sequence) };
        Ok(SequenceRef { raw, graph: graph.clone() })
    }
}

impl SequenceRef<'_> {

    fn pin(&mut self) -> Pin<&mut ffi::Sequence> {
        // SAFETY: the C++ Sequence is never moved through this handle; Pin only forbids moves.
        unsafe { Pin::new_unchecked(&mut *self.raw) }
    }

    fn check_tensor(&self, tensor: &Tensor) -> Result<(), Error> {
        if Rc::ptr_eq(&self.graph, &tensor.graph) {
            Ok(())
        } else {
            Err(Error::foreign_graph())
        }
    }

    pub fn copy(&mut self, src: &Tensor, dst: &Tensor) -> Result<(), Error> {
        self.check_tensor(src)?;
        self.check_tensor(dst)?;
        let pinned = self.pin();
        Ok(ffi::sequence_add_copy(pinned, &src.raw, &dst.raw)?)
    }

    pub fn execute(&mut self, set: &ComputeSet) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.graph, &set.graph) {
            return Err(Error::foreign_graph());
        }
        let pinned = self.pin();
        Ok(ffi::sequence_add_execute(pinned, &set.raw)?)
    }

    pub fn copy_from_stream(&mut self, stream: &DataStream, dst: &Tensor) -> Result<(), Error> {
        self.check_tensor(dst)?;
        if !Rc::ptr_eq(&self.graph, &stream.graph) {
            return Err(Error::foreign_graph());
        }
        let pinned = self.pin();
        Ok(ffi::sequence_copy_from_stream(pinned, &stream.raw, &dst.raw)?)
    }

    pub fn copy_to_stream(&mut self, src: &Tensor, stream: &DataStream) -> Result<(), Error> {
        self.check_tensor(src)?;
        if !Rc::ptr_eq(&self.graph, &stream.graph) {
            return Err(Error::foreign_graph());
        }
        let pinned = self.pin();
        Ok(ffi::sequence_copy_to_stream(pinned, &src.raw, &stream.raw)?)
    }
}

/// Creates the state C++ needs for a `Sequence`-appending callback (popnn/poplin adapters). `build` runs
/// with a borrowed `SequenceRef` bound to `graph`. Errors and panics become `Err` in the Poplar call.
pub fn sequence_appender<F>(graph: &Graph, mut build: F) -> usize
where
    F: FnMut(&mut SequenceRef<'_>) -> Result<(), Error> + 'static,
{
    let cell = graph.cell.clone();
    poplar_sys::leak_append_state(Box::new(move |address: usize| {
        if address == 0 {
            return Err("sequence appender received a null sequence".to_owned());
        }
        // SAFETY: C++ passes the address of the caller's Sequence for this call only. It is borrowed
        // exclusively here, and the view is dropped before the call returns.
        let raw = unsafe { &mut *(address as *mut ffi::Sequence) };
        let mut view = SequenceRef {
            raw,
            graph: cell.clone(),
        };
        build(&mut view).map_err(|e| e.message().to_owned())
    }))
}

// ---- Graph argument primitive (raw-address convention, approved by root).
//
// Invariants (must hold for every wrapper that calls a Poplar API which may invoke a graph callback):
// 1. The wrapper holds no RefCell borrow and no Rust `&mut` to the graph across the Poplar call. It passes the
//    graph by raw address (`root_address`) and releases any borrow first.
// 2. The callback receives a `GraphRef<'_>` that is valid only inside the closure and cannot escape it
//    (`!Send`, `!Sync`, higher-ranked lifetime).
// 3. Identity: the C++ argument must be the exact root `Graph` object that the callback was created from. The
//    public Poplar API has no handle identity (`getTopLevelGraph` returns a copy), so a virtual-graph argument is
//    rejected with an error instead of being accepted unverified.

use std::marker::PhantomData;

/// Non-owning view of the root graph during one callback. Tensors and compute sets created through it belong
/// to the root graph (same `GraphCell`), so the ForeignGraph checks apply.
pub struct GraphRef<'a> {
    raw: &'a mut ffi::Graph,
    root: GraphCell,
    // Makes the view `!Send` and `!Sync`.
    _not_thread_safe: PhantomData<*const ()>,
}

impl<'a> GraphRef<'a> {
    /// # Safety
    /// The caller guarantees an exclusive borrow of the root Graph for `'a`, no live RefCell borrow,
    /// and that the callback is synchronous, non-escaping, and receives only the exact root Graph
    /// object. Virtual/non-root graph objects must be rejected (`poplar/CORE_INTERFACES.md`, callback invariants 1–3).
    pub(crate) unsafe fn from_root_address(address: usize, root: &GraphCell) -> Result<GraphRef<'a>, Error> {
        if address != root_address(root)? {
            return Err(Error::invalid_input("callback graph is not the owning root graph object"));
        }
        // SAFETY: the caller contract guarantees a live exclusive root Graph borrow for `'a`.
        let raw = unsafe { &mut *(address as *mut ffi::Graph) };
        Ok(GraphRef { raw, root: root.clone(), _not_thread_safe: PhantomData })
    }
}

impl GraphRef<'_> {

    fn pin(&mut self) -> Pin<&mut ffi::Graph> {
        // SAFETY: the C++ Graph is never moved through this handle; Pin only forbids moves.
        unsafe { Pin::new_unchecked(&mut *self.raw) }
    }

    fn check(&self, tensor: &Tensor) -> Result<(), Error> {
        if Rc::ptr_eq(&self.root, &tensor.graph) {
            Ok(())
        } else {
            Err(Error::foreign_graph())
        }
    }

    pub fn add_variable_f32(&mut self, name: &str, shape: &[usize]) -> Result<Tensor, Error> {
        let raw = ffi::graph_add_variable(self.pin(), name, shape)?;
        Ok(Tensor {
            graph: self.root.clone(),
            raw,
        })
    }

    pub fn set_tile_mapping(&mut self, tensor: &Tensor, tile: u32) -> Result<(), Error> {
        self.check(tensor)?;
        Ok(ffi::graph_set_tile_mapping(self.pin(), &tensor.raw, tile)?)
    }

    pub fn add_compute_set(&mut self) -> Result<ComputeSet, Error> {
        Ok(ComputeSet {
            graph: self.root.clone(),
            raw: ffi::graph_add_compute_set(self.pin())?,
        })
    }

    pub fn add_vertex(&mut self, set: &ComputeSet, vertex_type: &str) -> Result<Vertex, Error> {
        if !Rc::ptr_eq(&self.root, &set.graph) {
            return Err(Error::foreign_graph());
        }
        Ok(Vertex {
            graph: self.root.clone(),
            raw: ffi::graph_add_vertex(self.pin(), &set.raw, vertex_type)?,
        })
    }

    pub fn connect(&mut self, vertex: &mut Vertex, field: &str, tensor: &Tensor) -> Result<(), Error> {
        self.check(tensor)?;
        if !Rc::ptr_eq(&self.root, &vertex.graph) {
            return Err(Error::foreign_graph());
        }
        Ok(ffi::graph_connect_vertex(
            self.pin(),
            vertex.raw.pin_mut(),
            field,
            &tensor.raw,
        )?)
    }
}

/// Raw address of the root `Graph` object behind `cell`. Takes a short borrow and returns no reference,
/// so the caller can pass the address to Poplar with no borrow held (invariant 1).
pub fn root_address(cell: &GraphCell) -> Result<usize, Error> {
    let root = cell
        .try_borrow()
        .map_err(|_| Error::invalid_input("graph is borrowed; release the borrow before creating a graph callback"))?;
    Ok(&**root as *const ffi::Graph as usize)
}

/// Creates the state for a graph callback bound to the root graph `graph`. `build` receives a `GraphRef`
/// valid only for that call. Returns `Err` at creation if the graph is currently borrowed.
pub fn graph_appender<F>(graph: &Graph, mut build: F) -> Result<usize, Error>
where
    F: FnMut(&mut GraphRef<'_>) -> Result<(), Error> + 'static,
{
    let expected = root_address(&graph.cell)?;
    let root = graph.cell.clone();
    Ok(poplar_sys::leak_append_state(Box::new(move |address: usize| {
        if address != expected {
            return Err("callback graph is not the owning root graph object".to_owned());
        }
        // SAFETY: C++ passes the address of the poplar::Graph argument (the root object, checked above) for this
        // call only. Invariant 1 means no other reference to it is live; the view is dropped before the call returns.
        let raw = unsafe { &mut *(address as *mut ffi::Graph) };
        let mut view = GraphRef {
            raw,
            root: root.clone(),
            _not_thread_safe: PhantomData,
        };
        build(&mut view).map_err(|e| e.message().to_owned())
    })))
}

#[cfg(test)]
mod graph_tests {
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    use super::*;

    // Host-only root graph (default C++ Graph, no device, no attach). Tests never run on hardware.
    fn host_graph() -> Graph {
        Graph {
            cell: Rc::new(RefCell::new(poplar_sys::ffi::test_graph_new().expect("graph"))),
            _parent: None,
        }
    }

    #[test]
    fn callback_receives_the_root_object_when_called_without_a_borrow() {
        let graph = host_graph();
        let flag = Arc::new(AtomicBool::new(false));
        let seen = flag.clone();
        let state = graph_appender(&graph, move |_view| {
            seen.store(true, Ordering::SeqCst);
            Ok(())
        })
        .expect("appender");
        let address = root_address(&graph.cell).expect("address");
        // No borrow is held here: this is the calling convention invariant 1 requires.
        poplar_sys::ffi::test_invoke_graph_appender_addr(state, address).expect("callback");
        assert!(flag.load(Ordering::SeqCst));
    }

    #[test]
    fn callback_for_another_graph_object_is_rejected() {
        let root = host_graph();
        let other = host_graph();
        let state = graph_appender(&root, |_view| Ok(())).expect("appender");
        let foreign = root_address(&other.cell).expect("address");
        match poplar_sys::ffi::test_invoke_graph_appender_addr(state, foreign) {
            Ok(()) => panic!("a non-root graph object must be rejected"),
            Err(error) => assert!(error.what().contains("owning root graph"), "{}", error.what()),
        }
    }

    #[test]
    fn creating_a_callback_while_the_graph_is_borrowed_is_an_error() {
        let graph = host_graph();
        let _held = graph.cell.borrow_mut();
        assert!(graph_appender(&graph, |_view| Ok(())).is_err());
    }

    #[test]
    fn callback_error_surfaces_through_the_poplar_call() {
        let graph = host_graph();
        let state = graph_appender(&graph, |_view| Err(Error::invalid_input("bad graph argument"))).expect("appender");
        let address = root_address(&graph.cell).expect("address");
        match poplar_sys::ffi::test_invoke_graph_appender_addr(state, address) {
            Ok(()) => panic!("expected the callback error"),
            Err(error) => assert!(error.what().contains("bad graph argument"), "{}", error.what()),
        }
    }


    #[test]
    fn graph_ref_constructor_rejects_wrong_address() {
        let graph = host_graph();
        // SAFETY: wrong addresses are rejected before dereference.
        let result = unsafe { GraphRef::from_root_address(usize::MAX, &graph.cell) };
        assert!(result.is_err());
    }

    #[test]
    fn sequence_ref_constructor_rejects_null() {
        let graph = host_graph();
        // SAFETY: null is rejected before dereference.
        let result = unsafe { SequenceRef::from_address(0, &graph.cell) };
        assert!(result.is_err());
    }
}
