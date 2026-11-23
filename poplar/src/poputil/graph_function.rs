//! `poputil::graphfn` (GraphFunction.hpp): `Signature`, `VoidFunction` and `TensorFunction`.
//! The C++ callback stages argument tensors (handles on the
//! same root graph) into a Rust stage, then runs the body through the core sequence appender, so
//! the closure receives a borrowed `SequenceRef` valid only for that call. No Graph argument reaches
//! a callback, so no virtual-graph argument exists here.

use std::cell::RefCell;
use std::rc::Rc;

use poplar_sys::bridge::poputil::ffi as po;
use poplar_sys::UniquePtr;

use crate::callback::{sequence_appender, SequenceRef};
use crate::error::Error;
use crate::graph::{Graph, GraphCell, Tensor};
use crate::program::Sequence;
use crate::tensor_list::TensorList;

/// Arguments of the current call, copied in before the body runs.
type Stage = Rc<RefCell<Vec<Tensor>>>;

/// Argument kinds for `Signature::push` (`graphfn::input`, `output`, `inout`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgType {
    Input,
    Output,
    InOut,
}

/// `graphfn::Signature` (`std::vector<ArgSig>`). Every tensor argument must belong to one root graph.
pub struct Signature {
    pub(crate) raw: UniquePtr<po::GraphFnSignature>,
    graph: Option<GraphCell>,
}

impl Signature {
    /// Empty signature.
    pub fn new() -> Result<Self, Error> {
        Ok(Self {
            raw: po::graph_fn_signature_new()?,
            graph: None,
        })
    }

    /// `graphfn::input/output/inout(similar, debugName)`: an argument shaped like `similar`.
    pub fn push(&mut self, kind: ArgType, similar: &Tensor, name: &str) -> Result<(), Error> {
        self.check_graph(&similar.graph)?;
        let code = match kind {
            ArgType::Input => 0,
            ArgType::Output => 1,
            ArgType::InOut => 2,
        };
        Ok(po::graph_fn_signature_push(self.raw.pin_mut(), code, &similar.raw, name)?)
    }

    /// `graphfn::created(debugName)`: an argument created by the function.
    pub fn push_created(&mut self, name: &str) -> Result<(), Error> {
        Ok(po::graph_fn_signature_push_created(self.raw.pin_mut(), name)?)
    }

    fn check_graph(&mut self, cell: &GraphCell) -> Result<(), Error> {
        match &self.graph {
            Some(existing) if !Rc::ptr_eq(existing, cell) => Err(Error::foreign_graph()),
            Some(_) => Ok(()),
            None => {
                self.graph = Some(cell.clone());
                Ok(())
            }
        }
    }
}

fn check_signature(graph: &Graph, sig: &Signature) -> Result<(), Error> {
    match &sig.graph {
        Some(cell) if !Rc::ptr_eq(cell, &graph.cell) => Err(Error::foreign_graph()),
        _ => Ok(()),
    }
}

/// Core append state that copies the staged `TensorList` (address from C++) into `stage`.
fn arg_state(cell: GraphCell, stage: Stage) -> usize {
    poplar_sys::leak_append_state(Box::new(move |address: usize| {
        if address == 0 {
            return Err("graph function received a null argument list".to_owned());
        }
        // SAFETY: C++ passes the address of the TensorList it staged for this call only. It is not
        // retained after the call returns.
        let list = unsafe { &*(address as *const poplar_sys::ffi::TensorList) };
        let len = poplar_sys::ffi::tensor_list_len(list).map_err(|e| e.to_string())?;
        let mut items = Vec::with_capacity(len);
        for index in 0..len {
            let raw = po::tensor_list_copy_at(list, index).map_err(|e| e.to_string())?;
            items.push(Tensor {
                graph: cell.clone(),
                raw,
            });
        }
        *stage.borrow_mut() = items;
        Ok(())
    }))
}

/// Creates the argument state and the sequence state for one function body.
fn stage_states<F>(graph: &Graph, mut body: F) -> (usize, usize)
where
    F: FnMut(&mut [Tensor], &mut SequenceRef<'_>) -> Result<(), Error> + 'static,
{
    let stage: Stage = Rc::new(RefCell::new(Vec::new()));
    let args = arg_state(graph.cell.clone(), stage.clone());
    let seq = sequence_appender(graph, move |view| {
        let mut items = std::mem::take(&mut *stage.borrow_mut());
        body(items.as_mut_slice(), view)
    });
    (args, seq)
}

/// Checks that every argument and `seq` belong to the function's root graph; builds the TensorList.
fn argument_list(graph: &GraphCell, args: &[&Tensor], seq: &Sequence) -> Result<TensorList, Error> {
    if !Rc::ptr_eq(graph, &seq.graph) {
        return Err(Error::foreign_graph());
    }
    let mut list = TensorList::new()?;
    for &tensor in args {
        if !Rc::ptr_eq(graph, &tensor.graph) {
            return Err(Error::foreign_graph());
        }
        list.push(tensor)?;
    }
    Ok(list)
}

/// `graphfn::VoidFunction`. The body runs once, inside the constructor, with the argument tensors
/// and a borrowed sequence (`std::function<void(std::vector<Tensor> &, Sequence &)>`).
pub struct VoidFunction {
    raw: UniquePtr<po::VoidFn>,
    graph: GraphCell,
}

impl VoidFunction {
    pub fn new<F>(graph: &Graph, sig: &Signature, inlined: bool, body: F) -> Result<Self, Error>
    where
        F: FnMut(&mut [Tensor], &mut SequenceRef<'_>) -> Result<(), Error> + 'static,
    {
        check_signature(graph, sig)?;
        let (args, seq) = stage_states(graph, body);
        let mut raw_graph = graph.cell.borrow_mut();
        let raw = po::void_fn_new(raw_graph.pin_mut(), &sig.raw, args, seq, inlined)?;
        Ok(Self {
            raw,
            graph: graph.cell.clone(),
        })
    }

    /// `operator()(std::vector<Tensor> &, Sequence &)`: appends a call of the function to `seq`.
    pub fn call(&mut self, args: &[&Tensor], seq: &mut Sequence) -> Result<(), Error> {
        let list = argument_list(&self.graph, args, seq)?;
        Ok(po::void_fn_call(self.raw.pin_mut(), &list.raw, seq.raw.pin_mut())?)
    }
}

/// `graphfn::TensorFunction`. The body returns the result tensor; it is handed back through a core
/// tensor builder (`std::function<Tensor(std::vector<Tensor> &, Sequence &)>`).
pub struct TensorFunction {
    raw: UniquePtr<po::TensorFn>,
    graph: GraphCell,
}

impl TensorFunction {
    pub fn new<F>(graph: &Graph, sig: &Signature, inlined: bool, body: F) -> Result<Self, Error>
    where
        F: FnMut(&mut [Tensor], &mut SequenceRef<'_>) -> Result<Tensor, Error> + 'static,
    {
        check_signature(graph, sig)?;
        let result: Rc<RefCell<Option<UniquePtr<poplar_sys::ffi::Tensor>>>> = Rc::new(RefCell::new(None));
        let slot = result.clone();
        let cell = graph.cell.clone();
        let mut body = body;
        let (args, seq) = stage_states(graph, move |items, view| {
            let out = body(items, view)?;
            if !Rc::ptr_eq(&cell, &out.graph) {
                return Err(Error::foreign_graph());
            }
            *slot.borrow_mut() = Some(out.raw);
            Ok(())
        });
        let result_state = poplar_sys::leak_tensor_state(Box::new(move || {
            let tensor = result
                .borrow_mut()
                .take()
                .ok_or_else(|| "tensor function produced no result".to_owned())?;
            let mut list = poplar_sys::ffi::tensor_list_new().map_err(|e| e.to_string())?;
            poplar_sys::ffi::tensor_list_push(list.pin_mut(), &tensor).map_err(|e| e.to_string())?;
            Ok(list)
        }));
        let mut raw_graph = graph.cell.borrow_mut();
        let raw = po::tensor_fn_new(raw_graph.pin_mut(), &sig.raw, args, seq, result_state, inlined)?;
        Ok(Self {
            raw,
            graph: graph.cell.clone(),
        })
    }

    /// `operator()(std::vector<Tensor> &, Sequence &)`: appends a call and returns its result tensor.
    pub fn call(&mut self, args: &[&Tensor], seq: &mut Sequence) -> Result<Tensor, Error> {
        let list = argument_list(&self.graph, args, seq)?;
        let raw = po::tensor_fn_call(self.raw.pin_mut(), &list.raw, seq.raw.pin_mut())?;
        Ok(Tensor {
            graph: self.graph.clone(),
            raw,
        })
    }
}

/// C++ `NameCall` (shim/poputil.cc): the DebugNameAndId path for one call, valid only during that call.
#[repr(C)]
struct NameCall {
    data: *const u8,
    len: usize,
}

/// Core append state that stores the DebugNameAndId path for the current call.
fn name_state(slot: Rc<RefCell<String>>) -> usize {
    poplar_sys::leak_append_state(Box::new(move |address: usize| {
        if address == 0 {
            return Err("graph function received a null debug name".to_owned());
        }
        // SAFETY: C++ passes the address of a NameCall that lives for this call only.
        let call = unsafe { &*(address as *const NameCall) };
        if call.len == 0 {
            slot.borrow_mut().clear();
            return Ok(());
        }
        if call.data.is_null() {
            return Err("graph function received a null debug name pointer".to_owned());
        }
        // SAFETY: data and len describe the path string C++ holds for this call.
        let bytes = unsafe { std::slice::from_raw_parts(call.data, call.len) };
        let text = std::str::from_utf8(bytes).map_err(|e| e.to_string())?;
        *slot.borrow_mut() = text.to_owned();
        Ok(())
    }))
}

/// Like `stage_states`, plus the DebugNameAndId path passed to the body as `&str`.
fn named_stage_states<F>(graph: &Graph, body: F) -> (usize, usize, usize)
where
    F: FnMut(&mut [Tensor], &mut SequenceRef<'_>, &str) -> Result<(), Error> + 'static,
{
    let stage: Stage = Rc::new(RefCell::new(Vec::new()));
    let label = Rc::new(RefCell::new(String::new()));
    let args = arg_state(graph.cell.clone(), stage.clone());
    let name = name_state(label.clone());
    let mut body = body;
    let seq = sequence_appender(graph, move |view| {
        let mut items = std::mem::take(&mut *stage.borrow_mut());
        let text = label.borrow().clone();
        body(items.as_mut_slice(), view, &text)
    });
    (args, name, seq)
}

/// Tensors of `args` must all belong to the function's root graph; no sequence is involved.
fn argument_list_for(graph: &GraphCell, args: &[&Tensor]) -> Result<TensorList, Error> {
    let mut list = TensorList::new()?;
    for &tensor in args {
        if !Rc::ptr_eq(graph, &tensor.graph) {
            return Err(Error::foreign_graph());
        }
        list.push(tensor)?;
    }
    Ok(list)
}

impl VoidFunction {
    /// `VoidFunction(Graph &, Signature, std::function<void(std::vector<Tensor> &, Sequence &, const DebugNameAndId &)>, bool)`.
    pub fn new_named<F>(graph: &Graph, sig: &Signature, inlined: bool, body: F) -> Result<Self, Error>
    where
        F: FnMut(&mut [Tensor], &mut SequenceRef<'_>, &str) -> Result<(), Error> + 'static,
    {
        check_signature(graph, sig)?;
        let (args, name, seq) = named_stage_states(graph, body);
        let mut raw_graph = graph.cell.borrow_mut();
        let raw = po::void_fn_named_new(raw_graph.pin_mut(), &sig.raw, args, seq, name, inlined)?;
        Ok(Self {
            raw,
            graph: graph.cell.clone(),
        })
    }
}

impl TensorFunction {
    /// `TensorFunction(Graph &, Signature, std::function<Tensor(std::vector<Tensor> &, Sequence &, const DebugNameAndId &)>, bool)`.
    pub fn new_named<F>(graph: &Graph, sig: &Signature, inlined: bool, body: F) -> Result<Self, Error>
    where
        F: FnMut(&mut [Tensor], &mut SequenceRef<'_>, &str) -> Result<Tensor, Error> + 'static,
    {
        check_signature(graph, sig)?;
        let result: Rc<RefCell<Option<UniquePtr<poplar_sys::ffi::Tensor>>>> = Rc::new(RefCell::new(None));
        let slot = result.clone();
        let cell = graph.cell.clone();
        let mut body = body;
        let (args, name, seq) = named_stage_states(graph, move |items, view, label| {
            let out = body(items, view, label)?;
            if !Rc::ptr_eq(&cell, &out.graph) {
                return Err(Error::foreign_graph());
            }
            *slot.borrow_mut() = Some(out.raw);
            Ok(())
        });
        let result_state = poplar_sys::leak_tensor_state(Box::new(move || {
            let tensor = result
                .borrow_mut()
                .take()
                .ok_or_else(|| "tensor function produced no result".to_owned())?;
            let mut list = poplar_sys::ffi::tensor_list_new().map_err(|e| e.to_string())?;
            poplar_sys::ffi::tensor_list_push(list.pin_mut(), &tensor).map_err(|e| e.to_string())?;
            Ok(list)
        }));
        let mut raw_graph = graph.cell.borrow_mut();
        let raw = po::tensor_fn_named_new(raw_graph.pin_mut(), &sig.raw, args, seq, name, result_state, inlined)?;
        Ok(Self {
            raw,
            graph: graph.cell.clone(),
        })
    }
}

/// `graphfn::ProgramFunction`. The body writes the program into a borrowed sequence; C++ returns that
/// sequence as the `Program` that `operator()` returns.
pub struct ProgramFunction {
    raw: UniquePtr<po::ProgramFn>,
    graph: GraphCell,
}

impl ProgramFunction {
    /// `ProgramFunction(Graph &, Signature, std::function<Program(std::vector<Tensor> &)>, bool)`.
    pub fn new<F>(graph: &Graph, sig: &Signature, inlined: bool, body: F) -> Result<Self, Error>
    where
        F: FnMut(&mut [Tensor], &mut SequenceRef<'_>) -> Result<(), Error> + 'static,
    {
        check_signature(graph, sig)?;
        let (args, seq) = stage_states(graph, body);
        let mut raw_graph = graph.cell.borrow_mut();
        let raw = po::program_fn_new(raw_graph.pin_mut(), &sig.raw, args, seq, inlined)?;
        Ok(Self {
            raw,
            graph: graph.cell.clone(),
        })
    }

    /// `ProgramFunction(Graph &, Signature, std::function<Program(std::vector<Tensor> &, const DebugNameAndId &)>, bool)`.
    pub fn new_named<F>(graph: &Graph, sig: &Signature, inlined: bool, body: F) -> Result<Self, Error>
    where
        F: FnMut(&mut [Tensor], &mut SequenceRef<'_>, &str) -> Result<(), Error> + 'static,
    {
        check_signature(graph, sig)?;
        let (args, name, seq) = named_stage_states(graph, body);
        let mut raw_graph = graph.cell.borrow_mut();
        let raw = po::program_fn_named_new(raw_graph.pin_mut(), &sig.raw, args, seq, name, inlined)?;
        Ok(Self {
            raw,
            graph: graph.cell.clone(),
        })
    }

    /// `operator()(std::vector<Tensor> &, const DebugContext &)`: runs the body and returns its `Program`.
    pub fn call(&mut self, args: &[&Tensor]) -> Result<crate::core_types::Program, Error> {
        let list = argument_list_for(&self.graph, args)?;
        Ok(po::program_fn_call(self.raw.pin_mut(), &list.raw)?)
    }
}
