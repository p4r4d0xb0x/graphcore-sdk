use std::rc::Rc;
use poplar_sys::{bridge::popnn::ffi,UniquePtr};
use crate::{element::Element,error::Error,graph::{Graph,GraphCell,Tensor},program::Sequence};
pub struct RnnLoopParams{raw:UniquePtr<ffi::RnnLoopParamsHandle>}
impl RnnLoopParams{pub fn new<T:Element>(b:usize,t:usize,l:&[usize])->Result<Self,Error>{Ok(Self{raw:ffi::rnn_loop_params_new(T::CODE,b,t,l)?})} pub fn with_variable_steps<T:Element>(g:&Graph,b:usize,t:usize,v:&Tensor,l:&[usize])->Result<Self,Error>{if !Rc::ptr_eq(&g.cell,&v.graph){return Err(Error::foreign_graph())}Ok(Self{raw:ffi::rnn_loop_params_new_variable(T::CODE,b,t,&v.raw,l)?})}pub fn variable_time_steps(&self)->bool{ffi::rnn_loop_params_variable(&self.raw)}pub fn batch_variable_time_steps(&self)->bool{ffi::rnn_loop_params_batch_variable(&self.raw)}pub fn max_shards(&self,g:&Graph)->Result<usize,Error>{Ok(ffi::rnn_loop_params_max_shards(&self.raw,&g.cell.borrow())?)}pub fn input_bytes_per_tile(&self,g:&Graph)->Result<usize,Error>{Ok(ffi::rnn_loop_params_input_bytes(&self.raw,&g.cell.borrow())?)}pub fn output_bytes_per_tile(&self,g:&Graph)->Result<usize,Error>{Ok(ffi::rnn_loop_params_output_bytes(&self.raw,&g.cell.borrow())?)}}
pub struct RnnSlice{graph:GraphCell,raw:UniquePtr<ffi::RnnSliceHandle>} pub struct RnnBatchwiseFlags{graph:GraphCell,raw:UniquePtr<ffi::RnnBatchwiseFlagsHandle>} pub struct TimeStepState{graph:GraphCell,raw:UniquePtr<ffi::TimeStepStateHandle>} pub struct StateSequence{graph:GraphCell,raw:UniquePtr<ffi::StateSequenceHandle>}
impl RnnSlice{pub fn input(&self,i:usize)->Result<Tensor,Error>{Ok(Tensor{graph:self.graph.clone(),raw:ffi::rnn_loop_slice_input(self.raw.as_ref().ok_or_else(||Error::invalid_input("null RnnSlice"))?,i)?})}pub fn interim_in(&self)->Tensor{Tensor{graph:self.graph.clone(),raw:ffi::rnn_loop_slice_interim_in(self.raw.as_ref().unwrap())}}pub fn interim_out(&self)->Tensor{Tensor{graph:self.graph.clone(),raw:ffi::rnn_loop_slice_interim_out(self.raw.as_ref().unwrap())}}pub fn output(&self,i:usize)->Result<Tensor,Error>{Ok(Tensor{graph:self.graph.clone(),raw:ffi::rnn_loop_slice_output(self.raw.as_ref().unwrap(),i)?})}}
impl RnnBatchwiseFlags{pub fn valid(&self)->bool{ffi::rnn_loop_flags_valid(self.raw.as_ref().unwrap())}pub fn mask(&self)->Tensor{Tensor{graph:self.graph.clone(),raw:ffi::rnn_loop_flags_mask(self.raw.as_ref().unwrap())}}pub fn inverse(&self)->Tensor{Tensor{graph:self.graph.clone(),raw:ffi::rnn_loop_flags_inverse(self.raw.as_ref().unwrap())}}}
impl TimeStepState{pub fn begin(&self)->Tensor{Tensor{graph:self.graph.clone(),raw:ffi::rnn_loop_time_begin(self.raw.as_ref().unwrap())}}pub fn counter(&self)->Tensor{Tensor{graph:self.graph.clone(),raw:ffi::rnn_loop_time_counter(self.raw.as_ref().unwrap())}}pub fn variable_seq_flag(&self)->Tensor{Tensor{graph:self.graph.clone(),raw:ffi::rnn_loop_time_variable_flag(self.raw.as_ref().unwrap())}}}
impl StateSequence{pub fn new(g:&Graph,o:&Tensor,i:usize)->Result<Self,Error>{if !Rc::ptr_eq(&g.cell,&o.graph){return Err(Error::foreign_graph())}Ok(Self{graph:g.cell.clone(),raw:ffi::rnn_loop_state_sequence_new(&o.raw,i)?})}pub fn output(&self)->Tensor{Tensor{graph:self.graph.clone(),raw:ffi::rnn_loop_state_output(self.raw.as_ref().unwrap())}}pub fn state_index(&self)->usize{ffi::rnn_loop_state_index(self.raw.as_ref().unwrap())}}
fn own(g:&Graph,r:UniquePtr<poplar_sys::ffi::Tensor>)->Tensor{Tensor{graph:g.cell.clone(),raw:r}}
pub fn create_initial_state(g:&Graph,p:&RnnLoopParams,o:bool,m:u32,n:u32,d:&str)->Result<Tensor,Error>{Ok(own(g,ffi::rnn_loop_create_initial_state(g.cell.borrow_mut().pin_mut(),&p.raw,o,m,n,d)?))}pub fn create_recurrent_tensor(g:&Graph,p:&RnnLoopParams,z:u32,n:u32,d:&str)->Result<Tensor,Error>{Ok(own(g,ffi::rnn_loop_create_recurrent_tensor(g.cell.borrow_mut().pin_mut(),&p.raw,z,n,d)?))}pub fn create_input_tensor(g:&Graph,p:&RnnLoopParams,n:u32,d:&str)->Result<Tensor,Error>{Ok(own(g,ffi::rnn_loop_create_input_tensor(g.cell.borrow_mut().pin_mut(),&p.raw,n,d)?))}pub fn create_output_tensor(g:&Graph,p:&RnnLoopParams,m:u32,n:u32,d:&str)->Result<Tensor,Error>{Ok(own(g,ffi::rnn_loop_create_output_tensor(g.cell.borrow_mut().pin_mut(),&p.raw,m,n,d)?))}pub fn shift_rnn_tensor(g:&Graph,p:&RnnLoopParams,b:&Tensor,o:&Tensor,s:&mut Sequence,n:u32,d:&str)->Result<Tensor,Error>{if !Rc::ptr_eq(&g.cell,&b.graph)||!Rc::ptr_eq(&g.cell,&o.graph)||!Rc::ptr_eq(&g.cell,&s.graph){return Err(Error::foreign_graph())}Ok(own(g,ffi::rnn_loop_shift_tensor(g.cell.borrow_mut().pin_mut(),&p.raw,&b.raw,&o.raw,s.raw.pin_mut(),n,d)?))}

// ---- popnn::rnn::Rnn callback overloads (Rnn.hpp:234/251/304/357).
// The root graph is passed to Poplar by address with no Rust borrow held (callback invariant 1 in
// `crate::callback`). Callback views are copies of the C++ arguments and are valid for one call only.
use crate::callback::{root_address, GraphRef, SequenceRef};
use crate::options::OptionFlags;
use crate::tensor_list::TensorList;

/// `popnn::rnn::LoopBodyType` (Rnn.hpp:234): (graph, time step state, batchwise flags, state tensors
/// (in/out), slice, created tensors (in/out), optional init program, debug path) -> loop body.
pub type LoopBodyType = Box<dyn for<'g, 's> FnMut(
    &mut GraphRef<'g>, &TimeStepState, &RnnBatchwiseFlags, &mut TensorList, &RnnSlice, &mut TensorList,
    Option<SequenceRef<'s>>, &str,
) -> Result<Sequence, Error> + 'static>;

/// `popnn::rnn::GatherBodyType` (Rnn.hpp:251): (graph, slice, steps per gather, optional init program,
/// debug path) -> gather body.
pub type GatherBodyType = Box<dyn for<'g, 's> FnMut(
    &mut GraphRef<'g>, &RnnSlice, u32, Option<SequenceRef<'s>>, &str,
) -> Result<Sequence, Error> + 'static>;

/// Result of `rnn`/`rnn_with_gather`: the returned tensors plus the written `interimOut` (Rnn.hpp:304 only).
pub struct RnnOutput { pub outputs: TensorList, pub interim_out: Option<Tensor> }

fn check_list(root: &GraphCell, list: &TensorList) -> Result<(), Error> {
    for i in 0..list.len()? { if !Rc::ptr_eq(root, &list.get(i)?.graph) { return Err(Error::foreign_graph()); } }
    Ok(())
}

fn init_prog<'s>(address: usize, root: &GraphCell) -> Result<Option<SequenceRef<'s>>, String> {
    if address == 0 { return Ok(None); }
    // SAFETY: C++ passes the active `Sequence*` argument for this synchronous invocation only.
    unsafe { SequenceRef::from_address(address, root) }.map(Some).map_err(|e| e.to_string())
}

fn finish_body(root: &GraphCell, body: Sequence) -> Result<usize, String> {
    if !Rc::ptr_eq(root, &body.graph) { return Err(Error::foreign_graph().to_string()); }
    Ok(body.raw.into_raw() as usize)
}

fn leak_loop(root: &GraphCell, mut loop_fn: LoopBodyType) -> usize {
    let root = root.clone();
    poplar_sys::bridge::popnn::leak_popnn_rnn_loop_state(Box::new(move |g, time, flags, state, slice, created, init, debug| {
        let s = |e: Error| e.to_string();
        // SAFETY: Poplar invokes the loop body synchronously; the constructor checks root identity and the
        // C++ adapter guarantees the Graph borrow expires on return.
        let mut graph = unsafe { GraphRef::from_root_address(g, &root) }.map_err(s)?;
        let time = TimeStepState { graph: root.clone(), raw: ffi::rnn_loop_time_from_address(time).map_err(|e| e.what().to_owned())? };
        let flags = RnnBatchwiseFlags { graph: root.clone(), raw: ffi::rnn_loop_flags_from_address(flags).map_err(|e| e.what().to_owned())? };
        let slice = RnnSlice { graph: root.clone(), raw: ffi::rnn_loop_slice_from_address(slice).map_err(|e| e.what().to_owned())? };
        let mut state_list = TensorList::from_raw(ffi::rnn_loop_vector_to_list(state).map_err(|e| e.what().to_owned())?, Some(root.clone()));
        let mut created_list = TensorList::from_raw(ffi::rnn_loop_vector_to_list(created).map_err(|e| e.what().to_owned())?, Some(root.clone()));
        let init = init_prog(init, &root)?;
        let body = loop_fn(&mut graph, &time, &flags, &mut state_list, &slice, &mut created_list, init, debug).map_err(s)?;
        check_list(&root, &state_list).map_err(s)?;
        check_list(&root, &created_list).map_err(s)?;
        ffi::rnn_loop_list_to_vector(state, &state_list.raw).map_err(|e| e.what().to_owned())?;
        ffi::rnn_loop_list_to_vector(created, &created_list.raw).map_err(|e| e.what().to_owned())?;
        finish_body(&root, body)
    }))
}

fn rnn_output(graph: &Graph, raw: UniquePtr<ffi::RnnLoopResultHandle>) -> Result<RnnOutput, Error> {
    let outputs = TensorList::from_raw(ffi::rnn_loop_result_outputs(&raw)?, Some(graph.cell.clone()));
    let interim_out = if ffi::rnn_loop_result_has_interim_out(&raw) { Some(own(graph, ffi::rnn_loop_result_interim_out(&raw)?)) } else { None };
    Ok(RnnOutput { outputs, interim_out })
}

fn state_sequence_address(g: &Graph, s: Option<&StateSequence>) -> Result<usize, Error> {
    match s {
        None => Ok(0),
        Some(s) if Rc::ptr_eq(&g.cell, &s.graph) => Ok(s.raw.as_ref().map_or(0, |v| v as *const ffi::StateSequenceHandle as usize)),
        Some(_) => Err(Error::foreign_graph()),
    }
}

/// `popnn::rnn::Rnn` with a loop body (Rnn.hpp:304). `interim_in` maps to the optional `interimIn`
/// pointer; with `want_interim_out` the written `interimOut` is returned in `RnnOutput::interim_out`.
#[allow(clippy::too_many_arguments)]
pub fn rnn(
    graph: &Graph, params: &RnnLoopParams, reverse: bool, init_state: &TensorList, state_sequence: Option<&StateSequence>,
    inputs: &TensorList, interim_in: Option<&Tensor>, want_interim_out: bool, outputs: &TensorList, created: &TensorList,
    seq: &mut Sequence, loop_fn: LoopBodyType, num_shards: u32, options: &mut OptionFlags, debug: &str,
) -> Result<RnnOutput, Error> {
    for list in [init_state, inputs, outputs, created] { check_list(&graph.cell, list)?; }
    if !Rc::ptr_eq(&graph.cell, &seq.graph) || interim_in.is_some_and(|t| !Rc::ptr_eq(&graph.cell, &t.graph)) { return Err(Error::foreign_graph()); }
    let state_sequence = state_sequence_address(graph, state_sequence)?;
    let interim_in = interim_in.map_or(0, |t| &*t.raw as *const poplar_sys::ffi::Tensor as usize);
    let address = root_address(&graph.cell)?;
    let loop_state = leak_loop(&graph.cell, loop_fn);
    let raw = ffi::rnn_loop_run(address, &params.raw, reverse, &init_state.raw, state_sequence, &inputs.raw, interim_in,
        want_interim_out, &outputs.raw, &created.raw, seq.raw.pin_mut(), loop_state, num_shards, options.raw.pin_mut(), debug)?;
    rnn_output(graph, raw)
}

/// `popnn::rnn::Rnn` with loop and gather bodies (Rnn.hpp:357).
#[allow(clippy::too_many_arguments)]
pub fn rnn_with_gather(
    graph: &Graph, params: &RnnLoopParams, init_state: &TensorList, state_sequence: Option<&StateSequence>,
    inputs: &TensorList, interim_in: &Tensor, num_temps: u32, seq: &mut Sequence, loop_fn: LoopBodyType,
    gather_inputs: &TensorList, mut gather_fn: GatherBodyType, num_shards: u32, steps_per_gather: u32,
    options: &mut OptionFlags, debug: &str,
) -> Result<RnnOutput, Error> {
    for list in [init_state, inputs, gather_inputs] { check_list(&graph.cell, list)?; }
    if !Rc::ptr_eq(&graph.cell, &seq.graph) || !Rc::ptr_eq(&graph.cell, &interim_in.graph) { return Err(Error::foreign_graph()); }
    let state_sequence = state_sequence_address(graph, state_sequence)?;
    let address = root_address(&graph.cell)?;
    let loop_state = leak_loop(&graph.cell, loop_fn);
    let root = graph.cell.clone();
    let gather_state = poplar_sys::bridge::popnn::leak_popnn_rnn_gather_state(Box::new(move |g, slice, steps, init, debug| {
        // SAFETY: as for the loop body: synchronous call, root identity checked, borrow expires on return.
        let mut graph = unsafe { GraphRef::from_root_address(g, &root) }.map_err(|e| e.to_string())?;
        let slice = RnnSlice { graph: root.clone(), raw: ffi::rnn_loop_slice_from_address(slice).map_err(|e| e.what().to_owned())? };
        let init = init_prog(init, &root)?;
        let body = gather_fn(&mut graph, &slice, steps, init, debug).map_err(|e| e.to_string())?;
        finish_body(&root, body)
    }));
    let raw = ffi::rnn_loop_run_gather(address, &params.raw, &init_state.raw, state_sequence, &inputs.raw, &interim_in.raw,
        num_temps, seq.raw.pin_mut(), loop_state, &gather_inputs.raw, gather_state, num_shards, steps_per_gather,
        options.raw.pin_mut(), debug)?;
    rnn_output(graph, raw)
}
