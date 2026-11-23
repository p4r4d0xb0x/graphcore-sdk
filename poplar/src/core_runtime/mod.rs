//! Poplar runtime types: debug contexts and debug info, profile values, executables and modules,
//! engine and runtime options, remote buffers, preallocations, tensor printing and resumable stream
//! callbacks.
//!
//! Safe types include `RemoteBuffer`, `DebugNameAndId`, `DebugContext`, `DebugInfo`,
//! `SourceLocationOwned`, `ProfileValue`, `ProfileVector`, `ProfileMap`, `Executable`, `Module`,
//! `Preallocations`, `EngineOptions`, `RuntimeOptions`, `PrintTensorFmt`, `ResumableStreamCallback`,
//! `VertexEdgeInfo`, `StorageInfo`, `ProgressFunc` and `StreamCallbackResult`. The raw counterparts are
//! in `poplar_sys::bridge::core_runtime::ffi`.
use crate::{device::Device, engine::Engine, error::Error, graph::DataStream, options::OptionFlags};
use poplar_sys::bridge::core_runtime::ffi;
impl OptionFlags {
    pub fn len(&self)->usize { ffi::option_flags_size(&self.raw) }
    pub fn is_empty(&self)->bool { self.len()==0 }
    pub fn get(&self,key:&str)->Result<String,Error> { Ok(ffi::option_flags_at(&self.raw,key)?) }
    pub fn clear(&mut self) { ffi::option_flags_clear(self.raw.pin_mut()); }
    pub fn iter(&self)->Vec<(String,String)> { let mut it=ffi::option_flags_entries(&self.raw).into_iter(); let mut out=Vec::new(); while let (Some(k),Some(v))=(it.next(),it.next()){out.push((k,v));} out }
    pub fn to_json(&self)->String { ffi::option_flags_json(&self.raw) }
    pub fn read_json(&mut self,json:&str)->Result<(),Error> { Ok(ffi::option_flags_read_json(self.raw.pin_mut(),json)?) }
}
impl DataStream {
    pub fn is_device_to_host(&self) -> bool { ffi::data_stream_is_device_to_host(ffi::data_stream_type(&self.raw)) }
    pub fn is_host_to_device(&self) -> bool { ffi::data_stream_is_host_to_device(ffi::data_stream_type(&self.raw)) }
    pub fn is_remote_buffer(&self) -> bool { ffi::data_stream_is_remote_buffer(ffi::data_stream_type(&self.raw)) }
    pub fn handle(&self)->String { ffi::data_stream_handle(&self.raw) }
    pub fn num_elements(&self)->usize { ffi::data_stream_num_elements(&self.raw) }
    pub fn replication_factor(&self)->u32 { ffi::data_stream_replication_factor(&self.raw) }
    pub fn stream_type(&self)->DataStreamType { DataStreamType::from_raw(ffi::data_stream_type(&self.raw)) }
    pub fn replicated_mode(&self)->ReplicatedStreamMode { ReplicatedStreamMode::from_raw(ffi::data_stream_replicated_mode(&self.raw)) }
}
impl Engine {
    pub fn stop(&mut self) -> Result<(), Error> { Ok(ffi::engine_stop(self.raw.pin_mut())?) }
    pub fn deploy(&mut self) -> Result<(), Error> { Ok(ffi::engine_deploy(self.raw.pin_mut())?) }
    pub fn prepare(&mut self, device: &Device) -> Result<(), Error> { Ok(ffi::engine_prepare(self.raw.pin_mut(), &device.inner.raw)?) }
    pub fn list_streams(&self) -> Vec<String> { ffi::engine_list_streams(&self.raw) }
    pub fn engine_options(&self) -> OptionFlags { OptionFlags { raw: ffi::engine_options(&self.raw) } }
    pub fn print_profile_summary(&mut self, flags: &OptionFlags) -> String { ffi::engine_print_profile_summary(self.raw.pin_mut(), &flags.raw) }
    pub fn serialize(&self) -> Vec<u8> { ffi::engine_serialize(&self.raw) }
}
pub struct Executable { raw: poplar_sys::UniquePtr<ffi::Executable> }
impl Executable {
    pub fn serialize(&self) -> Vec<u8> { ffi::executable_serialize(&self.raw) }
    pub fn deserialize(bytes: &[u8], check_package_hash: bool) -> Result<Self, Error> { Ok(Self { raw: ffi::executable_deserialize(bytes, check_package_hash)? }) }
}
#[derive(Clone,Copy,Debug,Eq,PartialEq)] pub enum DataStreamType { HostToDeviceFifo, DeviceToHostFifo, HostToDeviceBuffer, DeviceToHostBuffer }
impl DataStreamType { fn from_raw(v:u32)->Self { match v {0=>Self::HostToDeviceFifo,1=>Self::DeviceToHostFifo,2=>Self::HostToDeviceBuffer,_=>Self::DeviceToHostBuffer} } }
#[derive(Clone,Copy,Debug,Eq,PartialEq)] pub enum ReplicatedStreamMode { Replicate, Broadcast }
impl ReplicatedStreamMode { fn from_raw(v:u32)->Self { if v==0 {Self::Replicate} else {Self::Broadcast} } }

impl Engine {
    pub fn connect_stream_to_callback<F>(&mut self, handle: &str, nbytes: usize, callback: F) -> Result<(), Error>
    where F: FnMut(&mut [u8]) + Send + std::any::Any {
        let error = poplar_sys::new_callback_error();
        let state = poplar_sys::bridge::core_runtime::leak_device_to_host_callback(callback, error.clone());
        ffi::engine_connect_stream_d2h(self.raw.pin_mut(), handle, nbytes, state)?;
        self.callback_errors.push(error);
        Ok(())
    }
}

pub struct DebugNameAndId { raw: poplar_sys::UniquePtr<ffi::DebugNameAndId> }
impl DebugNameAndId {
    pub fn new(name: &str, debug_id: u64, parent: &str) -> Self { Self { raw: ffi::debug_name_and_id_new(name, debug_id, parent) } }
    pub fn path_name(&self) -> String { ffi::debug_name_and_id_path(&self.raw) }
}
pub struct DebugContext { raw: poplar_sys::UniquePtr<ffi::DebugContext> }
impl DebugContext {
    pub fn new(name: &str) -> Self { Self { raw: ffi::debug_context_new(name) } }
    pub fn from_debug_name_and_id(value: &DebugNameAndId, name: &str) -> Self { Self { raw: ffi::debug_context_from_name_id(&value.raw, name) } }
    pub fn path_name(&self) -> String { ffi::debug_context_path(&self.raw) }
}

pub struct ProfileValue { raw: poplar_sys::UniquePtr<ffi::ProfileValue> }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProfileValueType { Bool, String, Number, Vector, Map }
impl ProfileValue {
    pub fn number(value: f64) -> Self { Self { raw: own_profile_value(ffi::profile_value_new_number(value)) } }
    pub fn boolean(value: bool) -> Self { Self { raw: own_profile_value(ffi::profile_value_new_bool(value)) } }
    pub fn string(value: &str) -> Self { Self { raw: own_profile_value(ffi::profile_value_new_string(value)) } }
    pub fn value_type(&self) -> ProfileValueType { match ffi::profile_value_type(&self.raw) { 0=>ProfileValueType::Bool,1=>ProfileValueType::String,2=>ProfileValueType::Number,3=>ProfileValueType::Vector,_=>ProfileValueType::Map } }
    pub fn as_string(&self) -> Result<String, Error> { Ok(ffi::profile_value_as_string(&self.raw)?) }
    pub fn as_bool(&self) -> Result<bool, Error> { Ok(ffi::profile_value_as_bool(&self.raw)?) }
    pub fn as_int(&self) -> Result<i64, Error> { Ok(ffi::profile_value_as_int(&self.raw)?) }
    pub fn as_uint(&self) -> Result<u64, Error> { Ok(ffi::profile_value_as_uint(&self.raw)?) }
    pub fn as_f64(&self) -> Result<f64, Error> { Ok(ffi::profile_value_as_double(&self.raw)?) }
    pub fn len(&self) -> Result<usize, Error> { Ok(ffi::profile_value_size(&self.raw)?) }
    pub fn index(&self, index: usize) -> Result<Self, Error> { Ok(Self { raw: own_profile_value(ffi::profile_value_index(&self.raw, index)?) }) }
    pub fn get(&self, key: &str) -> Result<Self, Error> { Ok(Self { raw: own_profile_value(ffi::profile_value_key(&self.raw, key)?) }) }
    pub fn to_json(&self) -> String { ffi::profile_value_json(&self.raw) }
}

pub struct Module { raw: poplar_sys::UniquePtr<ffi::Module> }
impl Module {
    pub fn new() -> Self { Self { raw: ffi::module_new() } }
    pub fn serialize(&self) -> Vec<u8> { ffi::module_serialize(&self.raw) }
    pub fn deserialize(bytes: &[u8], check_package_hash: bool) -> Result<Self, Error> { Ok(Self { raw: ffi::module_deserialize(bytes, check_package_hash)? }) }
}
pub struct Preallocations { raw: poplar_sys::UniquePtr<ffi::Preallocations> }
impl Preallocations {
    pub fn for_target(target: &crate::device::Target) -> Self { Self { raw: ffi::preallocations_new_target(target.raw) } }
    pub fn for_device(device: &Device) -> Self { Self { raw: ffi::preallocations_new_device(&device.inner.raw) } }
    pub fn add_allocation(&mut self, tile: u32, address: usize, size: usize) { ffi::preallocations_add(self.raw.pin_mut(), tile, address, size); }
    pub fn add_named_allocation(&mut self, tile: u32, address: usize, size: usize, name: &str) { ffi::preallocations_add_named(self.raw.pin_mut(), tile, address, size, name); }
}
pub struct EngineOptions { raw: poplar_sys::UniquePtr<ffi::EngineOptions> }
impl EngineOptions {
    pub fn new(flags: &OptionFlags, target: &crate::device::Target, replication_factor: u32) -> Self { Self { raw: ffi::engine_options_new(&flags.raw, target.raw, replication_factor) } }
    pub fn hash(&self) -> usize { ffi::engine_options_hash(&self.raw) }
}
pub struct RuntimeOptions { raw: poplar_sys::UniquePtr<ffi::RuntimeOptions> }
impl RuntimeOptions {
    pub fn new(flags: &OptionFlags) -> Self { Self { raw: ffi::runtime_options_new(&flags.raw) } }
    pub fn equals(&self, other: &Self) -> bool { ffi::runtime_options_equal(&self.raw, &other.raw) }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SerializationFormat { Binary, Json }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FloatFormat { Auto, Fixed, Scientific, None }
pub struct PrintTensorFmt { raw: poplar_sys::UniquePtr<ffi::PrintTensorFmt> }
impl PrintTensorFmt {
    pub fn new(threshold: u32, edge_items: u32, width: u32, digits: u32, format: FloatFormat, separator: u8, open: u8, close: u8) -> Self {
        let format = match format { FloatFormat::Auto=>0, FloatFormat::Fixed=>1, FloatFormat::Scientific=>2, FloatFormat::None=>3 };
        Self { raw: ffi::print_tensor_fmt_new(threshold, edge_items, width, digits, format, separator, open, close) }
    }
    pub fn disable_formatting() -> Self { Self { raw: ffi::print_tensor_fmt_disable() } }
    pub fn equals(&self, other: &Self) -> bool { ffi::print_tensor_fmt_equal(&self.raw, &other.raw) }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FloatingPointBehaviour { pub inv: bool, pub div0: bool, pub oflo: bool, pub esr: bool, pub nanoo: bool }
impl FloatingPointBehaviour {
    pub fn new(inv: bool, div0: bool, oflo: bool, esr: bool, nanoo: bool) -> Self { Self { inv, div0, oflo, esr, nanoo } }
    pub fn inverted(self) -> Self { Self::new(!self.inv, !self.div0, !self.oflo, !self.esr, !self.nanoo) }
}

pub fn get_hw_seeds(graph: &crate::graph::Graph, sequence: &mut crate::program::Sequence, context: &DebugContext) -> Result<crate::graph::Tensor, Error> {
    if !std::rc::Rc::ptr_eq(&graph.cell, &sequence.graph) { return Err(Error::foreign_graph()); }
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::graph_get_hw_seeds(raw_graph.pin_mut(), sequence.raw.pin_mut(), &context.raw)?;
    Ok(crate::graph::Tensor { graph: graph.cell.clone(), raw })
}
pub fn set_hw_seeds(graph: &crate::graph::Graph, seeds: &crate::graph::Tensor, sequence: &mut crate::program::Sequence, context: &DebugContext) -> Result<(), Error> {
    if !std::rc::Rc::ptr_eq(&graph.cell, &sequence.graph) || !std::rc::Rc::ptr_eq(&graph.cell, &seeds.graph) { return Err(Error::foreign_graph()); }
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::graph_set_hw_seeds(raw_graph.pin_mut(), &seeds.raw, sequence.raw.pin_mut(), &context.raw)?)
}
pub fn set_floating_point_behaviour(graph: &crate::graph::Graph, sequence: &mut crate::program::Sequence, value: FloatingPointBehaviour, context: &DebugContext) -> Result<(), Error> {
    if !std::rc::Rc::ptr_eq(&graph.cell, &sequence.graph) { return Err(Error::foreign_graph()); }
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::graph_set_fp_behaviour(raw_graph.pin_mut(), sequence.raw.pin_mut(), value.inv, value.div0, value.oflo, value.esr, value.nanoo, &context.raw)?)
}
pub fn set_stochastic_rounding(graph: &crate::graph::Graph, sequence: &mut crate::program::Sequence, enabled: bool, context: &DebugContext) -> Result<(), Error> {
    if !std::rc::Rc::ptr_eq(&graph.cell, &sequence.graph) { return Err(Error::foreign_graph()); }
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::graph_set_stochastic_rounding(raw_graph.pin_mut(), sequence.raw.pin_mut(), enabled, &context.raw)?)
}
pub fn set_floating_point_behaviour_tensor(graph: &crate::graph::Graph, sequence: &mut crate::program::Sequence, behaviour: &crate::graph::Tensor, context: &DebugContext) -> Result<(), Error> {
    if !std::rc::Rc::ptr_eq(&graph.cell, &sequence.graph) || !std::rc::Rc::ptr_eq(&graph.cell, &behaviour.graph) { return Err(Error::foreign_graph()); }
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::graph_set_fp_behaviour_tensor(raw_graph.pin_mut(), sequence.raw.pin_mut(), &behaviour.raw, &context.raw)?)
}
pub fn get_and_modify_floating_point_behaviour(graph: &crate::graph::Graph, sequence: &mut crate::program::Sequence, clear: FloatingPointBehaviour, set: FloatingPointBehaviour, context: &DebugContext) -> Result<crate::graph::Tensor, Error> {
    if !std::rc::Rc::ptr_eq(&graph.cell, &sequence.graph) { return Err(Error::foreign_graph()); }
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::graph_get_modify_fp_behaviour(raw_graph.pin_mut(), sequence.raw.pin_mut(), clear.inv, clear.div0, clear.oflo, clear.esr, clear.nanoo, set.inv, set.div0, set.oflo, set.esr, set.nanoo, &context.raw)?;
    Ok(crate::graph::Tensor { graph: graph.cell.clone(), raw })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuarterFormat { F143, F152 }
impl QuarterFormat { fn raw(self) -> u32 { match self { Self::F143=>0, Self::F152=>1 } } }
pub fn create_constant_metadata_tensor(graph: &crate::graph::Graph, format: QuarterFormat, scale: i32, context: &DebugContext) -> Result<crate::graph::Tensor, Error> {
    let raw = ffi::graph_create_constant_metadata(graph.cell.borrow_mut().pin_mut(), format.raw(), scale, &context.raw)?;
    Ok(crate::graph::Tensor { graph: graph.cell.clone(), raw })
}
pub fn create_variable_metadata_tensor(graph: &crate::graph::Graph, format: QuarterFormat, scale: i32, context: &DebugContext) -> Result<crate::graph::Tensor, Error> {
    let raw = ffi::graph_create_variable_metadata(graph.cell.borrow_mut().pin_mut(), format.raw(), scale, &context.raw)?;
    Ok(crate::graph::Tensor { graph: graph.cell.clone(), raw })
}
pub fn create_variable_metadata_tensor_scaled(graph: &crate::graph::Graph, format: QuarterFormat, scale: &crate::graph::Tensor, sequence: &mut crate::program::Sequence, context: &DebugContext) -> Result<crate::graph::Tensor, Error> {
    if !std::rc::Rc::ptr_eq(&graph.cell, &scale.graph) || !std::rc::Rc::ptr_eq(&graph.cell, &sequence.graph) { return Err(Error::foreign_graph()); }
    let raw = ffi::graph_create_variable_metadata_scaled(graph.cell.borrow_mut().pin_mut(), format.raw(), &scale.raw, sequence.raw.pin_mut(), &context.raw)?;
    Ok(crate::graph::Tensor { graph: graph.cell.clone(), raw })
}
pub fn set_metadata_tensor(graph: &crate::graph::Graph, format: QuarterFormat, scale: &crate::graph::Tensor, output: &crate::graph::Tensor, sequence: &mut crate::program::Sequence, context: &DebugContext) -> Result<(), Error> {
    if !std::rc::Rc::ptr_eq(&graph.cell, &scale.graph) || !std::rc::Rc::ptr_eq(&graph.cell, &output.graph) || !std::rc::Rc::ptr_eq(&graph.cell, &sequence.graph) { return Err(Error::foreign_graph()); }
    Ok(ffi::graph_set_metadata(graph.cell.borrow_mut().pin_mut(), format.raw(), &scale.raw, &output.raw, sequence.raw.pin_mut(), &context.raw)?)
}

impl Engine {
    pub fn run_named(&mut self, program: u32, debug_name: &str) -> Result<(), Error> {
        ffi::engine_run_named(self.raw.pin_mut(), program, debug_name)?;
        for slot in &self.callback_errors {
            let guard = slot.lock().map_err(|_| Error::callback_failed("stream callback state poisoned".to_owned()))?;
            if let Some(message) = guard.as_ref() { return Err(Error::callback_failed(message.clone())); }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DebugSerializationFormat { Json, Cbor }
impl DebugNameAndId {
    pub fn from_id(debug_id: u64) -> Self { Self { raw: ffi::debug_name_and_id_from_id(debug_id) } }
    pub fn from_debug_info(info: &DebugInfo, name: &str) -> Self { Self { raw: ffi::debug_name_and_id_from_info(&info.raw, name) } }
    pub fn child(&self, name: &str) -> Self { Self { raw: ffi::debug_name_and_id_child(&self.raw, name) } }
    pub fn to_string(&self) -> String { ffi::debug_name_and_id_string(&self.raw) }
}
impl DebugContext {
    pub fn from_debug_info(info: &DebugInfo, name: &str) -> Self { Self { raw: ffi::debug_context_from_info(&info.raw, name) } }
    pub fn child(&self, name: &str) -> Self { Self { raw: ffi::debug_context_child(&self.raw, name) } }
    pub fn to_string(&self) -> String { ffi::debug_context_string(&self.raw) }
}
pub struct DebugInfo { raw: poplar_sys::UniquePtr<ffi::DebugInfo> }
impl DebugInfo {
    pub fn new(context: &DebugContext, layer: &str) -> Self { Self { raw: ffi::debug_info_new(&context.raw, layer) } }
    pub fn id(&self) -> u64 { ffi::debug_info_id(&self.raw) }
    pub fn path_name(&self) -> String { ffi::debug_info_path(&self.raw) }
    pub fn set_value(&mut self, name: &str, value: &ProfileValue) -> bool { ffi::debug_info_set_value(self.raw.pin_mut(), name, &value.raw) }
    pub fn initialize_streamer(filename: &str, format: DebugSerializationFormat) { ffi::debug_info_initialize(filename, match format { DebugSerializationFormat::Json=>0, DebugSerializationFormat::Cbor=>1 }); }
    pub fn close_streamer() { ffi::debug_info_close(); }
}
pub struct SourceLocation { raw: poplar_sys::UniquePtr<ffi::SourceLocation> }
impl SourceLocation {
    pub fn current() -> Self { Self { raw: ffi::source_location_current() } }
    pub fn function_name(&self) -> String { ffi::source_location_function(&self.raw) }
    pub fn file_name(&self) -> String { ffi::source_location_file(&self.raw) }
    pub fn line_number(&self) -> u32 { ffi::source_location_line(&self.raw) }
    pub fn is_valid(&self) -> bool { ffi::source_location_valid(&self.raw) }
}

fn own_profile_value(raw: *mut ffi::ProfileValue) -> poplar_sys::UniquePtr<ffi::ProfileValue> {
    // SAFETY: each bridge factory returns a fresh non-null ProfileValue allocated by C++ new.
    unsafe { poplar_sys::UniquePtr::from_raw(raw) }
}

pub fn cycle_count(graph: &crate::graph::Graph, sequence: &mut crate::program::Sequence, tile: u32, sync_type: crate::core_types::SyncType, context: &DebugContext) -> Result<crate::graph::Tensor, Error> {
    if !std::rc::Rc::ptr_eq(&graph.cell, &sequence.graph) { return Err(Error::foreign_graph()); }
    let raw = ffi::graph_cycle_count(graph.cell.borrow_mut().pin_mut(), sequence.raw.pin_mut(), tile, sync_type as u32, &context.raw)?;
    Ok(crate::graph::Tensor { graph: graph.cell.clone(), raw })
}
pub fn cycle_stamp(graph: &crate::graph::Graph, sequence: &mut crate::program::Sequence, tile: u32, sync_type: crate::core_types::SyncType, context: &DebugContext) -> Result<crate::graph::Tensor, Error> {
    if !std::rc::Rc::ptr_eq(&graph.cell, &sequence.graph) { return Err(Error::foreign_graph()); }
    let raw = ffi::graph_cycle_stamp(graph.cell.borrow_mut().pin_mut(), sequence.raw.pin_mut(), tile, sync_type as u32, &context.raw)?;
    Ok(crate::graph::Tensor { graph: graph.cell.clone(), raw })
}

impl OptionFlags {
    pub fn contains(&self, key: &str) -> bool { ffi::option_flags_contains(&self.raw, key) }
    pub fn equals(&self, other: &Self) -> bool { ffi::option_flags_equal(&self.raw, &other.raw) }
    pub fn swap(&mut self, other: &mut Self) { std::mem::swap(self, other); }
    pub fn clone_flags(&self) -> Self { Self { raw: ffi::option_flags_from_pairs(self.iter().into_iter().flat_map(|(k, v)| [k, v]).collect()) } }
    pub fn from_pairs(pairs: &[(&str, &str)]) -> Self {
        let flat = pairs.iter().flat_map(|(key, value)| [key.to_string(), value.to_string()]).collect();
        Self { raw: ffi::option_flags_from_pairs(flat) }
    }
}

impl OptionFlags {
    pub fn read_json_stream(&mut self, json: &str) -> Result<(), Error> { Ok(ffi::option_flags_read_json_stream(self.raw.pin_mut(), json)?) }
    pub fn read_json_from_env(&mut self, name: &str) -> Result<(), Error> { Ok(ffi::option_flags_read_json_env(self.raw.pin_mut(), name)?) }
    pub fn as_profile_value(&self) -> ProfileValue { ProfileValue { raw: own_profile_value(ffi::option_flags_get_profile_value(&self.raw)) } }
}

impl OptionFlags {
    pub fn set_pairs(&mut self, pairs: &[(&str, &str)]) -> Result<(), Error> {
        let flat = pairs.iter().flat_map(|(key, value)| [key.to_string(), value.to_string()]).collect();
        Ok(ffi::option_flags_set_pairs(self.raw.pin_mut(), flat)?)
    }
}
impl Clone for OptionFlags { fn clone(&self) -> Self { self.clone_flags() } }
impl PartialEq for OptionFlags { fn eq(&self, other: &Self) -> bool { self.equals(other) } }
impl OptionFlags {
    pub fn find(&self, key: &str) -> Option<(String, String)> { self.iter().into_iter().find(|(candidate, _)| candidate == key) }
}

impl DataStream {
    pub fn element_type(&self) -> String { ffi::data_stream_element_type(&self.raw) }
}
impl Clone for DataStream { fn clone(&self) -> Self { Self { graph: self.graph.clone(), raw: ffi::data_stream_clone(&self.raw) } } }

impl Engine {
    /// Connect a HostFunction closure. Pointer addresses are valid only for the callback invocation.
    pub fn connect_host_function<F>(&mut self, handle: &str, index: u32, callback: F) -> Result<(), Error>
    where F: FnMut(&[usize], &mut [usize]) + Send + std::any::Any {
        let error = poplar_sys::new_callback_error();
        let state = poplar_sys::bridge::core_runtime::leak_host_callback(callback, error.clone());
        ffi::engine_connect_host_function(self.raw.pin_mut(), handle, index, state)?;
        self.callback_errors.push(error);
        Ok(())
    }
}

pub struct RemoteBuffer { pub(crate) raw: poplar_sys::UniquePtr<ffi::RemoteBuffer>, graph: crate::graph::GraphCell }
impl RemoteBuffer {
    pub fn new(graph: &crate::graph::Graph) -> Self { Self { raw: ffi::remote_buffer_new(), graph: graph.cell.clone() } }
    pub fn handle(&self) -> String { ffi::remote_buffer_handle(&self.raw) }
    pub fn ipu_to_host_stream(&self) -> DataStream { DataStream { graph: self.graph.clone(), raw: ffi::remote_buffer_ipu_to_host_stream(&self.raw) } }
    pub fn host_to_ipu_stream(&self) -> DataStream { DataStream { graph: self.graph.clone(), raw: ffi::remote_buffer_host_to_ipu_stream(&self.raw) } }
    pub fn num_elements(&self) -> usize { ffi::remote_buffer_num_elements(&self.raw) }
    pub fn repeats(&self) -> usize { ffi::remote_buffer_repeats(&self.raw) }
    pub fn element_type(&self) -> String { ffi::remote_buffer_element_type(&self.raw) }
    pub fn is_rearranged_on_host(&self) -> bool { ffi::remote_buffer_rearrange_on_host(&self.raw) }
    pub fn is_optimised_for_memory(&self) -> bool { ffi::remote_buffer_optimised_for_memory(&self.raw) }
}
impl Clone for RemoteBuffer { fn clone(&self) -> Self { Self { raw: ffi::remote_buffer_clone(&self.raw), graph: self.graph.clone() } } }
impl PartialEq for RemoteBuffer { fn eq(&self, other: &Self) -> bool { ffi::remote_buffer_equal(&self.raw, &other.raw) } }
impl Engine {
    pub fn copy_from_remote_buffer<T: crate::element::Element>(&mut self, buffer: &RemoteBuffer, repeat: u64, replica: u32, output: &mut [T]) -> Result<(), Error> {
        if output.len() != buffer.num_elements() { return Err(Error::invalid_input("remote buffer element count does not match output length")); }
        let mut bytes = vec![0u8; output.len() * T::SIZE];
        ffi::engine_copy_from_remote_buffer(self.raw.pin_mut(), &buffer.raw, &mut bytes, T::CODE, repeat, replica)?;
        T::decode(&bytes, output);
        Ok(())
    }
    pub fn copy_to_remote_buffer<T: crate::element::Element>(&mut self, buffer: &RemoteBuffer, repeat: u64, replica: u32, input: &[T]) -> Result<(), Error> {
        if input.len() != buffer.num_elements() { return Err(Error::invalid_input("remote buffer element count does not match input length")); }
        let bytes = T::encode(input);
        Ok(ffi::engine_copy_to_remote_buffer(self.raw.pin_mut(), &buffer.raw, &bytes, T::CODE, repeat, replica)?)
    }
}

impl TimerTimePoint { pub fn new() -> Self { Self { raw: ffi::timer_time_point_new() } } }
pub struct TimerTimePoint { raw: poplar_sys::UniquePtr<ffi::TimerTimePoint> }
impl Engine {
    pub fn from_executable(executable: &Executable, flags: &OptionFlags) -> Result<Self, Error> {
        Ok(Self { raw: ffi::engine_from_executable(&executable.raw, &flags.raw)?, device: None, callback_errors: Vec::new() })
    }
    pub fn prepare_with_options(&mut self, device: &Device, options: &RuntimeOptions) -> Result<(), Error> { Ok(ffi::engine_prepare_runtime(self.raw.pin_mut(), &device.inner.raw, &options.raw)?) }
    pub fn run_with_options(&mut self, program: u32, debug_name: &str, options: &RuntimeOptions) -> Result<(), Error> { ffi::engine_run_runtime(self.raw.pin_mut(), program, debug_name, &options.raw)?; check_engine_callback_errors(self) }
    pub fn load_and_run(&mut self, device: &Device, program: u32) -> Result<(), Error> { Ok(ffi::engine_load_and_run(self.raw.pin_mut(), &device.inner.raw, program)?) }
    pub fn disable_execution_profiling(&mut self) { ffi::engine_disable_execution_profiling(self.raw.pin_mut()); }
    pub fn enable_execution_profiling(&mut self) { ffi::engine_enable_execution_profiling(self.raw.pin_mut()); }
    pub fn report_intervals(&mut self) -> String { ffi::engine_report_intervals(self.raw.pin_mut()) }
    pub fn get_time_stamp(&mut self) -> TimerTimePoint { TimerTimePoint { raw: ffi::engine_get_timestamp(self.raw.pin_mut()) } }
    pub fn report_timing(start: &TimerTimePoint, end: &TimerTimePoint) -> String { ffi::engine_report_timing(&start.raw, &end.raw) }
}

pub fn compile_graph<F>(graph: &crate::graph::Graph, programs: &[crate::core_types::Program], flags: &OptionFlags, preallocations: Option<&Preallocations>, check_option_flags: bool, context: &DebugContext, progress: F) -> Result<Executable, Error>
where F: FnMut(i32, i32) + Send + std::any::Any {
    let addresses = programs.iter().map(|program| program.as_ref().map(|value| value as *const ffi::Program as usize).ok_or_else(|| Error::invalid_input("null program pointer"))).collect::<Result<Vec<_>, _>>()?;
    let state = poplar_sys::new_callback_error();
    let progress_state = poplar_sys::bridge::core_runtime::leak_progress_callback(progress, state);
    let raw_graph = graph.cell.borrow();
    let raw = match (preallocations, check_option_flags) {
        (None, false) => ffi::compile_graph(&raw_graph, &addresses, &flags.raw, progress_state, &context.raw)?,
        (None, true) => ffi::compile_graph_checked(&raw_graph, &addresses, true, &flags.raw, progress_state, &context.raw)?,
        (Some(pre), false) => ffi::compile_graph_preallocated(&raw_graph, &addresses, &pre.raw, &flags.raw, progress_state, &context.raw)?,
        (Some(pre), true) => ffi::compile_graph_preallocated_checked(&raw_graph, &addresses, &pre.raw, true, &flags.raw, progress_state, &context.raw)?,
    };
    Ok(Executable { raw })
}

fn check_engine_callback_errors(engine: &Engine) -> Result<(), Error> {
    for slot in &engine.callback_errors {
        let guard = slot.lock().map_err(|_| Error::callback_failed("stream callback state poisoned".to_owned()))?;
        if let Some(message) = guard.as_ref() { return Err(Error::callback_failed(message.clone())); }
    }
    Ok(())
}
impl std::hash::Hash for EngineOptions {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) { state.write_usize(self.hash()); }
}

impl Engine {
    pub fn compile_programs<F>(graph: &crate::graph::Graph, programs: &[crate::core_types::Program], flags: &OptionFlags, preallocations: Option<&Preallocations>, check_option_flags: bool, context: &DebugContext, progress: F) -> Result<Self, Error>
    where F: FnMut(i32, i32) + Send + std::any::Any {
        let executable = compile_graph(graph, programs, flags, preallocations, check_option_flags, context, progress)?;
        Self::from_executable(&executable, flags)
    }
    pub fn compile_program<F>(graph: &crate::graph::Graph, program: &crate::core_types::Program, flags: &OptionFlags, context: &DebugContext, progress: F) -> Result<Self, Error>
    where F: FnMut(i32, i32) + Send + std::any::Any {
        Self::compile_programs(graph, std::slice::from_ref(program), flags, None, false, context, progress)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StorageInfo { pub start_offset: u64, pub length: u32 }
pub struct VertexEdgeInfo { raw: poplar_sys::UniquePtr<ffi::VertexEdgeInfo> }
impl VertexEdgeInfo {
    pub fn new() -> Self { Self { raw: ffi::vertex_edge_info_new() } }
    pub fn add_storage(&mut self, field: &str, value: StorageInfo) { ffi::vertex_edge_info_add(self.raw.pin_mut(), field, value.start_offset, value.length); }
    pub fn storage(&self) -> Vec<(String, Vec<StorageInfo>)> {
        ffi::vertex_edge_info_fields(&self.raw).into_iter().map(|field| {
            let raw = ffi::vertex_edge_info_storage(&self.raw, &field);
            let mut values = raw.into_iter();
            let mut entries = Vec::new();
            while let (Some(start_offset), Some(length)) = (values.next(), values.next()) { entries.push(StorageInfo { start_offset, length: length as u32 }); }
            (field, entries)
        }).collect()
    }
}
pub type ProgressFunc = Box<dyn FnMut(i32, i32) + Send>;

impl Engine {
    pub fn with_print_stream<R, F>(&mut self, operation: F) -> Result<(R, String), Error>
    where F: FnOnce(&mut Engine) -> Result<R, Error> {
        let capture = ffi::engine_capture_print_stream(self.raw.pin_mut())?;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| operation(self)));
        ffi::engine_reset_print_stream(self.raw.pin_mut());
        let output = ffi::print_stream_capture_text(&capture);
        match result { Ok(value) => value.map(|value| (value, output)), Err(payload) => std::panic::resume_unwind(payload) }
    }
    pub fn with_print_tensor_stream<R, F>(&mut self, operation: F) -> Result<(R, String), Error>
    where F: FnOnce(&mut Engine) -> Result<R, Error> {
        let capture = ffi::engine_capture_print_tensor_stream(self.raw.pin_mut())?;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| operation(self)));
        ffi::engine_reset_print_tensor_stream(self.raw.pin_mut());
        let output = ffi::print_stream_capture_text(&capture);
        match result { Ok(value) => value.map(|value| (value, output)), Err(payload) => std::panic::resume_unwind(payload) }
    }
}

pub fn compile_module<F>(graph: &crate::graph::Graph, program: &crate::core_types::Program, flags: &OptionFlags, preallocations: Option<&Preallocations>, context: &DebugContext, progress: F) -> Result<Module, Error>
where F: FnMut(i32, i32) + Send + std::any::Any {
    let address = program.as_ref().map(|value| value as *const poplar_sys::bridge::core_types::ffi::Program as usize).ok_or_else(|| Error::invalid_input("null program pointer"))?;
    let state = poplar_sys::new_callback_error();
    let progress_state = poplar_sys::bridge::core_runtime::leak_progress_callback(progress, state);
    let raw_graph = graph.cell.borrow();
    let raw = match preallocations {
        Some(pre) => ffi::compile_module_preallocated(&raw_graph, address, &pre.raw, &flags.raw, progress_state, &context.raw)?,
        None => ffi::compile_module(&raw_graph, address, &flags.raw, progress_state, &context.raw)?,
    };
    Ok(Module { raw })
}

pub struct ResumableStreamCallback { raw: poplar_sys::UniquePtr<ffi::ResumableControl>, error: poplar_sys::CallbackError }
// SAFETY: C++ notify is synchronized by Poplar; the Rust callback is Send and serialized, and its error is Mutex-protected.
unsafe impl Send for ResumableStreamCallback {}
impl ResumableStreamCallback {
    pub fn new<F>(nbytes: usize, callback: F) -> Self where F: FnMut(&mut [u8]) -> bool + Send + std::any::Any {
        let error = poplar_sys::new_callback_error();
        let state = poplar_sys::bridge::core_runtime::leak_resumable_callback(callback, error.clone());
        Self { raw: ffi::resumable_control_new(state, nbytes), error }
    }
    pub fn notify(&mut self) { ffi::resumable_control_notify(self.raw.pin_mut()); }
    pub fn is_awaiting(&self) -> bool { ffi::resumable_control_is_awaiting(&self.raw) }
    pub fn connect(&self, engine: &mut Engine, handle: &str) -> Result<(), Error> {
        ffi::engine_connect_resumable_stream(engine.raw.pin_mut(), handle, &self.raw)?;
        engine.callback_errors.push(self.error.clone());
        Ok(())
    }
}

impl Engine {
    /// Connects a typed circular buffer. Keep the buffer alive and unmoved until the next run returns.
    pub fn connect_stream<T: crate::element::Element>(&mut self, handle: &str, buffer: &mut [T]) -> Result<(), Error> {
        if T::CODE == 0 { return Err(Error::invalid_input("bool stream buffers require connect_stream_bytes")); }
        let byte_len = buffer.len().checked_mul(T::SIZE).ok_or_else(|| Error::invalid_input("stream byte length overflow"))?;
        // SAFETY: Element is sealed to contiguous primitive representations; byte_len is the checked backing slice size.
        let bytes = unsafe { std::slice::from_raw_parts_mut(buffer.as_mut_ptr().cast::<u8>(), byte_len) };
        Ok(poplar_sys::ffi::engine_connect_stream_bytes(self.raw.pin_mut(), handle, bytes)?)
    }
    /// Connects a typed fixed-address stream buffer. Keep the buffer alive and unmoved until the next run returns.
    pub fn connect_stream_fixed<T: crate::element::Element>(&mut self, handle: &str, buffer: &mut [T]) -> Result<(), Error> {
        if T::CODE == 0 { return Err(Error::invalid_input("bool stream buffers require connect_stream_bytes")); }
        let byte_len = buffer.len().checked_mul(T::SIZE).ok_or_else(|| Error::invalid_input("stream byte length overflow"))?;
        // SAFETY: Element is sealed to contiguous primitive representations; byte_len is the checked backing slice size.
        let bytes = unsafe { std::slice::from_raw_parts_mut(buffer.as_mut_ptr().cast::<u8>(), byte_len) };
        Ok(ffi::engine_connect_stream_fixed(self.raw.pin_mut(), handle, bytes)?)
    }
    pub fn connect_stream_to_callback_indexed<F>(&mut self, handle: &str, index: u32, nbytes: usize, callback: F) -> Result<(), Error>
    where F: FnMut(&mut [u8]) + Send + std::any::Any {
        let error = poplar_sys::new_callback_error();
        let state = poplar_sys::bridge::core_runtime::leak_device_to_host_callback(callback, error.clone());
        ffi::engine_connect_stream_d2h_indexed(self.raw.pin_mut(), handle, index, nbytes, state)?;
        self.callback_errors.push(error);
        Ok(())
    }
}

impl Engine {
    pub fn connect_stream_to_resumable_callback(&mut self, handle: &str, callback: &ResumableStreamCallback) -> Result<(), Error> {
        ffi::engine_connect_resumable_stream(self.raw.pin_mut(), handle, &callback.raw)?;
        self.callback_errors.push(callback.error.clone());
        Ok(())
    }
}


pub type ProfileValueBoolean = bool;
pub type ProfileValueNumber = f64;
pub type ProfileValueString = String;
pub struct ProfileVector { raw: poplar_sys::UniquePtr<ffi::ProfileVector> }
pub struct ProfileMap { raw: poplar_sys::UniquePtr<ffi::ProfileMap> }
pub type ProfileValueVector = ProfileVector;
pub type ProfileValueMap = ProfileMap;
impl ProfileValue {
    pub fn new() -> Self { Self { raw: own_profile_value(ffi::profile_value_new_default()) } }
    pub fn vector(value: &ProfileVector) -> Self { Self { raw: own_profile_value(ffi::profile_value_new_vector(&value.raw)) } }
    pub fn map(value: &ProfileMap) -> Self { Self { raw: own_profile_value(ffi::profile_value_new_map(&value.raw)) } }
    pub fn get_or_null(&self, key: &str) -> Option<Self> { let raw=ffi::profile_value_get_or_null(&self.raw,key); if raw.is_null() { None } else { Some(Self { raw: own_profile_value(raw) }) } }
    pub fn as_vector(&self) -> Result<ProfileVector, Error> { Ok(ProfileVector { raw: ffi::profile_value_as_vector(&self.raw)? }) }
    pub fn as_map(&self) -> Result<ProfileMap, Error> { Ok(ProfileMap { raw: ffi::profile_value_as_map(&self.raw)? }) }
    pub fn to_uint_vector(&self) -> Result<Vec<u64>, Error> { Ok(ffi::profile_value_to_uint_vector(&self.raw)?) }
}
impl ProfileValue {
    pub fn sum_double(&self) -> Result<f64, Error> { Ok(ffi::profile_value_sum_double(&self.raw)?) }
    pub fn sum_int(&self) -> Result<i64, Error> { Ok(ffi::profile_value_sum_int(&self.raw)?) }
    pub fn sum_uint(&self) -> Result<u64, Error> { Ok(ffi::profile_value_sum_uint(&self.raw)?) }
    pub fn sum_2d_int(&self) -> Result<i64, Error> { Ok(ffi::profile_value_sum_2d_int(&self.raw)?) }
    pub fn sum_2d_uint(&self) -> Result<u64, Error> { Ok(ffi::profile_value_sum_2d_uint(&self.raw)?) }
    pub fn to_json_pretty(&self, pretty: bool) -> String { ffi::profile_value_to_json_pretty(&self.raw, pretty) }
    pub fn to_cbor(&self, with_tag: bool) -> Vec<u8> { ffi::profile_value_to_cbor(&self.raw, with_tag) }
}
impl ProfileValue {
    pub fn assign_bool(&mut self, value: bool) { ffi::profile_value_assign_bool(self.raw.pin_mut(), value); }
    pub fn assign_number(&mut self, value: f64) { ffi::profile_value_assign_number(self.raw.pin_mut(), value); }
    pub fn assign_string(&mut self, value: &str) { ffi::profile_value_assign_string(self.raw.pin_mut(), value); }
    pub fn assign_vector(&mut self, value: &ProfileVector) { ffi::profile_value_assign_vector(self.raw.pin_mut(), &value.raw); }
    pub fn assign_map(&mut self, value: &ProfileMap) { ffi::profile_value_assign_map(self.raw.pin_mut(), &value.raw); }
}
impl Default for ProfileValue { fn default() -> Self { Self::new() } }
impl Clone for ProfileValue { fn clone(&self) -> Self { Self { raw: own_profile_value(ffi::profile_value_clone(&self.raw)) } } }
impl PartialEq for ProfileValue { fn eq(&self, other: &Self) -> bool { ffi::profile_value_equal(&self.raw, &other.raw) } }
impl std::fmt::Display for ProfileValue { fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.to_json()) } }
impl ProfileVector {
    pub fn len(&self) -> usize { ffi::profile_vector_size(&self.raw) }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    pub fn get(&self, index: usize) -> Result<ProfileValue, Error> { Ok(ProfileValue { raw: own_profile_value(ffi::profile_vector_get(&self.raw, index)?) }) }
}
impl ProfileMap {
    pub fn len(&self) -> usize { ffi::profile_map_size(&self.raw) }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    pub fn keys(&self) -> Vec<String> { ffi::profile_map_keys(&self.raw) }
    pub fn get(&self, key: &str) -> Result<ProfileValue, Error> { Ok(ProfileValue { raw: own_profile_value(ffi::profile_map_get(&self.raw, key)?) }) }
}
pub fn print_execution_summary(database_path: &str, options: &OptionFlags) -> String { ffi::profile_value_print_execution_summary(database_path, &options.raw) }
pub fn print_profile_summary(database_path: &str, options: &OptionFlags) -> String { ffi::profile_value_print_profile_summary(database_path, &options.raw) }

impl ProfileVector {
    pub fn new() -> Self { Self { raw: ffi::profile_vector_new() } }
    pub fn push(&mut self, value: &ProfileValue) { ffi::profile_vector_push(self.raw.pin_mut(), &value.raw); }
}
impl ProfileMap {
    pub fn new() -> Self { Self { raw: ffi::profile_map_new() } }
    pub fn insert(&mut self, key: &str, value: &ProfileValue) { ffi::profile_map_insert(self.raw.pin_mut(), key, &value.raw); }
}

#[cfg(test)]
mod profile_value_tests {
    use super::{ProfileMap, ProfileValue, ProfileVector};
    #[test]
    fn profile_value_vector_and_map_accessors_round_trip() {
        let mut vector = ProfileVector::new();
        vector.push(&ProfileValue::number(1.0));
        vector.push(&ProfileValue::number(2.0));
        let value = ProfileValue::vector(&vector);
        assert_eq!(value.len().expect("vector length"), 2);
        assert_eq!(value.sum_double().expect("sum"), 3.0);
        assert_eq!(value.index(1).expect("index").as_f64().expect("number"), 2.0);
        let mut map = ProfileMap::new();
        map.insert("answer", &ProfileValue::number(42.0));
        let value = ProfileValue::map(&map);
        assert_eq!(value.get("answer").expect("map entry").as_int().expect("integer"), 42);
        assert!(value.get_or_null("missing").is_none());
        assert!(value == value.clone());
    }
}

pub struct SourceLocationOwned { raw: poplar_sys::UniquePtr<ffi::SourceLocationHolder> }
impl SourceLocationOwned {
    pub fn new(function: &str, file: &str, line: u32) -> Self { Self { raw: ffi::source_location_holder_new(function, file, line) } }
    pub fn function_name(&self) -> String { ffi::source_location_holder_function(&self.raw) }
    pub fn file_name(&self) -> String { ffi::source_location_holder_file(&self.raw) }
    pub fn line_number(&self) -> u32 { ffi::source_location_holder_line(&self.raw) }
}
impl DebugContext {
    pub fn from_source_location(location: &SourceLocation) -> Self { Self { raw: ffi::debug_context_from_source_location(&location.raw) } }
    pub fn with_source_location(&self, location: &SourceLocationOwned) -> Self { Self { raw: ffi::debug_context_with_source_location(&self.raw, &location.raw) } }
}
impl Clone for DebugNameAndId { fn clone(&self) -> Self { Self { raw: ffi::debug_name_and_id_clone(&self.raw) } } }
impl SourceLocation { pub fn empty() -> Self { Self { raw: ffi::source_location_default() } } }
impl SourceLocationOwned { pub fn current_at(function: &str, file: &str, line: u32) -> Self { Self { raw: ffi::source_location_holder_current_at(function, file, line) } } }

pub struct ModuleSegment { pub tile: usize, pub address: usize, pub file_size: usize, pub memory_size: Option<usize>, pub data_address: usize }
pub type ModuleSegmentCallback = Box<dyn FnMut(ModuleSegment) + Send>;
impl Module {
    pub fn for_each_segment<F>(&self, mut callback: F) -> Result<(), Error>
    where F: FnMut(ModuleSegment) + Send + std::any::Any {
        let error = poplar_sys::new_callback_error();
        let state = poplar_sys::bridge::core_runtime::leak_module_segment_callback(move |tile,address,file_size,memory_size,data_address| callback(ModuleSegment {tile,address,file_size,memory_size,data_address}), error.clone());
        Ok(ffi::module_for_each_segment(&self.raw, state)?)
    }
    pub fn for_each_loadable_segment<F>(&self, mut callback: F) -> Result<(), Error>
    where F: FnMut(ModuleSegment) + Send + std::any::Any {
        let error = poplar_sys::new_callback_error();
        let state = poplar_sys::bridge::core_runtime::leak_module_segment_callback(move |tile,address,file_size,memory_size,data_address| callback(ModuleSegment {tile,address,file_size,memory_size,data_address}), error.clone());
        Ok(ffi::module_for_each_loadable_segment(&self.raw, state)?)
    }
}
impl Clone for Preallocations { fn clone(&self) -> Self { Self { raw: ffi::preallocations_clone(&self.raw) } } }
impl Clone for RuntimeOptions { fn clone(&self) -> Self { Self { raw: ffi::runtime_options_clone(&self.raw) } } }
impl std::hash::Hash for RuntimeOptions { fn hash<H: std::hash::Hasher>(&self, state: &mut H) { state.write_usize(ffi::runtime_options_hash(&self.raw)); } }
impl Clone for PrintTensorFmt { fn clone(&self) -> Self { Self { raw: ffi::print_tensor_fmt_clone(&self.raw) } } }
impl Executable { pub fn new() -> Self { Self { raw: ffi::executable_new() } } }

fn own_tensor(raw: *mut ffi::Tensor) -> poplar_sys::UniquePtr<ffi::Tensor> {
    // SAFETY: cycleStamp creates one fresh Tensor with C++ new for each returned address.
    unsafe { poplar_sys::UniquePtr::from_raw(raw) }
}
pub fn cycle_stamp_many(graph: &crate::graph::Graph, sequence: &mut crate::program::Sequence, tiles: &[u32], sync_type: crate::core_types::SyncType, context: &DebugContext) -> Result<Vec<crate::graph::Tensor>, Error> {
    if !std::rc::Rc::ptr_eq(&graph.cell, &sequence.graph) { return Err(Error::foreign_graph()); }
    let addresses = ffi::graph_cycle_stamp_many(graph.cell.borrow_mut().pin_mut(), sequence.raw.pin_mut(), tiles, sync_type as u32, &context.raw)?;
    Ok(addresses.into_iter().map(|address| crate::graph::Tensor { graph: graph.cell.clone(), raw: own_tensor(address as *mut ffi::Tensor) }).collect())
}

impl Engine {
    pub fn connect_stream_with_metadata_callback<F>(&mut self, handle: &str, nbytes: usize, mut callback: F) -> Result<(), Error>
    where F: FnMut(&mut [u8]) -> (QuarterFormat, i8) + Send + std::any::Any {
        let error=poplar_sys::new_callback_error();
        let state=poplar_sys::bridge::core_runtime::leak_metadata_callback(move |buffer| { let (format,scale)=callback(buffer); (format.raw(),scale) }, error.clone());
        ffi::engine_connect_stream_metadata(self.raw.pin_mut(), handle, nbytes, state)?;
        self.callback_errors.push(error);
        Ok(())
    }
}

impl Engine {
    pub fn read_quarter(&mut self, handle: &str, metadata: &mut crate::quarter::QuarterMetadata, bytes: &mut [u8]) -> Result<(), Error> { Ok(ffi::engine_read_quarter(self.raw.pin_mut(), handle, metadata.raw.pin_mut(), bytes)?) }
    pub fn write_quarter(&mut self, handle: &str, metadata: &crate::quarter::QuarterMetadata, bytes: &[u8]) -> Result<(), Error> { Ok(ffi::engine_write_quarter(self.raw.pin_mut(), handle, &metadata.raw, bytes)?) }
    pub fn connect_quarter_stream(&mut self, handle: &str, metadata: &[crate::quarter::QuarterMetadata], bytes: &mut [u8]) -> Result<(), Error> {
        let addresses = metadata.iter().map(|m| m.raw.as_ref().map(|v| v as *const _ as usize).ok_or_else(|| Error::invalid_input("null quarter metadata"))).collect::<Result<Vec<_>, _>>()?;
        Ok(ffi::engine_connect_quarter_stream(self.raw.pin_mut(), handle, &addresses, bytes)?)
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StreamCallbackResult { Success, NotAvailable }

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum EngineErrorCode { None=0, Unknown=1, Trap=2, FloatingPointInvalidOperation=3, FloatingPointDivideByZero=4, FloatingPointOverflow=5, TileMemoryBankConflict=6, InvalidExchangeConfiguration=7, InvalidAddress=8, InvalidOperand=9, InvalidProgramCounter=10, InvalidInstruction=11, ExchangeError=12, MemoryError=13, IpuSoftError=14, LinkDown=15, HostLinkDown=16, HostSyncTimeout=17, IpuMemoryFailure=18 }
pub struct ErrorLocation { raw: usize }
impl ErrorLocation {
    pub fn new() -> Self {
        // SAFETY: the C++ factory returns a fresh ErrorLocation allocated by new.
        Self { raw: unsafe { ffi::error_location_new() } }
    }
    pub fn is_valid(&self) -> bool {
        // SAFETY: self.raw is owned and initialized by the ErrorLocation constructor/list wrapper.
        unsafe { ffi::error_location_is_valid(self.raw) }
    }
    pub fn tile(&self) -> u32 {
        // SAFETY: self.raw is owned and initialized by the ErrorLocation constructor/list wrapper.
        unsafe { ffi::error_location_tile(self.raw) }
    }
}
impl Drop for ErrorLocation {
    fn drop(&mut self) {
        // SAFETY: self uniquely owns this C++ ErrorLocation allocation.
        unsafe { ffi::error_location_delete(self.raw); }
    }
}
impl PartialEq for ErrorLocation {
    fn eq(&self, other: &Self) -> bool {
        // SAFETY: both addresses are live ErrorLocation instances owned by their wrappers.
        unsafe { ffi::error_location_equal(self.raw, other.raw) }
    }
}
pub struct ErrorLocationList { raw: poplar_sys::UniquePtr<ffi::ErrorLocationList> }
impl ErrorLocationList {
    pub fn len(&self) -> usize { ffi::error_location_list_size(&self.raw) }
    pub fn is_empty(&self) -> bool { self.len()==0 }
    pub fn get(&self, index: usize) -> Result<ErrorLocation, Error> {
        if index >= self.len() { return Err(Error::invalid_input("error location index out of range")); }
        // SAFETY: index is checked against the owned C++ list; the C++ function returns a new copy allocated by new.
        Ok(ErrorLocation { raw: unsafe { ffi::error_location_list_get(&self.raw,index) } })
    }
}
impl Engine {
    pub fn insert_simulated_error(&mut self, code: EngineErrorCode, location: &ErrorLocation) -> Result<(), Error> {
        // SAFETY: location.raw is owned and valid for the synchronous C++ call.
        let _: () = unsafe { ffi::engine_insert_simulated_error(self.raw.pin_mut(), code as u32, location.raw)? };
        Ok(())
    }
    pub fn erase_simulated_error(&mut self, location: &ErrorLocation) -> Result<(), Error> {
        // SAFETY: location.raw is owned and valid for the synchronous C++ call.
        let _: () = unsafe { ffi::engine_erase_simulated_error(self.raw.pin_mut(), location.raw)? };
        Ok(())
    }
    pub fn clear_simulated_errors(&mut self) -> Result<(), Error> { Ok(ffi::engine_clear_simulated_errors(self.raw.pin_mut())?) }
    pub fn simulated_error_locations(&self, program: u32, tile: u32) -> ErrorLocationList { ErrorLocationList { raw: ffi::engine_simulated_error_locations(&self.raw, program, tile) } }
    pub fn simulated_error_locations_for_vertex(&self, name: &str, tile: u32) -> ErrorLocationList { ErrorLocationList { raw: ffi::engine_vertex_error_locations(&self.raw, name, tile) } }
}

pub struct Report { raw: poplar_sys::UniquePtr<ffi::Report> }
impl Report { pub fn to_string(&self) -> String { ffi::engine_report_to_string(&self.raw) } }
impl Engine {
    /// Reset the execution profile. Prefer PVA report APIs for new code.
    pub fn reset_execution_profile(&mut self) -> Result<(), Error> { Ok(ffi::engine_reset_execution_profile(self.raw.pin_mut())?) }
    pub fn get_report(&mut self, report_execution: bool) -> Result<Report, Error> { Ok(Report { raw: ffi::engine_get_report(self.raw.pin_mut(), report_execution)? }) }
}
