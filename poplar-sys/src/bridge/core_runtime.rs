//! Core runtime bridge.
use std::any::Any;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Mutex;

pub type CallbackError = std::sync::Arc<Mutex<Option<String>>>;
type DeviceToHostFn = Box<dyn FnMut(&mut [u8]) + Send>;
struct DeviceToHostState { callback: DeviceToHostFn, error: CallbackError }

pub fn leak_device_to_host_callback<F>(callback: F, error: CallbackError) -> usize
where F: FnMut(&mut [u8]) + Send + Any {
    Box::into_raw(Box::new(DeviceToHostState { callback: Box::new(callback), error })) as usize
}

pub fn d2h_callback_fill(state: usize, buffer: &mut [u8]) -> bool {
    // SAFETY: state is created by leak_device_to_host_callback and freed exactly once by C++.
    let state = unsafe { &mut *(state as *mut DeviceToHostState) };
    if state.error.lock().map(|e| e.is_some()).unwrap_or(true) { return false; }
    match catch_unwind(AssertUnwindSafe(|| (state.callback)(buffer))) {
        Ok(()) => true,
        Err(payload) => {
            let message = if let Some(s) = payload.downcast_ref::<&str>() { (*s).to_owned() }
                else if let Some(s) = payload.downcast_ref::<String>() { s.clone() }
                else { "device-to-host stream callback panicked".to_owned() };
            if let Ok(mut error) = state.error.lock() { *error = Some(message); }
            false
        }
    }
}

pub fn d2h_callback_drop(state: usize) {
    // SAFETY: matches the unique Box leaked by leak_device_to_host_callback.
    drop(unsafe { Box::from_raw(state as *mut DeviceToHostState) });
}

#[cxx::bridge(namespace = "poplar_shim::core_runtime")]
pub mod ffi {
    unsafe extern "C++" {
        include!("error.h"); include!("core_runtime.h");
        include!("types.h");
        #[namespace = "poplar"] type Graph = crate::ffi::Graph;
        #[namespace = "poplar"] type Tensor = crate::ffi::Tensor;
        #[namespace = "poplar::program"] type Sequence = crate::ffi::Sequence;
        #[namespace = "poplar"] type OptionFlags = crate::ffi::OptionFlags;
        #[namespace = "poplar"] type DataStream = crate::ffi::DataStream;
        #[namespace = "poplar"] type Engine = crate::ffi::Engine;
        #[namespace = "poplar"] type Device = crate::ffi::Device;
        #[namespace = "poplar"] type Executable;
        #[namespace = "poplar"] type DebugNameAndId;
        #[namespace = "poplar"] type RemoteBuffer;
        #[namespace = "poplar::program"] type Program = crate::bridge::core_types::ffi::Program;
        type TimerTimePoint;
        #[namespace = "poplar"] type VertexEdgeInfo;
        type PrintStreamCapture;
        type ResumableControl;
        type SourceLocationHolder;
        #[namespace = "poplar"] type DebugContext;
        #[namespace = "poplar"] type ProfileValue = crate::ffi::ProfileValue;
        type ProfileVector;
        type ProfileMap;
        #[namespace = "poplar"] type Target = crate::ffi::Target;
        #[namespace = "poplar"] type Module;
        #[namespace = "poplar"] type Preallocations;
        #[namespace = "poplar"] type EngineOptions;
        #[namespace = "poplar"] type RuntimeOptions;
        #[namespace = "poplar"] type PrintTensorFmt;
        #[namespace = "poplar"] type QuarterMetadata = crate::ffi::QuarterMetadata;
        #[namespace = "poplar"] type DebugInfo;
        #[namespace = "poplar"] type SourceLocation;
        type ErrorLocationList;
        #[namespace = "pva"] type Report;
        #[namespace = "poplar"] type DeviceManager;
        type DeviceList;
        #[namespace = "poplar"] type IPUModel;
        fn ipu_model_new(version: &str) -> Result<UniquePtr<IPUModel>>;
        fn ipu_model_equal(a: &IPUModel, b: &IPUModel) -> bool;
        fn ipu_model_not_equal(a: &IPUModel, b: &IPUModel) -> bool;
        fn ipu_model_version(model: &IPUModel) -> String;
        fn ipu_model_num_ipus(model: &IPUModel) -> u32;
        fn ipu_model_set_num_ipus(model: Pin<&mut IPUModel>, value: u32);
        fn ipu_model_tiles_per_ipu(model: &IPUModel) -> u32;
        fn ipu_model_set_tiles_per_ipu(model: Pin<&mut IPUModel>, value: u32);
        fn ipu_model_compile_ipu_code(model: &IPUModel) -> bool;
        fn ipu_model_set_compile_ipu_code(model: Pin<&mut IPUModel>, value: bool);
        fn ipu_model_relative_sync_delay(model: &IPUModel) -> u32;
        fn ipu_model_set_relative_sync_delay(model: Pin<&mut IPUModel>, value: u32) -> Result<()>;
        fn ipu_model_create_device(model: &IPUModel, options: &OptionFlags, accurate_half: bool, device_manager_id: u32) -> Result<UniquePtr<Device>>;
        fn device_driver_version(device: &Device) -> Result<Vec<u32>>;
        fn device_supports_remote_buffers(device: &Device) -> Result<bool>;
        fn device_has_gateway(device: &Device) -> Result<bool>;
        fn device_attributes(device: &Device) -> Result<Vec<String>>;
        fn device_attribute(device: &Device, id: u32) -> Result<String>;
        fn device_numa_topology(device: &Device) -> Result<Vec<i32>>;
        fn device_numa_nodes_used_for_ipus(device: &Device) -> Result<Vec<i32>>;
        fn device_driver_ids(device: &Device) -> Result<Vec<u32>>;
        fn device_reset(device: &Device) -> Result<()>;
        fn device_create_virtual(device: Pin<&mut Device>, tiles_per_ipu: u32) -> Result<UniquePtr<Device>>;
        fn device_create_cpu(num_ipus: u32) -> Result<UniquePtr<Device>>;
        fn device_create_simulator(target: &Target, options: &OptionFlags) -> Result<UniquePtr<Device>>;
        fn device_manager_create() -> Result<UniquePtr<DeviceManager>>;
        fn device_manager_num_devices(manager: &DeviceManager) -> Result<usize>;
        fn device_manager_get_device(manager: &DeviceManager, id: u32, options: &OptionFlags) -> Result<UniquePtr<Device>>;
        fn device_manager_get_devices(manager: &DeviceManager, options: &OptionFlags) -> Result<UniquePtr<DeviceList>>;
        fn device_manager_get_devices_typed(manager: &DeviceManager, target_type: u32, num_ipus: u32, options: &OptionFlags) -> Result<UniquePtr<DeviceList>>;
        fn device_manager_child_device_ids(manager: &DeviceManager, parent_id: u32, num_child_ipus: u32) -> Result<Vec<u32>>;
        fn device_list_size(list: &DeviceList) -> usize;
        fn device_list_take(list: Pin<&mut DeviceList>, index: usize) -> Result<UniquePtr<Device>>;
        fn option_flags_size(flags: &OptionFlags) -> usize;
        fn option_flags_at(flags: &OptionFlags, key: &str) -> Result<String>;
        fn option_flags_clear(flags: Pin<&mut OptionFlags>);
        fn option_flags_entries(flags: &OptionFlags) -> Vec<String>;
        fn option_flags_json(flags: &OptionFlags) -> String;
        fn option_flags_read_json(flags: Pin<&mut OptionFlags>, json: &str) -> Result<()>;
        fn option_flags_contains(flags: &OptionFlags, key: &str) -> bool;
        fn option_flags_equal(a: &OptionFlags, b: &OptionFlags) -> bool;
        fn option_flags_from_pairs(pairs: Vec<String>) -> UniquePtr<OptionFlags>;
        fn option_flags_set_pairs(flags: Pin<&mut OptionFlags>, pairs: Vec<String>) -> Result<()>;
        fn option_flags_read_json_stream(flags: Pin<&mut OptionFlags>, json: &str) -> Result<()>;
        fn option_flags_read_json_env(flags: Pin<&mut OptionFlags>, env_name: &str) -> Result<()>;
        fn option_flags_get_profile_value(flags: &OptionFlags) -> *mut ProfileValue;
        fn data_stream_handle(stream: &DataStream) -> String;
        fn data_stream_num_elements(stream: &DataStream) -> usize;
        fn data_stream_replication_factor(stream: &DataStream) -> u32;
        fn data_stream_type(stream: &DataStream) -> u32;
        fn data_stream_replicated_mode(stream: &DataStream) -> u32;
        fn data_stream_element_type(stream: &DataStream) -> String;
        fn data_stream_clone(stream: &DataStream) -> UniquePtr<DataStream>;
        fn remote_buffer_new() -> UniquePtr<RemoteBuffer>;
        fn remote_buffer_clone(value: &RemoteBuffer) -> UniquePtr<RemoteBuffer>;
        fn remote_buffer_handle(value: &RemoteBuffer) -> String;
        fn remote_buffer_ipu_to_host_stream(value: &RemoteBuffer) -> UniquePtr<DataStream>;
        fn remote_buffer_host_to_ipu_stream(value: &RemoteBuffer) -> UniquePtr<DataStream>;
        fn remote_buffer_num_elements(value: &RemoteBuffer) -> usize;
        fn remote_buffer_repeats(value: &RemoteBuffer) -> usize;
        fn remote_buffer_element_type(value: &RemoteBuffer) -> String;
        fn remote_buffer_rearrange_on_host(value: &RemoteBuffer) -> bool;
        fn remote_buffer_optimised_for_memory(value: &RemoteBuffer) -> bool;
        fn remote_buffer_equal(a: &RemoteBuffer, b: &RemoteBuffer) -> bool;
        fn engine_copy_from_remote_buffer(engine: Pin<&mut Engine>, buffer: &RemoteBuffer, bytes: &mut [u8], code: u8, repeat: u64, replica: u32) -> Result<()>;
        fn engine_copy_to_remote_buffer(engine: Pin<&mut Engine>, buffer: &RemoteBuffer, bytes: &[u8], code: u8, repeat: u64, replica: u32) -> Result<()>;
        fn engine_from_executable(executable: &Executable, flags: &OptionFlags) -> Result<UniquePtr<Engine>>;
        fn engine_prepare_runtime(engine: Pin<&mut Engine>, device: &Device, options: &RuntimeOptions) -> Result<()>;
        unsafe fn error_location_new() -> usize;
        unsafe fn error_location_delete(address: usize);
        unsafe fn error_location_is_valid(address: usize) -> bool;
        unsafe fn error_location_tile(address: usize) -> u32;
        unsafe fn error_location_equal(a: usize, b: usize) -> bool;
        unsafe fn engine_insert_simulated_error(engine: Pin<&mut Engine>, code: u32, location: usize) -> Result<()>;
        unsafe fn engine_erase_simulated_error(engine: Pin<&mut Engine>, location: usize) -> Result<()>;
        fn engine_clear_simulated_errors(engine: Pin<&mut Engine>) -> Result<()>;
        fn engine_simulated_error_locations(engine: &Engine, program: u32, tile: u32) -> UniquePtr<ErrorLocationList>;
        fn engine_vertex_error_locations(engine: &Engine, name: &str, tile: u32) -> UniquePtr<ErrorLocationList>;
        fn engine_reset_execution_profile(engine: Pin<&mut Engine>) -> Result<()>;
        fn engine_get_report(engine: Pin<&mut Engine>, report_execution: bool) -> Result<UniquePtr<Report>>;
        fn engine_report_to_string(value: &Report) -> String;
        fn error_location_list_size(value: &ErrorLocationList) -> usize;
        unsafe fn error_location_list_get(value: &ErrorLocationList, index: usize) -> usize;
        fn engine_run_runtime(engine: Pin<&mut Engine>, program: u32, debug_name: &str, options: &RuntimeOptions) -> Result<()>;
        fn engine_read_quarter(engine: Pin<&mut Engine>, handle: &str, metadata: Pin<&mut QuarterMetadata>, bytes: &mut [u8]) -> Result<()>;
        fn engine_write_quarter(engine: Pin<&mut Engine>, handle: &str, metadata: &QuarterMetadata, bytes: &[u8]) -> Result<()>;
        fn engine_connect_quarter_stream(engine: Pin<&mut Engine>, handle: &str, metadata_addresses: &[usize], bytes: &mut [u8]) -> Result<()>;
        fn engine_load_and_run(engine: Pin<&mut Engine>, device: &Device, program: u32) -> Result<()>;
        fn engine_disable_execution_profiling(engine: Pin<&mut Engine>);
        fn engine_enable_execution_profiling(engine: Pin<&mut Engine>);
        fn engine_report_intervals(engine: Pin<&mut Engine>) -> String;
        fn engine_get_timestamp(engine: Pin<&mut Engine>) -> UniquePtr<TimerTimePoint>;
        fn timer_time_point_new() -> UniquePtr<TimerTimePoint>;
        fn engine_report_timing(start: &TimerTimePoint, end: &TimerTimePoint) -> String;
        fn compile_graph(graph: &Graph, program_addresses: &[usize], flags: &OptionFlags, progress_state: usize, context: &DebugContext) -> Result<UniquePtr<Executable>>;
        fn compile_graph_checked(graph: &Graph, program_addresses: &[usize], check_option_flags: bool, flags: &OptionFlags, progress_state: usize, context: &DebugContext) -> Result<UniquePtr<Executable>>;
        fn compile_graph_preallocated(graph: &Graph, program_addresses: &[usize], preallocations: &Preallocations, flags: &OptionFlags, progress_state: usize, context: &DebugContext) -> Result<UniquePtr<Executable>>;
        fn compile_graph_preallocated_checked(graph: &Graph, program_addresses: &[usize], preallocations: &Preallocations, check_option_flags: bool, flags: &OptionFlags, progress_state: usize, context: &DebugContext) -> Result<UniquePtr<Executable>>;
        fn compile_module(graph: &Graph, program_address: usize, flags: &OptionFlags, progress_state: usize, context: &DebugContext) -> Result<UniquePtr<Module>>;
        fn compile_module_preallocated(graph: &Graph, program_address: usize, preallocations: &Preallocations, flags: &OptionFlags, progress_state: usize, context: &DebugContext) -> Result<UniquePtr<Module>>;
        fn vertex_edge_info_new() -> UniquePtr<VertexEdgeInfo>;
        fn vertex_edge_info_add(value: Pin<&mut VertexEdgeInfo>, field: &str, start_offset: u64, length: u32);
        fn vertex_edge_info_fields(value: &VertexEdgeInfo) -> Vec<String>;
        fn vertex_edge_info_storage(value: &VertexEdgeInfo, field: &str) -> Vec<u64>;
        fn engine_capture_print_stream(engine: Pin<&mut Engine>) -> Result<UniquePtr<PrintStreamCapture>>;
        fn engine_capture_print_tensor_stream(engine: Pin<&mut Engine>) -> Result<UniquePtr<PrintStreamCapture>>;
        fn engine_reset_print_stream(engine: Pin<&mut Engine>);
        fn engine_reset_print_tensor_stream(engine: Pin<&mut Engine>);
        fn print_stream_capture_text(value: &PrintStreamCapture) -> String;
        fn engine_run_named(engine: Pin<&mut Engine>, program: u32, debug_name: &str) -> Result<()>;
        fn engine_stop(engine: Pin<&mut Engine>) -> Result<()>;
        fn engine_deploy(engine: Pin<&mut Engine>) -> Result<()>;
        fn engine_prepare(engine: Pin<&mut Engine>, device: &Device) -> Result<()>;
        fn engine_list_streams(engine: &Engine) -> Vec<String>;
        fn engine_options(engine: &Engine) -> UniquePtr<OptionFlags>;
        fn engine_print_profile_summary(engine: Pin<&mut Engine>, flags: &OptionFlags) -> String;
        fn engine_serialize(engine: &Engine) -> Vec<u8>;
        fn executable_serialize(executable: &Executable) -> Vec<u8>;
        fn executable_deserialize(bytes: &[u8], check_package_hash: bool) -> Result<UniquePtr<Executable>>;
        fn engine_connect_stream_d2h(engine: Pin<&mut Engine>, handle: &str, nbytes: usize, state: usize) -> Result<()>;
        fn engine_connect_stream_d2h_indexed(engine: Pin<&mut Engine>, handle: &str, index: u32, nbytes: usize, state: usize) -> Result<()>;
        fn engine_connect_stream_fixed(engine: Pin<&mut Engine>, handle: &str, bytes: &mut [u8]) -> Result<()>;
        fn engine_connect_host_function(engine: Pin<&mut Engine>, handle: &str, index: u32, state: usize) -> Result<()>;
        fn resumable_control_new(state: usize, nbytes: usize) -> UniquePtr<ResumableControl>;
        fn resumable_control_notify(value: Pin<&mut ResumableControl>);
        fn resumable_control_is_awaiting(value: &ResumableControl) -> bool;
        fn engine_connect_resumable_stream(engine: Pin<&mut Engine>, handle: &str, value: &ResumableControl) -> Result<()>;
        fn engine_connect_stream_metadata(engine: Pin<&mut Engine>, handle: &str, nbytes: usize, state: usize) -> Result<()>;
        fn debug_name_and_id_new(name: &str, debug_id: u64, parent: &str) -> UniquePtr<DebugNameAndId>;
        fn debug_name_and_id_path(value: &DebugNameAndId) -> String;
        fn debug_context_new(name: &str) -> UniquePtr<DebugContext>;
        fn debug_context_from_name_id(value: &DebugNameAndId, name: &str) -> UniquePtr<DebugContext>;
        fn debug_context_path(value: &DebugContext) -> String;
        fn profile_value_new_number(value: f64) -> *mut ProfileValue;
        fn profile_value_new_bool(value: bool) -> *mut ProfileValue;
        fn profile_value_new_string(value: &str) -> *mut ProfileValue;
        fn profile_value_type(value: &ProfileValue) -> u32;
        fn profile_value_as_string(value: &ProfileValue) -> Result<String>;
        fn profile_value_as_bool(value: &ProfileValue) -> Result<bool>;
        fn profile_value_as_int(value: &ProfileValue) -> Result<i64>;
        fn profile_value_as_uint(value: &ProfileValue) -> Result<u64>;
        fn profile_value_as_double(value: &ProfileValue) -> Result<f64>;
        fn profile_value_size(value: &ProfileValue) -> Result<usize>;
        fn profile_value_index(value: &ProfileValue, index: usize) -> Result<*mut ProfileValue>;
        fn profile_value_key(value: &ProfileValue, key: &str) -> Result<*mut ProfileValue>;
        fn profile_value_json(value: &ProfileValue) -> String;
        fn profile_value_new_default() -> *mut ProfileValue;
        fn profile_value_new_vector(value: &ProfileVector) -> *mut ProfileValue;
        fn profile_value_new_map(value: &ProfileMap) -> *mut ProfileValue;
        fn profile_value_clone(value: &ProfileValue) -> *mut ProfileValue;
        fn profile_value_get_or_null(value: &ProfileValue, key: &str) -> *mut ProfileValue;
        fn profile_value_as_vector(value: &ProfileValue) -> Result<UniquePtr<ProfileVector>>;
        fn profile_value_as_map(value: &ProfileValue) -> Result<UniquePtr<ProfileMap>>;
        fn profile_value_to_uint_vector(value: &ProfileValue) -> Result<Vec<u64>>;
        fn profile_value_sum_double(value: &ProfileValue) -> Result<f64>;
        fn profile_value_sum_int(value: &ProfileValue) -> Result<i64>;
        fn profile_value_sum_uint(value: &ProfileValue) -> Result<u64>;
        fn profile_value_sum_2d_int(value: &ProfileValue) -> Result<i64>;
        fn profile_value_sum_2d_uint(value: &ProfileValue) -> Result<u64>;
        fn profile_value_equal(a: &ProfileValue, b: &ProfileValue) -> bool;
        fn profile_value_to_cbor(value: &ProfileValue, with_tag: bool) -> Vec<u8>;
        fn profile_value_to_json_pretty(value: &ProfileValue, pretty: bool) -> String;
        fn profile_value_assign_bool(value: Pin<&mut ProfileValue>, new_value: bool);
        fn profile_value_assign_number(value: Pin<&mut ProfileValue>, new_value: f64);
        fn profile_value_assign_string(value: Pin<&mut ProfileValue>, new_value: &str);
        fn profile_value_assign_vector(value: Pin<&mut ProfileValue>, new_value: &ProfileVector);
        fn profile_value_assign_map(value: Pin<&mut ProfileValue>, new_value: &ProfileMap);
        fn profile_vector_size(value: &ProfileVector) -> usize;
        fn profile_vector_get(value: &ProfileVector, index: usize) -> Result<*mut ProfileValue>;
        fn profile_map_size(value: &ProfileMap) -> usize;
        fn profile_map_keys(value: &ProfileMap) -> Vec<String>;
        fn profile_map_get(value: &ProfileMap, key: &str) -> Result<*mut ProfileValue>;
        fn profile_vector_new() -> UniquePtr<ProfileVector>;
        fn profile_vector_push(value: Pin<&mut ProfileVector>, child: &ProfileValue);
        fn profile_map_new() -> UniquePtr<ProfileMap>;
        fn profile_map_insert(value: Pin<&mut ProfileMap>, key: &str, child: &ProfileValue);
        fn profile_value_print_execution_summary(path: &str, options: &OptionFlags) -> String;
        fn profile_value_print_profile_summary(path: &str, options: &OptionFlags) -> String;
        fn module_new() -> UniquePtr<Module>;
        fn module_for_each_segment(value: &Module, state: usize) -> Result<()>;
        fn module_for_each_loadable_segment(value: &Module, state: usize) -> Result<()>;
        fn executable_new() -> UniquePtr<Executable>;
        fn preallocations_clone(value: &Preallocations) -> UniquePtr<Preallocations>;
        fn runtime_options_clone(value: &RuntimeOptions) -> UniquePtr<RuntimeOptions>;
        fn runtime_options_hash(value: &RuntimeOptions) -> usize;
        fn print_tensor_fmt_clone(value: &PrintTensorFmt) -> UniquePtr<PrintTensorFmt>;
        fn module_serialize(value: &Module) -> Vec<u8>;
        fn module_deserialize(bytes: &[u8], check_package_hash: bool) -> Result<UniquePtr<Module>>;
        fn preallocations_new_target(target: &Target) -> UniquePtr<Preallocations>;
        fn preallocations_new_device(device: &Device) -> UniquePtr<Preallocations>;
        fn preallocations_add(value: Pin<&mut Preallocations>, tile: u32, address: usize, size: usize);
        fn preallocations_add_named(value: Pin<&mut Preallocations>, tile: u32, address: usize, size: usize, name: &str);
        fn engine_options_new(flags: &OptionFlags, target: &Target, replication_factor: u32) -> UniquePtr<EngineOptions>;
        fn engine_options_hash(value: &EngineOptions) -> usize;
        fn runtime_options_new(flags: &OptionFlags) -> UniquePtr<RuntimeOptions>;
        fn runtime_options_equal(a: &RuntimeOptions, b: &RuntimeOptions) -> bool;
        fn print_tensor_fmt_new(threshold: u32, edge_items: u32, width: u32, digits: u32, float_format: u32, separator: u8, open_bracket: u8, close_bracket: u8) -> UniquePtr<PrintTensorFmt>;
        fn print_tensor_fmt_disable() -> UniquePtr<PrintTensorFmt>;
        fn print_tensor_fmt_equal(a: &PrintTensorFmt, b: &PrintTensorFmt) -> bool;
        fn graph_get_hw_seeds(graph: Pin<&mut Graph>, sequence: Pin<&mut Sequence>, context: &DebugContext) -> Result<UniquePtr<Tensor>>;
        fn graph_set_hw_seeds(graph: Pin<&mut Graph>, seeds: &Tensor, sequence: Pin<&mut Sequence>, context: &DebugContext) -> Result<()>;
        fn graph_set_fp_behaviour(graph: Pin<&mut Graph>, sequence: Pin<&mut Sequence>, inv: bool, div0: bool, oflo: bool, esr: bool, nanoo: bool, context: &DebugContext) -> Result<()>;
        fn graph_set_fp_behaviour_tensor(graph: Pin<&mut Graph>, sequence: Pin<&mut Sequence>, behaviour: &Tensor, context: &DebugContext) -> Result<()>;
        fn graph_set_stochastic_rounding(graph: Pin<&mut Graph>, sequence: Pin<&mut Sequence>, enabled: bool, context: &DebugContext) -> Result<()>;
        fn graph_get_modify_fp_behaviour(graph: Pin<&mut Graph>, sequence: Pin<&mut Sequence>, clear_inv: bool, clear_div0: bool, clear_oflo: bool, clear_esr: bool, clear_nanoo: bool, set_inv: bool, set_div0: bool, set_oflo: bool, set_esr: bool, set_nanoo: bool, context: &DebugContext) -> Result<UniquePtr<Tensor>>;
        fn data_stream_is_device_to_host(value: u32) -> bool;
        fn source_location_current() -> UniquePtr<SourceLocation>;
        fn source_location_default() -> UniquePtr<SourceLocation>;
        fn source_location_holder_current_at(function: &str, file: &str, line: u32) -> UniquePtr<SourceLocationHolder>;
        fn source_location_function(value: &SourceLocation) -> String;
        fn source_location_file(value: &SourceLocation) -> String;
        fn source_location_line(value: &SourceLocation) -> u32;
        fn source_location_valid(value: &SourceLocation) -> bool;
        fn debug_name_and_id_from_id(debug_id: u64) -> UniquePtr<DebugNameAndId>;
        fn debug_name_and_id_from_info(info: &DebugInfo, name: &str) -> UniquePtr<DebugNameAndId>;
        fn debug_name_and_id_child(value: &DebugNameAndId, name: &str) -> UniquePtr<DebugNameAndId>;
        fn debug_name_and_id_string(value: &DebugNameAndId) -> String;
        fn debug_context_from_info(info: &DebugInfo, name: &str) -> UniquePtr<DebugContext>;
        fn debug_context_child(value: &DebugContext, name: &str) -> UniquePtr<DebugContext>;
        fn debug_context_string(value: &DebugContext) -> String;
        fn debug_context_from_source_location_holder(value: &SourceLocationHolder) -> UniquePtr<DebugContext>;
        fn debug_context_from_source_location(value: &SourceLocation) -> UniquePtr<DebugContext>;
        fn debug_context_with_source_location(value: &DebugContext, location: &SourceLocationHolder) -> UniquePtr<DebugContext>;
        fn source_location_holder_new(function: &str, file: &str, line: u32) -> UniquePtr<SourceLocationHolder>;
        fn source_location_holder_function(value: &SourceLocationHolder) -> String;
        fn source_location_holder_file(value: &SourceLocationHolder) -> String;
        fn source_location_holder_line(value: &SourceLocationHolder) -> u32;
        fn debug_name_and_id_clone(value: &DebugNameAndId) -> UniquePtr<DebugNameAndId>;
        fn debug_info_new(context: &DebugContext, layer: &str) -> UniquePtr<DebugInfo>;
        fn debug_info_id(value: &DebugInfo) -> u64;
        fn debug_info_path(value: &DebugInfo) -> String;
        fn debug_info_set_value(value: Pin<&mut DebugInfo>, name: &str, item: &ProfileValue) -> bool;
        fn debug_info_initialize(filename: &str, format: u32);
        fn debug_info_close();
        fn graph_cycle_count(graph: Pin<&mut Graph>, sequence: Pin<&mut Sequence>, tile: u32, sync_type: u32, context: &DebugContext) -> Result<UniquePtr<Tensor>>;
        fn graph_cycle_stamp(graph: Pin<&mut Graph>, sequence: Pin<&mut Sequence>, tile: u32, sync_type: u32, context: &DebugContext) -> Result<UniquePtr<Tensor>>;
        fn graph_cycle_stamp_many(graph: Pin<&mut Graph>, sequence: Pin<&mut Sequence>, tiles: &[u32], sync_type: u32, context: &DebugContext) -> Result<Vec<usize>>;
        fn data_stream_is_host_to_device(value: u32) -> bool;
        fn data_stream_is_remote_buffer(value: u32) -> bool;
        fn graph_create_constant_metadata(graph: Pin<&mut Graph>, format: u32, scale: i32, context: &DebugContext) -> Result<UniquePtr<Tensor>>;
        fn graph_create_variable_metadata(graph: Pin<&mut Graph>, format: u32, scale: i32, context: &DebugContext) -> Result<UniquePtr<Tensor>>;
        fn graph_create_variable_metadata_scaled(graph: Pin<&mut Graph>, format: u32, scale: &Tensor, sequence: Pin<&mut Sequence>, context: &DebugContext) -> Result<UniquePtr<Tensor>>;
        fn graph_set_metadata(graph: Pin<&mut Graph>, format: u32, scale: &Tensor, output: &Tensor, sequence: Pin<&mut Sequence>, context: &DebugContext) -> Result<()>;
    }
    extern "Rust" {
        fn d2h_callback_fill(state: usize, buffer: &mut [u8]) -> bool;
        fn d2h_callback_drop(state: usize);
        fn host_callback_run(state: usize, inputs: &[usize], outputs: &mut [usize]) -> bool;
        fn host_callback_drop(state: usize);
        fn progress_callback_run(state: usize, current: i32, total: i32) -> bool;
        fn progress_callback_drop(state: usize);
        fn resumable_callback_run(state: usize, buffer: &mut [u8]) -> i32;
        fn resumable_callback_drop(state: usize);
        fn module_segment_run(state: usize, tile: usize, address: usize, file_size: usize, memory_size: usize, data: usize) -> bool;
        fn module_loadable_segment_run(state: usize, tile: usize, address: usize, size: usize, data: usize) -> bool;
        fn module_segment_drop(state: usize);
        fn metadata_callback_run(state: usize, buffer: &mut [u8]) -> u64;
        fn metadata_callback_drop(state: usize);
    }
}


type HostCallbackFn = Box<dyn FnMut(&[usize], &mut [usize]) + Send>;
struct HostCallbackState { callback: HostCallbackFn, error: CallbackError }
pub fn leak_host_callback<F>(callback: F, error: CallbackError) -> usize
where F: FnMut(&[usize], &mut [usize]) + Send + Any {
    Box::into_raw(Box::new(HostCallbackState { callback: Box::new(callback), error })) as usize
}
pub fn host_callback_run(state: usize, inputs: &[usize], outputs: &mut [usize]) -> bool {
    // SAFETY: state is leaked by leak_host_callback and freed once by the C++ callback owner.
    let state = unsafe { &mut *(state as *mut HostCallbackState) };
    if state.error.lock().map(|e| e.is_some()).unwrap_or(true) { return false; }
    match catch_unwind(AssertUnwindSafe(|| (state.callback)(inputs, outputs))) {
        Ok(()) => true,
        Err(payload) => {
            let message = if let Some(s) = payload.downcast_ref::<&str>() { (*s).to_owned() }
                else if let Some(s) = payload.downcast_ref::<String>() { s.clone() }
                else { "host function callback panicked".to_owned() };
            if let Ok(mut error) = state.error.lock() { *error = Some(message); }
            false
        }
    }
}
pub fn host_callback_drop(state: usize) {
    // SAFETY: matches the unique Box leaked by leak_host_callback.
    drop(unsafe { Box::from_raw(state as *mut HostCallbackState) });
}

type ProgressFn = Box<dyn FnMut(i32, i32) + Send>;
struct ProgressState { callback: ProgressFn, error: CallbackError }
pub fn leak_progress_callback<F>(callback: F, error: CallbackError) -> usize
where F: FnMut(i32, i32) + Send + Any {
    Box::into_raw(Box::new(ProgressState { callback: Box::new(callback), error })) as usize
}
pub fn progress_callback_run(state: usize, current: i32, total: i32) -> bool {
    // SAFETY: leaked by leak_progress_callback and freed once by the C++ guard.
    let state = unsafe { &mut *(state as *mut ProgressState) };
    if state.error.lock().map(|e| e.is_some()).unwrap_or(true) { return false; }
    match catch_unwind(AssertUnwindSafe(|| (state.callback)(current, total))) {
        Ok(()) => true,
        Err(payload) => {
            let message = if let Some(s) = payload.downcast_ref::<&str>() { (*s).to_owned() }
                else if let Some(s) = payload.downcast_ref::<String>() { s.clone() }
                else { "compileGraph progress callback panicked".to_owned() };
            if let Ok(mut error) = state.error.lock() { *error = Some(message); }
            false
        }
    }
}
pub fn progress_callback_drop(state: usize) {
    // SAFETY: matches the unique Box leaked by leak_progress_callback.
    drop(unsafe { Box::from_raw(state as *mut ProgressState) });
}

type ResumableCallbackFn = Box<dyn FnMut(&mut [u8]) -> bool + Send>;
struct ResumableCallbackState { callback: ResumableCallbackFn, error: CallbackError }
pub fn leak_resumable_callback<F>(callback: F, error: CallbackError) -> usize
where F: FnMut(&mut [u8]) -> bool + Send + Any {
    Box::into_raw(Box::new(ResumableCallbackState { callback: Box::new(callback), error })) as usize
}
pub fn resumable_callback_run(state: usize, buffer: &mut [u8]) -> i32 {
    // SAFETY: leaked by leak_resumable_callback and freed once by the C++ callback owner.
    let state = unsafe { &mut *(state as *mut ResumableCallbackState) };
    if state.error.lock().map(|e| e.is_some()).unwrap_or(true) { return -1; }
    match catch_unwind(AssertUnwindSafe(|| (state.callback)(buffer))) {
        Ok(true) => 1,
        Ok(false) => 0,
        Err(payload) => {
            let message = if let Some(s) = payload.downcast_ref::<&str>() { (*s).to_owned() } else if let Some(s) = payload.downcast_ref::<String>() { s.clone() } else { "resumable stream callback panicked".to_owned() };
            if let Ok(mut error) = state.error.lock() { *error = Some(message); }
            -1
        }
    }
}
pub fn resumable_callback_drop(state: usize) {
    // SAFETY: matches the unique Box leaked by leak_resumable_callback.
    drop(unsafe { Box::from_raw(state as *mut ResumableCallbackState) });
}

type ModuleSegmentFn = Box<dyn FnMut(usize, usize, usize, Option<usize>, usize) + Send>;
struct ModuleSegmentState { callback: ModuleSegmentFn, error: CallbackError }
pub fn leak_module_segment_callback<F>(callback: F, error: CallbackError) -> usize
where F: FnMut(usize, usize, usize, Option<usize>, usize) + Send + Any {
    Box::into_raw(Box::new(ModuleSegmentState { callback: Box::new(callback), error })) as usize
}
pub fn module_segment_run(state: usize, tile: usize, address: usize, file_size: usize, memory_size: usize, data: usize) -> bool {
    // SAFETY: the C++ Module callback owner retains this state until forEachSegment returns.
    let state = unsafe { &mut *(state as *mut ModuleSegmentState) };
    match catch_unwind(AssertUnwindSafe(|| (state.callback)(tile, address, file_size, Some(memory_size), data))) {
        Ok(()) => true,
        Err(payload) => { let message = if let Some(s)=payload.downcast_ref::<&str>() { (*s).to_owned() } else if let Some(s)=payload.downcast_ref::<String>() { s.clone() } else { "Module segment callback panicked".to_owned() }; if let Ok(mut e)=state.error.lock(){*e=Some(message);} false }
    }
}
pub fn module_loadable_segment_run(state: usize, tile: usize, address: usize, size: usize, data: usize) -> bool {
    // SAFETY: the C++ Module callback owner retains this state until forEachLoadableSegment returns.
    let state = unsafe { &mut *(state as *mut ModuleSegmentState) };
    match catch_unwind(AssertUnwindSafe(|| (state.callback)(tile, address, size, None, data))) {
        Ok(()) => true,
        Err(payload) => { let message = if let Some(s)=payload.downcast_ref::<&str>() { (*s).to_owned() } else if let Some(s)=payload.downcast_ref::<String>() { s.clone() } else { "Module loadable segment callback panicked".to_owned() }; if let Ok(mut e)=state.error.lock(){*e=Some(message);} false }
    }
}
pub fn module_segment_drop(state: usize) {
    // SAFETY: matches the unique Box leaked by leak_module_segment_callback.
    drop(unsafe { Box::from_raw(state as *mut ModuleSegmentState) });
}

type MetadataCallbackFn = Box<dyn FnMut(&mut [u8]) -> (u32, i8) + Send>;
struct MetadataCallbackState { callback: MetadataCallbackFn, error: CallbackError }
pub fn leak_metadata_callback<F>(callback: F, error: CallbackError) -> usize
where F: FnMut(&mut [u8]) -> (u32, i8) + Send + Any {
    Box::into_raw(Box::new(MetadataCallbackState { callback: Box::new(callback), error })) as usize
}
pub fn metadata_callback_run(state: usize, buffer: &mut [u8]) -> u64 {
    // SAFETY: state is leaked by leak_metadata_callback and freed exactly once by its C++ adapter.
    let state = unsafe { &mut *(state as *mut MetadataCallbackState) };
    if state.error.lock().map(|e| e.is_some()).unwrap_or(true) { return u64::MAX; }
    match catch_unwind(AssertUnwindSafe(|| (state.callback)(buffer))) {
        Ok((format, scale)) if format <= 1 && (-31..=31).contains(&scale) => (format as u64) | ((scale as u8 as u64) << 8),
        Ok(_) => { if let Ok(mut error)=state.error.lock(){*error=Some("invalid QuarterMetadata format or scale".to_owned());} u64::MAX },
        Err(payload) => { let message=if let Some(s)=payload.downcast_ref::<&str>(){(*s).to_owned()}else if let Some(s)=payload.downcast_ref::<String>(){s.clone()}else{"metadata stream callback panicked".to_owned()};if let Ok(mut error)=state.error.lock(){*error=Some(message);}u64::MAX }
    }
}
pub fn metadata_callback_drop(state: usize) {
    // SAFETY: matches the unique Box leaked by leak_metadata_callback.
    drop(unsafe { Box::from_raw(state as *mut MetadataCallbackState) });
}
