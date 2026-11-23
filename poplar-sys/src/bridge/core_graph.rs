//! Core graph bridge.
#[cxx::bridge(namespace = "poplar_shim::core_graph")]
pub mod ffi {
    extern "Rust" {
        fn run_late_init_callback_state(state: usize, fields: Vec<String>, counts: Vec<usize>, starts: Vec<u64>, lengths: Vec<u32>, output: &mut [u8]) -> bool;
        fn take_late_init_callback_error(state: usize) -> String;
        fn drop_late_init_callback_state(state: usize);
    }

    unsafe extern "C++" {
        include!("error.h");
        include!("core_graph.h");
        #[namespace = "poplar"] type Graph = crate::ffi::Graph;
        #[namespace = "poplar"] type Tensor = crate::ffi::Tensor;
        #[namespace = "poplar"] type Target = crate::ffi::Target;
        #[namespace = "poplar"] type DataStream = crate::bridge::core_runtime::ffi::DataStream;
        #[namespace = "poplar"] type OptionFlags = crate::bridge::core_runtime::ffi::OptionFlags;
        #[namespace = "poplar"] type RemoteBuffer = crate::bridge::core_runtime::ffi::RemoteBuffer;
        #[namespace = "poplar"] type VertexRef = crate::ffi::VertexRef;
        #[namespace = "poplar"] type ComputeSet = crate::ffi::ComputeSet;
        #[namespace = "poplar_shim"] type TensorList = crate::ffi::TensorList;
        #[namespace = "poplar"] type Interval = crate::ffi::Interval;
        #[namespace = "poplar::program"] type Sequence = crate::ffi::Sequence;
        #[namespace = "poplar::program"] type Program = crate::bridge::core_types::ffi::Program;
        #[namespace = "poplar"] type Function = crate::bridge::core_types::ffi::Function;
        #[namespace = "poplar"] type FunctionBuffer = crate::bridge::core_types::ffi::FunctionBuffer;
        #[namespace = "poplar"] type HostFunction = crate::bridge::core_types::ffi::HostFunction;
        #[namespace = "poplar_shim"] type TileMapping = crate::ffi::TileMapping;
        #[namespace = "poplar_shim"] type IntervalList = crate::ffi::IntervalList;
        type SortedRegions;
        type ConnectionDesc;
        #[namespace = "poplar"] type VertexPerfEstimate;
        #[namespace = "poplar"] type ErrorLocation;
        #[namespace = "poplar"] type VariableRef;
        #[namespace = "poplar"] type VariableInterval;
        #[namespace = "poplar"] type TensorRearranger = crate::bridge::core_misc::ffi::TensorRearranger;
        fn core_graph_version_string() -> String;
        fn core_graph_package_hash() -> String;
        fn core_graph_new_default_graph() -> Result<UniquePtr<Graph>>;
        fn core_graph_new_target_graph(target: &Target, replication: u32) -> Result<UniquePtr<Graph>>;
        fn core_graph_error_code_to_string(code: u32) -> Result<String>;
        fn core_graph_error_code_from_string(name: &str) -> Result<u32>;
        fn core_graph_error_code_to_stream(code: u32) -> String;
        fn core_graph_error_code_from_stream(text: &str) -> Result<u32>;
        fn core_graph_error_location_new() -> Result<UniquePtr<ErrorLocation>>;
        fn core_graph_error_location_clone(location: &ErrorLocation) -> Result<UniquePtr<ErrorLocation>>;
        fn core_graph_error_location_assign(location: Pin<&mut ErrorLocation>, other: &ErrorLocation) -> Result<()>;
        fn core_graph_error_location_eq(lhs: &ErrorLocation, rhs: &ErrorLocation) -> bool;
        fn core_graph_error_location_ne(lhs: &ErrorLocation, rhs: &ErrorLocation) -> bool;
        fn core_graph_error_location_hash(location: &ErrorLocation) -> usize;
        fn core_graph_error_location_is_set(location: &ErrorLocation) -> bool;
        fn core_graph_error_location_tile(location: &ErrorLocation) -> u32;
        fn core_graph_error_location_to_string(location: &ErrorLocation) -> String;
        fn core_graph_variable_ref_new(id: u32) -> Result<UniquePtr<VariableRef>>;
        fn core_graph_variable_ref_hash(variable: &VariableRef) -> usize;
        fn core_graph_variable_ref_std_hash(variable: &VariableRef) -> usize;
        fn core_graph_variable_ref_clone(variable: &VariableRef) -> Result<UniquePtr<VariableRef>>;
        fn core_graph_variable_ref_assign(variable: Pin<&mut VariableRef>, other: &VariableRef) -> Result<()>;
        fn core_graph_variable_ref_eq(lhs: &VariableRef, rhs: &VariableRef) -> bool;
        fn core_graph_variable_ref_lt(lhs: &VariableRef, rhs: &VariableRef) -> bool;
        fn core_graph_variable_interval_new(variable: &VariableRef, begin: usize, end: usize) -> Result<UniquePtr<VariableInterval>>;
        fn core_graph_variable_interval_eq(lhs: &VariableInterval, rhs: &VariableInterval) -> bool;
        fn core_graph_variable_interval_lt(lhs: &VariableInterval, rhs: &VariableInterval) -> bool;
        fn core_graph_variable_interval_default() -> Result<UniquePtr<VariableInterval>>;
        fn core_graph_variable_interval_clone(interval: &VariableInterval) -> Result<UniquePtr<VariableInterval>>;
        fn core_graph_variable_interval_assign(interval: Pin<&mut VariableInterval>, other: &VariableInterval) -> Result<()>;
        fn core_graph_get_variable(graph: &Graph, variable: &VariableRef) -> Result<UniquePtr<Tensor>>;
        fn core_graph_is_constant(graph: &Graph, variable: &VariableRef) -> Result<bool>;
        fn core_graph_set_field_size(graph: Pin<&mut Graph>, vertex: &VertexRef, field: &str, size: usize) -> Result<()>;
        fn core_graph_get_field_size(graph: &Graph, vertex: &VertexRef, field: &str) -> Result<usize>;
        fn core_graph_get_max_vertex_field_value(graph: &Graph, vertex: &str, field: &str) -> Result<f64>;
        fn core_graph_get_max_vertex_field_value_u64(graph: &Graph, vertex: &str, field: &str) -> Result<u64>;
        fn core_graph_get_max_vertex_field_value_i64(graph: &Graph, vertex: &str, field: &str) -> Result<i64>;
        fn core_graph_convert_tile_to_top(graph: &Graph, tile: u32) -> Result<u32>;
        fn core_graph_convert_top_to_tile(graph: &Graph, tile: u32) -> Result<u32>;
        fn core_graph_convert_virtual_to_physical(graph: &Graph, tile: u32) -> Result<u32>;
        fn core_graph_convert_physical_to_virtual(graph: &Graph, tile: u32) -> Result<u32>;
        fn core_graph_convert_physical_to_virtual_ipu(graph: &Graph, ipu: u32, tile: u32) -> Result<u32>;
        fn core_graph_get_variable_tile_mapping(graph: &Graph, tensor: &Tensor) -> Result<UniquePtr<TileMapping>>;
        fn core_graph_get_tile_mapping_full(graph: &Graph, tensor: &Tensor, require_complete: bool, allow_external: bool) -> Result<UniquePtr<TileMapping>>;
        fn core_graph_get_tile_mapping_with_status(graph: &Graph, tensor: &Tensor, is_complete: &mut bool, allow_external: bool) -> Result<UniquePtr<TileMapping>>;
        fn core_graph_get_tile_mapping_complete(graph: &Graph, tensor: &Tensor, allow_external: bool) -> Result<bool>;
        fn core_graph_get_sorted_regions(graph: &Graph, tensor: &Tensor, regions: &IntervalList, remove_aliases: bool) -> Result<UniquePtr<SortedRegions>>;
        fn core_graph_get_sorted_regions_with_aliases(graph: &Graph, tensor: &Tensor, regions: &IntervalList, remove_aliases: bool) -> Result<UniquePtr<SortedRegions>>;
        fn core_graph_get_simplifying_rearranger(graph: &Graph, tensor: &Tensor) -> Result<UniquePtr<TensorRearranger>>;
        fn core_graph_reorder_to_simplify(graph: &Graph, tensor: Pin<&mut Tensor>, others: &[usize], require_simplest_order: bool) -> Result<()>;
        fn core_graph_sorted_region_count(regions: &SortedRegions) -> usize;
        fn core_graph_sorted_region_interval_count(regions: &SortedRegions, region: usize) -> Result<usize>;
        fn core_graph_sorted_region_interval_begin(regions: &SortedRegions, region: usize, interval: usize) -> Result<usize>;
        fn core_graph_sorted_region_interval_end(regions: &SortedRegions, region: usize, interval: usize) -> Result<usize>;
        fn core_graph_sorted_region_alias_count(regions: &SortedRegions) -> usize;
        fn core_graph_sorted_region_alias(regions: &SortedRegions, index: usize) -> Result<usize>;
        fn core_graph_serialize(graph: &Graph, format: u32) -> Result<Vec<u8>>;
        fn core_graph_serialize_with_programs(graph: &Graph, programs: &[usize], format: u32) -> Result<Vec<u8>>;
        fn core_graph_serialize_tensors(graph: &Graph, tensors: &TensorList, format: u32) -> Result<Vec<u8>>;
        fn core_graph_deserialize_tensors(graph: Pin<&mut Graph>, data: &[u8], format: u32) -> Result<UniquePtr<TensorList>>;
        fn core_graph_get_perf_estimate(graph: &Graph, vertex: &VertexRef) -> Result<UniquePtr<VertexPerfEstimate>>;
        fn core_graph_perf_estimate_cycles(estimate: &VertexPerfEstimate) -> u64;
        fn core_graph_perf_estimate_flops(estimate: &VertexPerfEstimate) -> u64;
        fn core_graph_set_perf_estimate_value(graph: Pin<&mut Graph>, vertex: &VertexRef, estimate: &VertexPerfEstimate) -> Result<()>;
        fn core_graph_create_host_write_rearranged(graph: Pin<&mut Graph>, handle: &str, tensor: &Tensor, rearrange: bool) -> Result<()>;
        fn core_graph_create_host_read_rearranged(graph: Pin<&mut Graph>, handle: &str, tensor: &Tensor, rearrange: bool) -> Result<()>;
        fn core_graph_add_vertex_with_connections(graph: Pin<&mut Graph>, set: &ComputeSet, name: &str, fields: &Vec<String>, tensors: &TensorList) -> Result<UniquePtr<VertexRef>>;
        fn core_graph_add_external_exchange_vertex(graph: Pin<&mut Graph>, set: &ComputeSet, name: &str, count: u32, east: bool, xreq: bool) -> Result<UniquePtr<VertexRef>>;
        fn core_graph_connection_desc_tensor(field: &str, tensor: &Tensor) -> Result<UniquePtr<ConnectionDesc>>;
        fn core_graph_connection_desc_tensors(field: &str, tensors: &TensorList) -> Result<UniquePtr<ConnectionDesc>>;
        fn core_graph_connection_desc_scalar(field: &str, code: u8, value: &[u8]) -> Result<UniquePtr<ConnectionDesc>>;
        fn core_graph_add_vertex_descriptions(graph: Pin<&mut Graph>, set: &ComputeSet, name: &str, descriptions: &[usize]) -> Result<UniquePtr<VertexRef>>;
        fn core_graph_add_host_to_device_fifo(graph: Pin<&mut Graph>, handle: &str, code: u8, count: usize, mode: u32, options: &OptionFlags) -> Result<UniquePtr<DataStream>>;
        fn core_graph_add_device_to_host_fifo(graph: Pin<&mut Graph>, handle: &str, code: u8, count: usize, options: &OptionFlags) -> Result<UniquePtr<DataStream>>;
        fn core_graph_add_remote_buffer(graph: Pin<&mut Graph>, handle: &str, code: u8, count: usize, repeats: usize, rearrange: bool, optimise_memory: bool) -> Result<UniquePtr<RemoteBuffer>>;
        fn core_graph_add_function(graph: Pin<&mut Graph>, program: &Program) -> Result<UniquePtr<Function>>;
        fn core_graph_add_function_buffer(graph: Pin<&mut Graph>, function: &Function, mapping: u32) -> Result<UniquePtr<FunctionBuffer>>;
        fn core_graph_add_host_function(graph: Pin<&mut Graph>, handle: &str, input_codes: &[u8], input_sizes: &[usize], output_codes: &[u8], output_sizes: &[usize]) -> Result<UniquePtr<HostFunction>>;
        fn core_graph_get_num_vertices(graph: &Graph) -> u32;
        fn core_graph_has_codelet(graph: &Graph, name: &str) -> bool;
        fn core_graph_set_perf_estimate(graph: Pin<&mut Graph>, vertex: &VertexRef, cycles: u64, flops: u64) -> Result<()>;
        fn core_graph_get_max_field_dim(graph: &Graph, vertex_name: &str, field_name: &str, dim: u32) -> Result<usize>;
        fn core_graph_output_vertex_graph(graph: &Graph) -> String;
        fn core_graph_output_compute_graph(graph: &Graph) -> String;
        fn core_graph_replication_factor(graph: &Graph) -> u32;
        fn core_graph_add_replication_index_constant(graph: Pin<&mut Graph>) -> Result<UniquePtr<Tensor>>;
        fn core_graph_find_unbroadcast_tensor(graph: &Graph, tensor: &Tensor) -> Result<UniquePtr<Tensor>>;
        fn core_graph_add_codelets_source(graph: Pin<&mut Graph>, source: &str, kind: u32, flags: &str, target: &str) -> Result<String>;
        fn core_graph_add_codelets_array(graph: Pin<&mut Graph>, sources: &Vec<String>, flags: &str, target: &str) -> Result<String>;
        fn core_graph_add_codelets_stream(graph: Pin<&mut Graph>, source: &str, flags: &str, kind: u32, target: &str) -> Result<String>;
        fn core_graph_add_codelets_stream_quiet(graph: Pin<&mut Graph>, source: &str, flags: &str, kind: u32, target: &str) -> Result<()>;
        fn core_graph_add_codelet_placeholder(graph: Pin<&mut Graph>, source: &str, target: &str) -> Result<()>;
        fn core_graph_set_initial_vertex(graph: Pin<&mut Graph>, vertex: &VertexRef, field: &str, code: u8, values: &[u8], scalar: bool) -> Result<()>;
        fn core_graph_set_initial_tensor(graph: Pin<&mut Graph>, tensor: &Tensor, code: u8, values: &[u8], scalar: bool) -> Result<()>;
        fn core_graph_set_initial_tensor_replicas(graph: Pin<&mut Graph>, tensor: &Tensor, replicas: &[u32], values: &[u32]) -> Result<()>;
        fn core_graph_set_init_callback(graph: Pin<&mut Graph>, vertex: &VertexRef, field: &str, code: u8, state: usize) -> Result<()>;
        fn core_graph_create_virtual_graph_tiles(graph: Pin<&mut Graph>, count: u32) -> Result<UniquePtr<Graph>>;
        fn core_graph_create_virtual_graph_range(graph: Pin<&mut Graph>, lower: u32, upper: u32) -> Result<UniquePtr<Graph>>;
        fn core_graph_create_virtual_graph_tiles_list(graph: Pin<&mut Graph>, tiles: &[u32]) -> Result<UniquePtr<Graph>>;
        fn core_graph_get_top_level_graph(graph: Pin<&mut Graph>) -> Result<UniquePtr<Graph>>;
        fn core_graph_target(graph: &Graph) -> Result<&Target>;
        fn core_graph_connect_scalar(graph: Pin<&mut Graph>, vertex: &VertexRef, field: &str, code: u8, value: &[u8]) -> Result<()>;
        fn core_graph_add_external_variable(graph: Pin<&mut Graph>, code: u8, shape: &[usize], symbol: &str) -> Result<UniquePtr<Tensor>>;
        fn core_graph_add_variable(graph: Pin<&mut Graph>, code: u8, shape: &[usize], mapping: u32) -> Result<UniquePtr<Tensor>>;
        fn core_graph_add_variable_metadata(graph: Pin<&mut Graph>, code: u8, metadata: &Tensor, shape: &[usize], mapping: u32) -> Result<UniquePtr<Tensor>>;
        fn core_graph_add_constant(graph: Pin<&mut Graph>, code: u8, shape: &[usize], values: &[u8]) -> Result<UniquePtr<Tensor>>;
        fn core_graph_add_constant_half(graph: Pin<&mut Graph>, shape: &[usize], values: &[u8]) -> Result<UniquePtr<Tensor>>;
        fn core_graph_add_constant_metadata(graph: Pin<&mut Graph>, code: u8, metadata: &Tensor, shape: &[usize], values: &[u8]) -> Result<UniquePtr<Tensor>>;
        fn core_graph_add_constant_scalar(graph: Pin<&mut Graph>, code: u8, shape: &[usize], value: &[u8]) -> Result<UniquePtr<Tensor>>;
        fn core_graph_add_constant_scalar_metadata(graph: Pin<&mut Graph>, code: u8, metadata: &Tensor, shape: &[usize], value: &[u8]) -> Result<UniquePtr<Tensor>>;
        fn core_graph_clone_typed(graph: Pin<&mut Graph>, code: u8, tensor: &Tensor, method: u32) -> Result<UniquePtr<Tensor>>;
        fn core_graph_clone_typed_metadata(graph: Pin<&mut Graph>, code: u8, metadata: &Tensor, tensor: &Tensor, method: u32) -> Result<UniquePtr<Tensor>>;
        fn core_graph_clone_n_typed(graph: Pin<&mut Graph>, code: u8, tensor: &Tensor, count: usize, method: u32, duplication: u32) -> Result<UniquePtr<Tensor>>;
        fn core_graph_clone_n_typed_metadata(graph: Pin<&mut Graph>, code: u8, metadata: &Tensor, tensor: &Tensor, count: usize, method: u32, duplication: u32) -> Result<UniquePtr<Tensor>>;
        fn core_graph_clone(graph: Pin<&mut Graph>, tensor: &Tensor, code: u8, count: usize) -> Result<UniquePtr<Tensor>>;
    }
}

pub type LateInitCallback =
    Box<dyn Fn(Vec<String>, Vec<usize>, Vec<u64>, Vec<u32>) -> Result<Vec<u8>, String> + 'static>;

struct LateInitCallbackState {
    callback: LateInitCallback,
    error: std::sync::Mutex<Option<String>>,
}

pub fn leak_late_init_callback(callback: LateInitCallback) -> usize {
    Box::into_raw(Box::new(LateInitCallbackState {
        callback,
        error: std::sync::Mutex::new(None),
    })) as usize
}

fn run_late_init_callback_state(
    state: usize,
    fields: Vec<String>,
    counts: Vec<usize>,
    starts: Vec<u64>,
    lengths: Vec<u32>,
    output: &mut [u8],
) -> bool {
    // SAFETY: the shared C++ callback owner keeps the leaked state alive until this
    // synchronous callback returns; each invocation borrows it immutably.
    let state = unsafe { &*(state as *const LateInitCallbackState) };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (state.callback)(fields, counts, starts, lengths)
    })) {
        Ok(Ok(bytes)) if bytes.len() == output.len() => {
            output.copy_from_slice(&bytes);
            true
        }
        Ok(Ok(_)) => {
            if let Ok(mut error) = state.error.lock() {
                *error = Some("late-init callback returned a value with the wrong size".to_owned());
            }
            false
        }
        Ok(Err(error)) => {
            if let Ok(mut slot) = state.error.lock() { *slot = Some(error); }
            false
        }
        Err(payload) => {
            let message = payload.downcast_ref::<String>().cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_else(|| "late-init callback panicked".to_owned());
            if let Ok(mut slot) = state.error.lock() { *slot = Some(message); }
            false
        }
    }
}

fn take_late_init_callback_error(state: usize) -> String {
    // SAFETY: callers invoke this synchronously after `run_late_init_callback_state`
    // returns false, while the same shared C++ owner still holds the state.
    let state = unsafe { &*(state as *const LateInitCallbackState) };
    state.error.lock().ok().and_then(|mut error| error.take())
        .unwrap_or_else(|| "late-init callback failed".to_owned())
}

fn drop_late_init_callback_state(state: usize) {
    // SAFETY: the C++ shared-owner deleter calls this exactly once for the Box
    // created by `leak_late_init_callback`.
    drop(unsafe { Box::from_raw(state as *mut LateInitCallbackState) });
}
