//! Core miscellaneous bridge.
#[cxx::bridge(namespace = "poplar_shim::core_misc")]
pub mod ffi {
    struct PerfEstimateRs { cycles: u64, flops: u64 }
    extern "Rust" {
        fn run_perf_state(state: usize, vertex: &VertexIntrospector, target: &Target, output: &mut PerfEstimateRs) -> bool;
        fn perf_state_error(state: usize) -> String;
        fn drop_perf_state(state: usize);
    }

    unsafe extern "C++" {
        include!("error.h");
        include!("core_misc.h");
        #[namespace = "poplar"] type Graph = crate::ffi::Graph;
        #[namespace = "poplar"] type ComputeSet = crate::ffi::ComputeSet;
        #[namespace = "poplar"] type Tensor = crate::ffi::Tensor;
        #[namespace = "poplar"] type Interval = crate::ffi::Interval;
        #[namespace = "poplar"] type Target = crate::ffi::Target;
        #[namespace = "poplar"] type OptionFlags = crate::ffi::OptionFlags;
        type OwnedTarget;
        #[namespace = "poplar"] type QuarterMetadata = crate::ffi::QuarterMetadata;
        #[namespace = "poplar"] type TensorRearranger;
        #[namespace = "poplar"] type VertexIntrospector;
        #[namespace = "poplar"] type FieldData;
        #[namespace = "poplar_shim"] type IntervalList = crate::ffi::IntervalList;
        type VarRegionList;
        type ConstantValue;
        type GlobalExchangeConstraints;
        type FieldInitialValue;
        type FieldValues;
        #[namespace = "poplar::program"] type Sequence = crate::ffi::Sequence;
        fn tensor_upsample(tensor: &Tensor, scale: u32, dimension: u32) -> Result<UniquePtr<Tensor>>;
        fn tensor_clone(tensor: &Tensor) -> Result<UniquePtr<Tensor>>;
        fn tensor_flatten_partial(tensor: &Tensor, begin: u32, end: u32) -> Result<UniquePtr<Tensor>>;
        fn tensor_dim_shuffle_partial(tensor: &Tensor, source: &[u32], destination: &[u32]) -> Result<UniquePtr<Tensor>>;
        fn tensor_dim_roll(tensor: &Tensor, source: u32, destination: u32) -> Result<UniquePtr<Tensor>>;
        fn tensor_reshape_partial(tensor: &Tensor, begin: u32, end: u32, shape: &[usize]) -> Result<UniquePtr<Tensor>>;
        fn tensor_dim(tensor: &Tensor, dimension: u32) -> Result<usize>;
        fn tensor_contains_aliases(tensor: &Tensor) -> Result<bool>;
        fn tensor_contains_constant(tensor: &Tensor) -> Result<bool>;
        fn tensor_is_parallel_writeable(tensor: &Tensor) -> Result<bool>;
        fn tensor_intersects(tensor: &Tensor, other: &Tensor) -> Result<bool>;
        fn tensor_shape_string(tensor: &Tensor) -> Result<String>;
        fn tensor_var_string(tensor: &Tensor) -> Result<String>;
        fn tensor_debug_string(tensor: &Tensor) -> Result<String>;
        fn tensor_output(tensor: &Tensor, regions: bool) -> Result<String>;
        fn tensor_dump(tensor: &Tensor, regions: bool) -> Result<()>;
        fn tensor_valid(tensor: &Tensor) -> Result<bool>;
        fn tensor_metadata(tensor: &Tensor) -> Result<UniquePtr<Tensor>>;
        fn tensor_has_metadata(tensor: &Tensor) -> Result<bool>;
        fn tensor_equal(a: &Tensor, b: &Tensor) -> Result<bool>;
        fn tensor_concat(a: &Tensor, b: &Tensor, dimension: u32) -> Result<UniquePtr<Tensor>>;
        fn tensor_append(a: &Tensor, b: &Tensor, dimension: u32) -> Result<UniquePtr<Tensor>>;
        fn tensor_reinterpret(tensor: &Tensor, code: u8) -> Result<UniquePtr<Tensor>>;
        fn tensor_get_var_regions(tensor: &Tensor) -> Result<UniquePtr<VarRegionList>>;
        fn var_region_count(regions: &VarRegionList) -> Result<usize>;
        fn var_region_begin(regions: &VarRegionList, index: usize) -> Result<usize>;
        fn var_region_end(regions: &VarRegionList, index: usize) -> Result<usize>;
        fn tensor_constant_value(tensor: &Tensor, code: u8) -> Result<UniquePtr<ConstantValue>>;
        fn constant_value_present(value: &ConstantValue) -> Result<bool>;
        fn constant_value_bytes(value: &ConstantValue) -> Result<Vec<u8>>;
        fn interval_lower(interval: &Interval) -> Result<usize>;
        fn interval_upper(interval: &Interval) -> Result<usize>;
        fn interval_size(interval: &Interval) -> Result<usize>;
        fn interval_equal(a: &Interval, b: &Interval) -> Result<bool>;
        fn interval_less(a: &Interval, b: &Interval) -> Result<bool>;
        fn interval_display(interval: &Interval) -> Result<String>;
        fn quarter_new_format(format: u8, scale: i8) -> Result<UniquePtr<QuarterMetadata>>;
        fn quarter_from_binary(value: u8) -> Result<UniquePtr<QuarterMetadata>>;
        fn quarter_clone(value: &QuarterMetadata) -> Result<UniquePtr<QuarterMetadata>>;
        fn quarter_assign(value: Pin<&mut QuarterMetadata>, other: &QuarterMetadata) -> Result<()>;
        fn quarter_equal(a: &QuarterMetadata, b: &QuarterMetadata) -> Result<bool>;
        fn quarter_not_equal(a: &QuarterMetadata, b: &QuarterMetadata) -> Result<bool>;
        fn quarter_binary(value: &QuarterMetadata) -> Result<u8>;
        fn quarter_set_data(value: Pin<&mut QuarterMetadata>, data: u8) -> Result<()>;
        fn quarter_format(value: &QuarterMetadata) -> Result<u8>;
        fn quarter_scale(value: &QuarterMetadata) -> Result<i8>;
        fn quarter_string(value: &QuarterMetadata) -> Result<String>;
        fn owned_target_new() -> Result<UniquePtr<OwnedTarget>>;
        fn owned_target_clone(value: &OwnedTarget) -> Result<UniquePtr<OwnedTarget>>;
        fn owned_target_move(value: Pin<&mut OwnedTarget>) -> Result<UniquePtr<OwnedTarget>>;
        fn owned_target_copy_assign(value: Pin<&mut OwnedTarget>, other: &OwnedTarget) -> Result<()>;
        fn owned_target_move_assign(value: Pin<&mut OwnedTarget>, other: Pin<&mut OwnedTarget>) -> Result<()>;
        fn owned_target_deserialize(bytes: &[u8]) -> Result<UniquePtr<OwnedTarget>>;
        fn owned_target_serialize(value: &OwnedTarget) -> Result<Vec<u8>>;
        fn owned_target_get(value: &OwnedTarget) -> &Target;
        fn owned_target_create_virtual(base: &OwnedTarget, num_ipus: u32, tiles_per_ipu: u32) -> Result<UniquePtr<OwnedTarget>>;
        fn owned_target_create_cpu(accurate_half: bool, num_ipus: u32) -> Result<UniquePtr<OwnedTarget>>;
        fn owned_target_create_ipu(system: &str, options: &OptionFlags) -> Result<UniquePtr<OwnedTarget>>;
        fn owned_target_create_ipu_num(num_ipus: u32, system: &str, options: &OptionFlags) -> Result<UniquePtr<OwnedTarget>>;
        fn owned_target_create_ipu_virtual(num_ipus: u32, tiles_per_ipu: u32, system: &str, options: &OptionFlags) -> Result<UniquePtr<OwnedTarget>>;
        fn owned_target_create_ipu_deprecated_num(num_ipus: u32, system: &str, options_source: &OwnedTarget) -> Result<UniquePtr<OwnedTarget>>;
        fn owned_target_create_ipu_deprecated_virtual(num_ipus: u32, tiles_per_ipu: u32, system: &str, options_source: &OwnedTarget) -> Result<UniquePtr<OwnedTarget>>;
        fn target_hash(target: &Target) -> Result<usize>;
        fn target_serialize(target: &Target) -> Result<String>;
        fn target_type_code(target: &Target) -> Result<u8>;
        fn target_exchange_constraints(target: &Target) -> Result<UniquePtr<GlobalExchangeConstraints>>;
        fn exchange_constraint_count(value: &GlobalExchangeConstraints) -> Result<usize>;
        fn exchange_constraint_bandwidth(value: &GlobalExchangeConstraints, index: usize) -> Result<f64>;
        fn exchange_constraint_flow_count(value: &GlobalExchangeConstraints, index: usize) -> Result<usize>;
        fn exchange_constraint_flow_src(value: &GlobalExchangeConstraints, index: usize, flow: usize) -> Result<u32>;
        fn exchange_constraint_flow_dst(value: &GlobalExchangeConstraints, index: usize, flow: usize) -> Result<u32>;
        fn target_ipu_link_configuration(target: &Target) -> Result<u8>;
        fn target_ipu_link_topology(target: &Target) -> Result<u8>;
        fn target_system_string(target: &Target) -> Result<String>;
        fn target_memory_offsets(target: &Target) -> Result<Vec<u32>>;
        fn target_exchange_bus_sharing(target: &Target) -> Result<bool>;
        fn target_memory_bytes(target: &Target) -> Result<u64>;
        fn target_tile_host_exchange_xb(target: &Target, tile: u32) -> Result<u32>;
        fn target_tile_host_exchange_context(target: &Target, tile: u32) -> Result<u32>;
        fn target_tile_host_exchange_context_position(target: &Target, tile: u32) -> Result<u32>;
        fn target_type_size(target: &Target, code: u8) -> Result<usize>;
        fn target_vector_width(target: &Target, code: u8) -> Result<u32>;
        fn target_weights_per_conv_unit(target: &Target, code: u8) -> Result<u32>;
        fn target_conv_unit_input_load(target: &Target, code: u8) -> Result<u32>;
        fn target_conv_unit_max_pipeline(target: &Target, code: u8) -> Result<u32>;
        fn target_num_conv_units(target: &Target, activations: u8, partials: u8) -> Result<u32>;
        fn target_max_u64(target: &Target, code: u8) -> Result<u64>;
        fn target_max_i64(target: &Target, code: u8) -> Result<i64>;
        fn target_lowest_u64(target: &Target, code: u8) -> Result<u64>;
        fn target_lowest_i64(target: &Target, code: u8) -> Result<i64>;
        fn target_equal(a: &Target, b: &Target) -> Result<bool>;
        fn target_not_equal(a: &Target, b: &Target) -> Result<bool>;
        fn target_less(a: &Target, b: &Target) -> Result<bool>;
        fn copy_half_to_float(target: &Target, input: &[u16], output: &mut [f32]) -> Result<()>;
        fn copy_float_to_half(target: &Target, input: &[f32], output: &mut [u16]) -> Result<()>;
        fn copy_half_to_double(target: &Target, input: &[u16], output: &mut [f64]) -> Result<()>;
        fn copy_double_to_half(target: &Target, input: &[f64], output: &mut [u16]) -> Result<()>;
        fn target_make_fp_ictl_value(target: &Target, inv: bool, div0: bool, oflo: bool, esr: bool, nanoo: bool) -> Result<u32>;
        fn target_atomic_store_granularity(target: &Target) -> Result<usize>;
        fn target_gateway_mode_misc(target: &Target) -> Result<bool>;
        fn target_tile_clock_frequency_misc(target: &Target) -> Result<f64>;
        fn graph_register_perf_estimator(graph: Pin<&mut Graph>, name: &str, state: usize) -> Result<()>;
        fn vertex_field_info(vertex_address: usize, name: &str) -> Result<UniquePtr<FieldData>>;
        fn vertex_compute_set(vertex_address: usize) -> Result<UniquePtr<ComputeSet>>;
        fn field_rank(field: &FieldData) -> Result<u32>;
        fn field_size(field: &FieldData) -> Result<usize>;
        fn field_size_at_index(field: &FieldData, index: usize) -> Result<usize>;
        fn field_name(field: &FieldData) -> Result<String>;
        fn field_vector_layout(field: &FieldData, level: usize) -> Result<String>;
        fn field_vector_list_layout(field: &FieldData) -> Result<String>;
        fn field_initial_value(field: &FieldData, target: &Target, code: u8) -> Result<UniquePtr<FieldInitialValue>>;
        fn field_initial_value_bytes(value: &FieldInitialValue) -> Result<Vec<u8>>;
        fn field_initial_values(field: &FieldData, target: &Target, code: u8) -> Result<UniquePtr<FieldValues>>;
        fn field_values_rows(value: &FieldValues) -> Result<usize>;
        fn field_values_row_size(value: &FieldValues, row: usize) -> Result<usize>;
        fn field_values_bytes(value: &FieldValues) -> Result<Vec<u8>>;
        fn rearranger_new() -> Result<UniquePtr<TensorRearranger>>;
        fn rearranger_clone(value: &TensorRearranger) -> Result<UniquePtr<TensorRearranger>>;
        fn rearranger_assign(value: Pin<&mut TensorRearranger>, other: &TensorRearranger) -> Result<()>;
        fn rearranger_valid(value: &TensorRearranger) -> Result<bool>;
        fn rearrange_tensor(value: &TensorRearranger, tensor: &Tensor) -> Result<UniquePtr<Tensor>>;
        fn undo_rearrange_tensor(value: &TensorRearranger, tensor: &Tensor) -> Result<UniquePtr<Tensor>>;
        fn rearrange_intervals(value: &TensorRearranger, intervals: &IntervalList) -> Result<UniquePtr<IntervalList>>;
        fn undo_rearrange_intervals(value: &TensorRearranger, intervals: &IntervalList) -> Result<UniquePtr<IntervalList>>;
    }
}


/// The callback is owned by a Graph callback holder and invoked synchronously by that graph's API calls.
/// Graph is !Send/!Sync, so this closure intentionally stays on the graph thread and may capture GraphCell.
pub type PerfCallback = Box<dyn Fn(usize, usize) -> Result<(u64, u64), String> + 'static>;
struct PerfState { callback: PerfCallback, error: std::sync::Mutex<Option<String>> }
pub fn leak_perf_state(callback: PerfCallback) -> usize {
    Box::into_raw(Box::new(PerfState { callback, error: std::sync::Mutex::new(None) })) as usize
}
fn run_perf_state(state: usize, vertex: &ffi::VertexIntrospector, target: &ffi::Target, output: &mut ffi::PerfEstimateRs) -> bool {
    // SAFETY: state is allocated by leak_perf_state and remains owned by C++ until drop_perf_state.
    let state = unsafe { &*(state as *const PerfState) };
    let vertex_address = vertex as *const ffi::VertexIntrospector as usize;
    let target_address = target as *const ffi::Target as usize;
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (state.callback)(vertex_address, target_address))) {
        Ok(Ok((cycles, flops))) => { output.cycles = cycles; output.flops = flops; true }
        Ok(Err(error)) => { if let Ok(mut slot) = state.error.lock() { *slot = Some(error); } false }
        Err(payload) => {
            let message = payload.downcast_ref::<String>().cloned().or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned())).unwrap_or_else(|| "performance estimator panicked".to_owned());
            if let Ok(mut slot) = state.error.lock() { *slot = Some(message); } false
        }
    }
}
fn perf_state_error(state: usize) -> String {
    // SAFETY: state is allocated by leak_perf_state and remains owned by C++ until drop_perf_state.
    let state = unsafe { &*(state as *const PerfState) };
    state.error.lock().ok().and_then(|mut e| e.take()).unwrap_or_else(|| "performance estimator failed".to_owned())
}
fn drop_perf_state(state: usize) {
    // SAFETY: called exactly once by the shared C++ callback holder created by make_perf_estimator.
    drop(unsafe { Box::from_raw(state as *mut PerfState) });
}
