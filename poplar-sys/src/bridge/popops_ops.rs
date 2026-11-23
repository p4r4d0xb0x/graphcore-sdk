//! PopOps operations beyond the element-wise/Expr wrapper.
#[cxx::bridge(namespace = "poplar_shim::popops_ops")]
pub mod ffi {
    extern "Rust" {
        fn run_popops_transpose_state(state: usize, index: usize) -> bool;
        fn take_popops_transpose_state(state: usize) -> usize;
        fn popops_transpose_state_error(state: usize) -> String;
        fn drop_popops_transpose_state(state: usize);
        fn run_popops_loop_body_state(state: usize, index: usize) -> bool;
        fn take_popops_loop_body_state(state: usize) -> usize;
        fn popops_loop_body_state_error(state: usize) -> String;
        fn drop_popops_loop_body_state(state: usize);
        fn run_popops_scatter_update_state(state: usize, graph: usize, current: usize, update: usize, sequence: usize) -> bool;
        fn take_popops_scatter_update_state(state: usize) -> usize;
        fn popops_scatter_update_state_error(state: usize) -> String;
        fn drop_popops_scatter_update_state(state: usize);
    }

    unsafe extern "C++" {
        include!("error.h");
        include!("popops_ops.h");
        #[namespace = "poplar"] type Graph = crate::ffi::Graph;
        #[namespace = "poplar"] type Tensor = crate::ffi::Tensor;
        #[namespace = "poplar"] type ComputeSet = crate::ffi::ComputeSet;
        #[namespace = "poplar::program"] type Sequence = crate::ffi::Sequence;
        #[namespace = "poplar::program"] type Program = crate::bridge::core_types::ffi::Program;
        #[namespace = "poplar_shim"] type IntervalList = crate::ffi::IntervalList;
        #[namespace = "poplar_shim"] type TileMapping = crate::ffi::TileMapping;
        #[namespace = "poplar_shim"] type TensorList = crate::ffi::TensorList;
        #[namespace = "poplar_shim"] type ComputeSetList;
        #[namespace = "poplar_shim"] type SingleReduceOpList;
        #[namespace = "popops"] type ReduceParams;
        #[namespace = "popops"] type TopKParams;
        #[namespace = "popops"] type GatherParams;
        type TensorPair;
        fn first(self: &TensorPair) -> Result<UniquePtr<Tensor>>;
        fn second(self: &TensorPair) -> Result<UniquePtr<Tensor>>;
        fn reduce_params_new(op: u8, update: bool) -> Result<UniquePtr<ReduceParams>>;
        fn reduce_params_scaled(op: u8, update: bool, scale: &Tensor) -> Result<UniquePtr<ReduceParams>>;
        fn top_k_params_new(k: u32, largest: bool, sort_order: u32, stable: bool) -> Result<UniquePtr<TopKParams>>;
        fn gather_params_new(max_elements_per_tile: usize) -> Result<UniquePtr<GatherParams>>;
        fn compute_set_list_new() -> Result<UniquePtr<ComputeSetList>>;
        fn compute_set_list_push(list: Pin<&mut ComputeSetList>, set: &ComputeSet) -> Result<()>;
        fn single_reduce_op_list_new() -> Result<UniquePtr<SingleReduceOpList>>;
        #[namespace = "popops"] type SlicePlan;
        fn embedding_plan(graph: &Graph, type_code: u8, num_slices: usize, slice_size: usize, shape: &[usize]) -> Result<UniquePtr<SlicePlan>>;
        fn multi_slice(graph: Pin<&mut Graph>, t: &Tensor, indices: &Tensor, dims: &[usize], sizes: &[usize], seq: Pin<&mut Sequence>, plan: &SlicePlan) -> Result<UniquePtr<Tensor>>;
        fn multi_update(graph: Pin<&mut Graph>, t: &Tensor, updates: &Tensor, indices: &Tensor, dims: &[usize], sizes: &[usize], seq: Pin<&mut Sequence>, plan: &SlicePlan) -> Result<()>;
        fn pad_f32(graph: Pin<&mut Graph>, t: &Tensor, lower: &[isize], upper: &[isize], value: f32) -> Result<UniquePtr<Tensor>>;
        fn sort(graph: Pin<&mut Graph>, t: &Tensor, dimension: u32, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn zero_on_tile(graph: Pin<&mut Graph>, t: &Tensor, tile: u32, set: &ComputeSet) -> Result<()>;
        fn cast_into(graph: Pin<&mut Graph>, src: &Tensor, type_code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn cast_with_output(graph: Pin<&mut Graph>, src: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn scaled_add_to_value(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, scale: f32, seq: Pin<&mut Sequence>) -> Result<()>;
        fn scaled_subtract_from_value(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, scale: f32, seq: Pin<&mut Sequence>) -> Result<()>;
        fn scaled_add_to_tensor_scale(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, scale: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn scaled_subtract_from_tensor_scale(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, scale: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn scaled_add_to_two_tensor_scales(graph: Pin<&mut Graph>, a: &Tensor, scale_a: &Tensor, b: &Tensor, scale_b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn scaled_subtract_from_two_tensor_scales(graph: Pin<&mut Graph>, a: &Tensor, scale_a: &Tensor, b: &Tensor, scale_b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn scaled_subtract_from_two_float_scales(graph: Pin<&mut Graph>, a: &Tensor, scale_a: f32, b: &Tensor, scale_b: f32, seq: Pin<&mut Sequence>) -> Result<()>;
        fn gather(graph: Pin<&mut Graph>, data: &Tensor, indices: &Tensor, axis: u32, seq: Pin<&mut Sequence>, max_lookback: usize) -> Result<UniquePtr<Tensor>>;
        fn sort_in_place(graph: Pin<&mut Graph>, t: &Tensor, dimension: u32, seq: Pin<&mut Sequence>) -> Result<()>;
        fn sort_key_value(graph: Pin<&mut Graph>, keys: &Tensor, values: &Tensor, dimension: u32, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn sort_key_value_in_place(graph: Pin<&mut Graph>, keys: &Tensor, values: &Tensor, dimension: u32, seq: Pin<&mut Sequence>) -> Result<()>;
        fn cast_program(graph: Pin<&mut Graph>, src: &Tensor, dst: &Tensor) -> Result<UniquePtr<Program>>;
        fn check_accuracy_when_cast(graph: Pin<&mut Graph>, input: &Tensor, output_code: u8, tolerance: f64, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn create_gather_input(graph: Pin<&mut Graph>, type_code: u8, operand_shape: &[usize], axis: u32, params: &GatherParams) -> Result<UniquePtr<Tensor>>;
        fn create_gather_input_with_index_map(graph: Pin<&mut Graph>, type_code: u8, input_shape: &[usize], slice_sizes: &[usize], start_index_map: &[u32]) -> Result<UniquePtr<Tensor>>;
        fn gather_slices(graph: Pin<&mut Graph>, input: &Tensor, indices: &Tensor, index_vector_dim: usize, offset_dims: &[usize], slice_sizes: &[usize], collapsed_slice_dims: &[usize], start_index_map: &[u32], seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn reduce_with_output(graph: Pin<&mut Graph>, input: &Tensor, out: &Tensor, dims: &[usize], params: &ReduceParams, seq: Pin<&mut Sequence>) -> Result<()>;
        fn reduce_typed_compute_sets(graph: Pin<&mut Graph>, input: &Tensor, out_type: u8, dims: &[usize], params: &ReduceParams, css: Pin<&mut ComputeSetList>) -> Result<UniquePtr<Tensor>>;
        fn reduce_compute_sets(graph: Pin<&mut Graph>, input: &Tensor, dims: &[usize], params: &ReduceParams, css: Pin<&mut ComputeSetList>) -> Result<UniquePtr<Tensor>>;
        fn reduce_with_output_compute_sets(graph: Pin<&mut Graph>, input: &Tensor, out: &Tensor, dims: &[usize], params: &ReduceParams, css: Pin<&mut ComputeSetList>) -> Result<()>;
        fn reduce_many(graph: Pin<&mut Graph>, reductions: &SingleReduceOpList, outputs: Pin<&mut TensorList>, seq: Pin<&mut Sequence>) -> Result<()>;
        fn scaled_add_to_two_tensor_scales_specialised(graph: Pin<&mut Graph>, a: &Tensor, scale_a: &Tensor, b: &Tensor, scale_b: &Tensor, seq: Pin<&mut Sequence>, speciality: u8) -> Result<()>;
        fn scaled_add_to_specialised(graph: Pin<&mut Graph>, a: &Tensor, scale_a: f32, b: &Tensor, scale_b: f32, seq: Pin<&mut Sequence>, speciality: u8) -> Result<()>;
        fn scatter(graph: Pin<&mut Graph>, operand: &Tensor, indices: &Tensor, updates: &Tensor, index_vector_dim: usize, update_window_dims: &[u32], insert_window_dims: &[usize], scatter_dims_to_operand_dims: &[u32], seq: Pin<&mut Sequence>) -> Result<()>;
        fn top_k_params_to_string(params: &TopKParams) -> Result<String>;
        fn cast_into_compute_set(graph: Pin<&mut Graph>, src: &Tensor, dst: &Tensor, cs: &ComputeSet) -> Result<()>;
        fn cast_to_type_compute_set(graph: Pin<&mut Graph>, src: &Tensor, dst_code: u8, cs: &ComputeSet) -> Result<UniquePtr<Tensor>>;
        fn cast_to_type_metadata_compute_set(graph: Pin<&mut Graph>, src: &Tensor, dst_code: u8, metadata: &Tensor, cs: &ComputeSet) -> Result<UniquePtr<Tensor>>;
        fn create_slice_tensor_from_input(graph: Pin<&mut Graph>, input: &Tensor, dims: &[usize], sizes: &[usize], slice_dim: usize) -> Result<UniquePtr<Tensor>>;
        fn create_slice_tensor(graph: Pin<&mut Graph>, type_code: u8, shape: &[usize], dims: &[usize], sizes: &[usize], slice_dim: usize, plan: &SlicePlan) -> Result<UniquePtr<Tensor>>;
        fn create_indices_tensor(graph: Pin<&mut Graph>, shape: &[usize], num_indices: usize, plan: &SlicePlan) -> Result<UniquePtr<Tensor>>;
        fn create_sliceable_tensor_from_slice(graph: Pin<&mut Graph>, input: &Tensor, dims: &[usize], sizes: &[usize]) -> Result<UniquePtr<Tensor>>;
        fn create_dynamic_slice_output(graph: Pin<&mut Graph>, input: &Tensor, offset: &Tensor, dims: &[usize], sizes: &[usize]) -> Result<UniquePtr<Tensor>>;
        fn dynamic_slice_with_output(graph: Pin<&mut Graph>, input: &Tensor, offset: &Tensor, output: &Tensor, dims: &[usize], sizes: &[usize], seq: Pin<&mut Sequence>) -> Result<()>;
        fn fill_tile_regions(graph: Pin<&mut Graph>, t: &Tensor, tile_regions: &IntervalList, tile: u32, fill_cs: &ComputeSet, value: &[u8], code: u8) -> Result<()>;
        fn fill_on_tile(graph: Pin<&mut Graph>, t: &Tensor, tile: u32, fill_cs: &ComputeSet, value: &[u8], code: u8) -> Result<()>;
        fn fill_tile_mapping(graph: Pin<&mut Graph>, t: &Tensor, mapping: &TileMapping, fill_cs: &ComputeSet, value: &[u8], code: u8) -> Result<()>;
        fn top_k_key_value(graph: Pin<&mut Graph>, seq: Pin<&mut Sequence>, keys: &Tensor, values: &Tensor, params: &TopKParams) -> Result<UniquePtr<TensorPair>>;
        fn top_k_with_permutation(graph: Pin<&mut Graph>, seq: Pin<&mut Sequence>, t: &Tensor, params: &TopKParams) -> Result<UniquePtr<TensorPair>>;
        fn zero_tile_regions(graph: Pin<&mut Graph>, t: &Tensor, tile_regions: &IntervalList, tile: u32, zero_cs: &ComputeSet) -> Result<()>;
        fn zero_tile_mapping(graph: Pin<&mut Graph>, t: &Tensor, mapping: &TileMapping, zero_cs: &ComputeSet) -> Result<()>;
        fn encode_one_hot(graph: Pin<&mut Graph>, indices: &Tensor, encoded: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn encode_one_hot_with_values(graph: Pin<&mut Graph>, indices: &Tensor, encoded: &Tensor, seq: Pin<&mut Sequence>, on: &Tensor, off: &Tensor) -> Result<()>;
        fn iota_u32(graph: Pin<&mut Graph>, t: &Tensor, start: u32, seq: Pin<&mut Sequence>) -> Result<()>;
        fn iota_i32(graph: Pin<&mut Graph>, t: &Tensor, start: i32, seq: Pin<&mut Sequence>) -> Result<()>;
        fn all_true(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn has_nan(graph: Pin<&mut Graph>, src: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn has_nan_or_inf(graph: Pin<&mut Graph>, src: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn select_scalar_from_rows(graph: Pin<&mut Graph>, params: &Tensor, indices: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn update_scalar_in_rows(graph: Pin<&mut Graph>, params: &Tensor, indices: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        #[namespace = "poplar"] type OptionFlags = crate::ffi::OptionFlags;
        fn histogram(graph: Pin<&mut Graph>, input: &Tensor, levels: &Tensor, absolute_of_input: bool, seq: Pin<&mut Sequence>, options: &OptionFlags) -> Result<UniquePtr<Tensor>>;
        fn histogram_into(graph: Pin<&mut Graph>, input: &Tensor, output: &Tensor, update_output: bool, levels: &Tensor, absolute_of_input: bool, seq: Pin<&mut Sequence>, options: &OptionFlags) -> Result<()>;
        fn create_normalise_image_input(graph: Pin<&mut Graph>, type_code: u8, shape: &[usize]) -> Result<UniquePtr<Tensor>>;
        fn normalise_image(graph: Pin<&mut Graph>, seq: Pin<&mut Sequence>, input: &Tensor, in_scale: f32, offsets: &Tensor, scales: &Tensor) -> Result<UniquePtr<Tensor>>;
        fn create_host_sliceable_tensor(graph: Pin<&mut Graph>, type_code: u8, shape: &[usize], is_read: bool) -> Result<UniquePtr<TensorPair>>;
        fn create_host_transferable_tensor(graph: Pin<&mut Graph>, type_code: u8, shape: &[usize], is_read: bool) -> Result<UniquePtr<Tensor>>;
        #[namespace = "popops"] type SingleReduceOp;
        fn reduce_params_default() -> Result<UniquePtr<ReduceParams>>;
        fn single_reduce_op_new(input: &Tensor, dims: &[usize], params: &ReduceParams, out_type: u8, use_out_type: bool, debug_name: &str) -> Result<UniquePtr<SingleReduceOp>>;
        fn single_reduce_op_list_push(list: Pin<&mut SingleReduceOpList>, op: &SingleReduceOp) -> Result<()>;
        fn pad_i32(graph: Pin<&mut Graph>, t: &Tensor, lower: &[isize], upper: &[isize], value: i32, mapping: u8) -> Result<UniquePtr<Tensor>>;
        fn pad_tensor(graph: Pin<&mut Graph>, t: &Tensor, lower: &[isize], upper: &[isize], value: &Tensor, mapping: u8) -> Result<UniquePtr<Tensor>>;
        fn pad_1d_f32(graph: Pin<&mut Graph>, t: &Tensor, lower: isize, upper: isize, dim: u32, value: f32, mapping: u8) -> Result<UniquePtr<Tensor>>;
        fn pad_1d_i32(graph: Pin<&mut Graph>, t: &Tensor, lower: isize, upper: isize, dim: u32, value: i32, mapping: u8) -> Result<UniquePtr<Tensor>>;
        fn pad_1d_tensor(graph: Pin<&mut Graph>, t: &Tensor, lower: isize, upper: isize, dim: u32, value: &Tensor, mapping: u8) -> Result<UniquePtr<Tensor>>;
        fn pad_numpy(t: &Tensor, lower: &[isize], upper: &[isize], pad_type: u8) -> Result<UniquePtr<Tensor>>;
        fn pad_numpy_1d(t: &Tensor, lower: isize, upper: isize, dim: u32, pad_type: u8) -> Result<UniquePtr<Tensor>>;
        fn top_k(graph: Pin<&mut Graph>, t: &Tensor, params: &TopKParams, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn create_top_k_input(graph: Pin<&mut Graph>, type_code: u8, shape: &[usize], params: &TopKParams) -> Result<UniquePtr<Tensor>>;
        fn sort_order_to_string(code: u8) -> Result<String>;
        fn sequence_slice(graph: Pin<&mut Graph>, input: &Tensor, output: &Tensor, n: &Tensor, input_offset: &Tensor, output_offset: &Tensor, zero_unused: bool, seq: Pin<&mut Sequence>) -> Result<()>;
        fn spline_basis(graph: Pin<&mut Graph>, pseudo: &Tensor, kernel_size: &Tensor, is_open_spline: &Tensor, basis: &Tensor, weight_index: &Tensor, degree: u32, seq: Pin<&mut Sequence>) -> Result<()>;
        fn spline_weighting(graph: Pin<&mut Graph>, input: &Tensor, weight: &Tensor, basis: &Tensor, weight_index: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        #[namespace = "popops"] type CircBuf;
        fn circ_buf_new(graph: Pin<&mut Graph>, type_code: u8, size: u32, shape: &[usize]) -> Result<UniquePtr<CircBuf>>;
        fn circ_buf_prev(buf: Pin<&mut CircBuf>, index: u32, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn circ_buf_add(buf: Pin<&mut CircBuf>, tensor: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn circ_buf_index(buf: &CircBuf) -> Result<UniquePtr<Tensor>>;
        fn circ_buf_size(buf: &CircBuf) -> u32;
        fn circ_buf_tile_mapping(buf: Pin<&mut CircBuf>, mapping: Pin<&mut TileMapping>) -> Result<()>;
        fn create_sliceable_tensor(graph: Pin<&mut Graph>, type_code: u8, shape: &[usize], dims: &[usize], sizes: &[usize], min_grain_size: usize) -> Result<UniquePtr<Tensor>>;
        fn create_sliceable_tensor_with_plan(graph: Pin<&mut Graph>, type_code: u8, shape: &[usize], dims: &[usize], sizes: &[usize], plan: &SlicePlan, options: &OptionFlags) -> Result<UniquePtr<Tensor>>;
        fn create_grouped_sliceable_tensor(graph: Pin<&mut Graph>, type_code: u8, group_size: usize, shape: &[usize], dims: &[usize], sizes: &[usize], plan: &SlicePlan, options: &OptionFlags) -> Result<UniquePtr<Tensor>>;
        fn create_grouped_slice_tensor(graph: Pin<&mut Graph>, type_code: u8, group_size: usize, shape: &[usize], dims: &[usize], sizes: &[usize], slice_dim: usize, plan: &SlicePlan, options: &OptionFlags) -> Result<UniquePtr<Tensor>>;
        fn create_grouped_indices_tensor(graph: Pin<&mut Graph>, group_size: usize, shape: &[usize], num_indices: usize, plan: &SlicePlan, options: &OptionFlags) -> Result<UniquePtr<Tensor>>;
        fn grouped_multi_slice(graph: Pin<&mut Graph>, input: &Tensor, indices: &Tensor, dims: &[usize], sizes: &[usize], seq: Pin<&mut Sequence>, plan: &SlicePlan, options: &OptionFlags) -> Result<UniquePtr<Tensor>>;
        fn multi_slice_array(graph: Pin<&mut Graph>, input: &Tensor, indices: &[u32], slice_size: usize, seq: Pin<&mut Sequence>, options: &OptionFlags) -> Result<UniquePtr<Tensor>>;
        fn grouped_multi_update(graph: Pin<&mut Graph>, input: &Tensor, updates: &Tensor, indices: &Tensor, dims: &[usize], sizes: &[usize], seq: Pin<&mut Sequence>, plan: &SlicePlan, options: &OptionFlags) -> Result<()>;
        fn multi_update_add(graph: Pin<&mut Graph>, input: &Tensor, updates: &Tensor, indices: &Tensor, scale: &Tensor, dims: &[usize], sizes: &[usize], seq: Pin<&mut Sequence>, plan: &SlicePlan, options: &OptionFlags) -> Result<()>;
        fn grouped_multi_update_add(graph: Pin<&mut Graph>, input: &Tensor, updates: &Tensor, indices: &Tensor, scale: &Tensor, dims: &[usize], sizes: &[usize], seq: Pin<&mut Sequence>, plan: &SlicePlan, options: &OptionFlags) -> Result<()>;
        fn multi_update_add_array(graph: Pin<&mut Graph>, input: &Tensor, updates: &Tensor, indices: &[u32], scale: &Tensor, dim: usize, seq: Pin<&mut Sequence>, options: &OptionFlags) -> Result<()>;
        fn multi_update_max(graph: Pin<&mut Graph>, input: &Tensor, updates: &Tensor, indices: &Tensor, dims: &[usize], sizes: &[usize], seq: Pin<&mut Sequence>, plan: &SlicePlan, options: &OptionFlags) -> Result<()>;
        fn grouped_multi_update_max(graph: Pin<&mut Graph>, input: &Tensor, updates: &Tensor, indices: &Tensor, dims: &[usize], sizes: &[usize], seq: Pin<&mut Sequence>, plan: &SlicePlan, options: &OptionFlags) -> Result<()>;
        fn multi_update_mul(graph: Pin<&mut Graph>, input: &Tensor, updates: &Tensor, indices: &Tensor, dims: &[usize], sizes: &[usize], seq: Pin<&mut Sequence>, plan: &SlicePlan, options: &OptionFlags) -> Result<()>;
        fn embedding_plan_full(graph: &Graph, type_code: u8, group_size: usize, entries: usize, output_size: usize, lookups: &[usize], options: &OptionFlags) -> Result<UniquePtr<SlicePlan>>;
        fn can_use_fast_transpose(graph: &Graph, type_code: u8, rows: u32, cols: u32, count: u32) -> bool;
        fn partial_transpose(graph: Pin<&mut Graph>, input: &Tensor, cs: &ComputeSet) -> Result<UniquePtr<Tensor>>;
        fn minimum_regroup_grain_size(type_code: u8) -> u32;
        fn regroup_tensor(graph: Pin<&mut Graph>, input: &Tensor, seq: Pin<&mut Sequence>, cs: &ComputeSet, from_a: u32, from_b: u32, to_a: u32, to_b: u32) -> Result<UniquePtr<Tensor>>;
        fn regroup_if_possible(graph: Pin<&mut Graph>, input: &Tensor, seq: Pin<&mut Sequence>, to_a: u32, to_b: u32) -> Result<UniquePtr<Tensor>>;
        fn regroup_if_beneficial(graph: Pin<&mut Graph>, input: &Tensor, reference: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn regroup_if_beneficial_size(graph: Pin<&mut Graph>, input: &Tensor, group_size: usize, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        #[namespace = "popops::embedding"] type SlicePlanningParameters;
        fn slice_plan_new() -> Result<UniquePtr<SlicePlan>>;
        fn slice_plan_clone(plan: &SlicePlan) -> Result<UniquePtr<SlicePlan>>;
        fn slice_plan_move(plan: Pin<&mut SlicePlan>) -> Result<UniquePtr<SlicePlan>>;
        fn slice_plan_copy_assign(target: Pin<&mut SlicePlan>, source: &SlicePlan) -> Result<()>;
        fn slice_plan_move_assign(target: Pin<&mut SlicePlan>, source: Pin<&mut SlicePlan>) -> Result<()>;
        fn slice_plan_equal(a: &SlicePlan, b: &SlicePlan) -> bool;
        fn slice_plan_less(a: &SlicePlan, b: &SlicePlan) -> bool;
        fn slice_plan_to_string(plan: &SlicePlan) -> Result<String>;
        #[namespace = "poplar"] type ProfileValue = crate::bridge::poputil::ffi::ProfileValue;
        fn slice_plan_profile_value(plan: &SlicePlan) -> Result<UniquePtr<ProfileValue>>;
        fn get_slice_mapping(graph: Pin<&mut Graph>, input: &Tensor, dims: &[usize], sizes: &[usize], mapping: Pin<&mut TileMapping>) -> Result<()>;
        fn grouped_multi_update_mul(graph: Pin<&mut Graph>, input: &Tensor, updates: &Tensor, indices: &Tensor, dims: &[usize], sizes: &[usize], seq: Pin<&mut Sequence>, plan: &SlicePlan, options: &OptionFlags) -> Result<()>;
        fn slice_planning_params_new(graph: &Graph, type_code: u8, group: usize, entries: usize, output: usize, lookups: &[usize], options: &OptionFlags) -> Result<UniquePtr<SlicePlanningParameters>>;
        fn slice_planning_params_ungrouped(graph: &Graph, type_code: u8, entries: usize, output: usize, lookups: &[usize], options: &OptionFlags) -> Result<UniquePtr<SlicePlanningParameters>>;
        type SlicePlanList;
        fn slice_plan_list_len(list: &SlicePlanList) -> usize;
        fn slice_plan_list_get(list: &SlicePlanList, index: usize) -> Result<UniquePtr<SlicePlan>>;
        fn slice_planning_plan_multiple(params: &[usize]) -> Result<UniquePtr<SlicePlanList>>;
        type CopyList;
        fn copy_list_new() -> Result<UniquePtr<CopyList>>;
        fn copy_list_len(list: &CopyList) -> usize;
        fn copy_list_append_to(list: &CopyList, seq: Pin<&mut Sequence>) -> Result<()>;
        fn regroup_tensor_copies(graph: Pin<&mut Graph>, input: &Tensor, copies: Pin<&mut CopyList>, cs: &ComputeSet, from_a: u32, from_b: u32, to_a: u32, to_b: u32) -> Result<UniquePtr<Tensor>>;
        fn regroup_if_beneficial_copies(graph: Pin<&mut Graph>, input: &Tensor, reference: &Tensor, copies: Pin<&mut CopyList>, cs: &ComputeSet) -> Result<UniquePtr<Tensor>>;
        fn add_for_loop_counter_vertex(graph: Pin<&mut Graph>, input: &Tensor, output: &Tensor, initial: i32, increment: u32, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        // Callback-taking APIs. `graph_address` is the root Graph passed with no Rust borrow held;
        // `callback_state` comes from the matching leak_*_state and is dropped by C++.
        fn popops_callback_tensor(address: usize) -> Result<UniquePtr<Tensor>>;
        fn add_transpose_vertices(graph_address: usize, cs: &ComputeSet, type_code: u8, rows: u32, cols: u32, mapping: &TileMapping, callback_state: usize, debug: &str) -> Result<()>;
        fn counted_loop_range(graph_address: usize, begin: usize, end: usize, step: usize, callback_state: usize, debug: &str) -> Result<UniquePtr<Sequence>>;
        fn counted_loop_count(graph_address: usize, count: usize, callback_state: usize, debug: &str) -> Result<UniquePtr<Sequence>>;
        fn counted_for_loop(graph: Pin<&mut Graph>, count: &Tensor, initial_count: i32, count_limit: &Tensor, count_step: i32, body: &Sequence, debug: &str) -> Result<UniquePtr<Sequence>>;
        fn counted_for_loop_scalar(graph: Pin<&mut Graph>, initial_count: i32, count_limit: &Tensor, count_step: i32, body: &Sequence, debug: &str) -> Result<UniquePtr<Sequence>>;
        fn scatter_with_update_computation(graph_address: usize, operand: &Tensor, indices: &Tensor, updates: &Tensor, index_vector_dim: usize, update_window_dims: &[u32], insert_window_dims: &[usize], scatter_dims_to_operand_dims: &[u32], callback_state: usize, seq: Pin<&mut Sequence>, debug: &str) -> Result<()>;
    }
}

fn callback_panic_message(payload: Box<dyn std::any::Any + Send>, fallback: &str) -> String {
    payload.downcast_ref::<String>().cloned().or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned())).unwrap_or_else(|| fallback.to_owned())
}

/// `addTransposeVertices` getInOut (Rearrange.hpp:60): index -> owned 2-element `TensorList` pointer.
pub type PopopsTransposeCallback = Box<dyn FnMut(usize) -> Result<usize, String>>;
struct PopopsTransposeState { callback: PopopsTransposeCallback, result: Option<usize>, error: Option<String> }
pub fn leak_popops_transpose_state(callback: PopopsTransposeCallback) -> usize {
    Box::into_raw(Box::new(PopopsTransposeState { callback, result: None, error: None })) as usize
}
fn run_popops_transpose_state(state: usize, index: usize) -> bool {
    let state = unsafe { &mut *(state as *mut PopopsTransposeState) };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (state.callback)(index))) {
        Ok(Ok(result)) => { state.result = Some(result); true }
        Ok(Err(error)) => { state.error = Some(error); false }
        Err(payload) => { state.error = Some(callback_panic_message(payload, "addTransposeVertices callback panicked")); false }
    }
}
fn take_popops_transpose_state(state: usize) -> usize { unsafe { &mut *(state as *mut PopopsTransposeState) }.result.take().unwrap_or(0) }
fn popops_transpose_state_error(state: usize) -> String { unsafe { &*(state as *const PopopsTransposeState) }.error.clone().unwrap_or_else(|| "addTransposeVertices callback failed".to_owned()) }
fn drop_popops_transpose_state(state: usize) { drop(unsafe { Box::from_raw(state as *mut PopopsTransposeState) }); }

/// `CountedLoopBodyType` (Loop.hpp:18): index tensor address -> owned `Sequence` pointer.
pub type PopopsLoopBodyCallback = Box<dyn FnMut(usize) -> Result<usize, String>>;
struct PopopsLoopBodyState { callback: PopopsLoopBodyCallback, result: Option<usize>, error: Option<String> }
pub fn leak_popops_loop_body_state(callback: PopopsLoopBodyCallback) -> usize {
    Box::into_raw(Box::new(PopopsLoopBodyState { callback, result: None, error: None })) as usize
}
fn run_popops_loop_body_state(state: usize, index: usize) -> bool {
    let state = unsafe { &mut *(state as *mut PopopsLoopBodyState) };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (state.callback)(index))) {
        Ok(Ok(result)) => { state.result = Some(result); true }
        Ok(Err(error)) => { state.error = Some(error); false }
        Err(payload) => { state.error = Some(callback_panic_message(payload, "countedLoop body panicked")); false }
    }
}
fn take_popops_loop_body_state(state: usize) -> usize { unsafe { &mut *(state as *mut PopopsLoopBodyState) }.result.take().unwrap_or(0) }
fn popops_loop_body_state_error(state: usize) -> String { unsafe { &*(state as *const PopopsLoopBodyState) }.error.clone().unwrap_or_else(|| "countedLoop body failed".to_owned()) }
fn drop_popops_loop_body_state(state: usize) { drop(unsafe { Box::from_raw(state as *mut PopopsLoopBodyState) }); }

/// `UpdateComputationFunc` (Scatter.hpp:64): (graph, current, update, sequence) addresses -> owned `Tensor` pointer.
pub type PopopsScatterUpdateCallback = Box<dyn FnMut(usize, usize, usize, usize) -> Result<usize, String>>;
struct PopopsScatterUpdateState { callback: PopopsScatterUpdateCallback, result: Option<usize>, error: Option<String> }
pub fn leak_popops_scatter_update_state(callback: PopopsScatterUpdateCallback) -> usize {
    Box::into_raw(Box::new(PopopsScatterUpdateState { callback, result: None, error: None })) as usize
}
fn run_popops_scatter_update_state(state: usize, graph: usize, current: usize, update: usize, sequence: usize) -> bool {
    let state = unsafe { &mut *(state as *mut PopopsScatterUpdateState) };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (state.callback)(graph, current, update, sequence))) {
        Ok(Ok(result)) => { state.result = Some(result); true }
        Ok(Err(error)) => { state.error = Some(error); false }
        Err(payload) => { state.error = Some(callback_panic_message(payload, "scatter update computation panicked")); false }
    }
}
fn take_popops_scatter_update_state(state: usize) -> usize { unsafe { &mut *(state as *mut PopopsScatterUpdateState) }.result.take().unwrap_or(0) }
fn popops_scatter_update_state_error(state: usize) -> String { unsafe { &*(state as *const PopopsScatterUpdateState) }.error.clone().unwrap_or_else(|| "scatter update computation failed".to_owned()) }
fn drop_popops_scatter_update_state(state: usize) { drop(unsafe { Box::from_raw(state as *mut PopopsScatterUpdateState) }); }
