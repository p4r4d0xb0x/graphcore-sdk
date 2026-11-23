//! PopUtil bridge. Core types are re-imported from the core `ffi` module,
//! so a `Tensor` returned here is the same Rust type as a `Tensor` created in core.
//! Rows of `api-manifest.d/poputil.toml` map to these functions in `poplar/src/poputil/`.

#[cxx::bridge(namespace = "poplar_shim::poputil")]
pub mod ffi {
    unsafe extern "C++" {
        include!("error.h");
        include!("poputil.h");

        #[namespace = "poplar"]
        type Graph = crate::ffi::Graph;
        #[namespace = "poplar"]
        type Tensor = crate::ffi::Tensor;
        #[namespace = "poplar::program"]
        type Sequence = crate::ffi::Sequence;

        // Broadcast.hpp
        fn expand_to_match_ranks(a: Pin<&mut Tensor>, b: Pin<&mut Tensor>) -> Result<()>;
        fn broadcast_to_match_shape(a: Pin<&mut Tensor>, shape: &[usize]) -> Result<()>;
        fn broadcast_to_match_pair(a: Pin<&mut Tensor>, b: Pin<&mut Tensor>) -> Result<()>;
        fn broadcast_to_match_triple(
            a: Pin<&mut Tensor>,
            b: Pin<&mut Tensor>,
            c: Pin<&mut Tensor>,
        ) -> Result<()>;
        fn can_broadcast_to_match(a: &Tensor, b: &Tensor) -> Result<bool>;

        // TileMapping.hpp
        fn map_tensor_linearly_grained(
            graph: Pin<&mut Graph>,
            t: &Tensor,
            min_elements_per_tile: u32,
            grain_size: u32,
        ) -> Result<()>;
        fn map_tensor_linearly_with_offset_grained(
            graph: Pin<&mut Graph>,
            t: &Tensor,
            min_elements_per_tile: u32,
            grain_size: u32,
            offset: u32,
            ascending: bool,
        ) -> Result<()>;
        fn map_tensor_linearly(graph: Pin<&mut Graph>, t: &Tensor) -> Result<()>;
        fn map_tensor_linearly_with_offset(
            graph: Pin<&mut Graph>,
            t: &Tensor,
            offset: u32,
            ascending: bool,
        ) -> Result<()>;
        fn choose_mapping_offset(num_tiles: usize, shape: &[usize]) -> Result<usize>;
        fn choose_mapping_offset_seeded(num_tiles: usize, shape: &[usize], seed: usize) -> Result<usize>;
        fn get_tile_imbalance(
            graph: &Graph,
            t: &Tensor,
            min_elements_per_tile: u32,
            grain_size: u32,
        ) -> Result<u32>;
        fn clone_to_ipu(
            graph: Pin<&mut Graph>,
            t: &Tensor,
            dst_ipu: u32,
            name: &str,
            method_code: u8,
        ) -> Result<UniquePtr<Tensor>>;
        fn clone_to_graph(
            src: Pin<&mut Graph>,
            dst: Pin<&mut Graph>,
            t: &Tensor,
            name: &str,
            method_code: u8,
        ) -> Result<UniquePtr<Tensor>>;
        fn clone_and_expand_aliasing(
            graph: Pin<&mut Graph>,
            t: &Tensor,
            offset: u32,
            name: &str,
            out_offset: &mut u32,
        ) -> Result<UniquePtr<Tensor>>;
        fn copy_to_ipu(
            graph: Pin<&mut Graph>,
            t: &Tensor,
            seq: Pin<&mut Sequence>,
            dst_ipu: u32,
            name: &str,
            method_code: u8,
        ) -> Result<UniquePtr<Tensor>>;
        fn create_ipu_copy(
            graph: Pin<&mut Graph>,
            t: &Tensor,
            dst_ipu: u32,
            copy_src: Pin<&mut Tensor>,
            copy_dst: Pin<&mut Tensor>,
            name: &str,
            method_code: u8,
        ) -> Result<UniquePtr<Tensor>>;
        fn dim_is_split_over_tiles(graph: &Graph, t: &Tensor, dim: u32) -> Result<bool>;
        fn dim_is_split_over_ipus(graph: &Graph, t: &Tensor, dim: u32) -> Result<bool>;
        fn create_broadcast_operand(
            graph: Pin<&mut Graph>,
            full: &Tensor,
            type_code: u8,
            dim: u32,
            dither: bool,
            name: &str,
        ) -> Result<UniquePtr<Tensor>>;
        fn transform_tile_index(tile: u32, num_tiles: u32, offset: u32, ascending: bool) -> Result<u32>;
        fn inv_transform_tile_index(tile: u32, num_tiles: u32, offset: u32, ascending: bool) -> Result<u32>;

        // Util.hpp
        fn duplicate(
            graph: Pin<&mut Graph>,
            t: &Tensor,
            seq: Pin<&mut Sequence>,
            name: &str,
            method_code: u8,
        ) -> Result<UniquePtr<Tensor>>;
        fn clone_n(
            graph: Pin<&mut Graph>,
            t: &Tensor,
            n: u32,
            name: &str,
            method_code: u8,
        ) -> Result<UniquePtr<Tensor>>;
        fn balanced_partition(range_upper_bound: i32, split_count: i32) -> Result<Vec<i32>>;
        fn factor_dims(t: &Tensor, factors: &[usize], start_dim: u32) -> Result<UniquePtr<Tensor>>;
        fn unfactor_dims(t: &Tensor, num_dims: u32, start_dim: u32) -> Result<UniquePtr<Tensor>>;

        // VarStructure.hpp
        fn detect_innermost_grouping(graph: &Graph, t: &Tensor) -> Result<u32>;
        // Flattened (first, second) pairs of `GroupingInfo`.
        fn detect_dim_groupings_flat(graph: &Graph, t: &Tensor) -> Result<Vec<u32>>;
        fn create_partitionable_tensor(
            graph: Pin<&mut Graph>,
            type_code: u8,
            shape: &[usize],
            n_partitions: &[usize],
            name: &str,
        ) -> Result<UniquePtr<Tensor>>;

        // TensorMetaData.hpp: opaque type. popsparse re-imports it as
        // `crate::bridge::poputil::ffi::TensorMetaData` (C++ `poputil::TensorMetaData`).
        #[namespace = "poputil"]
        type TensorMetaData;
        fn tensor_meta_data_new() -> Result<UniquePtr<TensorMetaData>>;
        fn tensor_meta_data_clone(src: &TensorMetaData) -> Result<UniquePtr<TensorMetaData>>;
        fn tensor_meta_data_has_data(meta: &TensorMetaData) -> Result<bool>;

        // TileMapping.hpp: TensorUseTracker (opaque; C++ `poputil::TensorUseTracker`).
        // `method_code`: 0 OptimizeHaloRegions, 1 ConstrainMappingToUsedTiles, 2 None.
        #[namespace = "poputil"]
        type TensorUseTracker;
        fn tensor_use_tracker_new(num_tiles: u32, start_tile: u32, ascending: bool) -> Result<UniquePtr<TensorUseTracker>>;
        fn tensor_use_tracker_clone(other: &TensorUseTracker) -> Result<UniquePtr<TensorUseTracker>>;
        fn tensor_use_tracker_add(tracker: Pin<&mut TensorUseTracker>, graph: &Graph, tile: u32, t: &Tensor) -> Result<()>;
        fn tensor_use_tracker_merge(tracker: Pin<&mut TensorUseTracker>, other: UniquePtr<TensorUseTracker>) -> Result<()>;
        fn tensor_use_tracker_resolve(
            tracker: Pin<&mut TensorUseTracker>,
            graph: &Graph,
            grain_size: u32,
            min_elements_per_tile: u32,
            extend_partial_usage: bool,
            method_code: u8,
        ) -> Result<()>;
        fn tensor_use_tracker_map_by_use(
            tracker: Pin<&mut TensorUseTracker>,
            graph: Pin<&mut Graph>,
            grain_size: u32,
            min_elements_per_tile: u32,
            extend_partial_usage: bool,
            method_code: u8,
        ) -> Result<()>;
        fn tensor_use_tracker_is_empty(tracker: &TensorUseTracker) -> Result<bool>;

        // DebugInfo.hpp: OpDebugInfo (opaque). Only the constructor is wrapped; `add` needs core ProfileValue.
        #[namespace = "poputil"]
        type OpDebugInfo;
        fn op_debug_info_new(context_name: &str, op_name: &str) -> Result<UniquePtr<OpDebugInfo>>;

        // GraphFunction.hpp: shim-owned signature and function objects (see shim/poputil.h).
        // Arguments reach C++ callbacks through core append states (see shim/poputil.cc).
        #[namespace = "poplar"]
        type Target = crate::ffi::Target;
        #[namespace = "poplar_shim"]
        type TensorList = crate::ffi::TensorList;
        type GraphFnSignature;
        type VoidFn;
        type TensorFn;
        fn graph_fn_signature_new() -> Result<UniquePtr<GraphFnSignature>>;
        // `kind`: 0 InputArg, 1 OutputArg, 2 InOutArg.
        fn graph_fn_signature_push(sig: Pin<&mut GraphFnSignature>, kind: u8, similar: &Tensor, name: &str) -> Result<()>;
        fn graph_fn_signature_push_created(sig: Pin<&mut GraphFnSignature>, name: &str) -> Result<()>;
        fn void_fn_new(
            graph: Pin<&mut Graph>,
            sig: &GraphFnSignature,
            args_state: usize,
            seq_state: usize,
            inlined: bool,
        ) -> Result<UniquePtr<VoidFn>>;
        fn void_fn_call(f: Pin<&mut VoidFn>, args: &TensorList, seq: Pin<&mut Sequence>) -> Result<()>;
        fn tensor_fn_new(
            graph: Pin<&mut Graph>,
            sig: &GraphFnSignature,
            args_state: usize,
            seq_state: usize,
            result_state: usize,
            inlined: bool,
        ) -> Result<UniquePtr<TensorFn>>;
        fn tensor_fn_call(f: Pin<&mut TensorFn>, args: &TensorList, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;

        // VarStructure.hpp: iterateTensorPartitions (state: core append state, see iterate.rs).
        fn iterate_tensor_partitions(t: &Tensor, n_partitions: &[usize], state: usize) -> Result<()>;
        fn tensor_copy_ref(t: &Tensor) -> Result<UniquePtr<Tensor>>;
        fn tensor_list_copy_at(list: &TensorList, index: usize) -> Result<UniquePtr<Tensor>>;

        // Util.hpp: device-half helpers (Target from core).
        fn cast_to_device_half_value(target: &Target, input: f64) -> Result<f64>;
        fn check_accuracy_when_cast(
            target: &Target,
            input: f64,
            in_code: u8,
            out_code: u8,
            tolerance: f64,
        ) -> Result<bool>;

        // Core opaque types re-imported for the DebugInfo, interval, and quarter families (shim/types.h, shim/interval.h).
        #[namespace = "poplar"]
        type ProfileValue = crate::ffi::ProfileValue;
        #[namespace = "poplar"]
        type ComputeSet = crate::ffi::ComputeSet;
        #[namespace = "poplar"]
        type OptionFlags = crate::ffi::OptionFlags;
        #[namespace = "poplar_shim"]
        type IntervalList = crate::ffi::IntervalList;
        #[namespace = "poplar_shim"]
        type TileMapping = crate::ffi::TileMapping;
        // Shim-owned types (see shim/poputil.h).
        type ArgTypeList;
        type RegionGroups;
        #[namespace = "poputil"]
        type ArgType;
        #[namespace = "poputil"]
        type PoplibsOpDebugInfo;

        // DebugInfo.hpp: ProfileValue constructors (toProfileValue overloads).
        fn pv_i32(v: i32) -> Result<UniquePtr<ProfileValue>>;
        fn pv_u32(v: u32) -> Result<UniquePtr<ProfileValue>>;
        fn pv_u64(v: u64) -> Result<UniquePtr<ProfileValue>>;
        fn pv_u64_ll(v: u64) -> Result<UniquePtr<ProfileValue>>;
        fn pv_i64_ll(v: i64) -> Result<UniquePtr<ProfileValue>>;
        fn pv_u8(v: u8) -> Result<UniquePtr<ProfileValue>>;
        fn pv_bool(v: bool) -> Result<UniquePtr<ProfileValue>>;
        fn pv_f32(v: f32) -> Result<UniquePtr<ProfileValue>>;
        fn pv_f64(v: f64) -> Result<UniquePtr<ProfileValue>>;
        fn pv_text(v: &str) -> Result<UniquePtr<ProfileValue>>;
        fn pv_bool_slice(v: &[bool]) -> Result<UniquePtr<ProfileValue>>;
        fn pv_compute_set(v: &ComputeSet) -> Result<UniquePtr<ProfileValue>>;
        fn pv_option_flags(v: &OptionFlags) -> Result<UniquePtr<ProfileValue>>;
        fn pv_sequence(v: &Sequence) -> Result<UniquePtr<ProfileValue>>;
        fn pv_tensor(v: &Tensor) -> Result<UniquePtr<ProfileValue>>;
        fn pv_type(type_code: u8) -> Result<UniquePtr<ProfileValue>>;
        fn pv_clone_method(method_code: u8) -> Result<UniquePtr<ProfileValue>>;

        // DebugInfo.hpp: ArgType, ArgType list, OpDebugInfo members, PoplibsOpDebugInfo.
        fn arg_type_new(name: &str, value: &ProfileValue) -> Result<UniquePtr<ArgType>>;
        fn arg_type_from_pair(name: &str, value: &ProfileValue) -> Result<UniquePtr<ArgType>>;
        fn arg_type_list_new() -> Result<UniquePtr<ArgTypeList>>;
        fn arg_type_list_push(list: Pin<&mut ArgTypeList>, arg: &ArgType) -> Result<()>;
        fn op_debug_info_add_value(info: Pin<&mut OpDebugInfo>, name: &str, value: &ProfileValue) -> Result<()>;
        fn op_debug_info_add_args(info: Pin<&mut OpDebugInfo>, name: &str, args: &ArgTypeList) -> Result<()>;
        fn poplibs_op_debug_info_new(
            context_name: &str,
            args: &ArgTypeList,
            op_name: &str,
        ) -> Result<UniquePtr<PoplibsOpDebugInfo>>;
        fn poplibs_op_debug_info_add_outputs(info: Pin<&mut PoplibsOpDebugInfo>, args: &ArgTypeList) -> Result<()>;
        fn poplibs_op_debug_info_add_output(info: Pin<&mut PoplibsOpDebugInfo>, t: &Tensor) -> Result<()>;

        // TileMapping.hpp / Util.hpp: nested tile mappings over the core TileMapping and IntervalList.
        fn calc_linear_tile_mapping_graph(graph: &Graph, shape: &[usize], min: u32, grain: u32) -> Result<UniquePtr<TileMapping>>;
        fn calc_linear_tile_mapping_target(target: &Target, shape: &[usize], min: u32, grain: u32) -> Result<UniquePtr<TileMapping>>;
        fn calc_linear_tile_mapping_tensor(graph: &Graph, t: &Tensor, offset: u32, ascending: bool) -> Result<UniquePtr<TileMapping>>;
        fn calc_linear_tile_mapping_typed(target: &Target, shape: &[usize], type_code: u8, offset: u32, ascending: bool) -> Result<UniquePtr<TileMapping>>;
        fn calc_linear_tile_mapping_and_new_offset(graph: &Graph, t: &Tensor, offset: u32, new_offset: &mut u32) -> Result<UniquePtr<TileMapping>>;
        fn tile_imbalance_of_mapping(mapping: &TileMapping, min: u32, grain: u32) -> Result<u32>;
        fn merge_adjacent_regions_flat(list: Pin<&mut IntervalList>) -> Result<()>;
        fn merge_adjacent_regions_nested(mapping: Pin<&mut TileMapping>) -> Result<()>;
        fn flatten_intervals(mapping: &TileMapping) -> Result<UniquePtr<IntervalList>>;
        fn split_regions_flat(
            regions: &IntervalList,
            grain: u32,
            max_partitions: u32,
            min_elements: u32,
            max_elements: u32,
            max_per_region: u32,
        ) -> Result<UniquePtr<TileMapping>>;
        fn split_regions_between_workers_flat(
            target: &Target,
            regions: &IntervalList,
            grain: u32,
            min_elements: u32,
            max_elements: u32,
            max_per_region: u32,
        ) -> Result<UniquePtr<TileMapping>>;
        fn split_regions_nested(
            regions: &TileMapping,
            grain: u32,
            max_partitions: u32,
            min_elements: u32,
            max_elements: u32,
            max_per_region: u32,
        ) -> Result<UniquePtr<RegionGroups>>;
        fn split_regions_between_workers_nested(
            target: &Target,
            regions: &TileMapping,
            grain: u32,
            min_elements: u32,
            max_elements: u32,
            max_per_region: u32,
        ) -> Result<UniquePtr<RegionGroups>>;
        fn region_groups_len(groups: &RegionGroups) -> Result<usize>;
        fn region_groups_mapping(groups: &RegionGroups, index: usize) -> Result<UniquePtr<TileMapping>>;
        fn interval_sequence_num_elements(mapping: &TileMapping) -> Result<usize>;
        fn calculate_unshuffling_intervals(list: &IntervalList) -> Result<UniquePtr<IntervalList>>;

        // Quarter (format codes: 0 F143, 1 F152).
        fn create_constant_metadata_tensor(graph: Pin<&mut Graph>, format_code: u8, scale: i32) -> Result<UniquePtr<Tensor>>;
        fn create_variable_metadata_tensor(graph: Pin<&mut Graph>, format_code: u8, scale: i32) -> Result<UniquePtr<Tensor>>;

        // ProgramFunction.hpp (rows 62-65): the callback body is written into a borrowed Sequence and returned to C++
        // as a Program; the Program never crosses into Rust. Copy overload for row 19 is built from tensors in the shim.
        // Core opaque Program (core_types); the ProgramFunction callback result is returned as UniquePtr<Program>.
        #[namespace = "poplar::program"]
        type Program = crate::bridge::core_types::ffi::Program;
        // Core opaque DebugNameAndId (core_runtime), re-imported for the DebugNameAndId overloads (rows 60, 64, 68).
        #[namespace = "poplar"]
        type DebugNameAndId = crate::bridge::core_runtime::ffi::DebugNameAndId;
        type ProgramFn;
        fn program_fn_new(
            graph: Pin<&mut Graph>,
            sig: &GraphFnSignature,
            args_state: usize,
            seq_state: usize,
            inlined: bool,
        ) -> Result<UniquePtr<ProgramFn>>;
        fn program_fn_call(f: Pin<&mut ProgramFn>, args: &TensorList) -> Result<UniquePtr<Program>>;
        fn void_fn_named_new(graph: Pin<&mut Graph>, sig: &GraphFnSignature, args_state: usize, seq_state: usize, name_state: usize, inlined: bool) -> Result<UniquePtr<VoidFn>>;
        fn tensor_fn_named_new(graph: Pin<&mut Graph>, sig: &GraphFnSignature, args_state: usize, seq_state: usize, name_state: usize, result_state: usize, inlined: bool) -> Result<UniquePtr<TensorFn>>;
        fn program_fn_named_new(graph: Pin<&mut Graph>, sig: &GraphFnSignature, args_state: usize, seq_state: usize, name_state: usize, inlined: bool) -> Result<UniquePtr<ProgramFn>>;
        fn pv_copy(src: &Tensor, dst: &Tensor, debug_id: &str) -> Result<UniquePtr<ProfileValue>>;

        // OptionParsing.hpp
        fn option_as_bool(value: &str) -> Result<bool>;

        // VertexTemplates.hpp: C++ reference outputs for the Rust reimplementation (CPU test only).
        fn template_vertex_bool_int_str(name: &str, b: bool, i: i64, s: &str) -> Result<String>;
        fn template_vertex_type_uint(name: &str, type_code: u8, n: u32) -> Result<String>;
        fn template_vertex_params_closing(first: bool) -> Result<String>;
    }
}
