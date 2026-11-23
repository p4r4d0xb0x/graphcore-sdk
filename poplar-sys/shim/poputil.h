#pragma once

// poputil shim header. Declarations follow the rows of
// api-manifest.d/poputil.toml that are wrapped; see poplar/src/poputil/ for the Rust side.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "rust/cxx.h"
#include <poplar/OptionFlags.hpp>
#include "interval.h"
#include <poplar/ProfileValue.hpp>
#include <poplar/DebugContext.hpp>
#include <poplar/Graph.hpp>
#include <poplar/Program.hpp>
#include <poplar/Tensor.hpp>
#include <poputil/TensorMetaData.hpp>
#include <poputil/TileMapping.hpp>
#include <poputil/DebugInfo.hpp>
#include <poputil/GraphFunction.hpp>

#include "graph.h"

namespace poplar_shim {
namespace poputil {

// Broadcast.hpp
void expand_to_match_ranks(poplar::Tensor &a, poplar::Tensor &b);
void broadcast_to_match_shape(poplar::Tensor &a, rust::Slice<const std::size_t> shape);
void broadcast_to_match_pair(poplar::Tensor &a, poplar::Tensor &b);
void broadcast_to_match_triple(poplar::Tensor &a, poplar::Tensor &b, poplar::Tensor &c);
bool can_broadcast_to_match(const poplar::Tensor &a, const poplar::Tensor &b);

// TileMapping.hpp
void map_tensor_linearly_grained(poplar::Graph &graph, const poplar::Tensor &t,
                                 std::uint32_t min_elements_per_tile, std::uint32_t grain_size);
void map_tensor_linearly_with_offset_grained(poplar::Graph &graph, const poplar::Tensor &t,
                                             std::uint32_t min_elements_per_tile,
                                             std::uint32_t grain_size, std::uint32_t offset,
                                             bool ascending);
void map_tensor_linearly(poplar::Graph &graph, const poplar::Tensor &t);
void map_tensor_linearly_with_offset(poplar::Graph &graph, const poplar::Tensor &t,
                                     std::uint32_t offset, bool ascending);
std::size_t choose_mapping_offset(std::size_t num_tiles, rust::Slice<const std::size_t> shape);
std::size_t choose_mapping_offset_seeded(std::size_t num_tiles, rust::Slice<const std::size_t> shape,
                                         std::size_t seed);
std::uint32_t get_tile_imbalance(const poplar::Graph &graph, const poplar::Tensor &t,
                                 std::uint32_t min_elements_per_tile, std::uint32_t grain_size);
std::unique_ptr<poplar::Tensor> clone_to_ipu(poplar::Graph &graph, const poplar::Tensor &t,
                                             std::uint32_t dst_ipu, rust::Str name,
                                             std::uint8_t method_code);
std::unique_ptr<poplar::Tensor> clone_to_graph(poplar::Graph &src, poplar::Graph &dst,
                                               const poplar::Tensor &t, rust::Str name,
                                               std::uint8_t method_code);
std::unique_ptr<poplar::Tensor> clone_and_expand_aliasing(poplar::Graph &graph,
                                                          const poplar::Tensor &t,
                                                          std::uint32_t offset, rust::Str name,
                                                          std::uint32_t &out_offset);
std::unique_ptr<poplar::Tensor> copy_to_ipu(poplar::Graph &graph, const poplar::Tensor &t,
                                            poplar::program::Sequence &seq, std::uint32_t dst_ipu,
                                            rust::Str name, std::uint8_t method_code);
std::unique_ptr<poplar::Tensor> create_ipu_copy(poplar::Graph &graph, const poplar::Tensor &t,
                                                std::uint32_t dst_ipu, poplar::Tensor &copy_src,
                                                poplar::Tensor &copy_dst, rust::Str name,
                                                std::uint8_t method_code);
bool dim_is_split_over_tiles(const poplar::Graph &graph, const poplar::Tensor &t, std::uint32_t dim);
bool dim_is_split_over_ipus(const poplar::Graph &graph, const poplar::Tensor &t, std::uint32_t dim);
std::unique_ptr<poplar::Tensor> create_broadcast_operand(poplar::Graph &graph,
                                                         const poplar::Tensor &full,
                                                         std::uint8_t type_code, std::uint32_t dim,
                                                         bool dither, rust::Str name);
std::uint32_t transform_tile_index(std::uint32_t tile, std::uint32_t num_tiles,
                                   std::uint32_t offset, bool ascending);
std::uint32_t inv_transform_tile_index(std::uint32_t tile, std::uint32_t num_tiles,
                                       std::uint32_t offset, bool ascending);

// Util.hpp
std::unique_ptr<poplar::Tensor> duplicate(poplar::Graph &graph, const poplar::Tensor &t,
                                          poplar::program::Sequence &seq, rust::Str name,
                                          std::uint8_t method_code);
std::unique_ptr<poplar::Tensor> clone_n(poplar::Graph &graph, const poplar::Tensor &t,
                                        std::uint32_t n, rust::Str name, std::uint8_t method_code);
rust::Vec<std::int32_t> balanced_partition(std::int32_t range_upper_bound, std::int32_t split_count);
std::unique_ptr<poplar::Tensor> factor_dims(const poplar::Tensor &t,
                                            rust::Slice<const std::size_t> factors,
                                            std::uint32_t start_dim);
std::unique_ptr<poplar::Tensor> unfactor_dims(const poplar::Tensor &t, std::uint32_t num_dims,
                                              std::uint32_t start_dim);

// VarStructure.hpp
std::uint32_t detect_innermost_grouping(const poplar::Graph &graph, const poplar::Tensor &t);
rust::Vec<std::uint32_t> detect_dim_groupings_flat(const poplar::Graph &graph,
                                                   const poplar::Tensor &t);
std::unique_ptr<poplar::Tensor> create_partitionable_tensor(poplar::Graph &graph,
                                                            std::uint8_t type_code,
                                                            rust::Slice<const std::size_t> shape,
                                                            rust::Slice<const std::size_t> n_partitions,
                                                            rust::Str name);

// TensorMetaData.hpp (opaque; see bridge/poputil.rs)
std::unique_ptr<::poputil::TensorMetaData> tensor_meta_data_new();
std::unique_ptr<::poputil::TensorMetaData> tensor_meta_data_clone(const ::poputil::TensorMetaData &src);
bool tensor_meta_data_has_data(const ::poputil::TensorMetaData &meta);

// TileMapping.hpp: TensorUseTracker (see bridge/poputil.rs)
std::unique_ptr<::poputil::TensorUseTracker> tensor_use_tracker_new(std::uint32_t num_tiles, std::uint32_t start_tile, bool ascending);
std::unique_ptr<::poputil::TensorUseTracker> tensor_use_tracker_clone(const ::poputil::TensorUseTracker &other);
void tensor_use_tracker_add(::poputil::TensorUseTracker &tracker, const poplar::Graph &graph, std::uint32_t tile, const poplar::Tensor &t);
void tensor_use_tracker_merge(::poputil::TensorUseTracker &tracker, std::unique_ptr<::poputil::TensorUseTracker> other);
void tensor_use_tracker_resolve(::poputil::TensorUseTracker &tracker, const poplar::Graph &graph, std::uint32_t grain_size, std::uint32_t min_elements_per_tile, bool extend_partial_usage, std::uint8_t method_code);
void tensor_use_tracker_map_by_use(::poputil::TensorUseTracker &tracker, poplar::Graph &graph, std::uint32_t grain_size, std::uint32_t min_elements_per_tile, bool extend_partial_usage, std::uint8_t method_code);
bool tensor_use_tracker_is_empty(const ::poputil::TensorUseTracker &tracker);

// DebugInfo.hpp: OpDebugInfo (see bridge/poputil.rs)
std::unique_ptr<::poputil::OpDebugInfo> op_debug_info_new(rust::Str context_name, rust::Str op_name);

// GraphFunction.hpp (see bridge/poputil.rs)
struct GraphFnSignature {
  ::poputil::graphfn::Signature sig;
};
struct VoidFn {
  std::unique_ptr<::poputil::graphfn::VoidFunction> fn;
};
struct TensorFn {
  std::unique_ptr<::poputil::graphfn::TensorFunction> fn;
};
std::unique_ptr<GraphFnSignature> graph_fn_signature_new();
void graph_fn_signature_push(GraphFnSignature &sig, std::uint8_t kind, const poplar::Tensor &similar, rust::Str name);
void graph_fn_signature_push_created(GraphFnSignature &sig, rust::Str name);
std::unique_ptr<VoidFn> void_fn_new(poplar::Graph &graph, const GraphFnSignature &sig, std::size_t args_state, std::size_t seq_state, bool inlined);
void void_fn_call(VoidFn &f, const TensorList &args, poplar::program::Sequence &seq);
std::unique_ptr<TensorFn> tensor_fn_new(poplar::Graph &graph, const GraphFnSignature &sig, std::size_t args_state, std::size_t seq_state, std::size_t result_state, bool inlined);
std::unique_ptr<poplar::Tensor> tensor_fn_call(TensorFn &f, const TensorList &args, poplar::program::Sequence &seq);

// VarStructure.hpp (iterateTensorPartitions) and copy helpers
void iterate_tensor_partitions(const poplar::Tensor &t, rust::Slice<const std::size_t> n_partitions, std::size_t state);
std::unique_ptr<poplar::Tensor> tensor_copy_ref(const poplar::Tensor &t);
std::unique_ptr<poplar::Tensor> tensor_list_copy_at(const TensorList &list, std::size_t index);

// Util.hpp: device-half helpers
double cast_to_device_half_value(const poplar::Target &target, double input);
bool check_accuracy_when_cast(const poplar::Target &target, double input, std::uint8_t in_code, std::uint8_t out_code, double tolerance);

// DebugInfo.hpp (ProfileValue, ArgType, PoplibsOpDebugInfo)
struct ArgTypeList {
  std::vector<::poputil::ArgType> items;
};
std::unique_ptr<poplar::ProfileValue> pv_i32(std::int32_t v);
std::unique_ptr<poplar::ProfileValue> pv_u32(std::uint32_t v);
std::unique_ptr<poplar::ProfileValue> pv_u64(std::uint64_t v);
std::unique_ptr<poplar::ProfileValue> pv_u64_ll(std::uint64_t v);
std::unique_ptr<poplar::ProfileValue> pv_i64_ll(std::int64_t v);
std::unique_ptr<poplar::ProfileValue> pv_u8(std::uint8_t v);
std::unique_ptr<poplar::ProfileValue> pv_bool(bool v);
std::unique_ptr<poplar::ProfileValue> pv_f32(float v);
std::unique_ptr<poplar::ProfileValue> pv_f64(double v);
std::unique_ptr<poplar::ProfileValue> pv_text(rust::Str v);
std::unique_ptr<poplar::ProfileValue> pv_bool_slice(rust::Slice<const bool> v);
std::unique_ptr<poplar::ProfileValue> pv_compute_set(const poplar::ComputeSet &set);
std::unique_ptr<poplar::ProfileValue> pv_option_flags(const poplar::OptionFlags &flags);
std::unique_ptr<poplar::ProfileValue> pv_sequence(const poplar::program::Sequence &seq);
std::unique_ptr<poplar::ProfileValue> pv_tensor(const poplar::Tensor &t);
std::unique_ptr<poplar::ProfileValue> pv_type(std::uint8_t type_code);
std::unique_ptr<poplar::ProfileValue> pv_clone_method(std::uint8_t method_code);
std::unique_ptr<::poputil::ArgType> arg_type_new(rust::Str name, const poplar::ProfileValue &value);
std::unique_ptr<::poputil::ArgType> arg_type_from_pair(rust::Str name, const poplar::ProfileValue &value);
std::unique_ptr<ArgTypeList> arg_type_list_new();
void arg_type_list_push(ArgTypeList &list, const ::poputil::ArgType &arg);
void op_debug_info_add_value(::poputil::OpDebugInfo &info, rust::Str name, const poplar::ProfileValue &value);
void op_debug_info_add_args(::poputil::OpDebugInfo &info, rust::Str name, const ArgTypeList &args);
std::unique_ptr<::poputil::PoplibsOpDebugInfo> poplibs_op_debug_info_new(rust::Str context_name, const ArgTypeList &args, rust::Str op_name);
void poplibs_op_debug_info_add_outputs(::poputil::PoplibsOpDebugInfo &info, const ArgTypeList &args);
void poplibs_op_debug_info_add_output(::poputil::PoplibsOpDebugInfo &info, const poplar::Tensor &t);

// TileMapping.hpp / Util.hpp (nested mappings: core TileMapping and IntervalList)
struct RegionGroups {
  std::vector<std::vector<std::vector<poplar::Interval>>> groups;
};
std::unique_ptr<TileMapping> calc_linear_tile_mapping_graph(const poplar::Graph &graph, rust::Slice<const std::size_t> shape, std::uint32_t min, std::uint32_t grain);
std::unique_ptr<TileMapping> calc_linear_tile_mapping_target(const poplar::Target &target, rust::Slice<const std::size_t> shape, std::uint32_t min, std::uint32_t grain);
std::unique_ptr<TileMapping> calc_linear_tile_mapping_tensor(const poplar::Graph &graph, const poplar::Tensor &t, std::uint32_t offset, bool ascending);
std::unique_ptr<TileMapping> calc_linear_tile_mapping_typed(const poplar::Target &target, rust::Slice<const std::size_t> shape, std::uint8_t type_code, std::uint32_t offset, bool ascending);
std::unique_ptr<TileMapping> calc_linear_tile_mapping_and_new_offset(const poplar::Graph &graph, const poplar::Tensor &t, std::uint32_t offset, std::uint32_t &new_offset);
std::uint32_t tile_imbalance_of_mapping(const TileMapping &mapping, std::uint32_t min, std::uint32_t grain);
void merge_adjacent_regions_flat(IntervalList &list);
void merge_adjacent_regions_nested(TileMapping &mapping);
std::unique_ptr<IntervalList> flatten_intervals(const TileMapping &mapping);
std::unique_ptr<TileMapping> split_regions_flat(const IntervalList &regions, std::uint32_t grain, std::uint32_t max_partitions, std::uint32_t min_elements, std::uint32_t max_elements, std::uint32_t max_per_region);
std::unique_ptr<TileMapping> split_regions_between_workers_flat(const poplar::Target &target, const IntervalList &regions, std::uint32_t grain, std::uint32_t min_elements, std::uint32_t max_elements, std::uint32_t max_per_region);
std::unique_ptr<RegionGroups> split_regions_nested(const TileMapping &regions, std::uint32_t grain, std::uint32_t max_partitions, std::uint32_t min_elements, std::uint32_t max_elements, std::uint32_t max_per_region);
std::unique_ptr<RegionGroups> split_regions_between_workers_nested(const poplar::Target &target, const TileMapping &regions, std::uint32_t grain, std::uint32_t min_elements, std::uint32_t max_elements, std::uint32_t max_per_region);
std::size_t region_groups_len(const RegionGroups &groups);
std::unique_ptr<TileMapping> region_groups_mapping(const RegionGroups &groups, std::size_t index);
std::size_t interval_sequence_num_elements(const TileMapping &mapping);
std::unique_ptr<IntervalList> calculate_unshuffling_intervals(const IntervalList &list);

// Quarter (poplar::QuarterMetadata::Format codes: 0 F143, 1 F152)
std::unique_ptr<poplar::Tensor> create_constant_metadata_tensor(poplar::Graph &graph, std::uint8_t format_code, std::int32_t scale);
std::unique_ptr<poplar::Tensor> create_variable_metadata_tensor(poplar::Graph &graph, std::uint8_t format_code, std::int32_t scale);

// ProgramFunction.hpp (see bridge/poputil.rs)
struct ProgramFn {
  std::unique_ptr<::poputil::graphfn::ProgramFunction> fn;
};
std::unique_ptr<ProgramFn> program_fn_new(poplar::Graph &graph, const GraphFnSignature &sig, std::size_t args_state, std::size_t seq_state, bool inlined);
std::unique_ptr<poplar::program::Program> program_fn_call(ProgramFn &f, const TensorList &args);
// DebugInfo.hpp: toProfileValue(const poplar::program::Copy &) for row 19
std::unique_ptr<poplar::ProfileValue> pv_copy(const poplar::Tensor &src, const poplar::Tensor &dst, rust::Str debug_id);

// OptionParsing.hpp
bool option_as_bool(rust::Str value);

// VertexTemplates.hpp (reference outputs for the CPU comparison test)
rust::String template_vertex_bool_int_str(rust::Str name, bool b, std::int64_t i, rust::Str s);
rust::String template_vertex_type_uint(rust::Str name, std::uint8_t type_code, std::uint32_t n);
rust::String template_vertex_params_closing(bool first);

// DebugNameAndId overloads (rows 60, 64, 68): the body also receives the Poplar debug path name.
std::unique_ptr<VoidFn> void_fn_named_new(poplar::Graph &graph, const GraphFnSignature &sig, std::size_t args_state, std::size_t seq_state, std::size_t name_state, bool inlined);
std::unique_ptr<TensorFn> tensor_fn_named_new(poplar::Graph &graph, const GraphFnSignature &sig, std::size_t args_state, std::size_t seq_state, std::size_t name_state, std::size_t result_state, bool inlined);
std::unique_ptr<ProgramFn> program_fn_named_new(poplar::Graph &graph, const GraphFnSignature &sig, std::size_t args_state, std::size_t seq_state, std::size_t name_state, bool inlined);

} // namespace poputil
} // namespace poplar_shim
