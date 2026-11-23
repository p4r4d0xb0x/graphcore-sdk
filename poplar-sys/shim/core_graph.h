#pragma once
#include "rust/cxx.h"
#include <poplar/Graph.hpp>
#include <poplar/DataStream.hpp>
#include <poplar/OptionFlags.hpp>
#include <poplar/Tensor.hpp>
#include <poplar/Program.hpp>
#include <poplar/GraphElements.hpp>
#include <poplar/Interval.hpp>
#include <poplar/VariableRef.hpp>
#include <poplar/Error.hpp>
#include <poplar/FunctionBufferMappingType.hpp>
#include <poplar/PerfEstimateFunc.hpp>
#include <poplar/SerializationFormat.hpp>
#include "graph.h"
#include "interval.h"
#include <tuple>
#include "rust/cxx.h"
namespace poplar_shim { namespace core_graph {
struct SortedRegions {
  std::vector<std::vector<poplar::Interval>> items;
  std::vector<std::size_t> aliases;
};
struct ConnectionDesc {
  enum class Kind : std::uint8_t { Tensor, Tensors, Scalar };
  Kind kind;
  std::string field;
  std::vector<poplar::Tensor> tensors;
  std::uint8_t code = 0;
  std::vector<std::uint8_t> value;
};
rust::String core_graph_version_string();
rust::String core_graph_package_hash();
std::unique_ptr<poplar::Graph> core_graph_new_default_graph();
std::unique_ptr<poplar::Graph> core_graph_new_target_graph(const poplar::Target &, std::uint32_t);
void core_graph_set_field_size(poplar::Graph &, const poplar::VertexRef &, rust::Str, std::size_t);
std::size_t core_graph_get_field_size(const poplar::Graph &, const poplar::VertexRef &, rust::Str);
double core_graph_get_max_vertex_field_value(const poplar::Graph &, rust::Str, rust::Str);
std::uint64_t core_graph_get_max_vertex_field_value_u64(const poplar::Graph &, rust::Str, rust::Str);
std::int64_t core_graph_get_max_vertex_field_value_i64(const poplar::Graph &, rust::Str, rust::Str);
std::uint32_t core_graph_convert_tile_to_top(const poplar::Graph &, std::uint32_t);
std::uint32_t core_graph_convert_top_to_tile(const poplar::Graph &, std::uint32_t);
std::uint32_t core_graph_convert_virtual_to_physical(const poplar::Graph &, std::uint32_t);
std::uint32_t core_graph_convert_physical_to_virtual(const poplar::Graph &, std::uint32_t);
std::uint32_t core_graph_convert_physical_to_virtual_ipu(const poplar::Graph &, std::uint32_t, std::uint32_t);
std::unique_ptr<poplar_shim::TileMapping> core_graph_get_variable_tile_mapping(const poplar::Graph &, const poplar::Tensor &);
std::unique_ptr<poplar_shim::TileMapping> core_graph_get_tile_mapping_full(const poplar::Graph &, const poplar::Tensor &, bool, bool);
std::unique_ptr<poplar_shim::TileMapping> core_graph_get_tile_mapping_with_status(const poplar::Graph &, const poplar::Tensor &, bool &, bool);
bool core_graph_get_tile_mapping_complete(const poplar::Graph &, const poplar::Tensor &, bool);
std::unique_ptr<SortedRegions> core_graph_get_sorted_regions(const poplar::Graph &, const poplar::Tensor &, const poplar_shim::IntervalList &, bool);
std::unique_ptr<SortedRegions> core_graph_get_sorted_regions_with_aliases(const poplar::Graph &, const poplar::Tensor &, const poplar_shim::IntervalList &, bool);
std::unique_ptr<poplar::TensorRearranger> core_graph_get_simplifying_rearranger(const poplar::Graph &, const poplar::Tensor &);
void core_graph_reorder_to_simplify(const poplar::Graph &, poplar::Tensor &, rust::Slice<const std::size_t>, bool);
std::size_t core_graph_sorted_region_count(const SortedRegions &);
std::size_t core_graph_sorted_region_interval_count(const SortedRegions &, std::size_t);
std::size_t core_graph_sorted_region_interval_begin(const SortedRegions &, std::size_t, std::size_t);
std::size_t core_graph_sorted_region_interval_end(const SortedRegions &, std::size_t, std::size_t);
std::size_t core_graph_sorted_region_alias_count(const SortedRegions &);
std::size_t core_graph_sorted_region_alias(const SortedRegions &, std::size_t);
rust::Vec<std::uint8_t> core_graph_serialize(const poplar::Graph &, std::uint32_t);
rust::Vec<std::uint8_t> core_graph_serialize_with_programs(const poplar::Graph &, rust::Slice<const std::size_t>, std::uint32_t);
rust::Vec<std::uint8_t> core_graph_serialize_tensors(const poplar::Graph &, const poplar_shim::TensorList &, std::uint32_t);
std::unique_ptr<poplar_shim::TensorList> core_graph_deserialize_tensors(poplar::Graph &, rust::Slice<const std::uint8_t>, std::uint32_t);
std::unique_ptr<poplar::VertexPerfEstimate> core_graph_get_perf_estimate(const poplar::Graph &, const poplar::VertexRef &);
std::uint64_t core_graph_perf_estimate_cycles(const poplar::VertexPerfEstimate &);
std::uint64_t core_graph_perf_estimate_flops(const poplar::VertexPerfEstimate &);
void core_graph_set_perf_estimate_value(poplar::Graph &, const poplar::VertexRef &, const poplar::VertexPerfEstimate &);
void core_graph_create_host_write_rearranged(poplar::Graph &, rust::Str, const poplar::Tensor &, bool);
void core_graph_create_host_read_rearranged(poplar::Graph &, rust::Str, const poplar::Tensor &, bool);
std::unique_ptr<poplar::VertexRef> core_graph_add_vertex_with_connections(poplar::Graph &, const poplar::ComputeSet &, rust::Str, const rust::Vec<rust::String> &, const poplar_shim::TensorList &);
std::unique_ptr<poplar::VertexRef> core_graph_add_external_exchange_vertex(poplar::Graph &, const poplar::ComputeSet &, rust::Str, std::uint32_t, bool, bool);
void core_graph_set_init_callback(poplar::Graph &, const poplar::VertexRef &, rust::Str, std::uint8_t, std::size_t);
std::unique_ptr<ConnectionDesc> core_graph_connection_desc_tensor(rust::Str, const poplar::Tensor &);
std::unique_ptr<ConnectionDesc> core_graph_connection_desc_tensors(rust::Str, const poplar_shim::TensorList &);
std::unique_ptr<ConnectionDesc> core_graph_connection_desc_scalar(rust::Str, std::uint8_t, rust::Slice<const std::uint8_t>);
std::unique_ptr<poplar::VertexRef> core_graph_add_vertex_descriptions(poplar::Graph &, const poplar::ComputeSet &, rust::Str, rust::Slice<const std::size_t>);
std::unique_ptr<poplar::DataStream> core_graph_add_host_to_device_fifo(poplar::Graph &, rust::Str, std::uint8_t, std::size_t, std::uint32_t, const poplar::OptionFlags &);
std::unique_ptr<poplar::DataStream> core_graph_add_device_to_host_fifo(poplar::Graph &, rust::Str, std::uint8_t, std::size_t, const poplar::OptionFlags &);
std::unique_ptr<poplar::RemoteBuffer> core_graph_add_remote_buffer(poplar::Graph &, rust::Str, std::uint8_t, std::size_t, std::size_t, bool, bool);
unsigned core_graph_get_num_vertices(const poplar::Graph &);
bool core_graph_has_codelet(const poplar::Graph &, rust::Str);
void core_graph_set_perf_estimate(poplar::Graph &, const poplar::VertexRef &, std::uint64_t, std::uint64_t);
std::size_t core_graph_get_max_field_dim(const poplar::Graph &, rust::Str, rust::Str, std::uint32_t);
rust::String core_graph_output_vertex_graph(const poplar::Graph &);
rust::String core_graph_output_compute_graph(const poplar::Graph &);
unsigned core_graph_replication_factor(const poplar::Graph &);
std::unique_ptr<poplar::Tensor> core_graph_add_replication_index_constant(poplar::Graph &);
std::unique_ptr<poplar::Tensor> core_graph_find_unbroadcast_tensor(const poplar::Graph &, const poplar::Tensor &);
rust::String core_graph_add_codelets_source(poplar::Graph &, rust::Str, std::uint32_t, rust::Str, rust::Str);
rust::String core_graph_add_codelets_array(poplar::Graph &, const rust::Vec<rust::String> &, rust::Str, rust::Str);
rust::String core_graph_add_codelets_stream(poplar::Graph &, rust::Str, rust::Str, std::uint32_t, rust::Str);
void core_graph_add_codelets_stream_quiet(poplar::Graph &, rust::Str, rust::Str, std::uint32_t, rust::Str);
void core_graph_add_codelet_placeholder(poplar::Graph &, rust::Str, rust::Str);
void core_graph_set_initial_vertex(poplar::Graph &, const poplar::VertexRef &, rust::Str, std::uint8_t, rust::Slice<const std::uint8_t>, bool);
void core_graph_set_initial_tensor(poplar::Graph &, const poplar::Tensor &, std::uint8_t, rust::Slice<const std::uint8_t>, bool);
void core_graph_set_initial_tensor_replicas(poplar::Graph &, const poplar::Tensor &, rust::Slice<const std::uint32_t>, rust::Slice<const std::uint32_t>);
std::unique_ptr<poplar::Graph> core_graph_create_virtual_graph_tiles(poplar::Graph &, std::uint32_t);
std::unique_ptr<poplar::Graph> core_graph_create_virtual_graph_range(poplar::Graph &, std::uint32_t, std::uint32_t);
std::unique_ptr<poplar::Graph> core_graph_create_virtual_graph_tiles_list(poplar::Graph &, rust::Slice<const std::uint32_t>);
std::unique_ptr<poplar::Graph> core_graph_get_top_level_graph(poplar::Graph &);
const poplar::Target &core_graph_target(const poplar::Graph &);
void core_graph_connect_scalar(poplar::Graph &, const poplar::VertexRef &, rust::Str, std::uint8_t, rust::Slice<const std::uint8_t>);
rust::String core_graph_error_code_to_string(std::uint32_t);
std::uint32_t core_graph_error_code_from_string(rust::Str);
rust::String core_graph_error_code_to_stream(std::uint32_t);
std::uint32_t core_graph_error_code_from_stream(rust::Str);
std::unique_ptr<poplar::ErrorLocation> core_graph_error_location_new();
std::unique_ptr<poplar::ErrorLocation> core_graph_error_location_clone(const poplar::ErrorLocation &);
void core_graph_error_location_assign(poplar::ErrorLocation &, const poplar::ErrorLocation &);
bool core_graph_error_location_eq(const poplar::ErrorLocation &, const poplar::ErrorLocation &);
bool core_graph_error_location_ne(const poplar::ErrorLocation &, const poplar::ErrorLocation &);
std::size_t core_graph_error_location_hash(const poplar::ErrorLocation &);
bool core_graph_error_location_is_set(const poplar::ErrorLocation &);
std::uint32_t core_graph_error_location_tile(const poplar::ErrorLocation &);
rust::String core_graph_error_location_to_string(const poplar::ErrorLocation &);
std::unique_ptr<poplar::VariableRef> core_graph_variable_ref_new(std::uint32_t);
std::size_t core_graph_variable_ref_hash(const poplar::VariableRef &);
std::size_t core_graph_variable_ref_std_hash(const poplar::VariableRef &);
std::unique_ptr<poplar::VariableRef> core_graph_variable_ref_clone(const poplar::VariableRef &);
void core_graph_variable_ref_assign(poplar::VariableRef &, const poplar::VariableRef &);
bool core_graph_variable_ref_eq(const poplar::VariableRef &, const poplar::VariableRef &);
bool core_graph_variable_ref_lt(const poplar::VariableRef &, const poplar::VariableRef &);
std::unique_ptr<poplar::VariableInterval> core_graph_variable_interval_new(const poplar::VariableRef &, std::size_t, std::size_t);
bool core_graph_variable_interval_eq(const poplar::VariableInterval &, const poplar::VariableInterval &);
bool core_graph_variable_interval_lt(const poplar::VariableInterval &, const poplar::VariableInterval &);
std::unique_ptr<poplar::VariableInterval> core_graph_variable_interval_default();
std::unique_ptr<poplar::VariableInterval> core_graph_variable_interval_clone(const poplar::VariableInterval &);
void core_graph_variable_interval_assign(poplar::VariableInterval &, const poplar::VariableInterval &);
std::unique_ptr<poplar::Tensor> core_graph_get_variable(const poplar::Graph &, const poplar::VariableRef &);
bool core_graph_is_constant(const poplar::Graph &, const poplar::VariableRef &);
std::unique_ptr<poplar::Function> core_graph_add_function(poplar::Graph &, const poplar::program::Program &);
std::unique_ptr<poplar::FunctionBuffer> core_graph_add_function_buffer(poplar::Graph &, const poplar::Function &, std::uint32_t);
std::unique_ptr<poplar::HostFunction> core_graph_add_host_function(poplar::Graph &, rust::Str,
    rust::Slice<const std::uint8_t>, rust::Slice<const std::size_t>,
    rust::Slice<const std::uint8_t>, rust::Slice<const std::size_t>);
std::unique_ptr<poplar::Tensor> core_graph_add_external_variable(poplar::Graph &, std::uint8_t, rust::Slice<const std::size_t>, rust::Str);
std::unique_ptr<poplar::Tensor> core_graph_add_variable(poplar::Graph &, std::uint8_t, rust::Slice<const std::size_t>, std::uint32_t);
std::unique_ptr<poplar::Tensor> core_graph_add_variable_metadata(poplar::Graph &, std::uint8_t, const poplar::Tensor &, rust::Slice<const std::size_t>, std::uint32_t);
std::unique_ptr<poplar::Tensor> core_graph_add_constant(poplar::Graph &, std::uint8_t, rust::Slice<const std::size_t>, rust::Slice<const std::uint8_t>);
std::unique_ptr<poplar::Tensor> core_graph_add_constant_half(poplar::Graph &, rust::Slice<const std::size_t>, rust::Slice<const std::uint8_t>);
std::unique_ptr<poplar::Tensor> core_graph_add_constant_metadata(poplar::Graph &, std::uint8_t, const poplar::Tensor &, rust::Slice<const std::size_t>, rust::Slice<const std::uint8_t>);
std::unique_ptr<poplar::Tensor> core_graph_add_constant_scalar(poplar::Graph &, std::uint8_t, rust::Slice<const std::size_t>, rust::Slice<const std::uint8_t>);
std::unique_ptr<poplar::Tensor> core_graph_add_constant_scalar_metadata(poplar::Graph &, std::uint8_t, const poplar::Tensor &, rust::Slice<const std::size_t>, rust::Slice<const std::uint8_t>);
std::unique_ptr<poplar::Tensor> core_graph_clone_typed(poplar::Graph &, std::uint8_t, const poplar::Tensor &, std::uint32_t);
std::unique_ptr<poplar::Tensor> core_graph_clone_typed_metadata(poplar::Graph &, std::uint8_t, const poplar::Tensor &, const poplar::Tensor &, std::uint32_t);
std::unique_ptr<poplar::Tensor> core_graph_clone_n_typed(poplar::Graph &, std::uint8_t, const poplar::Tensor &, std::size_t, std::uint32_t, std::uint32_t);
std::unique_ptr<poplar::Tensor> core_graph_clone_n_typed_metadata(poplar::Graph &, std::uint8_t, const poplar::Tensor &, const poplar::Tensor &, std::size_t, std::uint32_t, std::uint32_t);
std::unique_ptr<poplar::Tensor> core_graph_clone(poplar::Graph &, const poplar::Tensor &, std::uint8_t, std::size_t);
} }
