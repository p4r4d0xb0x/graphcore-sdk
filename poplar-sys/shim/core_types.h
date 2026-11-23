#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "rust/cxx.h"
#include <poplar/Graph.hpp>
#include <poplar/Program.hpp>
#include <poplar/Tensor.hpp>
#include <poplar/GraphElements.hpp>
#include <poplar/DataStream.hpp>
#include <poplar/PrintTensor.hpp>
#include <poplar/TypeConversion.hpp>
#include <poplar/TypeTraits.hpp>
#include <poplar/CodeletFileType.hpp>
#include <poplar/FunctionBufferMappingType.hpp>
#include <poplar/TargetType.hpp>
#include <poplar/TensorCloneMethod.hpp>
#include <poplar/VariableMappingMethod.hpp>
#include <poplar/VectorLayout.hpp>
#include <poplar/IpuLinkConfiguration.hpp>
#include <poplar/IpuLinkTopology.hpp>
#include <poplar/GlobalExchangeConstraints.hpp>
#include <poplar/replication_factor.hpp>

#include <poplar/CodeletFileType.hpp>
#include <poplar/FunctionBufferMappingType.hpp>
#include <poplar/TargetType.hpp>
#include <poplar/TensorCloneMethod.hpp>
#include <poplar/VariableMappingMethod.hpp>
#include <poplar/VectorLayout.hpp>
#include <poplar/IpuLinkConfiguration.hpp>
#include <poplar/IpuLinkTopology.hpp>
#include <poplar/GlobalExchangeConstraints.hpp>
#include <poplar/replication_factor.hpp>

#include <poplar/Quarter.hpp>
#include <poplar/Half.hpp>
#include <gccs/ArrayRef.hpp>
#include <poplar/SyncType.hpp>
namespace poplar_shim { namespace core_types {
std::uint32_t vertex_ref_get_id(const poplar::VertexRef &vertex);
std::unique_ptr<poplar::FieldRef> vertex_ref_field(const poplar::VertexRef &vertex, rust::Str field);
std::unique_ptr<poplar::FieldRef> field_ref_index(const poplar::FieldRef &field, std::size_t index);
bool field_ref_is_indexed(const poplar::FieldRef &field);
std::size_t field_ref_get_index(const poplar::FieldRef &field);
std::unique_ptr<poplar::ComputeSet> compute_set_new(std::uint32_t id);
std::uint32_t compute_set_get_id(const poplar::ComputeSet &set);
bool compute_set_eq(const poplar::ComputeSet &lhs, const poplar::ComputeSet &rhs);
bool function_eq(const poplar::Function &lhs, const poplar::Function &rhs);
bool function_buffer_eq(const poplar::FunctionBuffer &lhs, const poplar::FunctionBuffer &rhs);
std::unique_ptr<poplar::program::Program> program_new();
std::unique_ptr<poplar::program::Program> program_clone(const poplar::program::Program &program);
bool program_equal(const poplar::program::Program &lhs, const poplar::program::Program &rhs);
void program_assign_copy(poplar::program::Program &lhs, const poplar::program::Program &rhs);
void program_assign_move(poplar::program::Program &lhs, poplar::program::Program &rhs);
std::unique_ptr<poplar::program::Program> program_execute_new(const poplar::ComputeSet &set, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_copy_tensor_new(const poplar::Tensor &src, const poplar::Tensor &dst, bool dont_outline, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_copy_stream_to_tensor_new(const poplar::DataStream &stream, const poplar::Tensor &dst, bool optimise_memory, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_copy_tensor_to_stream_new(const poplar::Tensor &src, const poplar::DataStream &stream, bool optimise_memory, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_copy_function_buffer_new(const poplar::FunctionBuffer &buffer, const poplar::Function &function, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_copy_remote_to_tensor_new(const poplar::RemoteBuffer &buffer, const poplar::Tensor &dst, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_copy_remote_range_to_tensor_new(const poplar::RemoteBuffer &buffer, const poplar::Tensor &dst, const poplar::Tensor &offset, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_copy_tensor_to_remote_new(const poplar::Tensor &src, const poplar::RemoteBuffer &buffer, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_copy_tensor_range_to_remote_new(const poplar::Tensor &src, const poplar::RemoteBuffer &buffer, const poplar::Tensor &offset, rust::Str debug_id);

std::unique_ptr<poplar::program::Program> program_cross_replica_copy_new(const poplar::Tensor &src, const poplar::Tensor &dst, rust::Slice<const std::uint32_t> from_replicas, rust::Slice<const std::uint32_t> to_replicas, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_assume_equal_new(const poplar::Tensor &tensor, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_block_new(const poplar::program::Program &body, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_abort_new(rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_abort_message_new(rust::Str message, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_abort_on_condition_new(const poplar::Tensor &predicate, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_abort_on_condition_message_new(const poplar::Tensor &predicate, rust::Str message, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_error_new(rust::Str message, const poplar::Tensor &debug_tensor, rust::Str debug_id);
std::unique_ptr<poplar::PrintTensorFmt> print_tensor_fmt_new(std::uint32_t summary_threshold, std::uint32_t edge_items, std::uint32_t max_line_width, std::uint32_t digits, std::uint32_t float_format, std::uint8_t separator, std::uint8_t open_bracket, std::uint8_t close_bracket);
std::unique_ptr<poplar::PrintTensorFmt> print_tensor_fmt_disable_new();
std::unique_ptr<poplar::program::Program> program_print_tensor_new(const poplar::Tensor &tensor, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_print_tensor_title_new(rust::Str title, const poplar::Tensor &tensor, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_print_tensor_fmt_new(const poplar::Tensor &tensor, const poplar::PrintTensorFmt &fmt, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_print_tensor_title_fmt_new(rust::Str title, const poplar::Tensor &tensor, const poplar::PrintTensorFmt &fmt, rust::Str debug_id);
rust::String program_dump(const poplar::Graph &graph, const poplar::program::Program &program);
std::unique_ptr<poplar::program::Sequence> sequence_new_with_debug(rust::Str debug_id);
struct TypeTraitsInfo;
std::unique_ptr<poplar::Type> type_from_kind(std::uint32_t kind);
std::unique_ptr<poplar::Type> type_clone(const poplar::Type &value);
rust::String type_to_string(const poplar::Type &value);
rust::String type_stream_string(const poplar::Type &value);
bool type_equal(const poplar::Type &lhs, const poplar::Type &rhs);
bool type_not_equal(const poplar::Type &lhs, const poplar::Type &rhs);
bool type_less(const poplar::Type &lhs, const poplar::Type &rhs);
std::size_t type_hash(const poplar::Type &value);
bool type_is_floating_point(const poplar::Type &value);
bool type_requires_metadata(const poplar::Type &value);
std::size_t type_byte_width(const poplar::Type &value);
TypeTraitsInfo type_traits_for_kind(std::uint32_t kind);
bool half_equal_bits(std::uint16_t lhs, std::uint16_t rhs);
bool half_not_equal_bits(std::uint16_t lhs, std::uint16_t rhs);
void convert_from_device_half(const poplar::Type &value, rust::Slice<const std::uint8_t> src, rust::Slice<std::uint16_t> dst);
void convert_from_device_half_metadata(const poplar::Type &value, const poplar::QuarterMetadata &metadata, rust::Slice<const std::uint8_t> src, rust::Slice<std::uint16_t> dst);
void convert_from_device_float(const poplar::Type &value, rust::Slice<const std::uint8_t> src, rust::Slice<float> dst);
void convert_from_device_float_metadata(const poplar::Type &value, const poplar::QuarterMetadata &metadata, rust::Slice<const std::uint8_t> src, rust::Slice<float> dst);
void convert_to_device_half(const poplar::Type &value, rust::Slice<const std::uint16_t> src, rust::Slice<std::uint8_t> dst);
bool convert_to_device_half_metadata(const poplar::Type &value, const poplar::QuarterMetadata &metadata, rust::Slice<const std::uint16_t> src, rust::Slice<std::uint8_t> dst, bool nan_on_overflow);
void convert_to_device_float(const poplar::Type &value, rust::Slice<const float> src, rust::Slice<std::uint8_t> dst);
bool convert_to_device_float_metadata(const poplar::Type &value, const poplar::QuarterMetadata &metadata, rust::Slice<const float> src, rust::Slice<std::uint8_t> dst, bool nan_on_overflow);
void convert_to_device_double(const poplar::Type &value, rust::Slice<const double> src, rust::Slice<std::uint8_t> dst);
bool convert_to_device_double_metadata(const poplar::Type &value, const poplar::QuarterMetadata &metadata, rust::Slice<const double> src, rust::Slice<std::uint8_t> dst, bool nan_on_overflow);
std::unique_ptr<poplar::QuarterMetadata> calculate_metadata_half(const poplar::Type &value, rust::Slice<const std::uint16_t> src, std::uint32_t metric);
std::unique_ptr<poplar::QuarterMetadata> calculate_metadata_float(const poplar::Type &value, rust::Slice<const float> src, std::uint32_t metric);
std::unique_ptr<poplar::QuarterMetadata> calculate_metadata_double(const poplar::Type &value, rust::Slice<const double> src, std::uint32_t metric);
std::unique_ptr<poplar::QuarterMetadata> calculate_metadata_half_format(const poplar::Type &value, rust::Slice<const std::uint16_t> src, std::uint32_t format, std::uint32_t metric);
std::unique_ptr<poplar::QuarterMetadata> calculate_metadata_float_format(const poplar::Type &value, rust::Slice<const float> src, std::uint32_t format, std::uint32_t metric);
std::unique_ptr<poplar::QuarterMetadata> calculate_metadata_double_format(const poplar::Type &value, rust::Slice<const double> src, std::uint32_t format, std::uint32_t metric);
std::uint32_t codelet_file_type_from_path(rust::Str path);
rust::String codelet_file_type_extension(std::uint32_t kind);
rust::String codelet_file_type_language(std::uint32_t kind);
rust::String sync_type_to_string(std::uint32_t kind);
rust::String target_type_to_string(std::uint32_t kind);
rust::String tensor_clone_method_to_string(std::uint32_t kind);
rust::String tensor_clone_duplication_method_to_string(std::uint32_t kind);
rust::String variable_mapping_method_to_string(std::uint32_t kind);
rust::String vector_layout_to_string(std::uint32_t kind);
rust::String vector_layout_stream_string(std::uint32_t kind);
rust::String vector_list_layout_to_string(std::uint32_t kind);
rust::String vector_list_layout_stream_string(std::uint32_t kind);
rust::String ipu_link_configuration_stream_string(std::uint32_t kind);
rust::String ipu_link_topology_stream_string(std::uint32_t kind);
std::unique_ptr<poplar::replication_factor> replication_factor_new(std::uint32_t value);
std::uint32_t replication_factor_value(const poplar::replication_factor &value);
void replication_factor_increment(poplar::replication_factor &value);
bool replication_factor_eq(const poplar::replication_factor &lhs, const poplar::replication_factor &rhs);
bool replication_factor_ne(const poplar::replication_factor &lhs, const poplar::replication_factor &rhs);
bool replication_factor_lt(const poplar::replication_factor &lhs, const poplar::replication_factor &rhs);
std::unique_ptr<poplar::GlobalExchangeFlow> global_flow_new(std::uint32_t src, std::uint32_t dst);
std::uint32_t global_flow_src(const poplar::GlobalExchangeFlow &flow);
std::uint32_t global_flow_dst(const poplar::GlobalExchangeFlow &flow);
bool global_flow_eq(const poplar::GlobalExchangeFlow &lhs, const poplar::GlobalExchangeFlow &rhs);
bool global_flow_lt(const poplar::GlobalExchangeFlow &lhs, const poplar::GlobalExchangeFlow &rhs);
std::size_t global_flow_hash(const poplar::GlobalExchangeFlow &flow);
std::unique_ptr<poplar::GlobalExchangeConstraint> global_constraint_new(double bandwidth, rust::Slice<const std::uint32_t> srcs, rust::Slice<const std::uint32_t> dsts);
double global_constraint_bandwidth(const poplar::GlobalExchangeConstraint &value);
std::size_t global_constraint_flow_count(const poplar::GlobalExchangeConstraint &value);
std::unique_ptr<poplar::GlobalExchangeFlow> global_constraint_flow_at(const poplar::GlobalExchangeConstraint &value, std::size_t index);
bool global_constraint_eq(const poplar::GlobalExchangeConstraint &lhs, const poplar::GlobalExchangeConstraint &rhs);
bool global_constraint_lt(const poplar::GlobalExchangeConstraint &lhs, const poplar::GlobalExchangeConstraint &rhs);
std::size_t global_constraint_hash(const poplar::GlobalExchangeConstraint &value);
std::uint32_t codelet_file_type_from_path(rust::Str path);
rust::String codelet_file_type_extension(std::uint32_t kind);
rust::String codelet_file_type_language(std::uint32_t kind);
rust::String sync_type_to_string(std::uint32_t kind);
rust::String target_type_to_string(std::uint32_t kind);
rust::String tensor_clone_method_to_string(std::uint32_t kind);
rust::String tensor_clone_duplication_method_to_string(std::uint32_t kind);
rust::String variable_mapping_method_to_string(std::uint32_t kind);
rust::String vector_layout_to_string(std::uint32_t kind);
rust::String vector_layout_stream_string(std::uint32_t kind);
rust::String vector_list_layout_to_string(std::uint32_t kind);
rust::String vector_list_layout_stream_string(std::uint32_t kind);
rust::String ipu_link_configuration_stream_string(std::uint32_t kind);
rust::String ipu_link_topology_stream_string(std::uint32_t kind);
std::unique_ptr<poplar::replication_factor> replication_factor_new(std::uint32_t value);
std::uint32_t replication_factor_value(const poplar::replication_factor &value);
void replication_factor_increment(poplar::replication_factor &value);
bool replication_factor_eq(const poplar::replication_factor &lhs, const poplar::replication_factor &rhs);
bool replication_factor_ne(const poplar::replication_factor &lhs, const poplar::replication_factor &rhs);
bool replication_factor_lt(const poplar::replication_factor &lhs, const poplar::replication_factor &rhs);
std::unique_ptr<poplar::GlobalExchangeFlow> global_flow_new(std::uint32_t src, std::uint32_t dst);
std::uint32_t global_flow_src(const poplar::GlobalExchangeFlow &flow);
std::uint32_t global_flow_dst(const poplar::GlobalExchangeFlow &flow);
bool global_flow_eq(const poplar::GlobalExchangeFlow &lhs, const poplar::GlobalExchangeFlow &rhs);
bool global_flow_lt(const poplar::GlobalExchangeFlow &lhs, const poplar::GlobalExchangeFlow &rhs);
std::size_t global_flow_hash(const poplar::GlobalExchangeFlow &flow);
std::unique_ptr<poplar::GlobalExchangeConstraint> global_constraint_new(double bandwidth, rust::Slice<const std::uint32_t> srcs, rust::Slice<const std::uint32_t> dsts);
double global_constraint_bandwidth(const poplar::GlobalExchangeConstraint &value);
std::size_t global_constraint_flow_count(const poplar::GlobalExchangeConstraint &value);
std::unique_ptr<poplar::GlobalExchangeFlow> global_constraint_flow_at(const poplar::GlobalExchangeConstraint &value, std::size_t index);
bool global_constraint_eq(const poplar::GlobalExchangeConstraint &lhs, const poplar::GlobalExchangeConstraint &rhs);
bool global_constraint_lt(const poplar::GlobalExchangeConstraint &lhs, const poplar::GlobalExchangeConstraint &rhs);
std::size_t global_constraint_hash(const poplar::GlobalExchangeConstraint &value);

std::uint32_t codelet_file_type_from_path(rust::Str path);
rust::String codelet_file_type_extension(std::uint32_t kind);
rust::String codelet_file_type_language(std::uint32_t kind);
rust::String sync_type_to_string(std::uint32_t kind);
rust::String target_type_to_string(std::uint32_t kind);
rust::String tensor_clone_method_to_string(std::uint32_t kind);
rust::String tensor_clone_duplication_method_to_string(std::uint32_t kind);
rust::String variable_mapping_method_to_string(std::uint32_t kind);
rust::String vector_layout_to_string(std::uint32_t kind);
rust::String vector_layout_stream_string(std::uint32_t kind);
rust::String vector_list_layout_to_string(std::uint32_t kind);
rust::String vector_list_layout_stream_string(std::uint32_t kind);
rust::String ipu_link_configuration_stream_string(std::uint32_t kind);
rust::String ipu_link_topology_stream_string(std::uint32_t kind);
std::unique_ptr<poplar::replication_factor> replication_factor_new(std::uint32_t value);
std::uint32_t replication_factor_value(const poplar::replication_factor &value);
void replication_factor_increment(poplar::replication_factor &value);
bool replication_factor_eq(const poplar::replication_factor &lhs, const poplar::replication_factor &rhs);
bool replication_factor_ne(const poplar::replication_factor &lhs, const poplar::replication_factor &rhs);
bool replication_factor_lt(const poplar::replication_factor &lhs, const poplar::replication_factor &rhs);
std::unique_ptr<poplar::GlobalExchangeFlow> global_flow_new(std::uint32_t src, std::uint32_t dst);
std::uint32_t global_flow_src(const poplar::GlobalExchangeFlow &flow);
std::uint32_t global_flow_dst(const poplar::GlobalExchangeFlow &flow);
bool global_flow_eq(const poplar::GlobalExchangeFlow &lhs, const poplar::GlobalExchangeFlow &rhs);
bool global_flow_lt(const poplar::GlobalExchangeFlow &lhs, const poplar::GlobalExchangeFlow &rhs);
std::size_t global_flow_hash(const poplar::GlobalExchangeFlow &flow);
std::unique_ptr<poplar::GlobalExchangeConstraint> global_constraint_new(double bandwidth, rust::Slice<const std::uint32_t> srcs, rust::Slice<const std::uint32_t> dsts);
double global_constraint_bandwidth(const poplar::GlobalExchangeConstraint &value);
std::size_t global_constraint_flow_count(const poplar::GlobalExchangeConstraint &value);
std::unique_ptr<poplar::GlobalExchangeFlow> global_constraint_flow_at(const poplar::GlobalExchangeConstraint &value, std::size_t index);
bool global_constraint_eq(const poplar::GlobalExchangeConstraint &lhs, const poplar::GlobalExchangeConstraint &rhs);
bool global_constraint_lt(const poplar::GlobalExchangeConstraint &lhs, const poplar::GlobalExchangeConstraint &rhs);
std::size_t global_constraint_hash(const poplar::GlobalExchangeConstraint &value);
bool program_is_empty(const poplar::program::Program &program);
void sequence_add_program(poplar::program::Sequence &sequence, const poplar::program::Program &program);
std::unique_ptr<poplar::program::Program> program_copy_new(const poplar::Tensor &src, const poplar::Tensor &dst, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_write_undef_new(const poplar::Tensor &tensor, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_sync_new(std::uint32_t sync_type, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_repeat_new(std::uint32_t count, const poplar::program::Program &body, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_repeat_while_true_new(const poplar::program::Program &cond, const poplar::Tensor &predicate, const poplar::program::Program &body, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_repeat_while_false_new(const poplar::program::Program &cond, const poplar::Tensor &predicate, const poplar::program::Program &body, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_loop_new(const poplar::program::Program &body, rust::Str debug_id);
std::unique_ptr<poplar::program::Program> program_if_new(const poplar::Tensor &predicate, const poplar::program::Program &true_body, const poplar::program::Program &false_body, rust::Str debug_id);
class SwitchBuilder {
public:
  poplar::Tensor control;
  std::vector<std::pair<std::int32_t, poplar::program::Program>> cases;
  std::unique_ptr<poplar::program::Program> default_body;
  std::string debug_id;
  bool bounds_check = false;
  bool unreachable = false;
  SwitchBuilder(const poplar::Tensor &control, std::string debug_id);
};
std::unique_ptr<SwitchBuilder> switch_builder_new(const poplar::Tensor &control, rust::Str debug_id);
std::unique_ptr<SwitchBuilder> switch_builder_with_default_new(const poplar::Tensor &control, const poplar::program::Program &default_body, rust::Str debug_id);
std::unique_ptr<SwitchBuilder> switch_builder_with_bounds_check_new(const poplar::Tensor &control, rust::Str debug_id);
std::unique_ptr<SwitchBuilder> switch_builder_unreachable_new(const poplar::Tensor &control, rust::Str debug_id);
void switch_builder_add(SwitchBuilder &builder, std::int32_t value, const poplar::program::Program &body);
std::unique_ptr<poplar::program::Program> switch_builder_finish(std::unique_ptr<SwitchBuilder> builder);
std::unique_ptr<poplar::program::Program> program_call_function_new(const poplar::Function &function, rust::Str debug_id);
class HostCallBuilder {
public:
  poplar::HostFunction function;
  std::string debug_id;
  std::vector<poplar::Tensor> inputs, outputs;
  HostCallBuilder(const poplar::HostFunction &function, std::string debug_id);
};
std::unique_ptr<HostCallBuilder> host_call_builder_new(const poplar::HostFunction &function, rust::Str debug_id);
void host_call_builder_add_input(HostCallBuilder &builder, const poplar::Tensor &tensor);
void host_call_builder_add_output(HostCallBuilder &builder, const poplar::Tensor &tensor);
std::unique_ptr<poplar::program::Program> host_call_builder_finish(std::unique_ptr<HostCallBuilder> builder);
std::unique_ptr<poplar::Function> program_function_new(std::uint32_t function_id);
std::uint32_t function_id(const poplar::Function &function);
std::unique_ptr<poplar::FunctionBuffer> function_buffer_new(std::uint32_t function_buffer_id);
std::uint32_t function_buffer_id(const poplar::FunctionBuffer &function_buffer);
std::unique_ptr<poplar::HostFunction> host_function_new(std::uint32_t function_id);
std::uint32_t host_function_id(const poplar::HostFunction &host_function);
} }
