#pragma once
#include "rust/cxx.h"
#include <memory>
#include <poplar/Interval.hpp>
#include <poplar/Quarter.hpp>
#include <poplar/Target.hpp>
#include <poplar/OptionFlags.hpp>
#include <poplar/VariableRef.hpp>
#include <poplar/TensorRearranger.hpp>
#include <poplar/VertexIntrospector.hpp>
#include <poplar/PerfEstimateFunc.hpp>
#include <poplar/GlobalExchangeConstraints.hpp>
#include <functional>
#include "interval.h"
#include <vector>
#include <istream>
#include <utility>
#include <poplar/Tensor.hpp>
namespace poplar_shim { namespace core_misc {
struct OwnedTarget {
  poplar::Target inner;
  OwnedTarget() = default;
  explicit OwnedTarget(const poplar::Target &target) : inner(target) {}
  explicit OwnedTarget(std::istream &in) : inner(in) {}
  explicit OwnedTarget(poplar::Target &&target) : inner(std::move(target)) {}
};
struct VarRegionList { std::vector<poplar::VariableInterval> rows; };
struct ConstantValue { bool present = false; std::vector<std::uint8_t> bytes; };
struct GlobalExchangeConstraints { std::vector<poplar::GlobalExchangeConstraint> items; };
struct FieldInitialValue { std::vector<std::uint8_t> bytes; };
struct FieldValues { std::vector<std::size_t> sizes; std::vector<std::uint8_t> bytes; };
std::unique_ptr<poplar::Tensor> tensor_upsample(const poplar::Tensor &, std::uint32_t, std::uint32_t);
std::unique_ptr<poplar::Tensor> tensor_clone(const poplar::Tensor &);
std::unique_ptr<poplar::Tensor> tensor_flatten_partial(const poplar::Tensor &, std::uint32_t, std::uint32_t);
std::unique_ptr<poplar::Tensor> tensor_dim_shuffle_partial(const poplar::Tensor &, rust::Slice<const std::uint32_t>, rust::Slice<const std::uint32_t>);
std::unique_ptr<poplar::Tensor> tensor_dim_roll(const poplar::Tensor &, std::uint32_t, std::uint32_t);
std::unique_ptr<poplar::Tensor> tensor_reshape_partial(const poplar::Tensor &, std::uint32_t, std::uint32_t, rust::Slice<const std::size_t>);
std::size_t tensor_dim(const poplar::Tensor &, std::uint32_t);
bool tensor_contains_aliases(const poplar::Tensor &);
bool tensor_contains_constant(const poplar::Tensor &);
bool tensor_is_parallel_writeable(const poplar::Tensor &);
bool tensor_intersects(const poplar::Tensor &, const poplar::Tensor &);
rust::String tensor_shape_string(const poplar::Tensor &);
rust::String tensor_var_string(const poplar::Tensor &);
rust::String tensor_debug_string(const poplar::Tensor &);
rust::String tensor_output(const poplar::Tensor &, bool);
void tensor_dump(const poplar::Tensor &, bool);
bool tensor_valid(const poplar::Tensor &);
std::unique_ptr<poplar::Tensor> tensor_metadata(const poplar::Tensor &);
bool tensor_has_metadata(const poplar::Tensor &);
bool tensor_equal(const poplar::Tensor &, const poplar::Tensor &);
std::unique_ptr<poplar::Tensor> tensor_concat(const poplar::Tensor &, const poplar::Tensor &, std::uint32_t);
std::unique_ptr<poplar::Tensor> tensor_append(const poplar::Tensor &, const poplar::Tensor &, std::uint32_t);
std::unique_ptr<poplar::Tensor> tensor_reinterpret(const poplar::Tensor &, std::uint8_t);
std::unique_ptr<VarRegionList> tensor_get_var_regions(const poplar::Tensor &);
std::size_t var_region_count(const VarRegionList &);
std::size_t var_region_begin(const VarRegionList &, std::size_t);
std::size_t var_region_end(const VarRegionList &, std::size_t);
std::unique_ptr<ConstantValue> tensor_constant_value(const poplar::Tensor &, std::uint8_t);
bool constant_value_present(const ConstantValue &);
rust::Vec<std::uint8_t> constant_value_bytes(const ConstantValue &);
std::size_t interval_lower(const poplar::Interval &);
std::size_t interval_upper(const poplar::Interval &);
std::size_t interval_size(const poplar::Interval &);
bool interval_equal(const poplar::Interval &, const poplar::Interval &);
bool interval_less(const poplar::Interval &, const poplar::Interval &);
rust::String interval_display(const poplar::Interval &);
std::unique_ptr<poplar::QuarterMetadata> quarter_new_format(std::uint8_t, std::int8_t);
std::unique_ptr<poplar::QuarterMetadata> quarter_from_binary(std::uint8_t);
std::unique_ptr<poplar::QuarterMetadata> quarter_clone(const poplar::QuarterMetadata &);
void quarter_assign(poplar::QuarterMetadata &, const poplar::QuarterMetadata &);
bool quarter_equal(const poplar::QuarterMetadata &, const poplar::QuarterMetadata &);
bool quarter_not_equal(const poplar::QuarterMetadata &, const poplar::QuarterMetadata &);
std::uint8_t quarter_binary(const poplar::QuarterMetadata &);
void quarter_set_data(poplar::QuarterMetadata &, std::uint8_t);
std::uint8_t quarter_format(const poplar::QuarterMetadata &);
std::int8_t quarter_scale(const poplar::QuarterMetadata &);
rust::String quarter_string(const poplar::QuarterMetadata &);
std::unique_ptr<OwnedTarget> owned_target_new();
std::unique_ptr<OwnedTarget> owned_target_clone(const OwnedTarget &);
std::unique_ptr<OwnedTarget> owned_target_move(OwnedTarget &);
void owned_target_copy_assign(OwnedTarget &, const OwnedTarget &);
void owned_target_move_assign(OwnedTarget &, OwnedTarget &);
std::unique_ptr<OwnedTarget> owned_target_deserialize(rust::Slice<const std::uint8_t>);
rust::Vec<std::uint8_t> owned_target_serialize(const OwnedTarget &);
const poplar::Target &owned_target_get(const OwnedTarget &);
std::unique_ptr<OwnedTarget> owned_target_create_virtual(const OwnedTarget &, std::uint32_t, std::uint32_t);
std::unique_ptr<OwnedTarget> owned_target_create_cpu(bool, std::uint32_t);
std::unique_ptr<OwnedTarget> owned_target_create_ipu(rust::Str, const poplar::OptionFlags &);
std::unique_ptr<OwnedTarget> owned_target_create_ipu_num(std::uint32_t, rust::Str, const poplar::OptionFlags &);
std::unique_ptr<OwnedTarget> owned_target_create_ipu_virtual(std::uint32_t, std::uint32_t, rust::Str, const poplar::OptionFlags &);
std::unique_ptr<OwnedTarget> owned_target_create_ipu_deprecated_num(std::uint32_t, rust::Str, const OwnedTarget &);
std::unique_ptr<OwnedTarget> owned_target_create_ipu_deprecated_virtual(std::uint32_t, std::uint32_t, rust::Str, const OwnedTarget &);
std::size_t target_hash(const poplar::Target &);
rust::String target_serialize(const poplar::Target &);
std::uint8_t target_type_code(const poplar::Target &);
std::unique_ptr<GlobalExchangeConstraints> target_exchange_constraints(const poplar::Target &);
std::size_t exchange_constraint_count(const GlobalExchangeConstraints &);
double exchange_constraint_bandwidth(const GlobalExchangeConstraints &, std::size_t);
std::size_t exchange_constraint_flow_count(const GlobalExchangeConstraints &, std::size_t);
std::uint32_t exchange_constraint_flow_src(const GlobalExchangeConstraints &, std::size_t, std::size_t);
std::uint32_t exchange_constraint_flow_dst(const GlobalExchangeConstraints &, std::size_t, std::size_t);
std::uint8_t target_ipu_link_configuration(const poplar::Target &);
std::uint8_t target_ipu_link_topology(const poplar::Target &);
rust::String target_system_string(const poplar::Target &);
rust::Vec<std::uint32_t> target_memory_offsets(const poplar::Target &);
bool target_exchange_bus_sharing(const poplar::Target &);
std::uint64_t target_memory_bytes(const poplar::Target &);
std::uint32_t target_tile_host_exchange_xb(const poplar::Target &, std::uint32_t);
std::uint32_t target_tile_host_exchange_context(const poplar::Target &, std::uint32_t);
std::uint32_t target_tile_host_exchange_context_position(const poplar::Target &, std::uint32_t);
std::size_t target_type_size(const poplar::Target &, std::uint8_t);
std::uint32_t target_vector_width(const poplar::Target &, std::uint8_t);
std::uint32_t target_weights_per_conv_unit(const poplar::Target &, std::uint8_t);
std::uint32_t target_conv_unit_input_load(const poplar::Target &, std::uint8_t);
std::uint32_t target_conv_unit_max_pipeline(const poplar::Target &, std::uint8_t);
std::uint32_t target_num_conv_units(const poplar::Target &, std::uint8_t, std::uint8_t);
std::uint64_t target_max_u64(const poplar::Target &, std::uint8_t);
std::int64_t target_max_i64(const poplar::Target &, std::uint8_t);
std::uint64_t target_lowest_u64(const poplar::Target &, std::uint8_t);
std::int64_t target_lowest_i64(const poplar::Target &, std::uint8_t);
bool target_equal(const poplar::Target &, const poplar::Target &);
bool target_not_equal(const poplar::Target &, const poplar::Target &);
bool target_less(const poplar::Target &, const poplar::Target &);
void copy_half_to_float(const poplar::Target &, rust::Slice<const std::uint16_t>, rust::Slice<float>);
void copy_float_to_half(const poplar::Target &, rust::Slice<const float>, rust::Slice<std::uint16_t>);
void copy_half_to_double(const poplar::Target &, rust::Slice<const std::uint16_t>, rust::Slice<double>);
void copy_double_to_half(const poplar::Target &, rust::Slice<const double>, rust::Slice<std::uint16_t>);
std::uint32_t target_make_fp_ictl_value(const poplar::Target &, bool, bool, bool, bool, bool);
std::size_t target_atomic_store_granularity(const poplar::Target &);
bool target_gateway_mode_misc(const poplar::Target &);
double target_tile_clock_frequency_misc(const poplar::Target &);
void graph_register_perf_estimator(poplar::Graph &, rust::Str, std::size_t);
std::unique_ptr<poplar::FieldData> vertex_field_info(std::size_t, rust::Str);
std::unique_ptr<poplar::ComputeSet> vertex_compute_set(std::size_t);
std::uint32_t field_rank(const poplar::FieldData &);
std::size_t field_size(const poplar::FieldData &);
std::size_t field_size_at_index(const poplar::FieldData &, std::size_t);
rust::String field_name(const poplar::FieldData &);
rust::String field_vector_layout(const poplar::FieldData &, std::size_t);
rust::String field_vector_list_layout(const poplar::FieldData &);
std::unique_ptr<FieldInitialValue> field_initial_value(const poplar::FieldData &, const poplar::Target &, std::uint8_t);
rust::Vec<std::uint8_t> field_initial_value_bytes(const FieldInitialValue &);
std::unique_ptr<FieldValues> field_initial_values(const poplar::FieldData &, const poplar::Target &, std::uint8_t);
std::size_t field_values_rows(const FieldValues &);
std::size_t field_values_row_size(const FieldValues &, std::size_t);
rust::Vec<std::uint8_t> field_values_bytes(const FieldValues &);
std::unique_ptr<poplar::TensorRearranger> rearranger_new();
std::unique_ptr<poplar::TensorRearranger> rearranger_clone(const poplar::TensorRearranger &);
void rearranger_assign(poplar::TensorRearranger &, const poplar::TensorRearranger &);
bool rearranger_valid(const poplar::TensorRearranger &);
std::unique_ptr<poplar::Tensor> rearrange_tensor(const poplar::TensorRearranger &, const poplar::Tensor &);
std::unique_ptr<poplar::Tensor> undo_rearrange_tensor(const poplar::TensorRearranger &, const poplar::Tensor &);
std::unique_ptr<poplar_shim::IntervalList> rearrange_intervals(const poplar::TensorRearranger &, const poplar_shim::IntervalList &);
std::unique_ptr<poplar_shim::IntervalList> undo_rearrange_intervals(const poplar::TensorRearranger &, const poplar_shim::IntervalList &);
} }
