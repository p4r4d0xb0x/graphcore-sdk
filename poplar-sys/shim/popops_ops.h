#pragma once
#include <cstddef>
#include <memory>
#include <vector>
#include "rust/cxx.h"
#include "graph.h"
#include "interval.h"
#include <poplar/Graph.hpp>
#include <poplar/Program.hpp>
#include <poplar/Tensor.hpp>
#include <popops/SequenceSlice.hpp>
#include <popops/SplineBasis.hpp>
#include <popops/SplineWeighting.hpp>
#include <popops/SortOrder.hpp>
#include <popops/Operation.hpp>
#include <popops/CircBuf.hpp>
#include <popops/Rearrange.hpp>
#include <popops/Loop.hpp>
#include <popops/Scatter.hpp>
#include <popops/ScaledAdd.hpp>
#include <popops/Encoding.hpp>
#include <popops/AllTrue.hpp>
#include <popops/NaN.hpp>
#include <popops/SelectScalarFromRows.hpp>
#include <popops/UpdateScalarInRows.hpp>
#include <popops/GatherStatistics.hpp>
#include <popops/NormaliseImage.hpp>
#include <popops/HostSliceTensor.hpp>
#include <popops/DynamicSlice.hpp>
#include <popops/Pad.hpp>
#include <popops/Sort.hpp>
#include <popops/Gather.hpp>
#include <popops/ScaledAdd.hpp>
#include <popops/Cast.hpp>
#include <popops/Zero.hpp>
#include <popops/Reduce.hpp>
#include <popops/Fill.hpp>
#include <popops/TopK.hpp>
#include <popops/Scatter.hpp>
namespace poplar_shim {
struct ComputeSetList { std::vector<poplar::ComputeSet> items; };
struct SingleReduceOpList { std::vector<::popops::SingleReduceOp> items; };
}
namespace poplar_shim::popops_ops {
struct SlicePlanList { std::vector<::popops::SlicePlan> inner; };
struct CopyList;
std::unique_ptr<::poplar_shim::popops_ops::CopyList> copy_list_new();
std::size_t copy_list_len(const ::poplar_shim::popops_ops::CopyList&);
void copy_list_append_to(const ::poplar_shim::popops_ops::CopyList&, poplar::program::Sequence&);
std::unique_ptr<poplar::Tensor> regroup_tensor_copies(poplar::Graph&, const poplar::Tensor&, ::poplar_shim::popops_ops::CopyList&, const poplar::ComputeSet&, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t);
std::unique_ptr<poplar::Tensor> regroup_if_beneficial_copies(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, ::poplar_shim::popops_ops::CopyList&, const poplar::ComputeSet&);
std::unique_ptr<poplar::Tensor> add_for_loop_counter_vertex(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, int, unsigned, poplar::program::Sequence&);
struct TensorPair {
  poplar::Tensor first_value;
  poplar::Tensor second_value;
  TensorPair(poplar::Tensor a, poplar::Tensor b) : first_value(std::move(a)), second_value(std::move(b)) {}
  std::unique_ptr<poplar::Tensor> first() const;
  std::unique_ptr<poplar::Tensor> second() const;
};
std::unique_ptr<TensorPair> top_k_key_value_pair(poplar::Graph&, poplar::program::Sequence&, const poplar::Tensor&, const poplar::Tensor&, const ::popops::TopKParams&);
std::unique_ptr<TensorPair> top_k_with_permutation_pair(poplar::Graph&, poplar::program::Sequence&, const poplar::Tensor&, const ::popops::TopKParams&);
rust::String format_top_k_params(const ::popops::TopKParams&);
std::unique_ptr<::popops::ReduceParams> reduce_params_new(std::uint8_t, bool);
std::unique_ptr<::popops::ReduceParams> reduce_params_scaled(std::uint8_t, bool, const poplar::Tensor&);
std::unique_ptr<::popops::TopKParams> top_k_params_new(std::uint32_t, bool, std::uint32_t, bool);
std::unique_ptr<::popops::GatherParams> gather_params_new(std::size_t);
std::unique_ptr<ComputeSetList> compute_set_list_new();
void compute_set_list_push(ComputeSetList&, const poplar::ComputeSet&);
std::unique_ptr<SingleReduceOpList> single_reduce_op_list_new();
void fill_scalar_tile_regions(poplar::Graph&, const poplar::Tensor&, const std::vector<poplar::Interval>&, unsigned, const poplar::ComputeSet&, rust::Slice<const std::uint8_t>, std::uint8_t);
void fill_scalar_on_tile(poplar::Graph&, const poplar::Tensor&, unsigned, const poplar::ComputeSet&, rust::Slice<const std::uint8_t>, std::uint8_t);
void fill_scalar_tile_mapping(poplar::Graph&, const poplar::Tensor&, const std::vector<std::vector<poplar::Interval>>&, const poplar::ComputeSet&, rust::Slice<const std::uint8_t>, std::uint8_t);
}

namespace poplar_shim::popops_ops {
std::unique_ptr<::popops::SlicePlan> embedding_plan(const poplar::Graph&, std::uint8_t, std::size_t, std::size_t, rust::Slice<const std::size_t>);
std::unique_ptr<poplar::Tensor> multi_slice(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, rust::Slice<const std::size_t>, rust::Slice<const std::size_t>, poplar::program::Sequence&, const ::popops::SlicePlan&);
void multi_update(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, rust::Slice<const std::size_t>, rust::Slice<const std::size_t>, poplar::program::Sequence&, const ::popops::SlicePlan&);
std::unique_ptr<poplar::Tensor> pad_f32(poplar::Graph&, const poplar::Tensor&, rust::Slice<const std::ptrdiff_t>, rust::Slice<const std::ptrdiff_t>, float);
std::unique_ptr<poplar::Tensor> sort(poplar::Graph&, const poplar::Tensor&, unsigned, poplar::program::Sequence&);
void scaled_add_to_value(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, float, poplar::program::Sequence&);
void scaled_subtract_from_value(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, float, poplar::program::Sequence&);
void scaled_add_to_tensor_scale(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, poplar::program::Sequence&);
void scaled_subtract_from_tensor_scale(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, poplar::program::Sequence&);
std::unique_ptr<poplar::Tensor> cast_into(poplar::Graph&, const poplar::Tensor&, std::uint8_t, const poplar::Tensor&, poplar::program::Sequence&);
void cast_with_output(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, poplar::program::Sequence&);
void zero_on_tile(poplar::Graph&, const poplar::Tensor&, std::uint32_t, const poplar::ComputeSet&);
void scaled_add_to_two_tensor_scales(poplar::Graph& graph, const poplar::Tensor& a, const poplar::Tensor& scale_a, const poplar::Tensor& b, const poplar::Tensor& scale_b, poplar::program::Sequence& seq);
void scaled_subtract_from_two_tensor_scales(poplar::Graph& graph, const poplar::Tensor& a, const poplar::Tensor& scale_a, const poplar::Tensor& b, const poplar::Tensor& scale_b, poplar::program::Sequence& seq);
void scaled_subtract_from_two_float_scales(poplar::Graph& graph, const poplar::Tensor& a, float scale_a, const poplar::Tensor& b, float scale_b, poplar::program::Sequence& seq);
std::unique_ptr<poplar::Tensor> gather(poplar::Graph& graph, const poplar::Tensor& data, const poplar::Tensor& indices, std::uint32_t axis, poplar::program::Sequence& seq, std::size_t max_lookback);
void sort_in_place(poplar::Graph& graph, const poplar::Tensor& t, std::uint32_t dimension, poplar::program::Sequence& seq);
std::unique_ptr<poplar::Tensor> sort_key_value(poplar::Graph& graph, const poplar::Tensor& keys, const poplar::Tensor& values, std::uint32_t dimension, poplar::program::Sequence& seq);
void sort_key_value_in_place(poplar::Graph& graph, const poplar::Tensor& keys, const poplar::Tensor& values, std::uint32_t dimension, poplar::program::Sequence& seq);
std::unique_ptr<poplar::program::Program> cast_program(poplar::Graph& graph, const poplar::Tensor& src, const poplar::Tensor& dst);
std::unique_ptr<poplar::Tensor> check_accuracy_when_cast(poplar::Graph& graph, const poplar::Tensor& input, std::uint8_t output_code, double tolerance, poplar::program::Sequence& seq);
std::unique_ptr<poplar::Tensor> create_gather_input(poplar::Graph& graph, std::uint8_t type_code, rust::Slice<const std::size_t> operand_shape, std::uint32_t axis, const ::popops::GatherParams& params);
std::unique_ptr<poplar::Tensor> create_gather_input_with_index_map(poplar::Graph& graph, std::uint8_t type_code, rust::Slice<const std::size_t> input_shape, rust::Slice<const std::size_t> slice_sizes, rust::Slice<const std::uint32_t> start_index_map);
std::unique_ptr<poplar::Tensor> gather_slices(poplar::Graph& graph, const poplar::Tensor& input, const poplar::Tensor& indices, std::size_t index_vector_dim, rust::Slice<const std::size_t> offset_dims, rust::Slice<const std::size_t> slice_sizes, rust::Slice<const std::size_t> collapsed_slice_dims, rust::Slice<const std::uint32_t> start_index_map, poplar::program::Sequence& seq);
void reduce_with_output(poplar::Graph& graph, const poplar::Tensor& input, const poplar::Tensor& out, rust::Slice<const std::size_t> dims, const ::popops::ReduceParams& params, poplar::program::Sequence& seq);
std::unique_ptr<poplar::Tensor> reduce_typed_compute_sets(poplar::Graph& graph, const poplar::Tensor& input, std::uint8_t out_type, rust::Slice<const std::size_t> dims, const ::popops::ReduceParams& params, ::poplar_shim::ComputeSetList& css);
std::unique_ptr<poplar::Tensor> reduce_compute_sets(poplar::Graph& graph, const poplar::Tensor& input, rust::Slice<const std::size_t> dims, const ::popops::ReduceParams& params, ::poplar_shim::ComputeSetList& css);
void reduce_with_output_compute_sets(poplar::Graph& graph, const poplar::Tensor& input, const poplar::Tensor& out, rust::Slice<const std::size_t> dims, const ::popops::ReduceParams& params, ::poplar_shim::ComputeSetList& css);
void reduce_many(poplar::Graph& graph, const ::poplar_shim::SingleReduceOpList& reductions, ::poplar_shim::TensorList& outputs, poplar::program::Sequence& seq);
void scaled_add_to_two_tensor_scales_specialised(poplar::Graph& graph, const poplar::Tensor& a, const poplar::Tensor& scale_a, const poplar::Tensor& b, const poplar::Tensor& scale_b, poplar::program::Sequence& seq, std::uint8_t speciality);
void scaled_add_to_specialised(poplar::Graph& graph, const poplar::Tensor& a, float scale_a, const poplar::Tensor& b, float scale_b, poplar::program::Sequence& seq, std::uint8_t speciality);
void scatter(poplar::Graph& graph, const poplar::Tensor& operand, const poplar::Tensor& indices, const poplar::Tensor& updates, std::size_t index_vector_dim, rust::Slice<const std::uint32_t> update_window_dims, rust::Slice<const std::size_t> insert_window_dims, rust::Slice<const std::uint32_t> scatter_dims_to_operand_dims, poplar::program::Sequence& seq);
rust::String top_k_params_to_string(const ::popops::TopKParams& params);
void cast_into_compute_set(poplar::Graph& graph, const poplar::Tensor& src, const poplar::Tensor& dst, const poplar::ComputeSet& cs);
std::unique_ptr<poplar::Tensor> cast_to_type_compute_set(poplar::Graph& graph, const poplar::Tensor& src, std::uint8_t dst_code, const poplar::ComputeSet& cs);
std::unique_ptr<poplar::Tensor> cast_to_type_metadata_compute_set(poplar::Graph& graph, const poplar::Tensor& src, std::uint8_t dst_code, const poplar::Tensor& metadata, const poplar::ComputeSet& cs);
std::unique_ptr<poplar::Tensor> create_slice_tensor_from_input(poplar::Graph& graph, const poplar::Tensor& input, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, std::size_t slice_dim);
std::unique_ptr<poplar::Tensor> create_slice_tensor(poplar::Graph& graph, std::uint8_t type_code, rust::Slice<const std::size_t> shape, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, std::size_t slice_dim, const ::popops::SlicePlan& plan);
std::unique_ptr<poplar::Tensor> create_indices_tensor(poplar::Graph& graph, rust::Slice<const std::size_t> shape, std::size_t num_indices, const ::popops::SlicePlan& plan);
std::unique_ptr<poplar::Tensor> create_sliceable_tensor_from_slice(poplar::Graph& graph, const poplar::Tensor& input, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes);
std::unique_ptr<poplar::Tensor> create_dynamic_slice_output(poplar::Graph& graph, const poplar::Tensor& input, const poplar::Tensor& offset, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes);
void dynamic_slice_with_output(poplar::Graph& graph, const poplar::Tensor& input, const poplar::Tensor& offset, const poplar::Tensor& output, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, poplar::program::Sequence& seq);
void fill_tile_regions(poplar::Graph& graph, const poplar::Tensor& t, const ::poplar_shim::IntervalList& tile_regions, std::uint32_t tile, const poplar::ComputeSet& fill_cs, rust::Slice<const std::uint8_t> value, std::uint8_t code);
void fill_on_tile(poplar::Graph& graph, const poplar::Tensor& t, std::uint32_t tile, const poplar::ComputeSet& fill_cs, rust::Slice<const std::uint8_t> value, std::uint8_t code);
void fill_tile_mapping(poplar::Graph& graph, const poplar::Tensor& t, const ::poplar_shim::TileMapping& mapping, const poplar::ComputeSet& fill_cs, rust::Slice<const std::uint8_t> value, std::uint8_t code);
std::unique_ptr<::poplar_shim::popops_ops::TensorPair> top_k_key_value(poplar::Graph& graph, poplar::program::Sequence& seq, const poplar::Tensor& keys, const poplar::Tensor& values, const ::popops::TopKParams& params);
std::unique_ptr<::poplar_shim::popops_ops::TensorPair> top_k_with_permutation(poplar::Graph& graph, poplar::program::Sequence& seq, const poplar::Tensor& t, const ::popops::TopKParams& params);
void zero_tile_regions(poplar::Graph& graph, const poplar::Tensor& t, const ::poplar_shim::IntervalList& tile_regions, std::uint32_t tile, const poplar::ComputeSet& zero_cs);
void zero_tile_mapping(poplar::Graph& graph, const poplar::Tensor& t, const ::poplar_shim::TileMapping& mapping, const poplar::ComputeSet& zero_cs);
void encode_one_hot(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, poplar::program::Sequence&);
void encode_one_hot_with_values(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, poplar::program::Sequence&, const poplar::Tensor&, const poplar::Tensor&);
void iota_u32(poplar::Graph&, const poplar::Tensor&, std::uint32_t, poplar::program::Sequence&);
void iota_i32(poplar::Graph&, const poplar::Tensor&, std::int32_t, poplar::program::Sequence&);
std::unique_ptr<poplar::Tensor> all_true(poplar::Graph&, const poplar::Tensor&, poplar::program::Sequence&);
std::unique_ptr<poplar::Tensor> has_nan(poplar::Graph&, const poplar::Tensor&, poplar::program::Sequence&);
std::unique_ptr<poplar::Tensor> has_nan_or_inf(poplar::Graph&, const poplar::Tensor&, poplar::program::Sequence&);
std::unique_ptr<poplar::Tensor> select_scalar_from_rows(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, poplar::program::Sequence&);
void update_scalar_in_rows(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, poplar::program::Sequence&);
#include <popops/GatherStatistics.hpp>
#include <popops/NormaliseImage.hpp>
#include <popops/HostSliceTensor.hpp>
std::unique_ptr<poplar::Tensor> histogram(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, bool, poplar::program::Sequence&, const poplar::OptionFlags&);
void histogram_into(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, bool, const poplar::Tensor&, bool, poplar::program::Sequence&, const poplar::OptionFlags&);
std::unique_ptr<poplar::Tensor> create_normalise_image_input(poplar::Graph&, std::uint8_t, rust::Slice<const std::size_t>);
std::unique_ptr<poplar::Tensor> normalise_image(poplar::Graph&, poplar::program::Sequence&, const poplar::Tensor&, float, const poplar::Tensor&, const poplar::Tensor&);
std::unique_ptr<::poplar_shim::popops_ops::TensorPair> create_host_sliceable_tensor(poplar::Graph&, std::uint8_t, rust::Slice<const std::size_t>, bool);
std::unique_ptr<poplar::Tensor> create_host_transferable_tensor(poplar::Graph&, std::uint8_t, rust::Slice<const std::size_t>, bool);
std::unique_ptr<::popops::ReduceParams> reduce_params_default();
std::unique_ptr<::popops::SingleReduceOp> single_reduce_op_new(const poplar::Tensor&, rust::Slice<const std::size_t>, const ::popops::ReduceParams&, std::uint8_t, bool, rust::Str);
void single_reduce_op_list_push(::poplar_shim::SingleReduceOpList&, const ::popops::SingleReduceOp&);
std::unique_ptr<poplar::Tensor> pad_i32(poplar::Graph&, const poplar::Tensor&, rust::Slice<const std::ptrdiff_t>, rust::Slice<const std::ptrdiff_t>, std::int32_t, std::uint8_t);
std::unique_ptr<poplar::Tensor> pad_tensor(poplar::Graph&, const poplar::Tensor&, rust::Slice<const std::ptrdiff_t>, rust::Slice<const std::ptrdiff_t>, const poplar::Tensor&, std::uint8_t);
std::unique_ptr<poplar::Tensor> pad_1d_f32(poplar::Graph&, const poplar::Tensor&, std::ptrdiff_t, std::ptrdiff_t, unsigned, float, std::uint8_t);
std::unique_ptr<poplar::Tensor> pad_1d_i32(poplar::Graph&, const poplar::Tensor&, std::ptrdiff_t, std::ptrdiff_t, unsigned, std::int32_t, std::uint8_t);
std::unique_ptr<poplar::Tensor> pad_1d_tensor(poplar::Graph&, const poplar::Tensor&, std::ptrdiff_t, std::ptrdiff_t, unsigned, const poplar::Tensor&, std::uint8_t);
std::unique_ptr<poplar::Tensor> pad_numpy(const poplar::Tensor&, rust::Slice<const std::ptrdiff_t>, rust::Slice<const std::ptrdiff_t>, std::uint8_t);
std::unique_ptr<poplar::Tensor> pad_numpy_1d(const poplar::Tensor&, std::ptrdiff_t, std::ptrdiff_t, unsigned, std::uint8_t);
std::unique_ptr<poplar::Tensor> top_k(poplar::Graph&, const poplar::Tensor&, const ::popops::TopKParams&, poplar::program::Sequence&);
std::unique_ptr<poplar::Tensor> create_top_k_input(poplar::Graph&, std::uint8_t, rust::Slice<const std::size_t>, const ::popops::TopKParams&);
rust::String sort_order_to_string(std::uint8_t);
void sequence_slice(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, bool, poplar::program::Sequence&);
void spline_basis(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, unsigned, poplar::program::Sequence&);
std::unique_ptr<poplar::Tensor> spline_weighting(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, poplar::program::Sequence&);
std::unique_ptr<::popops::CircBuf> circ_buf_new(poplar::Graph&, std::uint8_t, std::uint32_t, rust::Slice<const std::size_t>);
std::unique_ptr<poplar::Tensor> circ_buf_prev(::popops::CircBuf&, std::uint32_t, poplar::program::Sequence&);
void circ_buf_add(::popops::CircBuf&, const poplar::Tensor&, poplar::program::Sequence&);
std::unique_ptr<poplar::Tensor> circ_buf_index(const ::popops::CircBuf&);
std::uint32_t circ_buf_size(const ::popops::CircBuf&);
void circ_buf_tile_mapping(::popops::CircBuf&, ::poplar_shim::TileMapping&);
std::unique_ptr<poplar::Tensor> create_sliceable_tensor(poplar::Graph&, std::uint8_t, rust::Slice<const std::size_t>, rust::Slice<const std::size_t>, rust::Slice<const std::size_t>, std::size_t);
std::unique_ptr<poplar::Tensor> create_sliceable_tensor_with_plan(poplar::Graph&, std::uint8_t, rust::Slice<const std::size_t>, rust::Slice<const std::size_t>, rust::Slice<const std::size_t>, const ::popops::SlicePlan&, const poplar::OptionFlags&);
std::unique_ptr<poplar::Tensor> create_grouped_sliceable_tensor(poplar::Graph&, std::uint8_t, std::size_t, rust::Slice<const std::size_t>, rust::Slice<const std::size_t>, rust::Slice<const std::size_t>, const ::popops::SlicePlan&, const poplar::OptionFlags&);
std::unique_ptr<poplar::Tensor> create_grouped_slice_tensor(poplar::Graph&, std::uint8_t, std::size_t, rust::Slice<const std::size_t>, rust::Slice<const std::size_t>, rust::Slice<const std::size_t>, std::size_t, const ::popops::SlicePlan&, const poplar::OptionFlags&);
std::unique_ptr<poplar::Tensor> create_grouped_indices_tensor(poplar::Graph&, std::size_t, rust::Slice<const std::size_t>, std::size_t, const ::popops::SlicePlan&, const poplar::OptionFlags&);
std::unique_ptr<poplar::Tensor> grouped_multi_slice(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, rust::Slice<const std::size_t>, rust::Slice<const std::size_t>, poplar::program::Sequence&, const ::popops::SlicePlan&, const poplar::OptionFlags&);
std::unique_ptr<poplar::Tensor> multi_slice_array(poplar::Graph&, const poplar::Tensor&, rust::Slice<const std::uint32_t>, std::size_t, poplar::program::Sequence&, const poplar::OptionFlags&);
void grouped_multi_update(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, rust::Slice<const std::size_t>, rust::Slice<const std::size_t>, poplar::program::Sequence&, const ::popops::SlicePlan&, const poplar::OptionFlags&);
void multi_update_add(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, rust::Slice<const std::size_t>, rust::Slice<const std::size_t>, poplar::program::Sequence&, const ::popops::SlicePlan&, const poplar::OptionFlags&);
void grouped_multi_update_add(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, rust::Slice<const std::size_t>, rust::Slice<const std::size_t>, poplar::program::Sequence&, const ::popops::SlicePlan&, const poplar::OptionFlags&);
void multi_update_add_array(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, rust::Slice<const std::uint32_t>, const poplar::Tensor&, std::size_t, poplar::program::Sequence&, const poplar::OptionFlags&);
void multi_update_max(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, rust::Slice<const std::size_t>, rust::Slice<const std::size_t>, poplar::program::Sequence&, const ::popops::SlicePlan&, const poplar::OptionFlags&);
void grouped_multi_update_max(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, rust::Slice<const std::size_t>, rust::Slice<const std::size_t>, poplar::program::Sequence&, const ::popops::SlicePlan&, const poplar::OptionFlags&);
void multi_update_mul(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, rust::Slice<const std::size_t>, rust::Slice<const std::size_t>, poplar::program::Sequence&, const ::popops::SlicePlan&, const poplar::OptionFlags&);
std::unique_ptr<::popops::SlicePlan> embedding_plan_full(const poplar::Graph&, std::uint8_t, std::size_t, std::size_t, std::size_t, rust::Slice<const std::size_t>, const poplar::OptionFlags&);
bool can_use_fast_transpose(const poplar::Graph&, std::uint8_t, std::uint32_t, std::uint32_t, std::uint32_t);
std::unique_ptr<poplar::Tensor> partial_transpose(poplar::Graph&, const poplar::Tensor&, const poplar::ComputeSet&);
std::uint32_t minimum_regroup_grain_size(std::uint8_t);
std::unique_ptr<poplar::Tensor> regroup_tensor(poplar::Graph&, const poplar::Tensor&, poplar::program::Sequence&, const poplar::ComputeSet&, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t);
std::unique_ptr<poplar::Tensor> regroup_if_possible(poplar::Graph&, const poplar::Tensor&, poplar::program::Sequence&, std::uint32_t, std::uint32_t);
std::unique_ptr<poplar::Tensor> regroup_if_beneficial(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, poplar::program::Sequence&);
std::unique_ptr<poplar::Tensor> regroup_if_beneficial_size(poplar::Graph&, const poplar::Tensor&, std::size_t, poplar::program::Sequence&);
struct CopyList { std::vector<poplar::program::Copy> items; };
std::unique_ptr<::popops::SlicePlan> slice_plan_new();
std::unique_ptr<::popops::SlicePlan> slice_plan_clone(const ::popops::SlicePlan&);
std::unique_ptr<::popops::SlicePlan> slice_plan_move(::popops::SlicePlan&);
void slice_plan_copy_assign(::popops::SlicePlan&, const ::popops::SlicePlan&);
void slice_plan_move_assign(::popops::SlicePlan&, ::popops::SlicePlan&);
bool slice_plan_equal(const ::popops::SlicePlan&, const ::popops::SlicePlan&);
bool slice_plan_less(const ::popops::SlicePlan&, const ::popops::SlicePlan&);
rust::String slice_plan_to_string(const ::popops::SlicePlan&);
std::unique_ptr<poplar::ProfileValue> slice_plan_profile_value(const ::popops::SlicePlan&);
void get_slice_mapping(poplar::Graph&, const poplar::Tensor&, rust::Slice<const std::size_t>, rust::Slice<const std::size_t>, ::poplar_shim::TileMapping&);
void grouped_multi_update_mul(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, rust::Slice<const std::size_t>, rust::Slice<const std::size_t>, poplar::program::Sequence&, const ::popops::SlicePlan&, const poplar::OptionFlags&);
std::unique_ptr<::popops::embedding::SlicePlanningParameters> slice_planning_params_new(const poplar::Graph&, std::uint8_t, std::size_t, std::size_t, std::size_t, rust::Slice<const std::size_t>, const poplar::OptionFlags&);
std::unique_ptr<::popops::embedding::SlicePlanningParameters> slice_planning_params_ungrouped(const poplar::Graph&, std::uint8_t, std::size_t, std::size_t, rust::Slice<const std::size_t>, const poplar::OptionFlags&);
std::size_t slice_plan_list_len(const SlicePlanList&);
std::unique_ptr<::popops::SlicePlan> slice_plan_list_get(const SlicePlanList&, std::size_t);
std::unique_ptr<SlicePlanList> slice_planning_plan_multiple(rust::Slice<const std::uintptr_t>);
// Callback-taking APIs (Rearrange.hpp:60, Loop.hpp:41/67/107/138, Scatter.hpp:105). The callback state
// is owned by a shared_ptr whose deleter calls the matching Rust drop_*_state function.
std::unique_ptr<poplar::Tensor> popops_callback_tensor(std::size_t);
void add_transpose_vertices(std::size_t, const poplar::ComputeSet&, std::uint8_t, std::uint32_t, std::uint32_t, const ::poplar_shim::TileMapping&, std::size_t, rust::Str);
std::unique_ptr<poplar::program::Sequence> counted_loop_range(std::size_t, std::size_t, std::size_t, std::size_t, std::size_t, rust::Str);
std::unique_ptr<poplar::program::Sequence> counted_loop_count(std::size_t, std::size_t, std::size_t, rust::Str);
std::unique_ptr<poplar::program::Sequence> counted_for_loop(poplar::Graph&, const poplar::Tensor&, std::int32_t, const poplar::Tensor&, std::int32_t, const poplar::program::Sequence&, rust::Str);
std::unique_ptr<poplar::program::Sequence> counted_for_loop_scalar(poplar::Graph&, std::int32_t, const poplar::Tensor&, std::int32_t, const poplar::program::Sequence&, rust::Str);
void scatter_with_update_computation(std::size_t, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, std::size_t, rust::Slice<const std::uint32_t>, rust::Slice<const std::size_t>, rust::Slice<const std::uint32_t>, std::size_t, poplar::program::Sequence&, rust::Str);
}
