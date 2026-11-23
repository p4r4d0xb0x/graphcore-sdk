#include "popops_ops.h"
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include "graph.h"
#include "poplar-sys/src/bridge/popops_ops.rs.h"
#include <popops/Encoding.hpp>
#include <stdexcept>
namespace poplar_shim::popops_ops {
std::unique_ptr<::popops::SlicePlan> embedding_plan(const poplar::Graph &graph, std::uint8_t code, std::size_t slices, std::size_t slice_size, rust::Slice<const std::size_t> shape) {
  std::vector<std::size_t> dims(shape.begin(), shape.end());
  return std::make_unique<::popops::SlicePlan>(::popops::embedding::plan(graph, element_type(code), slices, slice_size, dims, {}));
}
std::unique_ptr<poplar::Tensor> multi_slice(poplar::Graph &graph, const poplar::Tensor &t, const poplar::Tensor &indices, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, poplar::program::Sequence &seq, const ::popops::SlicePlan &plan) {
  std::vector<std::size_t> d(dims.begin(), dims.end()), s(sizes.begin(), sizes.end());
  return std::make_unique<poplar::Tensor>(::popops::multiSlice(graph, t, indices, d, s, seq, plan, {}, {}));
}
void multi_update(poplar::Graph &graph, const poplar::Tensor &t, const poplar::Tensor &updates, const poplar::Tensor &indices, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, poplar::program::Sequence &seq, const ::popops::SlicePlan &plan) {
  std::vector<std::size_t> d(dims.begin(), dims.end()), s(sizes.begin(), sizes.end());
  ::popops::multiUpdate(graph, t, updates, indices, d, s, seq, plan, {}, {});
}
#include <popops/SortOrder.hpp>
std::unique_ptr<poplar::Tensor> pad_f32(poplar::Graph &graph, const poplar::Tensor &t, rust::Slice<const std::ptrdiff_t> lower, rust::Slice<const std::ptrdiff_t> upper, float value) { std::vector<std::ptrdiff_t> l(lower.begin(), lower.end()), u(upper.begin(), upper.end()); return std::make_unique<poplar::Tensor>(::popops::pad(graph, t, l, u, value, ::popops::padding::MappingMethod::ZERO)); }
std::unique_ptr<poplar::Tensor> sort(poplar::Graph &graph, const poplar::Tensor &t, unsigned dim, poplar::program::Sequence &seq) { return std::make_unique<poplar::Tensor>(::popops::sort(graph, t, dim, seq, {})); }
void scaled_add_to_value(poplar::Graph &g, const poplar::Tensor &a, const poplar::Tensor &b, float scale, poplar::program::Sequence &s) { ::popops::scaledAddTo(g, a, b, scale, s, {}, {}); }
void scaled_subtract_from_value(poplar::Graph &g, const poplar::Tensor &a, const poplar::Tensor &b, float scale, poplar::program::Sequence &s) { ::popops::scaledSubtractFrom(g, a, b, scale, s, {}, {}); }
void scaled_add_to_tensor_scale(poplar::Graph &g, const poplar::Tensor &a, const poplar::Tensor &b, const poplar::Tensor &scale, poplar::program::Sequence &s) { ::popops::scaledAddTo(g, a, b, scale, s, {}, {}); }
void scaled_subtract_from_tensor_scale(poplar::Graph &g, const poplar::Tensor &a, const poplar::Tensor &b, const poplar::Tensor &scale, poplar::program::Sequence &s) { ::popops::scaledSubtractFrom(g, a, b, scale, s, {}, {}); }
std::unique_ptr<poplar::Tensor> cast_into(poplar::Graph &g, const poplar::Tensor &src, std::uint8_t code, const poplar::Tensor &out, poplar::program::Sequence &s) { return std::make_unique<poplar::Tensor>(::popops::cast(g, src, element_type(code), out, s, {})); }
void cast_with_output(poplar::Graph &g, const poplar::Tensor &src, const poplar::Tensor &out, poplar::program::Sequence &s) { ::popops::castWithOutput(g, src, out, s, {}); }
void zero_on_tile(poplar::Graph &g, const poplar::Tensor &t, std::uint32_t tile, const poplar::ComputeSet &set) { ::popops::zero(g, t, tile, set); }
void scaled_add_to_two_tensor_scales(poplar::Graph& graph, const poplar::Tensor& a, const poplar::Tensor& scale_a, const poplar::Tensor& b, const poplar::Tensor& scale_b, poplar::program::Sequence& seq) { ::popops::scaledAddTo(graph, a, scale_a, b, scale_b, seq, {}, {}); }
void scaled_subtract_from_two_tensor_scales(poplar::Graph& graph, const poplar::Tensor& a, const poplar::Tensor& scale_a, const poplar::Tensor& b, const poplar::Tensor& scale_b, poplar::program::Sequence& seq) { ::popops::scaledSubtractFrom(graph, a, scale_a, b, scale_b, seq, {}, {}); }
void scaled_subtract_from_two_float_scales(poplar::Graph& graph, const poplar::Tensor& a, float scale_a, const poplar::Tensor& b, float scale_b, poplar::program::Sequence& seq) { ::popops::scaledSubtractFrom(graph, a, scale_a, b, scale_b, seq, {}, {}); }
std::unique_ptr<poplar::Tensor> gather(poplar::Graph& graph, const poplar::Tensor& data, const poplar::Tensor& indices, std::uint32_t axis, poplar::program::Sequence& seq, std::size_t max_lookback) { auto r = ::popops::gather(graph, data, indices, axis, seq, ::popops::GatherParams(max_lookback), {}, {}); return std::make_unique<poplar::Tensor>(std::move(r)); }
void sort_in_place(poplar::Graph& graph, const poplar::Tensor& t, std::uint32_t dimension, poplar::program::Sequence& seq) { ::popops::sortInPlace(graph, t, dimension, seq, {}); }
std::unique_ptr<poplar::Tensor> sort_key_value(poplar::Graph& graph, const poplar::Tensor& keys, const poplar::Tensor& values, std::uint32_t dimension, poplar::program::Sequence& seq) { auto r = ::popops::sortKeyValue(graph, keys, values, dimension, seq, {}); return std::make_unique<poplar::Tensor>(std::move(r)); }
void sort_key_value_in_place(poplar::Graph& graph, const poplar::Tensor& keys, const poplar::Tensor& values, std::uint32_t dimension, poplar::program::Sequence& seq) { ::popops::sortKeyValueInPlace(graph, keys, values, dimension, seq, {}); }
std::unique_ptr<poplar::program::Program> cast_program(poplar::Graph& graph, const poplar::Tensor& src, const poplar::Tensor& dst) { auto r = ::popops::cast(graph, src, dst); return std::make_unique<poplar::program::Program>(std::move(r)); }
std::unique_ptr<poplar::Tensor> create_gather_input(poplar::Graph& graph, std::uint8_t type_code, rust::Slice<const std::size_t> operand_shape, std::uint32_t axis, const ::popops::GatherParams& params) { auto r = ::popops::createGatherInput(graph, element_type(type_code), ::std::vector<std::size_t>(operand_shape.begin(), operand_shape.end()), axis, params); return std::make_unique<poplar::Tensor>(std::move(r)); }
std::unique_ptr<poplar::Tensor> create_gather_input_with_index_map(poplar::Graph& graph, std::uint8_t type_code, rust::Slice<const std::size_t> input_shape, rust::Slice<const std::size_t> slice_sizes, rust::Slice<const std::uint32_t> start_index_map) { auto r = ::popops::createGatherInput(graph, element_type(type_code), ::std::vector<std::size_t>(input_shape.begin(), input_shape.end()), ::std::vector<std::size_t>(slice_sizes.begin(), slice_sizes.end()), ::std::vector<unsigned>(start_index_map.begin(), start_index_map.end())); return std::make_unique<poplar::Tensor>(std::move(r)); }
std::unique_ptr<poplar::Tensor> gather_slices(poplar::Graph& graph, const poplar::Tensor& input, const poplar::Tensor& indices, std::size_t index_vector_dim, rust::Slice<const std::size_t> offset_dims, rust::Slice<const std::size_t> slice_sizes, rust::Slice<const std::size_t> collapsed_slice_dims, rust::Slice<const std::uint32_t> start_index_map, poplar::program::Sequence& seq) { auto r = ::popops::gather(graph, input, indices, index_vector_dim, ::std::vector<std::size_t>(offset_dims.begin(), offset_dims.end()), ::std::vector<std::size_t>(slice_sizes.begin(), slice_sizes.end()), ::std::vector<std::size_t>(collapsed_slice_dims.begin(), collapsed_slice_dims.end()), ::std::vector<unsigned>(start_index_map.begin(), start_index_map.end()), seq); return std::make_unique<poplar::Tensor>(std::move(r)); }
void reduce_with_output(poplar::Graph& graph, const poplar::Tensor& input, const poplar::Tensor& out, rust::Slice<const std::size_t> dims, const ::popops::ReduceParams& params, poplar::program::Sequence& seq) { ::popops::reduceWithOutput(graph, input, out, ::std::vector<std::size_t>(dims.begin(), dims.end()), params, seq); }
std::unique_ptr<poplar::Tensor> reduce_typed_compute_sets(poplar::Graph& graph, const poplar::Tensor& input, std::uint8_t out_type, rust::Slice<const std::size_t> dims, const ::popops::ReduceParams& params, ::poplar_shim::ComputeSetList& css) { auto r = ::popops::reduce(graph, input, element_type(out_type), ::std::vector<std::size_t>(dims.begin(), dims.end()), params, css.items); return std::make_unique<poplar::Tensor>(std::move(r)); }
std::unique_ptr<poplar::Tensor> reduce_compute_sets(poplar::Graph& graph, const poplar::Tensor& input, rust::Slice<const std::size_t> dims, const ::popops::ReduceParams& params, ::poplar_shim::ComputeSetList& css) { auto r = ::popops::reduce(graph, input, ::std::vector<std::size_t>(dims.begin(), dims.end()), params, css.items); return std::make_unique<poplar::Tensor>(std::move(r)); }
void reduce_with_output_compute_sets(poplar::Graph& graph, const poplar::Tensor& input, const poplar::Tensor& out, rust::Slice<const std::size_t> dims, const ::popops::ReduceParams& params, ::poplar_shim::ComputeSetList& css) { ::popops::reduceWithOutput(graph, input, out, ::std::vector<std::size_t>(dims.begin(), dims.end()), params, css.items); }
void reduce_many(poplar::Graph& graph, const ::poplar_shim::SingleReduceOpList& reductions, ::poplar_shim::TensorList& outputs, poplar::program::Sequence& seq) { ::popops::reduceMany(graph, reductions.items, outputs.items, seq); }
void scaled_add_to_two_tensor_scales_specialised(poplar::Graph& graph, const poplar::Tensor& a, const poplar::Tensor& scale_a, const poplar::Tensor& b, const poplar::Tensor& scale_b, poplar::program::Sequence& seq, std::uint8_t speciality) { ::popops::scaledAddTo(graph, a, scale_a, b, scale_b, seq, (speciality == 0 ? ::popops::ScaledAddSpecialisation::DEFAULT : ::popops::ScaledAddSpecialisation::X_MINUS_AX_PLUS_BY)); }
void scaled_add_to_specialised(poplar::Graph& graph, const poplar::Tensor& a, float scale_a, const poplar::Tensor& b, float scale_b, poplar::program::Sequence& seq, std::uint8_t speciality) { ::popops::scaledAddTo(graph, a, scale_a, b, scale_b, seq, (speciality == 0 ? ::popops::ScaledAddSpecialisation::DEFAULT : ::popops::ScaledAddSpecialisation::X_MINUS_AX_PLUS_BY)); }
void scatter(poplar::Graph& graph, const poplar::Tensor& operand, const poplar::Tensor& indices, const poplar::Tensor& updates, std::size_t index_vector_dim, rust::Slice<const std::uint32_t> update_window_dims, rust::Slice<const std::size_t> insert_window_dims, rust::Slice<const std::uint32_t> scatter_dims_to_operand_dims, poplar::program::Sequence& seq) { ::popops::scatter(graph, operand, indices, updates, index_vector_dim, ::std::vector<unsigned>(update_window_dims.begin(), update_window_dims.end()), ::std::vector<std::size_t>(insert_window_dims.begin(), insert_window_dims.end()), ::std::vector<unsigned>(scatter_dims_to_operand_dims.begin(), scatter_dims_to_operand_dims.end()), seq); }
rust::String top_k_params_to_string(const ::popops::TopKParams& params) { return ::poplar_shim::popops_ops::format_top_k_params(params); }
void cast_into_compute_set(poplar::Graph& graph, const poplar::Tensor& src, const poplar::Tensor& dst, const poplar::ComputeSet& cs) { ::popops::cast(graph, src, dst, cs); }
std::unique_ptr<poplar::Tensor> cast_to_type_compute_set(poplar::Graph& graph, const poplar::Tensor& src, std::uint8_t dst_code, const poplar::ComputeSet& cs) { auto r = ::popops::cast(graph, src, element_type(dst_code), cs); return std::make_unique<poplar::Tensor>(std::move(r)); }
std::unique_ptr<poplar::Tensor> cast_to_type_metadata_compute_set(poplar::Graph& graph, const poplar::Tensor& src, std::uint8_t dst_code, const poplar::Tensor& metadata, const poplar::ComputeSet& cs) { auto r = ::popops::cast(graph, src, element_type(dst_code), metadata, cs); return std::make_unique<poplar::Tensor>(std::move(r)); }
std::unique_ptr<poplar::Tensor> create_slice_tensor_from_input(poplar::Graph& graph, const poplar::Tensor& input, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, std::size_t slice_dim) { auto r = ::popops::createSliceTensor(graph, input, std::vector<std::size_t>(dims.begin(),dims.end()), std::vector<std::size_t>(sizes.begin(),sizes.end()), slice_dim); return std::make_unique<poplar::Tensor>(std::move(r)); }
std::unique_ptr<poplar::Tensor> create_slice_tensor(poplar::Graph& graph, std::uint8_t type_code, rust::Slice<const std::size_t> shape, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, std::size_t slice_dim, const ::popops::SlicePlan& plan) { auto r = ::popops::createSliceTensor(graph, element_type(type_code), std::vector<std::size_t>(shape.begin(),shape.end()), std::vector<std::size_t>(dims.begin(),dims.end()), std::vector<std::size_t>(sizes.begin(),sizes.end()), slice_dim, plan, {}, {}); return std::make_unique<poplar::Tensor>(std::move(r)); }
std::unique_ptr<poplar::Tensor> create_indices_tensor(poplar::Graph& graph, rust::Slice<const std::size_t> shape, std::size_t num_indices, const ::popops::SlicePlan& plan) { auto r = ::popops::createIndicesTensor(graph, std::vector<std::size_t>(shape.begin(),shape.end()), num_indices, plan, {}, {}); return std::make_unique<poplar::Tensor>(std::move(r)); }
std::unique_ptr<poplar::Tensor> create_sliceable_tensor_from_slice(poplar::Graph& graph, const poplar::Tensor& input, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes) { auto r = ::popops::createSliceableTensorFromSlice(graph, input, std::vector<std::size_t>(dims.begin(),dims.end()), std::vector<std::size_t>(sizes.begin(),sizes.end())); return std::make_unique<poplar::Tensor>(std::move(r)); }
std::unique_ptr<poplar::Tensor> create_dynamic_slice_output(poplar::Graph& graph, const poplar::Tensor& input, const poplar::Tensor& offset, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes) { auto r = ::popops::createDynamicSliceOutput(graph, input, offset, std::vector<std::size_t>(dims.begin(),dims.end()), std::vector<std::size_t>(sizes.begin(),sizes.end())); return std::make_unique<poplar::Tensor>(std::move(r)); }
void dynamic_slice_with_output(poplar::Graph& graph, const poplar::Tensor& input, const poplar::Tensor& offset, const poplar::Tensor& output, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, poplar::program::Sequence& seq) { ::popops::dynamicSliceWithOutput(graph, input, offset, output, std::vector<std::size_t>(dims.begin(),dims.end()), std::vector<std::size_t>(sizes.begin(),sizes.end()), seq); }
void fill_tile_regions(poplar::Graph& graph, const poplar::Tensor& t, const ::poplar_shim::IntervalList& tile_regions, std::uint32_t tile, const poplar::ComputeSet& fill_cs, rust::Slice<const std::uint8_t> value, std::uint8_t code) { ::poplar_shim::popops_ops::fill_scalar_tile_regions(graph, t, tile_regions.items, tile, fill_cs, value, code); }
void fill_on_tile(poplar::Graph& graph, const poplar::Tensor& t, std::uint32_t tile, const poplar::ComputeSet& fill_cs, rust::Slice<const std::uint8_t> value, std::uint8_t code) { ::poplar_shim::popops_ops::fill_scalar_on_tile(graph, t, tile, fill_cs, value, code); }
void fill_tile_mapping(poplar::Graph& graph, const poplar::Tensor& t, const ::poplar_shim::TileMapping& mapping, const poplar::ComputeSet& fill_cs, rust::Slice<const std::uint8_t> value, std::uint8_t code) { ::poplar_shim::popops_ops::fill_scalar_tile_mapping(graph, t, mapping.tiles, fill_cs, value, code); }
std::unique_ptr<::poplar_shim::popops_ops::TensorPair> top_k_key_value(poplar::Graph& graph, poplar::program::Sequence& seq, const poplar::Tensor& keys, const poplar::Tensor& values, const ::popops::TopKParams& params) { return ::poplar_shim::popops_ops::top_k_key_value_pair(graph, seq, keys, values, params); }
std::unique_ptr<::poplar_shim::popops_ops::TensorPair> top_k_with_permutation(poplar::Graph& graph, poplar::program::Sequence& seq, const poplar::Tensor& t, const ::popops::TopKParams& params) { return ::poplar_shim::popops_ops::top_k_with_permutation_pair(graph, seq, t, params); }
void zero_tile_regions(poplar::Graph& graph, const poplar::Tensor& t, const ::poplar_shim::IntervalList& tile_regions, std::uint32_t tile, const poplar::ComputeSet& zero_cs) { ::popops::zero(graph, t, tile_regions.items, tile, zero_cs); }
void zero_tile_mapping(poplar::Graph& graph, const poplar::Tensor& t, const ::poplar_shim::TileMapping& mapping, const poplar::ComputeSet& zero_cs) { ::popops::zero(graph, t, mapping.tiles, zero_cs); }
std::unique_ptr<poplar::Tensor> check_accuracy_when_cast(poplar::Graph& graph, const poplar::Tensor& input, std::uint8_t output_code, double tolerance, poplar::program::Sequence& seq) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
auto r = ::popops::checkAccuracyWhenCast(graph, input, element_type(output_code), tolerance, seq);
#pragma GCC diagnostic pop
return std::make_unique<poplar::Tensor>(std::move(r));
}
void encode_one_hot(poplar::Graph &g, const poplar::Tensor &i, const poplar::Tensor &e, poplar::program::Sequence &s) { ::popops::encodeOneHot(g, i, e, s, {}); }
void encode_one_hot_with_values(poplar::Graph &g, const poplar::Tensor &i, const poplar::Tensor &e, poplar::program::Sequence &s, const poplar::Tensor &on, const poplar::Tensor &off) { ::popops::encodeOneHot(g, i, e, s, on, off, {}); }
void iota_u32(poplar::Graph &g, const poplar::Tensor &t, std::uint32_t start, poplar::program::Sequence &s) { ::popops::iota(g, t, static_cast<unsigned>(start), s, {}); }
void iota_i32(poplar::Graph &g, const poplar::Tensor &t, std::int32_t start, poplar::program::Sequence &s) { ::popops::iota(g, t, static_cast<int>(start), s, {}); }
std::unique_ptr<poplar::Tensor> all_true(poplar::Graph &g, const poplar::Tensor &a, poplar::program::Sequence &s) { return std::make_unique<poplar::Tensor>(::popops::allTrue(g, a, s, {})); }
std::unique_ptr<poplar::Tensor> has_nan(poplar::Graph &g, const poplar::Tensor &x, poplar::program::Sequence &s) { return std::make_unique<poplar::Tensor>(::popops::hasNaN(g, x, s, {})); }
std::unique_ptr<poplar::Tensor> has_nan_or_inf(poplar::Graph &g, const poplar::Tensor &x, poplar::program::Sequence &s) { return std::make_unique<poplar::Tensor>(::popops::hasNaNOrInf(g, x, s, {})); }
std::unique_ptr<poplar::Tensor> select_scalar_from_rows(poplar::Graph &g, const poplar::Tensor &p, const poplar::Tensor &i, poplar::program::Sequence &s) { return std::make_unique<poplar::Tensor>(::popops::selectScalarFromRows(g, p, i, s, {})); }
void update_scalar_in_rows(poplar::Graph &g, const poplar::Tensor &p, const poplar::Tensor &i, poplar::program::Sequence &s) { ::popops::updateScalarInRows(g, p, i, s, {}); }
std::unique_ptr<poplar::Tensor> histogram(poplar::Graph &g, const poplar::Tensor &input, const poplar::Tensor &levels, bool absolute, poplar::program::Sequence &seq, const poplar::OptionFlags &options) { return std::make_unique<poplar::Tensor>(::popops::histogram(g, input, levels, absolute, seq, {}, options)); }
void histogram_into(poplar::Graph &g, const poplar::Tensor &input, const poplar::Tensor &output, bool update, const poplar::Tensor &levels, bool absolute, poplar::program::Sequence &seq, const poplar::OptionFlags &options) { ::popops::histogram(g, input, const_cast<poplar::Tensor&>(output), update, levels, absolute, seq, {}, options); }
std::unique_ptr<poplar::Tensor> create_normalise_image_input(poplar::Graph &g, std::uint8_t code, rust::Slice<const std::size_t> shape) { return std::make_unique<poplar::Tensor>(::popops::createNormaliseImageInput(g, element_type(code), std::vector<std::size_t>(shape.begin(), shape.end()), {})); }
std::unique_ptr<poplar::Tensor> normalise_image(poplar::Graph &g, poplar::program::Sequence &seq, const poplar::Tensor &input, float scale, const poplar::Tensor &offsets, const poplar::Tensor &scales) { return std::make_unique<poplar::Tensor>(::popops::normaliseImage(g, seq, input, scale, offsets, scales, {})); }
std::unique_ptr<::poplar_shim::popops_ops::TensorPair> create_host_sliceable_tensor(poplar::Graph &g, std::uint8_t code, rust::Slice<const std::size_t> shape, bool is_read) { auto r = ::popops::createHostSliceableTensor(g, element_type(code), std::vector<std::size_t>(shape.begin(), shape.end()), is_read, {}); return std::make_unique<::poplar_shim::popops_ops::TensorPair>(std::move(r.indices), std::move(r.tensor)); }
std::unique_ptr<poplar::Tensor> create_host_transferable_tensor(poplar::Graph &g, std::uint8_t code, rust::Slice<const std::size_t> shape, bool is_read) { return std::make_unique<poplar::Tensor>(::popops::createHostTransferableTensor(g, element_type(code), std::vector<std::size_t>(shape.begin(), shape.end()), is_read, {})); }
std::unique_ptr<::popops::ReduceParams> reduce_params_default() { return std::make_unique<::popops::ReduceParams>(); }
std::unique_ptr<::popops::SingleReduceOp> single_reduce_op_new(const poplar::Tensor &input, rust::Slice<const std::size_t> dims, const ::popops::ReduceParams &params, std::uint8_t out_type, bool use_out_type, rust::Str debug_name) { std::vector<std::size_t> d(dims.begin(), dims.end()); std::string name(debug_name.data(), debug_name.size()); if (use_out_type) return std::make_unique<::popops::SingleReduceOp>(input, std::move(d), params, element_type(out_type), std::move(name)); return std::make_unique<::popops::SingleReduceOp>(input, std::move(d), params, std::move(name)); }
void single_reduce_op_list_push(::poplar_shim::SingleReduceOpList &list, const ::popops::SingleReduceOp &op) { list.items.push_back(op); }
static ::popops::padding::MappingMethod padding_mapping(std::uint8_t c) { switch(c) { case 0: return ::popops::padding::MappingMethod::NONE; case 1: return ::popops::padding::MappingMethod::ZERO; case 2: return ::popops::padding::MappingMethod::EDGE; default: throw std::invalid_argument("invalid padding mapping"); } }
static ::popops::padding::Type padding_type(std::uint8_t c) { switch(c) { case 0: return ::popops::padding::Type::EDGE; case 1: return ::popops::padding::Type::REFLECT; default: throw std::invalid_argument("invalid padding type"); } }
std::unique_ptr<poplar::Tensor> pad_i32(poplar::Graph &g, const poplar::Tensor &t, rust::Slice<const std::ptrdiff_t> l, rust::Slice<const std::ptrdiff_t> u, std::int32_t v, std::uint8_t m) { return std::make_unique<poplar::Tensor>(::popops::pad(g,t,{l.begin(),l.end()},{u.begin(),u.end()},static_cast<int>(v),padding_mapping(m))); }
std::unique_ptr<poplar::Tensor> pad_tensor(poplar::Graph &g, const poplar::Tensor &t, rust::Slice<const std::ptrdiff_t> l, rust::Slice<const std::ptrdiff_t> u, const poplar::Tensor &v, std::uint8_t m) { return std::make_unique<poplar::Tensor>(::popops::pad(g,t,{l.begin(),l.end()},{u.begin(),u.end()},v,padding_mapping(m))); }
std::unique_ptr<poplar::Tensor> pad_1d_f32(poplar::Graph &g, const poplar::Tensor &t, std::ptrdiff_t l, std::ptrdiff_t u, unsigned d, float v, std::uint8_t m) { return std::make_unique<poplar::Tensor>(::popops::pad(g,t,l,u,d,v,padding_mapping(m))); }
std::unique_ptr<poplar::Tensor> pad_1d_i32(poplar::Graph &g, const poplar::Tensor &t, std::ptrdiff_t l, std::ptrdiff_t u, unsigned d, std::int32_t v, std::uint8_t m) { return std::make_unique<poplar::Tensor>(::popops::pad(g,t,l,u,d,static_cast<int>(v),padding_mapping(m))); }
std::unique_ptr<poplar::Tensor> pad_1d_tensor(poplar::Graph &g, const poplar::Tensor &t, std::ptrdiff_t l, std::ptrdiff_t u, unsigned d, const poplar::Tensor &v, std::uint8_t m) { return std::make_unique<poplar::Tensor>(::popops::pad(g,t,l,u,d,v,padding_mapping(m))); }
std::unique_ptr<poplar::Tensor> pad_numpy(const poplar::Tensor &t, rust::Slice<const std::ptrdiff_t> l, rust::Slice<const std::ptrdiff_t> u, std::uint8_t ty) { return std::make_unique<poplar::Tensor>(::popops::pad(t,{l.begin(),l.end()},{u.begin(),u.end()},padding_type(ty))); }
std::unique_ptr<poplar::Tensor> pad_numpy_1d(const poplar::Tensor &t, std::ptrdiff_t l, std::ptrdiff_t u, unsigned d, std::uint8_t ty) { return std::make_unique<poplar::Tensor>(::popops::pad(t,l,u,d,padding_type(ty))); }
std::unique_ptr<poplar::Tensor> top_k(poplar::Graph &g, const poplar::Tensor &t, const ::popops::TopKParams &p, poplar::program::Sequence &s) { return std::make_unique<poplar::Tensor>(::popops::topK(g,s,t,p,{})); }
std::unique_ptr<poplar::Tensor> create_top_k_input(poplar::Graph &g, std::uint8_t type, rust::Slice<const std::size_t> shape, const ::popops::TopKParams &p) { return std::make_unique<poplar::Tensor>(::popops::createTopKInput(g,element_type(type),{shape.begin(),shape.end()},p,{})); }
rust::String sort_order_to_string(std::uint8_t code) { std::ostringstream os; os << static_cast<::popops::SortOrder>(code); return os.str(); }
void sequence_slice(poplar::Graph &g, const poplar::Tensor &a, const poplar::Tensor &b, const poplar::Tensor &n, const poplar::Tensor &io, const poplar::Tensor &oo, bool z, poplar::program::Sequence &s) { ::popops::sequenceSlice(g,a,b,n,io,oo,z,s,{}); }
void spline_basis(poplar::Graph &g, const poplar::Tensor &p, const poplar::Tensor &k, const poplar::Tensor &o, const poplar::Tensor &b, const poplar::Tensor &w, unsigned d, poplar::program::Sequence &s) { ::popops::splineBasis(g,p,k,o,b,w,d,s,{}); }
std::unique_ptr<poplar::Tensor> spline_weighting(poplar::Graph &g, const poplar::Tensor &i, const poplar::Tensor &w, const poplar::Tensor &b, const poplar::Tensor &x, poplar::program::Sequence &s) { return std::make_unique<poplar::Tensor>(::popops::splineWeighting(g,i,w,b,x,s,{})); }
std::unique_ptr<::popops::CircBuf> circ_buf_new(poplar::Graph &g, std::uint8_t code, std::uint32_t size, rust::Slice<const std::size_t> shape) { return std::make_unique<::popops::CircBuf>(g, element_type(code), size, std::vector<std::size_t>(shape.begin(), shape.end()), poplar::DebugContext{}); }
std::unique_ptr<poplar::Tensor> circ_buf_prev(::popops::CircBuf &buf, std::uint32_t index, poplar::program::Sequence &seq) { return std::make_unique<poplar::Tensor>(buf.prev(index, seq, {})); }
void circ_buf_add(::popops::CircBuf &buf, const poplar::Tensor &t, poplar::program::Sequence &seq) { buf.add(t, seq, {}); }
std::unique_ptr<poplar::Tensor> circ_buf_index(const ::popops::CircBuf &buf) { return std::make_unique<poplar::Tensor>(buf.getIndex()); }
std::uint32_t circ_buf_size(const ::popops::CircBuf &buf) { return buf.size(); }
void circ_buf_tile_mapping(::popops::CircBuf &buf, ::poplar_shim::TileMapping &mapping) { mapping.tiles = buf.getTileMapping(); }
std::unique_ptr<poplar::Tensor> create_sliceable_tensor(poplar::Graph &g, std::uint8_t code, rust::Slice<const std::size_t> shape, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, std::size_t grain) { return std::make_unique<poplar::Tensor>(::popops::createSliceableTensor(g, element_type(code), {shape.begin(), shape.end()}, {dims.begin(), dims.end()}, {sizes.begin(), sizes.end()}, grain, {})); }
std::unique_ptr<poplar::Tensor> create_sliceable_tensor_with_plan(poplar::Graph &g, std::uint8_t code, rust::Slice<const std::size_t> shape, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, const ::popops::SlicePlan &plan, const poplar::OptionFlags &options) { return std::make_unique<poplar::Tensor>(::popops::createSliceableTensor(g, element_type(code), {shape.begin(), shape.end()}, {dims.begin(), dims.end()}, {sizes.begin(), sizes.end()}, plan, options, {})); }
std::unique_ptr<poplar::Tensor> create_grouped_sliceable_tensor(poplar::Graph &g, std::uint8_t code, std::size_t group, rust::Slice<const std::size_t> shape, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, const ::popops::SlicePlan &plan, const poplar::OptionFlags &options) { return std::make_unique<poplar::Tensor>(::popops::createGroupedSliceableTensor(g, element_type(code), group, {shape.begin(), shape.end()}, {dims.begin(), dims.end()}, {sizes.begin(), sizes.end()}, plan, options, {})); }
std::unique_ptr<poplar::Tensor> create_grouped_slice_tensor(poplar::Graph &g, std::uint8_t code, std::size_t group, rust::Slice<const std::size_t> shape, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, std::size_t slice_dim, const ::popops::SlicePlan &plan, const poplar::OptionFlags &options) { return std::make_unique<poplar::Tensor>(::popops::createGroupedSliceTensor(g, element_type(code), group, {shape.begin(), shape.end()}, {dims.begin(), dims.end()}, {sizes.begin(), sizes.end()}, slice_dim, plan, options, {})); }
std::unique_ptr<poplar::Tensor> create_grouped_indices_tensor(poplar::Graph &g, std::size_t group, rust::Slice<const std::size_t> shape, std::size_t count, const ::popops::SlicePlan &plan, const poplar::OptionFlags &options) { return std::make_unique<poplar::Tensor>(::popops::createGroupedIndicesTensor(g, group, {shape.begin(), shape.end()}, count, plan, options, {})); }
std::unique_ptr<poplar::Tensor> grouped_multi_slice(poplar::Graph &g, const poplar::Tensor &t, const poplar::Tensor &offsets, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, poplar::program::Sequence &seq, const ::popops::SlicePlan &plan, const poplar::OptionFlags &options) { return std::make_unique<poplar::Tensor>(::popops::groupedMultiSlice(g, t, offsets, {dims.begin(), dims.end()}, {sizes.begin(), sizes.end()}, seq, plan, options, {})); }
std::unique_ptr<poplar::Tensor> multi_slice_array(poplar::Graph &g, const poplar::Tensor &t, rust::Slice<const std::uint32_t> offsets, std::size_t dim, poplar::program::Sequence &seq, const poplar::OptionFlags &options) { return std::make_unique<poplar::Tensor>(::popops::multiSlice(g, t, std::vector<unsigned>(offsets.begin(), offsets.end()), dim, seq, {}, options)); }
void grouped_multi_update(poplar::Graph &g, const poplar::Tensor &t, const poplar::Tensor &s, const poplar::Tensor &offsets, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, poplar::program::Sequence &seq, const ::popops::SlicePlan &plan, const poplar::OptionFlags &options) { ::popops::groupedMultiUpdate(g, t, s, offsets, {dims.begin(), dims.end()}, {sizes.begin(), sizes.end()}, seq, plan, options, {}); }
void multi_update_add(poplar::Graph &g, const poplar::Tensor &t, const poplar::Tensor &s, const poplar::Tensor &offsets, const poplar::Tensor &scale, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, poplar::program::Sequence &seq, const ::popops::SlicePlan &plan, const poplar::OptionFlags &options) { ::popops::multiUpdateAdd(g, t, s, offsets, scale, {dims.begin(), dims.end()}, {sizes.begin(), sizes.end()}, seq, plan, options, {}); }
void grouped_multi_update_add(poplar::Graph &g, const poplar::Tensor &t, const poplar::Tensor &s, const poplar::Tensor &offsets, const poplar::Tensor &scale, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, poplar::program::Sequence &seq, const ::popops::SlicePlan &plan, const poplar::OptionFlags &options) { ::popops::groupedMultiUpdateAdd(g, t, s, offsets, scale, {dims.begin(), dims.end()}, {sizes.begin(), sizes.end()}, seq, plan, options, {}); }
void multi_update_add_array(poplar::Graph &g, const poplar::Tensor &t, const poplar::Tensor &s, rust::Slice<const std::uint32_t> offsets, const poplar::Tensor &scale, std::size_t dim, poplar::program::Sequence &seq, const poplar::OptionFlags &options) { ::popops::multiUpdateAdd(g, t, s, std::vector<unsigned>(offsets.begin(), offsets.end()), scale, dim, seq, {}, options); }
void multi_update_max(poplar::Graph &g, const poplar::Tensor &t, const poplar::Tensor &s, const poplar::Tensor &offsets, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, poplar::program::Sequence &seq, const ::popops::SlicePlan &plan, const poplar::OptionFlags &options) { ::popops::multiUpdateMax(g, t, s, offsets, {dims.begin(), dims.end()}, {sizes.begin(), sizes.end()}, seq, plan, options, {}); }
void grouped_multi_update_max(poplar::Graph &g, const poplar::Tensor &t, const poplar::Tensor &s, const poplar::Tensor &offsets, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, poplar::program::Sequence &seq, const ::popops::SlicePlan &plan, const poplar::OptionFlags &options) { ::popops::groupedMultiUpdateMax(g, t, s, offsets, {dims.begin(), dims.end()}, {sizes.begin(), sizes.end()}, seq, plan, options, {}); }
void multi_update_mul(poplar::Graph &g, const poplar::Tensor &t, const poplar::Tensor &s, const poplar::Tensor &offsets, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, poplar::program::Sequence &seq, const ::popops::SlicePlan &plan, const poplar::OptionFlags &options) { ::popops::multiUpdateMul(g, t, s, offsets, {dims.begin(), dims.end()}, {sizes.begin(), sizes.end()}, seq, plan, options, {}); }
std::unique_ptr<::popops::SlicePlan> embedding_plan_full(const poplar::Graph &g, std::uint8_t code, std::size_t group, std::size_t entries, std::size_t output, rust::Slice<const std::size_t> lookups, const poplar::OptionFlags &options) { return std::make_unique<::popops::SlicePlan>(::popops::embedding::plan(g, element_type(code), group, entries, output, {lookups.begin(), lookups.end()}, options)); }
bool can_use_fast_transpose(const poplar::Graph &g, std::uint8_t code, std::uint32_t rows, std::uint32_t cols, std::uint32_t count) { return ::popops::rearrange::canUseFastTranspose(g.getTarget(), element_type(code), rows, cols, count); }
std::unique_ptr<poplar::Tensor> partial_transpose(poplar::Graph &g, const poplar::Tensor &t, const poplar::ComputeSet &cs) { return std::make_unique<poplar::Tensor>(::popops::rearrange::partialTranspose(g, t, cs, {})); }
std::uint32_t minimum_regroup_grain_size(std::uint8_t code) { return ::popops::rearrange::getMinimumRegroupGrainSize(element_type(code)); }
std::unique_ptr<poplar::Tensor> regroup_tensor(poplar::Graph &g, const poplar::Tensor &t, poplar::program::Sequence &seq, const poplar::ComputeSet &cs, std::uint32_t fa, std::uint32_t fb, std::uint32_t ta, std::uint32_t tb) { return std::make_unique<poplar::Tensor>(::popops::rearrange::regroupTensor(g, t, seq, cs, {fa, fb}, {ta, tb}, {})); }
std::unique_ptr<poplar::Tensor> regroup_if_possible(poplar::Graph &g, const poplar::Tensor &t, poplar::program::Sequence &seq, std::uint32_t ta, std::uint32_t tb) { return std::make_unique<poplar::Tensor>(::popops::rearrange::regroupIfPossible(g, t, seq, {ta, tb}, {})); }
std::unique_ptr<poplar::Tensor> regroup_if_beneficial(poplar::Graph &g, const poplar::Tensor &t, const poplar::Tensor &ref, poplar::program::Sequence &seq) { return std::make_unique<poplar::Tensor>(::popops::rearrange::regroupIfBeneficial(g, t, ref, seq, {})); }
std::unique_ptr<poplar::Tensor> regroup_if_beneficial_size(poplar::Graph &g, const poplar::Tensor &t, std::size_t group, poplar::program::Sequence &seq) { return std::make_unique<poplar::Tensor>(::popops::rearrange::regroupIfBeneficial(g, t, group, seq, {})); }
std::unique_ptr<::popops::SlicePlan> slice_plan_new() { return std::make_unique<::popops::SlicePlan>(); }
std::unique_ptr<::popops::SlicePlan> slice_plan_clone(const ::popops::SlicePlan &p) { return std::make_unique<::popops::SlicePlan>(p); }
std::unique_ptr<::popops::SlicePlan> slice_plan_move(::popops::SlicePlan &p) { return std::make_unique<::popops::SlicePlan>(std::move(p)); }
void slice_plan_copy_assign(::popops::SlicePlan &a, const ::popops::SlicePlan &b) { a = b; }
void slice_plan_move_assign(::popops::SlicePlan &a, ::popops::SlicePlan &b) { a = std::move(b); }
bool slice_plan_equal(const ::popops::SlicePlan &a, const ::popops::SlicePlan &b) { return a == b; }
bool slice_plan_less(const ::popops::SlicePlan &a, const ::popops::SlicePlan &b) { return a < b; }
rust::String slice_plan_to_string(const ::popops::SlicePlan &p) { std::ostringstream s; s << p; return s.str(); }
std::unique_ptr<poplar::ProfileValue> slice_plan_profile_value(const ::popops::SlicePlan &p) { return std::make_unique<poplar::ProfileValue>(::poputil::toProfileValue(p)); }
void get_slice_mapping(poplar::Graph &g, const poplar::Tensor &t, rust::Slice<const std::size_t> dims, rust::Slice<const std::size_t> sizes, ::poplar_shim::TileMapping &m) { m.tiles = ::popops::getSliceMapping(g, t, {dims.begin(), dims.end()}, {sizes.begin(), sizes.end()}); }
void grouped_multi_update_mul(poplar::Graph &g, const poplar::Tensor &t, const poplar::Tensor &s, const poplar::Tensor &o, rust::Slice<const std::size_t> d, rust::Slice<const std::size_t> z, poplar::program::Sequence &q, const ::popops::SlicePlan &p, const poplar::OptionFlags &f) { ::popops::groupedMultiUpdateMul(g,t,s,o,{d.begin(),d.end()},{z.begin(),z.end()},q,p,f,{}); }
std::unique_ptr<::popops::embedding::SlicePlanningParameters> slice_planning_params_new(const poplar::Graph &g, std::uint8_t type, std::size_t group, std::size_t entries, std::size_t output, rust::Slice<const std::size_t> lookups, const poplar::OptionFlags &options) { std::vector<std::size_t> l(lookups.begin(),lookups.end()); auto t=element_type(type); return std::make_unique<::popops::embedding::SlicePlanningParameters>(g,t,group,entries,output,l,options); }
std::unique_ptr<::popops::embedding::SlicePlanningParameters> slice_planning_params_ungrouped(const poplar::Graph &g, std::uint8_t type, std::size_t entries, std::size_t output, rust::Slice<const std::size_t> lookups, const poplar::OptionFlags &options) { std::vector<std::size_t> l(lookups.begin(),lookups.end()); auto t=element_type(type); return std::make_unique<::popops::embedding::SlicePlanningParameters>(g,t,entries,output,l,options); }
std::size_t slice_plan_list_len(const SlicePlanList &l) { return l.inner.size(); }
std::unique_ptr<::popops::SlicePlan> slice_plan_list_get(const SlicePlanList &l, std::size_t i) { if (i >= l.inner.size()) throw std::out_of_range("SlicePlanList index"); return std::make_unique<::popops::SlicePlan>(l.inner[i]); }
std::unique_ptr<SlicePlanList> slice_planning_plan_multiple(rust::Slice<const std::uintptr_t> params) { std::vector<::popops::embedding::SlicePlanningParameters> values; values.reserve(params.size()); for (auto p : params) values.push_back(*reinterpret_cast<const ::popops::embedding::SlicePlanningParameters *>(p)); auto plans = ::popops::embedding::planMultiple(values); auto out = std::make_unique<SlicePlanList>(); out->inner = std::move(plans); return out; }
std::unique_ptr<::poplar_shim::popops_ops::CopyList> copy_list_new() { return std::make_unique<::poplar_shim::popops_ops::CopyList>(); }
std::size_t copy_list_len(const ::poplar_shim::popops_ops::CopyList &l) { return l.items.size(); }
void copy_list_append_to(const ::poplar_shim::popops_ops::CopyList &l, poplar::program::Sequence &seq) { for (const auto &c : l.items) seq.add(c); }
std::unique_ptr<poplar::Tensor> regroup_tensor_copies(poplar::Graph &g, const poplar::Tensor &t, ::poplar_shim::popops_ops::CopyList &copies, const poplar::ComputeSet &cs, std::uint32_t fa, std::uint32_t fb, std::uint32_t ta, std::uint32_t tb) { return std::make_unique<poplar::Tensor>(::popops::rearrange::regroupTensor(g,t,copies.items,cs,{fa,fb},{ta,tb},{})); }
std::unique_ptr<poplar::Tensor> regroup_if_beneficial_copies(poplar::Graph &g, const poplar::Tensor &t, const poplar::Tensor &ref, ::poplar_shim::popops_ops::CopyList &copies, const poplar::ComputeSet &cs) { return std::make_unique<poplar::Tensor>(::popops::rearrange::regroupIfBeneficial(g,t,ref,copies.items,cs,{})); }
std::unique_ptr<poplar::Tensor> add_for_loop_counter_vertex(poplar::Graph &g, const poplar::Tensor &in, const poplar::Tensor &out, int initial, unsigned increment, poplar::program::Sequence &seq) { return std::make_unique<poplar::Tensor>(::popops::addForLoopCounterVertex(g,in,out,initial,increment,seq,{})); }
}

namespace poplar_shim::popops_ops {
namespace {
poplar::DebugContext callback_debug(rust::Str debug) { return poplar::DebugContext(std::string(debug.data(), debug.size())); }
std::shared_ptr<std::size_t> callback_owner(std::size_t state, void (*drop_state)(std::size_t)) {
  return std::shared_ptr<std::size_t>(new std::size_t(state), [drop_state](std::size_t *p) { drop_state(*p); delete p; });
}
[[noreturn]] void throw_callback_error(const rust::String &error) { throw std::runtime_error(std::string(error.data(), error.size())); }
} // namespace

std::unique_ptr<poplar::Tensor> popops_callback_tensor(std::size_t address) {
  if (!address) throw std::runtime_error("null popops callback tensor");
  return std::make_unique<poplar::Tensor>(*reinterpret_cast<const poplar::Tensor *>(address));
}

void add_transpose_vertices(std::size_t graph_address, const poplar::ComputeSet &cs, std::uint8_t code, std::uint32_t rows, std::uint32_t cols, const ::poplar_shim::TileMapping &mapping, std::size_t state, rust::Str debug) {
  auto owner = callback_owner(state, &drop_popops_transpose_state);
  if (!graph_address) throw std::runtime_error("null graph address");
  auto &graph = *reinterpret_cast<poplar::Graph *>(graph_address);
  std::function<std::pair<const poplar::Tensor, const poplar::Tensor>(std::size_t)> get_in_out = [owner](std::size_t index) {
    if (!run_popops_transpose_state(*owner, index)) throw_callback_error(popops_transpose_state_error(*owner));
    auto *raw = reinterpret_cast<::poplar_shim::TensorList *>(take_popops_transpose_state(*owner));
    if (!raw) throw std::runtime_error("addTransposeVertices callback returned no TensorList");
    std::unique_ptr<::poplar_shim::TensorList> list(raw);
    if (list->items.size() != 2) throw std::runtime_error("addTransposeVertices callback must return exactly two tensors");
    return std::pair<const poplar::Tensor, const poplar::Tensor>(list->items[0], list->items[1]);
  };
  ::popops::rearrange::addTransposeVertices(graph, cs, element_type(code), rows, cols, mapping.tiles, get_in_out, callback_debug(debug));
}

namespace {
::popops::CountedLoopBodyType counted_loop_body(std::shared_ptr<std::size_t> owner) {
  return [owner](const poplar::Tensor &index) -> poplar::program::Program {
    if (!run_popops_loop_body_state(*owner, reinterpret_cast<std::size_t>(&index))) throw_callback_error(popops_loop_body_state_error(*owner));
    auto *raw = reinterpret_cast<poplar::program::Sequence *>(take_popops_loop_body_state(*owner));
    if (!raw) throw std::runtime_error("countedLoop body returned no Sequence");
    std::unique_ptr<poplar::program::Sequence> body(raw);
    return poplar::program::Program(*body);
  };
}
} // namespace

std::unique_ptr<poplar::program::Sequence> counted_loop_range(std::size_t graph_address, std::size_t begin, std::size_t end, std::size_t step, std::size_t state, rust::Str debug) {
  auto owner = callback_owner(state, &drop_popops_loop_body_state);
  if (!graph_address) throw std::runtime_error("null graph address");
  auto &graph = *reinterpret_cast<poplar::Graph *>(graph_address);
  auto body = counted_loop_body(owner);
  return std::make_unique<poplar::program::Sequence>(::popops::countedLoop(graph, begin, end, step, body, callback_debug(debug)));
}

std::unique_ptr<poplar::program::Sequence> counted_loop_count(std::size_t graph_address, std::size_t count, std::size_t state, rust::Str debug) {
  auto owner = callback_owner(state, &drop_popops_loop_body_state);
  if (!graph_address) throw std::runtime_error("null graph address");
  auto &graph = *reinterpret_cast<poplar::Graph *>(graph_address);
  auto body = counted_loop_body(owner);
  return std::make_unique<poplar::program::Sequence>(::popops::countedLoop(graph, count, body, callback_debug(debug)));
}

std::unique_ptr<poplar::program::Sequence> counted_for_loop(poplar::Graph &graph, const poplar::Tensor &count, std::int32_t initial, const poplar::Tensor &limit, std::int32_t step, const poplar::program::Sequence &body, rust::Str debug) {
  return std::make_unique<poplar::program::Sequence>(::popops::countedForLoop(graph, count, static_cast<int>(initial), limit, static_cast<int>(step), body, callback_debug(debug)));
}

std::unique_ptr<poplar::program::Sequence> counted_for_loop_scalar(poplar::Graph &graph, std::int32_t initial, const poplar::Tensor &limit, std::int32_t step, const poplar::program::Sequence &body, rust::Str debug) {
  return std::make_unique<poplar::program::Sequence>(::popops::countedForLoop(graph, static_cast<int>(initial), limit, static_cast<int>(step), body, callback_debug(debug)));
}

void scatter_with_update_computation(std::size_t graph_address, const poplar::Tensor &operand, const poplar::Tensor &indices, const poplar::Tensor &updates, std::size_t index_vector_dim, rust::Slice<const std::uint32_t> update_window_dims, rust::Slice<const std::size_t> insert_window_dims, rust::Slice<const std::uint32_t> scatter_dims_to_operand_dims, std::size_t state, poplar::program::Sequence &seq, rust::Str debug) {
  auto owner = callback_owner(state, &drop_popops_scatter_update_state);
  if (!graph_address) throw std::runtime_error("null graph address");
  auto &graph = *reinterpret_cast<poplar::Graph *>(graph_address);
  ::popops::UpdateComputationFunc update = [owner](poplar::Graph &g, poplar::Tensor &current, poplar::Tensor &value, poplar::program::Sequence &prog) -> poplar::Tensor {
    if (!run_popops_scatter_update_state(*owner, reinterpret_cast<std::size_t>(&g), reinterpret_cast<std::size_t>(&current), reinterpret_cast<std::size_t>(&value), reinterpret_cast<std::size_t>(&prog)))
      throw_callback_error(popops_scatter_update_state_error(*owner));
    auto *raw = reinterpret_cast<poplar::Tensor *>(take_popops_scatter_update_state(*owner));
    if (!raw) throw std::runtime_error("scatter update computation returned no Tensor");
    std::unique_ptr<poplar::Tensor> result(raw);
    return *result;
  };
  ::popops::scatter(graph, operand, indices, updates, index_vector_dim,
      std::vector<unsigned>(update_window_dims.begin(), update_window_dims.end()),
      std::vector<std::size_t>(insert_window_dims.begin(), insert_window_dims.end()),
      std::vector<unsigned>(scatter_dims_to_operand_dims.begin(), scatter_dims_to_operand_dims.end()),
      update, seq, callback_debug(debug));
}
} // namespace poplar_shim::popops_ops
