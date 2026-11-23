#include "poputil.h"

#include <functional>

// Core callback primitives (run_append_state / drop_append_state / append_state_error, make_tensor_builder).
#include "callback.h"
#include "poplar-sys/src/lib.rs.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <poplar/TensorCloneMethod.hpp>
#include <poplar/Quarter.hpp>
#include <poputil/Broadcast.hpp>
#include <poputil/OptionParsing.hpp>
#include <poputil/TileMapping.hpp>
#include <poputil/Util.hpp>
#include <poputil/VarStructure.hpp>
#include <poputil/VertexTemplates.hpp>

namespace poplar_shim {
namespace poputil {
namespace {

std::string to_std(rust::Str text) { return std::string(text.data(), text.size()); }

poplar::DebugContext debug_context(rust::Str name) { return poplar::DebugContext(to_std(name)); }

std::vector<std::size_t> to_vec(rust::Slice<const std::size_t> values) {
  return std::vector<std::size_t>(values.begin(), values.end());
}

// Codes match poplar/src/poputil/mod.rs `CloneMethod`.
poplar::TensorCloneMethod clone_method(std::uint8_t code) {
  switch (code) {
  case 0:
    return poplar::TensorCloneMethod::PRESERVE_ORDER_AND_ALIASES;
  case 1:
    return poplar::TensorCloneMethod::CREATE_NEW_ORDER;
  case 2:
    return poplar::TensorCloneMethod::PRESERVE_ORDER_UNLESS_ALIASES;
  case 3:
    return poplar::TensorCloneMethod::GATHER_AND_PRESERVE_TILE_ORDER_AND_ALIASES;
  default:
    throw std::invalid_argument("unknown tensor clone method code");
  }
}

std::unique_ptr<poplar::Tensor> own(poplar::Tensor &&tensor) {
  return std::make_unique<poplar::Tensor>(std::move(tensor));
}

} // namespace

// Broadcast.hpp
void expand_to_match_ranks(poplar::Tensor &a, poplar::Tensor &b) {
  ::poputil::expandToMatchRanks(a, b);
}
void broadcast_to_match_shape(poplar::Tensor &a, rust::Slice<const std::size_t> shape) {
  ::poputil::broadcastToMatch(a, to_vec(shape));
}
void broadcast_to_match_pair(poplar::Tensor &a, poplar::Tensor &b) {
  ::poputil::broadcastToMatch(a, b);
}
void broadcast_to_match_triple(poplar::Tensor &a, poplar::Tensor &b, poplar::Tensor &c) {
  ::poputil::broadcastToMatch(a, b, c);
}
bool can_broadcast_to_match(const poplar::Tensor &a, const poplar::Tensor &b) {
  return ::poputil::canBroadcastToMatch(a, b);
}

// TileMapping.hpp
void map_tensor_linearly_grained(poplar::Graph &graph, const poplar::Tensor &t,
                                 std::uint32_t min_elements_per_tile, std::uint32_t grain_size) {
  ::poputil::mapTensorLinearly(graph, t, min_elements_per_tile, grain_size);
}
void map_tensor_linearly_with_offset_grained(poplar::Graph &graph, const poplar::Tensor &t,
                                             std::uint32_t min_elements_per_tile,
                                             std::uint32_t grain_size, std::uint32_t offset,
                                             bool ascending) {
  ::poputil::mapTensorLinearlyWithOffset(graph, t, min_elements_per_tile, grain_size, offset,
                                         ascending);
}
void map_tensor_linearly(poplar::Graph &graph, const poplar::Tensor &t) {
  ::poputil::mapTensorLinearly(graph, t);
}
void map_tensor_linearly_with_offset(poplar::Graph &graph, const poplar::Tensor &t,
                                     std::uint32_t offset, bool ascending) {
  ::poputil::mapTensorLinearlyWithOffset(graph, t, offset, ascending);
}
std::size_t choose_mapping_offset(std::size_t num_tiles, rust::Slice<const std::size_t> shape) {
  return ::poputil::chooseMappingOffset(num_tiles, to_vec(shape));
}
std::size_t choose_mapping_offset_seeded(std::size_t num_tiles, rust::Slice<const std::size_t> shape,
                                         std::size_t seed) {
  return ::poputil::chooseMappingOffset(num_tiles, to_vec(shape), seed);
}
std::uint32_t get_tile_imbalance(const poplar::Graph &graph, const poplar::Tensor &t,
                                 std::uint32_t min_elements_per_tile, std::uint32_t grain_size) {
  return ::poputil::getTileImbalance(graph, t, min_elements_per_tile, grain_size);
}
std::unique_ptr<poplar::Tensor> clone_to_ipu(poplar::Graph &graph, const poplar::Tensor &t,
                                             std::uint32_t dst_ipu, rust::Str name,
                                             std::uint8_t method_code) {
  return own(::poputil::cloneToIpu(graph, t, dst_ipu, debug_context(name), clone_method(method_code)));
}
std::unique_ptr<poplar::Tensor> clone_to_graph(poplar::Graph &src, poplar::Graph &dst,
                                               const poplar::Tensor &t, rust::Str name,
                                               std::uint8_t method_code) {
  return own(::poputil::cloneToGraph(src, dst, t, debug_context(name), clone_method(method_code)));
}
std::unique_ptr<poplar::Tensor> clone_and_expand_aliasing(poplar::Graph &graph,
                                                          const poplar::Tensor &t,
                                                          std::uint32_t offset, rust::Str name,
                                                          std::uint32_t &out_offset) {
  auto result = ::poputil::cloneAndExpandAliasing(graph, t, offset, debug_context(name));
  out_offset = result.second;
  return own(std::move(result.first));
}
std::unique_ptr<poplar::Tensor> copy_to_ipu(poplar::Graph &graph, const poplar::Tensor &t,
                                            poplar::program::Sequence &seq, std::uint32_t dst_ipu,
                                            rust::Str name, std::uint8_t method_code) {
  return own(::poputil::copyToIpu(graph, t, seq, dst_ipu, debug_context(name),
                                  clone_method(method_code)));
}
std::unique_ptr<poplar::Tensor> create_ipu_copy(poplar::Graph &graph, const poplar::Tensor &t,
                                                std::uint32_t dst_ipu, poplar::Tensor &copy_src,
                                                poplar::Tensor &copy_dst, rust::Str name,
                                                std::uint8_t method_code) {
  return own(::poputil::createIpuCopy(graph, t, dst_ipu, copy_src, copy_dst, debug_context(name),
                                      clone_method(method_code)));
}
bool dim_is_split_over_tiles(const poplar::Graph &graph, const poplar::Tensor &t, std::uint32_t dim) {
  return ::poputil::dimIsSplitOverTiles(graph, t, dim);
}
bool dim_is_split_over_ipus(const poplar::Graph &graph, const poplar::Tensor &t, std::uint32_t dim) {
  return ::poputil::dimIsSplitOverIPUs(graph, t, dim);
}
std::unique_ptr<poplar::Tensor> create_broadcast_operand(poplar::Graph &graph,
                                                         const poplar::Tensor &full,
                                                         std::uint8_t type_code, std::uint32_t dim,
                                                         bool dither, rust::Str name) {
  return own(::poputil::createBroadcastOperand(graph, full, poplar_shim::element_type(type_code),
                                               dim, dither, debug_context(name)));
}
std::uint32_t transform_tile_index(std::uint32_t tile, std::uint32_t num_tiles, std::uint32_t offset,
                                   bool ascending) {
  return ::poputil::transformTileIndex(tile, num_tiles, offset, ascending);
}
std::uint32_t inv_transform_tile_index(std::uint32_t tile, std::uint32_t num_tiles,
                                       std::uint32_t offset, bool ascending) {
  return ::poputil::invTransformTileIndex(tile, num_tiles, offset, ascending);
}

// Util.hpp
std::unique_ptr<poplar::Tensor> duplicate(poplar::Graph &graph, const poplar::Tensor &t,
                                          poplar::program::Sequence &seq, rust::Str name,
                                          std::uint8_t method_code) {
  return own(::poputil::duplicate(graph, t, seq, debug_context(name), clone_method(method_code)));
}
std::unique_ptr<poplar::Tensor> clone_n(poplar::Graph &graph, const poplar::Tensor &t,
                                        std::uint32_t n, rust::Str name, std::uint8_t method_code) {
  return own(::poputil::cloneN(graph, t, n, debug_context(name), clone_method(method_code)));
}
rust::Vec<std::int32_t> balanced_partition(std::int32_t range_upper_bound, std::int32_t split_count) {
  rust::Vec<std::int32_t> out;
  for (const int part : ::poputil::balancedPartition(range_upper_bound, split_count)) {
    out.push_back(part);
  }
  return out;
}
std::unique_ptr<poplar::Tensor> factor_dims(const poplar::Tensor &t,
                                            rust::Slice<const std::size_t> factors,
                                            std::uint32_t start_dim) {
  return own(::poputil::factorDims(t, to_vec(factors), start_dim));
}
std::unique_ptr<poplar::Tensor> unfactor_dims(const poplar::Tensor &t, std::uint32_t num_dims,
                                              std::uint32_t start_dim) {
  return own(::poputil::unfactorDims(t, num_dims, start_dim));
}

// VarStructure.hpp
std::uint32_t detect_innermost_grouping(const poplar::Graph &graph, const poplar::Tensor &t) {
  return ::poputil::detectInnermostGrouping(graph, t);
}
rust::Vec<std::uint32_t> detect_dim_groupings_flat(const poplar::Graph &graph,
                                                   const poplar::Tensor &t) {
  rust::Vec<std::uint32_t> out;
  for (const auto &grouping : ::poputil::detectDimGroupings(graph, t)) {
    out.push_back(grouping.first);
    out.push_back(grouping.second);
  }
  return out;
}
std::unique_ptr<poplar::Tensor> create_partitionable_tensor(poplar::Graph &graph,
                                                            std::uint8_t type_code,
                                                            rust::Slice<const std::size_t> shape,
                                                            rust::Slice<const std::size_t> n_partitions,
                                                            rust::Str name) {
  return own(::poputil::createPartitionableTensor(graph, poplar_shim::element_type(type_code),
                                                  to_vec(shape), to_vec(n_partitions),
                                                  debug_context(name)));
}

// TensorMetaData.hpp
std::unique_ptr<::poputil::TensorMetaData> tensor_meta_data_new() {
  return std::make_unique<::poputil::TensorMetaData>();
}
std::unique_ptr<::poputil::TensorMetaData> tensor_meta_data_clone(const ::poputil::TensorMetaData &src) {
  return std::make_unique<::poputil::TensorMetaData>(src);
}
bool tensor_meta_data_has_data(const ::poputil::TensorMetaData &meta) {
  return meta.getData() != nullptr;
}

// TileMapping.hpp: TensorUseTracker. Codes match poplar/src/poputil/tracker.rs `MappingMethod`.
namespace {
::poputil::TensorUseTracker::MappingMethod mapping_method(std::uint8_t code) {
  using Method = ::poputil::TensorUseTracker::MappingMethod;
  switch (code) {
  case 0:
    return Method::OptimizeHaloRegions;
  case 1:
    return Method::ConstrainMappingToUsedTiles;
  case 2:
    return Method::None;
  default:
    throw std::invalid_argument("unknown tensor use tracker mapping method code");
  }
}
} // namespace

std::unique_ptr<::poputil::TensorUseTracker> tensor_use_tracker_new(std::uint32_t num_tiles, std::uint32_t start_tile, bool ascending) {
  return std::make_unique<::poputil::TensorUseTracker>(num_tiles, start_tile, ascending);
}
std::unique_ptr<::poputil::TensorUseTracker> tensor_use_tracker_clone(const ::poputil::TensorUseTracker &other) {
  return std::make_unique<::poputil::TensorUseTracker>(other);
}
void tensor_use_tracker_add(::poputil::TensorUseTracker &tracker, const poplar::Graph &graph, std::uint32_t tile, const poplar::Tensor &t) {
  tracker.add(graph, tile, t);
}
void tensor_use_tracker_merge(::poputil::TensorUseTracker &tracker, std::unique_ptr<::poputil::TensorUseTracker> other) {
  if (!other) {
    throw std::invalid_argument("null TensorUseTracker");
  }
  tracker.add(std::move(*other));
}
void tensor_use_tracker_resolve(::poputil::TensorUseTracker &tracker, const poplar::Graph &graph, std::uint32_t grain_size, std::uint32_t min_elements_per_tile, bool extend_partial_usage, std::uint8_t method_code) {
  tracker.resolve(graph, grain_size, min_elements_per_tile, extend_partial_usage, mapping_method(method_code));
}
void tensor_use_tracker_map_by_use(::poputil::TensorUseTracker &tracker, poplar::Graph &graph, std::uint32_t grain_size, std::uint32_t min_elements_per_tile, bool extend_partial_usage, std::uint8_t method_code) {
  tracker.mapTensorsByUse(graph, grain_size, min_elements_per_tile, extend_partial_usage, mapping_method(method_code));
}
bool tensor_use_tracker_is_empty(const ::poputil::TensorUseTracker &tracker) {
  return tracker.empty();
}

// DebugInfo.hpp
std::unique_ptr<::poputil::OpDebugInfo> op_debug_info_new(rust::Str context_name, rust::Str op_name) {
  return std::make_unique<::poputil::OpDebugInfo>(debug_context(context_name), to_std(op_name));
}

// GraphFunction.hpp, VarStructure.hpp (iterate) and Util.hpp (device half).
namespace {

void run_state(std::size_t id, std::uintptr_t address) {
  if (!run_append_state(id, static_cast<std::size_t>(address))) {
    throw std::runtime_error(std::string(append_state_error(id)));
  }
}

// Owns the two Rust append states of one graph function: argument staging and the sequence body.
class StageHolder {
public:
  StageHolder(std::size_t args, std::size_t seq) : args_(args), seq_(seq) {}
  ~StageHolder() {
    drop_append_state(args_);
    drop_append_state(seq_);
  }
  std::size_t args() const { return args_; }
  std::size_t seq() const { return seq_; }

private:
  std::size_t args_;
  std::size_t seq_;
};

void stage_and_run(const StageHolder &holder, std::vector<poplar::Tensor> &params,
                   poplar::program::Sequence &prog) {
  TensorList list;
  list.items = params;
  run_state(holder.args(), reinterpret_cast<std::uintptr_t>(&list));
  run_state(holder.seq(), reinterpret_cast<std::uintptr_t>(&prog));
}

// Owns the one append state of iterateTensorPartitions.
class AppendOwner {
public:
  explicit AppendOwner(std::size_t state) : state_(state) {}
  ~AppendOwner() { drop_append_state(state_); }
  std::size_t state() const { return state_; }

private:
  std::size_t state_;
};

// Layout read by poplar/src/poputil/iterate.rs (`PartitionCall`). Valid only during one call.
struct PartitionCall {
  const std::size_t *index;
  std::size_t len;
  const poplar::Tensor *tensor;
};

} // namespace

std::unique_ptr<GraphFnSignature> graph_fn_signature_new() {
  return std::make_unique<GraphFnSignature>();
}
void graph_fn_signature_push(GraphFnSignature &sig, std::uint8_t kind, const poplar::Tensor &similar, rust::Str name) {
  switch (kind) {
  case 0:
    sig.sig.push_back(::poputil::graphfn::input(similar, to_std(name)));
    return;
  case 1:
    sig.sig.push_back(::poputil::graphfn::output(similar, to_std(name)));
    return;
  case 2:
    sig.sig.push_back(::poputil::graphfn::inout(similar, to_std(name)));
    return;
  default:
    throw std::invalid_argument("unknown graph function argument kind");
  }
}
void graph_fn_signature_push_created(GraphFnSignature &sig, rust::Str name) {
  sig.sig.push_back(::poputil::graphfn::created(to_std(name)));
}

std::unique_ptr<VoidFn> void_fn_new(poplar::Graph &graph, const GraphFnSignature &sig, std::size_t args_state, std::size_t seq_state, bool inlined) {
  auto holder = std::make_shared<StageHolder>(args_state, seq_state);
  std::function<void(std::vector<poplar::Tensor> &, poplar::program::Sequence &)> body =
      [holder](std::vector<poplar::Tensor> &params, poplar::program::Sequence &prog) {
        stage_and_run(*holder, params, prog);
      };
  auto out = std::make_unique<VoidFn>();
  out->fn = std::make_unique<::poputil::graphfn::VoidFunction>(graph, sig.sig, body, inlined);
  return out;
}
void void_fn_call(VoidFn &f, const TensorList &args, poplar::program::Sequence &seq) {
  std::vector<poplar::Tensor> params = args.items;
  (*f.fn)(params, seq);
}

std::unique_ptr<TensorFn> tensor_fn_new(poplar::Graph &graph, const GraphFnSignature &sig, std::size_t args_state, std::size_t seq_state, std::size_t result_state, bool inlined) {
  auto holder = std::make_shared<StageHolder>(args_state, seq_state);
  // Created here so the Rust result state is freed even if the function constructor throws.
  auto builder = make_tensor_builder(result_state);
  std::function<poplar::Tensor(std::vector<poplar::Tensor> &, poplar::program::Sequence &)> body =
      [holder, builder](std::vector<poplar::Tensor> &params, poplar::program::Sequence &prog) -> poplar::Tensor {
        stage_and_run(*holder, params, prog);
        std::vector<poplar::Tensor> out = builder();
        if (out.empty()) {
          throw std::runtime_error("tensor function produced no result");
        }
        return out.front();
      };
  auto out = std::make_unique<TensorFn>();
  out->fn = std::make_unique<::poputil::graphfn::TensorFunction>(graph, sig.sig, body, inlined);
  return out;
}
std::unique_ptr<poplar::Tensor> tensor_fn_call(TensorFn &f, const TensorList &args, poplar::program::Sequence &seq) {
  std::vector<poplar::Tensor> params = args.items;
  return std::make_unique<poplar::Tensor>((*f.fn)(params, seq));
}

void iterate_tensor_partitions(const poplar::Tensor &t, rust::Slice<const std::size_t> n_partitions, std::size_t state) {
  auto owner = std::make_shared<AppendOwner>(state);
  ::poputil::iterateTensorPartitions(
      t, to_vec(n_partitions),
      [owner](const std::vector<std::size_t> &index, const poplar::Tensor &s) {
        PartitionCall call{index.data(), index.size(), &s};
        run_state(owner->state(), reinterpret_cast<std::uintptr_t>(&call));
      });
}
std::unique_ptr<poplar::Tensor> tensor_copy_ref(const poplar::Tensor &t) {
  return std::make_unique<poplar::Tensor>(t);
}
std::unique_ptr<poplar::Tensor> tensor_list_copy_at(const TensorList &list, std::size_t index) {
  if (index >= list.items.size()) {
    throw std::out_of_range("tensor list index out of range");
  }
  return std::make_unique<poplar::Tensor>(list.items[index]);
}

double cast_to_device_half_value(const poplar::Target &target, double input) {
  return ::poputil::castToDeviceHalfValue(target, input);
}
bool check_accuracy_when_cast(const poplar::Target &target, double input, std::uint8_t in_code, std::uint8_t out_code, double tolerance) {
  return ::poputil::checkAccuracyWhenCast(target, input, poplar_shim::element_type(in_code),
                                          poplar_shim::element_type(out_code), tolerance);
}

// Nested tile-mapping and interval helpers (core TileMapping and IntervalList are plain host structs).
std::unique_ptr<TileMapping> nested_to_mapping(std::vector<std::vector<poplar::Interval>> tiles) {
  auto mapping = std::make_unique<TileMapping>();
  mapping->tiles = std::move(tiles);
  return mapping;
}
std::unique_ptr<IntervalList> flat_to_list(std::vector<poplar::Interval> items) {
  auto list = std::make_unique<IntervalList>();
  list->items = std::move(items);
  return list;
}

// ProfileValue constructors. Each overload is the C++ toProfileValue overload (DebugInfo.hpp).
std::unique_ptr<poplar::ProfileValue> pv_i32(std::int32_t v) {
  return std::make_unique<poplar::ProfileValue>(::poputil::toProfileValue(static_cast<int>(v)));
}
std::unique_ptr<poplar::ProfileValue> pv_u32(std::uint32_t v) {
  return std::make_unique<poplar::ProfileValue>(::poputil::toProfileValue(static_cast<unsigned int>(v)));
}
std::unique_ptr<poplar::ProfileValue> pv_u64(std::uint64_t v) {
  return std::make_unique<poplar::ProfileValue>(::poputil::toProfileValue(static_cast<unsigned long>(v)));
}
std::unique_ptr<poplar::ProfileValue> pv_u64_ll(std::uint64_t v) {
  return std::make_unique<poplar::ProfileValue>(::poputil::toProfileValue(static_cast<unsigned long long>(v)));
}
std::unique_ptr<poplar::ProfileValue> pv_i64_ll(std::int64_t v) {
  return std::make_unique<poplar::ProfileValue>(::poputil::toProfileValue(static_cast<long long>(v)));
}
std::unique_ptr<poplar::ProfileValue> pv_u8(std::uint8_t v) {
  return std::make_unique<poplar::ProfileValue>(::poputil::toProfileValue(static_cast<unsigned char>(v)));
}
std::unique_ptr<poplar::ProfileValue> pv_bool(bool v) {
  return std::make_unique<poplar::ProfileValue>(::poputil::toProfileValue(v));
}
std::unique_ptr<poplar::ProfileValue> pv_f32(float v) {
  return std::make_unique<poplar::ProfileValue>(::poputil::toProfileValue(v));
}
std::unique_ptr<poplar::ProfileValue> pv_f64(double v) {
  return std::make_unique<poplar::ProfileValue>(::poputil::toProfileValue(v));
}
std::unique_ptr<poplar::ProfileValue> pv_text(rust::Str v) {
  const std::string text = to_std(v);
  return std::make_unique<poplar::ProfileValue>(::poputil::toProfileValue(text));
}
std::unique_ptr<poplar::ProfileValue> pv_bool_slice(rust::Slice<const bool> v) {
  const std::vector<bool> items(v.begin(), v.end());
  return std::make_unique<poplar::ProfileValue>(::poputil::toProfileValue(items));
}
std::unique_ptr<poplar::ProfileValue> pv_compute_set(const poplar::ComputeSet &set) {
  return std::make_unique<poplar::ProfileValue>(::poputil::toProfileValue(set));
}
std::unique_ptr<poplar::ProfileValue> pv_option_flags(const poplar::OptionFlags &flags) {
  return std::make_unique<poplar::ProfileValue>(::poputil::toProfileValue(flags));
}
std::unique_ptr<poplar::ProfileValue> pv_sequence(const poplar::program::Sequence &seq) {
  return std::make_unique<poplar::ProfileValue>(::poputil::toProfileValue(seq));
}
std::unique_ptr<poplar::ProfileValue> pv_tensor(const poplar::Tensor &t) {
  return std::make_unique<poplar::ProfileValue>(::poputil::toProfileValue(t));
}
std::unique_ptr<poplar::ProfileValue> pv_type(std::uint8_t type_code) {
  return std::make_unique<poplar::ProfileValue>(::poputil::toProfileValue(poplar_shim::element_type(type_code)));
}
std::unique_ptr<poplar::ProfileValue> pv_clone_method(std::uint8_t method_code) {
  return std::make_unique<poplar::ProfileValue>(::poputil::toProfileValue(clone_method(method_code)));
}

// DebugInfo.hpp: ArgType and the list used by the list-taking constructors.
std::unique_ptr<::poputil::ArgType> arg_type_new(rust::Str name, const poplar::ProfileValue &value) {
  return std::make_unique<::poputil::ArgType>(to_std(name), value);
}
std::unique_ptr<::poputil::ArgType> arg_type_from_pair(rust::Str name, const poplar::ProfileValue &value) {
  return std::make_unique<::poputil::ArgType>(std::make_pair(to_std(name), value));
}
std::unique_ptr<ArgTypeList> arg_type_list_new() { return std::make_unique<ArgTypeList>(); }
void arg_type_list_push(ArgTypeList &list, const ::poputil::ArgType &arg) { list.items.push_back(arg); }
void op_debug_info_add_value(::poputil::OpDebugInfo &info, rust::Str name, const poplar::ProfileValue &value) {
  info.add(to_std(name), value);
}
void op_debug_info_add_args(::poputil::OpDebugInfo &info, rust::Str name, const ArgTypeList &args) {
  info.add(to_std(name), args.items);
}
std::unique_ptr<::poputil::PoplibsOpDebugInfo> poplibs_op_debug_info_new(rust::Str context_name, const ArgTypeList &args, rust::Str op_name) {
  return std::make_unique<::poputil::PoplibsOpDebugInfo>(debug_context(context_name), args.items, to_std(op_name));
}
void poplibs_op_debug_info_add_outputs(::poputil::PoplibsOpDebugInfo &info, const ArgTypeList &args) {
  info.addOutputs(args.items);
}
void poplibs_op_debug_info_add_output(::poputil::PoplibsOpDebugInfo &info, const poplar::Tensor &t) {
  info.addOutput(t);
}

// TileMapping.hpp / Util.hpp
std::unique_ptr<TileMapping> calc_linear_tile_mapping_graph(const poplar::Graph &graph, rust::Slice<const std::size_t> shape, std::uint32_t min, std::uint32_t grain) {
  return nested_to_mapping(::poputil::calcLinearTileMapping(graph, to_vec(shape), min, grain));
}
std::unique_ptr<TileMapping> calc_linear_tile_mapping_target(const poplar::Target &target, rust::Slice<const std::size_t> shape, std::uint32_t min, std::uint32_t grain) {
  return nested_to_mapping(::poputil::calcLinearTileMapping(target, to_vec(shape), min, grain));
}
std::unique_ptr<TileMapping> calc_linear_tile_mapping_tensor(const poplar::Graph &graph, const poplar::Tensor &t, std::uint32_t offset, bool ascending) {
  return nested_to_mapping(::poputil::calcLinearTileMapping(graph, t, offset, ascending));
}
std::unique_ptr<TileMapping> calc_linear_tile_mapping_typed(const poplar::Target &target, rust::Slice<const std::size_t> shape, std::uint8_t type_code, std::uint32_t offset, bool ascending) {
  return nested_to_mapping(::poputil::calcLinearTileMapping(target, to_vec(shape), poplar_shim::element_type(type_code), offset, ascending));
}
std::unique_ptr<TileMapping> calc_linear_tile_mapping_and_new_offset(const poplar::Graph &graph, const poplar::Tensor &t, std::uint32_t offset, std::uint32_t &new_offset) {
  auto result = ::poputil::calcLinearTileMappingAndNewOffset(graph, t, offset);
  new_offset = result.second;
  return nested_to_mapping(std::move(result.first));
}
std::uint32_t tile_imbalance_of_mapping(const TileMapping &mapping, std::uint32_t min, std::uint32_t grain) {
  return ::poputil::getTileImbalance(mapping.tiles, min, grain);
}
void merge_adjacent_regions_flat(IntervalList &list) {
  ::poputil::mergeAdjacentRegions(list.items);
}
void merge_adjacent_regions_nested(TileMapping &mapping) {
  ::poputil::mergeAdjacentRegions(mapping.tiles);
}
std::unique_ptr<IntervalList> flatten_intervals(const TileMapping &mapping) {
  return flat_to_list(::poputil::flattenIntervals(mapping.tiles));
}
std::unique_ptr<TileMapping> split_regions_flat(const IntervalList &regions, std::uint32_t grain, std::uint32_t max_partitions, std::uint32_t min_elements, std::uint32_t max_elements, std::uint32_t max_per_region) {
  return nested_to_mapping(::poputil::splitRegions(regions.items, grain, max_partitions, min_elements, max_elements, max_per_region));
}
std::unique_ptr<TileMapping> split_regions_between_workers_flat(const poplar::Target &target, const IntervalList &regions, std::uint32_t grain, std::uint32_t min_elements, std::uint32_t max_elements, std::uint32_t max_per_region) {
  return nested_to_mapping(::poputil::splitRegionsBetweenWorkers(target, regions.items, grain, min_elements, max_elements, max_per_region));
}
std::unique_ptr<RegionGroups> split_regions_nested(const TileMapping &regions, std::uint32_t grain, std::uint32_t max_partitions, std::uint32_t min_elements, std::uint32_t max_elements, std::uint32_t max_per_region) {
  auto out = std::make_unique<RegionGroups>();
  out->groups = ::poputil::splitRegions(regions.tiles, grain, max_partitions, min_elements, max_elements, max_per_region);
  return out;
}
std::unique_ptr<RegionGroups> split_regions_between_workers_nested(const poplar::Target &target, const TileMapping &regions, std::uint32_t grain, std::uint32_t min_elements, std::uint32_t max_elements, std::uint32_t max_per_region) {
  auto out = std::make_unique<RegionGroups>();
  out->groups = ::poputil::splitRegionsBetweenWorkers(target, regions.tiles, grain, min_elements, max_elements, max_per_region);
  return out;
}
std::size_t region_groups_len(const RegionGroups &groups) { return groups.groups.size(); }
std::unique_ptr<TileMapping> region_groups_mapping(const RegionGroups &groups, std::size_t index) {
  if (index >= groups.groups.size()) {
    throw std::out_of_range("region group index out of range");
  }
  return nested_to_mapping(groups.groups[index]);
}
std::size_t interval_sequence_num_elements(const TileMapping &mapping) {
  return ::poputil::intervalSequenceNumElements(mapping.tiles);
}
std::unique_ptr<IntervalList> calculate_unshuffling_intervals(const IntervalList &list) {
  return flat_to_list(::poputil::calculateUnshufflingIntervals(list.items));
}

// Quarter
poplar::QuarterMetadata::Format quarter_format(std::uint8_t code) {
  switch (code) {
  case 0:
    return poplar::QuarterMetadata::Format::F143;
  case 1:
    return poplar::QuarterMetadata::Format::F152;
  default:
    throw std::invalid_argument("unknown quarter format code");
  }
}
std::unique_ptr<poplar::Tensor> create_constant_metadata_tensor(poplar::Graph &graph, std::uint8_t format_code, std::int32_t scale) {
  return own(::poputil::createConstantMetadataTensor(graph, quarter_format(format_code), scale));
}
std::unique_ptr<poplar::Tensor> create_variable_metadata_tensor(poplar::Graph &graph, std::uint8_t format_code, std::int32_t scale) {
  return own(::poputil::createVariableMetadataTensor(graph, quarter_format(format_code), scale));
}

// ProgramFunction.hpp and the Copy ProfileValue overload
std::unique_ptr<ProgramFn> program_fn_new(poplar::Graph &graph, const GraphFnSignature &sig, std::size_t args_state, std::size_t seq_state, bool inlined) {
  auto holder = std::make_shared<StageHolder>(args_state, seq_state);
  std::function<poplar::program::Program(std::vector<poplar::Tensor> &)> body =
      [holder](std::vector<poplar::Tensor> &params) -> poplar::program::Program {
        poplar::program::Sequence prog;
        stage_and_run(*holder, params, prog);
        return prog;
      };
  auto out = std::make_unique<ProgramFn>();
  out->fn = std::make_unique<::poputil::graphfn::ProgramFunction>(graph, sig.sig, body, inlined);
  return out;
}
std::unique_ptr<poplar::program::Program> program_fn_call(ProgramFn &f, const TensorList &args) {
  std::vector<poplar::Tensor> params = args.items;
  return std::make_unique<poplar::program::Program>((*f.fn)(params));
}
// DebugNameAndId overloads (rows 60, 64, 68). The Poplar debug path is handed to the Rust name state as NameCall.
namespace {
struct NameCall {
  const char *data;
  std::size_t len;
};

void run_debug_name(std::size_t id, const poplar::DebugNameAndId &name) {
  const std::string path = name.getPathName();
  NameCall call{path.data(), path.size()};
  run_state(id, reinterpret_cast<std::uintptr_t>(&call));
}

class NamedHolder {
public:
  NamedHolder(std::size_t args, std::size_t seq, std::size_t name) : args_(args), seq_(seq), name_(name) {}
  ~NamedHolder() {
    drop_append_state(args_);
    drop_append_state(seq_);
    drop_append_state(name_);
  }
  std::size_t args() const { return args_; }
  std::size_t seq() const { return seq_; }
  std::size_t name() const { return name_; }

private:
  std::size_t args_;
  std::size_t seq_;
  std::size_t name_;
};

void stage_named(const NamedHolder &holder, std::vector<poplar::Tensor> &params, poplar::program::Sequence &prog, const poplar::DebugNameAndId &name) {
  TensorList list;
  list.items = params;
  run_state(holder.args(), reinterpret_cast<std::uintptr_t>(&list));
  run_debug_name(holder.name(), name);
  run_state(holder.seq(), reinterpret_cast<std::uintptr_t>(&prog));
}
} // namespace

std::unique_ptr<VoidFn> void_fn_named_new(poplar::Graph &graph, const GraphFnSignature &sig, std::size_t args_state, std::size_t seq_state, std::size_t name_state, bool inlined) {
  auto holder = std::make_shared<NamedHolder>(args_state, seq_state, name_state);
  std::function<void(std::vector<poplar::Tensor> &, poplar::program::Sequence &, const poplar::DebugNameAndId &)> body =
      [holder](std::vector<poplar::Tensor> &params, poplar::program::Sequence &prog, const poplar::DebugNameAndId &name) {
        stage_named(*holder, params, prog, name);
      };
  auto out = std::make_unique<VoidFn>();
  out->fn = std::make_unique<::poputil::graphfn::VoidFunction>(graph, sig.sig, body, inlined);
  return out;
}

std::unique_ptr<TensorFn> tensor_fn_named_new(poplar::Graph &graph, const GraphFnSignature &sig, std::size_t args_state, std::size_t seq_state, std::size_t name_state, std::size_t result_state, bool inlined) {
  auto holder = std::make_shared<NamedHolder>(args_state, seq_state, name_state);
  auto builder = make_tensor_builder(result_state);
  std::function<poplar::Tensor(std::vector<poplar::Tensor> &, poplar::program::Sequence &, const poplar::DebugNameAndId &)> body =
      [holder, builder](std::vector<poplar::Tensor> &params, poplar::program::Sequence &prog, const poplar::DebugNameAndId &name) -> poplar::Tensor {
        stage_named(*holder, params, prog, name);
        std::vector<poplar::Tensor> out = builder();
        if (out.empty()) {
          throw std::runtime_error("tensor function produced no result");
        }
        return out.front();
      };
  auto out = std::make_unique<TensorFn>();
  out->fn = std::make_unique<::poputil::graphfn::TensorFunction>(graph, sig.sig, body, inlined);
  return out;
}

std::unique_ptr<ProgramFn> program_fn_named_new(poplar::Graph &graph, const GraphFnSignature &sig, std::size_t args_state, std::size_t seq_state, std::size_t name_state, bool inlined) {
  auto holder = std::make_shared<NamedHolder>(args_state, seq_state, name_state);
  std::function<poplar::program::Program(std::vector<poplar::Tensor> &, const poplar::DebugNameAndId &)> body =
      [holder](std::vector<poplar::Tensor> &params, const poplar::DebugNameAndId &name) -> poplar::program::Program {
        poplar::program::Sequence prog;
        stage_named(*holder, params, prog, name);
        return prog;
      };
  auto out = std::make_unique<ProgramFn>();
  out->fn = std::make_unique<::poputil::graphfn::ProgramFunction>(graph, sig.sig, body, inlined);
  return out;
}

std::unique_ptr<poplar::ProfileValue> pv_copy(const poplar::Tensor &src, const poplar::Tensor &dst, rust::Str debug_id) {
  const poplar::program::Copy copy(src, dst, false, debug_context(debug_id));
  return std::make_unique<poplar::ProfileValue>(::poputil::toProfileValue(copy));
}

// OptionParsing.hpp
bool option_as_bool(rust::Str value) {
  const std::string text = to_std(value);
  return ::poplibs::parse::asBool(text);
}

// VertexTemplates.hpp
rust::String template_vertex_bool_int_str(rust::Str name, bool b, std::int64_t i, rust::Str s) {
  const std::string text = ::poputil::templateVertex(to_std(name), b, i, to_std(s));
  return rust::String(text);
}
rust::String template_vertex_type_uint(rust::Str name, std::uint8_t type_code, std::uint32_t n) {
  const std::string text =
      ::poputil::templateVertex(to_std(name), poplar_shim::element_type(type_code), n);
  return rust::String(text);
}
rust::String template_vertex_params_closing(bool first) {
  return rust::String(::poputil::templateVertexParams(first));
}

} // namespace poputil
} // namespace poplar_shim
