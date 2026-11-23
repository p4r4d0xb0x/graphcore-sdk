#include "core_misc.h"
#include "poplar-sys/src/bridge/core_misc.rs.h"
#include <sstream>
#include <cstring>
#include <stdexcept>
#include <sstream>
namespace poplar_shim { namespace core_misc {
std::unique_ptr<poplar::Tensor> tensor_upsample(const poplar::Tensor &t, std::uint32_t s, std::uint32_t d) { return std::make_unique<poplar::Tensor>(t.upsample(s, d, poplar::UpsampleMethod::REPEAT)); }
std::unique_ptr<poplar::Tensor> tensor_clone(const poplar::Tensor &t) { return std::make_unique<poplar::Tensor>(t); }
std::unique_ptr<poplar::Tensor> tensor_flatten_partial(const poplar::Tensor &t, std::uint32_t b, std::uint32_t e) { return std::make_unique<poplar::Tensor>(t.flatten(b, e)); }
std::unique_ptr<poplar::Tensor> tensor_dim_shuffle_partial(const poplar::Tensor &t, rust::Slice<const std::uint32_t> s, rust::Slice<const std::uint32_t> d) { return std::make_unique<poplar::Tensor>(t.dimShufflePartial({s.data(), s.size()}, {d.data(), d.size()})); }
std::unique_ptr<poplar::Tensor> tensor_dim_roll(const poplar::Tensor &t, std::uint32_t s, std::uint32_t d) { return std::make_unique<poplar::Tensor>(t.dimRoll(s, d)); }
std::unique_ptr<poplar::Tensor> tensor_reshape_partial(const poplar::Tensor &t, std::uint32_t b, std::uint32_t e, rust::Slice<const std::size_t> s) { return std::make_unique<poplar::Tensor>(t.reshapePartial(b, e, {s.data(), s.size()})); }
std::size_t tensor_dim(const poplar::Tensor &t, std::uint32_t d) { return t.dim(d); }
bool tensor_contains_aliases(const poplar::Tensor &t) { return t.containsAliases(); }
bool tensor_contains_constant(const poplar::Tensor &t) { return t.containsConstant(); }
bool tensor_is_parallel_writeable(const poplar::Tensor &t) { return t.isParallelWriteable(); }
bool tensor_intersects(const poplar::Tensor &a, const poplar::Tensor &b) { return a.intersectsWith(b); }
rust::String tensor_shape_string(const poplar::Tensor &t) { return rust::String(t.shapeToString()); }
rust::String tensor_var_string(const poplar::Tensor &t) { return rust::String(t.getVarStr()); }
rust::String tensor_debug_string(const poplar::Tensor &t) { return rust::String(t.getDebugStr()); }
rust::String tensor_output(const poplar::Tensor &t, bool r) { std::ostringstream s; if (r) t.outputRegions(s); else t.output(s); return rust::String(s.str()); }
void tensor_dump(const poplar::Tensor &t, bool r) { if (r) t.dumpRegions(); else t.dump(); }
bool tensor_valid(const poplar::Tensor &t) { return t.valid(); }
std::unique_ptr<poplar::Tensor> tensor_metadata(const poplar::Tensor &t) { return std::make_unique<poplar::Tensor>(t.getMetadata()); }
bool tensor_has_metadata(const poplar::Tensor &t) { return t.hasMetadata(); }
bool tensor_equal(const poplar::Tensor &a, const poplar::Tensor &b) { return a == b; }
std::unique_ptr<poplar::Tensor> tensor_concat(const poplar::Tensor &a, const poplar::Tensor &b, std::uint32_t d) { return std::make_unique<poplar::Tensor>(poplar::concat(a, b, d)); }
std::unique_ptr<poplar::Tensor> tensor_append(const poplar::Tensor &a, const poplar::Tensor &b, std::uint32_t d) { return std::make_unique<poplar::Tensor>(poplar::append(a, b, d)); }
std::size_t interval_lower(const poplar::Interval &i) { return i.lower(); }
std::size_t interval_upper(const poplar::Interval &i) { return i.upper(); }
std::size_t interval_size(const poplar::Interval &i) { return i.size(); }
bool interval_equal(const poplar::Interval &a, const poplar::Interval &b) { return a == b; }
bool interval_less(const poplar::Interval &a, const poplar::Interval &b) { return a < b; }
rust::String interval_display(const poplar::Interval &i) { std::ostringstream s; s << i; return rust::String(s.str()); }

std::unique_ptr<poplar::QuarterMetadata> quarter_new_format(std::uint8_t f, std::int8_t s) {
  auto format = f == 0 ? poplar::QuarterMetadata::Format::F143 : poplar::QuarterMetadata::Format::F152;
  return std::make_unique<poplar::QuarterMetadata>(format, static_cast<signed char>(s));
}
std::unique_ptr<poplar::QuarterMetadata> quarter_from_binary(std::uint8_t v) { return std::make_unique<poplar::QuarterMetadata>(v); }
std::unique_ptr<poplar::QuarterMetadata> quarter_clone(const poplar::QuarterMetadata &v) { return std::make_unique<poplar::QuarterMetadata>(v); }
void quarter_assign(poplar::QuarterMetadata &v, const poplar::QuarterMetadata &o) { v = o; }
bool quarter_equal(const poplar::QuarterMetadata &a, const poplar::QuarterMetadata &b) { return a == b; }
bool quarter_not_equal(const poplar::QuarterMetadata &a, const poplar::QuarterMetadata &b) { return a != b; }
std::uint8_t quarter_binary(const poplar::QuarterMetadata &v) { return v.getBinary(); }
void quarter_set_data(poplar::QuarterMetadata &v, std::uint8_t d) { v.data() = d; }
std::uint8_t quarter_format(const poplar::QuarterMetadata &v) { return static_cast<std::uint8_t>(v.getFormat()); }
std::int8_t quarter_scale(const poplar::QuarterMetadata &v) { return static_cast<std::int8_t>(v.getScale()); }
rust::String quarter_string(const poplar::QuarterMetadata &v) { return rust::String(v.toString()); }
std::unique_ptr<OwnedTarget> owned_target_new() { return std::make_unique<OwnedTarget>(); }
std::unique_ptr<OwnedTarget> owned_target_clone(const OwnedTarget &v) { return std::make_unique<OwnedTarget>(v.inner); }
std::unique_ptr<OwnedTarget> owned_target_move(OwnedTarget &v) { return std::make_unique<OwnedTarget>(std::move(v.inner)); }
void owned_target_copy_assign(OwnedTarget &v, const OwnedTarget &o) { v.inner = o.inner; }
void owned_target_move_assign(OwnedTarget &v, OwnedTarget &o) { v.inner = std::move(o.inner); }
std::unique_ptr<OwnedTarget> owned_target_deserialize(rust::Slice<const std::uint8_t> bytes) {
  std::string data(reinterpret_cast<const char *>(bytes.data()), bytes.size());
  std::istringstream in(data, std::ios::in | std::ios::binary);
  return std::make_unique<OwnedTarget>(in);
}
rust::Vec<std::uint8_t> owned_target_serialize(const OwnedTarget &v) {
  std::ostringstream out(std::ios::out | std::ios::binary); v.inner.serialize(out);
  rust::Vec<std::uint8_t> bytes; auto data = out.str();
  for (unsigned char c : data) bytes.push_back(c);
  return bytes;
}
const poplar::Target &owned_target_get(const OwnedTarget &v) { return v.inner; }
std::unique_ptr<OwnedTarget> owned_target_create_virtual(const OwnedTarget &b, std::uint32_t n, std::uint32_t t) { return std::make_unique<OwnedTarget>(b.inner.createVirtualTarget(n,t)); }
std::unique_ptr<OwnedTarget> owned_target_create_cpu(bool accurate_half, std::uint32_t n) { return std::make_unique<OwnedTarget>(poplar::Target::createCPUTarget(accurate_half,n)); }
std::unique_ptr<OwnedTarget> owned_target_create_ipu(rust::Str s, const poplar::OptionFlags &o) { return std::make_unique<OwnedTarget>(poplar::Target::createIPUTarget(poplar::StringRef(s.data(),s.size()),o)); }
std::unique_ptr<OwnedTarget> owned_target_create_ipu_num(std::uint32_t n, rust::Str s, const poplar::OptionFlags &o) { return std::make_unique<OwnedTarget>(poplar::Target::createIPUTarget(n,poplar::StringRef(s.data(),s.size()),o)); }
std::unique_ptr<OwnedTarget> owned_target_create_ipu_virtual(std::uint32_t n, std::uint32_t t, rust::Str s, const poplar::OptionFlags &o) { return std::make_unique<OwnedTarget>(poplar::Target::createIPUTarget(n,t,poplar::StringRef(s.data(),s.size()),o)); }
// These two wrap the deprecated createIPUTarget(..., const Target &) overloads on purpose (manifest rows).
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
std::unique_ptr<OwnedTarget> owned_target_create_ipu_deprecated_num(std::uint32_t n, rust::Str s, const OwnedTarget &source) { return std::make_unique<OwnedTarget>(poplar::Target::createIPUTarget(n,poplar::StringRef(s.data(),s.size()),source.inner.getTargetOptions())); }
std::unique_ptr<OwnedTarget> owned_target_create_ipu_deprecated_virtual(std::uint32_t n, std::uint32_t t, rust::Str s, const OwnedTarget &source) { return std::make_unique<OwnedTarget>(poplar::Target::createIPUTarget(n,t,poplar::StringRef(s.data(),s.size()),source.inner.getTargetOptions())); }
#pragma GCC diagnostic pop
std::size_t target_hash(const poplar::Target &t) { return t.hash(); }
rust::String target_serialize(const poplar::Target &t) { std::ostringstream s; t.serialize(s); return rust::String(s.str()); }
std::uint8_t target_type_code(const poplar::Target &t) { return static_cast<std::uint8_t>(t.getTargetType()); }
std::unique_ptr<GlobalExchangeConstraints> target_exchange_constraints(const poplar::Target &t) { auto v = std::make_unique<GlobalExchangeConstraints>(); v->items = t.getGlobalExchangeConstraints(); return v; }
std::size_t exchange_constraint_count(const GlobalExchangeConstraints &v) { return v.items.size(); }
double exchange_constraint_bandwidth(const GlobalExchangeConstraints &v, std::size_t i) { return v.items.at(i).bandwidth; }
std::size_t exchange_constraint_flow_count(const GlobalExchangeConstraints &v, std::size_t i) { return v.items.at(i).flows.size(); }
std::uint32_t exchange_constraint_flow_src(const GlobalExchangeConstraints &v, std::size_t i, std::size_t j) { return v.items.at(i).flows.at(j).src; }
std::uint32_t exchange_constraint_flow_dst(const GlobalExchangeConstraints &v, std::size_t i, std::size_t j) { return v.items.at(i).flows.at(j).dst; }
std::uint8_t target_ipu_link_configuration(const poplar::Target &t) { return static_cast<std::uint8_t>(t.getIpuLinkConfiguration()); }
std::uint8_t target_ipu_link_topology(const poplar::Target &t) { return static_cast<std::uint8_t>(t.getIpuLinkTopology()); }
rust::String target_system_string(const poplar::Target &t) { return rust::String(t.getTargetSystemString()); }
rust::Vec<std::uint32_t> target_memory_offsets(const poplar::Target &t) {
  rust::Vec<std::uint32_t> out; for (auto x : t.getMemoryElementOffsets()) out.push_back(x); return out;
}
bool target_exchange_bus_sharing(const poplar::Target &t) { return t.supportsExchangeBusSharing(); }
std::uint64_t target_memory_bytes(const poplar::Target &t) { return t.getMemoryBytes(); }
std::uint32_t target_tile_host_exchange_xb(const poplar::Target &t, std::uint32_t n) { return t.getTileHostExchangeXB(n); }
std::uint32_t target_tile_host_exchange_context(const poplar::Target &t, std::uint32_t n) { return t.getTileHostExchangeContext(n); }
std::uint32_t target_tile_host_exchange_context_position(const poplar::Target &t, std::uint32_t n) { return t.getTileHostExchangeContextPosition(n); }
poplar::Type type_for_code(std::uint8_t c) {
  switch (c) {
  case 0: return poplar::BOOL; case 1: return poplar::SIGNED_CHAR; case 2: return poplar::SHORT;
  case 3: return poplar::INT; case 4: return poplar::LONGLONG; case 5: return poplar::UNSIGNED_CHAR;
  case 6: return poplar::UNSIGNED_SHORT; case 7: return poplar::UNSIGNED_INT; case 8: return poplar::UNSIGNED_LONGLONG;
  case 9: return poplar::HALF; case 10: return poplar::FLOAT; default: throw std::invalid_argument("unknown Poplar type code");
  }
}
std::size_t target_type_size(const poplar::Target &t, std::uint8_t c) { return t.getTypeSize(type_for_code(c)); }
std::uint32_t target_vector_width(const poplar::Target &t, std::uint8_t c) { return t.getVectorWidth(type_for_code(c)); }
std::uint32_t target_weights_per_conv_unit(const poplar::Target &t, std::uint8_t c) { return t.getWeightsPerConvUnit(type_for_code(c)); }
std::uint32_t target_conv_unit_input_load(const poplar::Target &t, std::uint8_t c) { return t.getConvUnitInputLoadElemsPerCycle(type_for_code(c)); }
std::uint32_t target_conv_unit_max_pipeline(const poplar::Target &t, std::uint8_t c) { return t.getConvUnitMaxPipelineDepth(type_for_code(c)); }
std::uint32_t target_num_conv_units(const poplar::Target &t, std::uint8_t a, std::uint8_t p) { return t.getNumConvUnits(type_for_code(a), type_for_code(p)); }
std::uint64_t target_max_u64(const poplar::Target &t, std::uint8_t c) { return t.getTypeLimitsMaxAs<std::uint64_t>(type_for_code(c)); }
std::int64_t target_max_i64(const poplar::Target &t, std::uint8_t c) { return t.getTypeLimitsMaxAs<std::int64_t>(type_for_code(c)); }
std::uint64_t target_lowest_u64(const poplar::Target &t, std::uint8_t c) { return t.getTypeLimitsLowestAs<std::uint64_t>(type_for_code(c)); }
std::int64_t target_lowest_i64(const poplar::Target &t, std::uint8_t c) { return t.getTypeLimitsLowestAs<std::int64_t>(type_for_code(c)); }
bool target_equal(const poplar::Target &a, const poplar::Target &b) { return a == b; }
bool target_not_equal(const poplar::Target &a, const poplar::Target &b) { return a != b; }
bool target_less(const poplar::Target &a, const poplar::Target &b) { return a < b; }
void copy_half_to_float(const poplar::Target &t, rust::Slice<const std::uint16_t> i, rust::Slice<float> o) { ::poplar::copyDeviceHalfToFloat(t, i.data(), o.data(), i.size()); }
void copy_float_to_half(const poplar::Target &t, rust::Slice<const float> i, rust::Slice<std::uint16_t> o) { ::poplar::copyFloatToDeviceHalf(t, i.data(), o.data(), i.size()); }
void copy_half_to_double(const poplar::Target &t, rust::Slice<const std::uint16_t> i, rust::Slice<double> o) { ::poplar::copyDeviceHalfToDouble(t, i.data(), o.data(), i.size()); }
void copy_double_to_half(const poplar::Target &t, rust::Slice<const double> i, rust::Slice<std::uint16_t> o) { ::poplar::copyDoubleToDeviceHalf(t, i.data(), o.data(), i.size()); }
std::uint32_t target_make_fp_ictl_value(const poplar::Target &t, bool i, bool d, bool o, bool e, bool n) { return t.makeFpIctlValue(i,d,o,e,n); }
std::size_t target_atomic_store_granularity(const poplar::Target &t) { return t.getAtomicStoreGranularity(); }
bool target_gateway_mode_misc(const poplar::Target &t) { return t.getGatewayMode(); }
double target_tile_clock_frequency_misc(const poplar::Target &t) { return t.getTileClockFrequency(); }

std::unique_ptr<poplar::Tensor> tensor_reinterpret(const poplar::Tensor &t, std::uint8_t c) { return std::make_unique<poplar::Tensor>(t.reinterpret(type_for_code(c))); }
std::unique_ptr<VarRegionList> tensor_get_var_regions(const poplar::Tensor &t) {
  auto out = std::make_unique<VarRegionList>();
  out->rows = t.getVarRegions();
  return out;
}
std::size_t var_region_count(const VarRegionList &r) { return r.rows.size(); }
std::size_t var_region_begin(const VarRegionList &r, std::size_t i) { return r.rows.at(i).interval.begin(); }
std::size_t var_region_end(const VarRegionList &r, std::size_t i) { return r.rows.at(i).interval.end(); }
template <typename T> static bool copy_constant(const poplar::Tensor &t, std::vector<std::uint8_t> &out) {
  T value{};
  if (!t.getConstantValue(&value)) return false;
  out.resize(sizeof(T)); std::memcpy(out.data(), &value, sizeof(T)); return true;
}
std::unique_ptr<ConstantValue> tensor_constant_value(const poplar::Tensor &t, std::uint8_t c) {
  auto out = std::make_unique<ConstantValue>();
  switch (c) {
  case 0: out->present = copy_constant<bool>(t, out->bytes); break;
  case 3: out->present = copy_constant<std::int32_t>(t, out->bytes); break;
  case 4: out->present = copy_constant<long long>(t, out->bytes); break;
  case 5: out->present = copy_constant<std::uint8_t>(t, out->bytes); break;
  case 7: out->present = copy_constant<std::uint32_t>(t, out->bytes); break;
  case 8: out->present = copy_constant<unsigned long long>(t, out->bytes); break;
  case 10: out->present = copy_constant<float>(t, out->bytes); break;
  default: throw std::invalid_argument("getConstantValue supports bool, i32, i64, u8, u32, u64, and f32");
  }
  return out;
}
bool constant_value_present(const ConstantValue &v) { return v.present; }
rust::Vec<std::uint8_t> constant_value_bytes(const ConstantValue &v) {
  rust::Vec<std::uint8_t> out; for (auto b : v.bytes) out.push_back(b); return out;
}

std::unique_ptr<poplar::TensorRearranger> rearranger_new() { return std::make_unique<poplar::TensorRearranger>(); }
std::unique_ptr<poplar::TensorRearranger> rearranger_clone(const poplar::TensorRearranger &r) { return std::make_unique<poplar::TensorRearranger>(r); }
void rearranger_assign(poplar::TensorRearranger &r, const poplar::TensorRearranger &o) { r = o; }
bool rearranger_valid(const poplar::TensorRearranger &r) { return r.valid(); }
std::unique_ptr<poplar::Tensor> rearrange_tensor(const poplar::TensorRearranger &r, const poplar::Tensor &t) { return std::make_unique<poplar::Tensor>(r.rearrange(t)); }
std::unique_ptr<poplar::Tensor> undo_rearrange_tensor(const poplar::TensorRearranger &r, const poplar::Tensor &t) { return std::make_unique<poplar::Tensor>(r.undoRearrangement(t)); }
std::unique_ptr<poplar_shim::IntervalList> rearrange_intervals(const poplar::TensorRearranger &r, const poplar_shim::IntervalList &v) {
  auto out = std::make_unique<poplar_shim::IntervalList>(); out->items = r.rearrange(v.items); return out;
}
std::unique_ptr<poplar_shim::IntervalList> undo_rearrange_intervals(const poplar::TensorRearranger &r, const poplar_shim::IntervalList &v) {
  auto out = std::make_unique<poplar_shim::IntervalList>(); out->items = r.undoRearrangement(v.items); return out;
}

namespace {
::poplar::PerfEstimateFunc make_perf_estimator(std::size_t state) {
  auto owner = std::shared_ptr<std::size_t>(new std::size_t(state), [](std::size_t *p) { drop_perf_state(*p); delete p; });
  return [owner](const poplar::VertexIntrospector &vertex, const poplar::Target &target) {
    PerfEstimateRs result{};
    if (!run_perf_state(*owner, vertex, target, result)) {
      auto error = perf_state_error(*owner);
      throw std::runtime_error(std::string(error.data(), error.size()));
    }
    return poplar::VertexPerfEstimate(result.cycles, result.flops);
  };
}
}
void graph_register_perf_estimator(poplar::Graph &g, rust::Str name, std::size_t state) {
  g.registerPerfEstimator(std::string(name.data(), name.size()), make_perf_estimator(state));
}
std::unique_ptr<poplar::FieldData> vertex_field_info(std::size_t address, rust::Str name) {
  auto *vertex = reinterpret_cast<const poplar::VertexIntrospector *>(address);
  return std::make_unique<poplar::FieldData>(vertex->getFieldInfo(std::string(name.data(), name.size())));
}
std::unique_ptr<poplar::ComputeSet> vertex_compute_set(std::size_t address) {
  auto *vertex = reinterpret_cast<const poplar::VertexIntrospector *>(address);
  return std::make_unique<poplar::ComputeSet>(vertex->getComputeSet());
}
std::uint32_t field_rank(const poplar::FieldData &f) { return f.rank(); }
std::size_t field_size(const poplar::FieldData &f) { return f.size(); }
std::size_t field_size_at_index(const poplar::FieldData &f, std::size_t i) { return f.getSizeAtIndex(i); }
rust::String field_name(const poplar::FieldData &f) { return rust::String(f.name()); }
rust::String field_vector_layout(const poplar::FieldData &f, std::size_t level) { std::ostringstream s; s << f.getProfilerVectorLayout(level); return rust::String(s.str()); }
rust::String field_vector_list_layout(const poplar::FieldData &f) { std::ostringstream s; s << f.getProfilerVectorListLayout(); return rust::String(s.str()); }
template <typename T> static void store_scalar(std::vector<std::uint8_t> &out, T value) { out.resize(sizeof(T)); std::memcpy(out.data(), &value, sizeof(T)); }
std::unique_ptr<FieldInitialValue> field_initial_value(const poplar::FieldData &f, const poplar::Target &t, std::uint8_t c) {
  auto out = std::make_unique<FieldInitialValue>();
  switch(c) {
  case 0: store_scalar(out->bytes, f.getInitialValue<bool>(t)); break;
  case 3: store_scalar(out->bytes, f.getInitialValue<std::int32_t>(t)); break;
  case 4: store_scalar(out->bytes, f.getInitialValue<long long>(t)); break;
  case 5: store_scalar(out->bytes, f.getInitialValue<std::uint8_t>(t)); break;
  case 7: store_scalar(out->bytes, f.getInitialValue<std::uint32_t>(t)); break;
  case 8: store_scalar(out->bytes, f.getInitialValue<unsigned long long>(t)); break;
  case 10: store_scalar(out->bytes, f.getInitialValue<float>(t)); break;
  default: throw std::invalid_argument("initial value supports bool, i32, i64, u8, u32, u64, and f32");
  }
  return out;
}
rust::Vec<std::uint8_t> field_initial_value_bytes(const FieldInitialValue &v) { rust::Vec<std::uint8_t> out; for(auto b:v.bytes) out.push_back(b); return out; }
template <typename T> static void append_field_value(std::vector<std::uint8_t> &out, T value) {
  auto *p = reinterpret_cast<const std::uint8_t *>(&value); out.insert(out.end(), p, p + sizeof(T));
}
template <typename T> static void store_values_1d(const poplar::FieldData &f, const poplar::Target &t, FieldValues &out) {
  auto values = f.getInitialValues<T>(t); out.sizes.push_back(values.size());
  for (auto value : values) append_field_value(out.bytes, value);
}
template <typename T> static void store_values_2d(const poplar::FieldData &f, const poplar::Target &t, FieldValues &out) {
  auto rows = f.getInitialValues<std::vector<T>>(t);
  for (const auto &row : rows) { out.sizes.push_back(row.size()); for (auto value : row) append_field_value(out.bytes, value); }
}
template <typename T> static void store_field_values(const poplar::FieldData &f, const poplar::Target &t, FieldValues &out) {
  if (f.rank() == 1) store_values_1d<T>(f,t,out); else if (f.rank() == 2) store_values_2d<T>(f,t,out); else throw std::invalid_argument("getInitialValues requires a rank-1 or rank-2 field");
}
std::unique_ptr<FieldValues> field_initial_values(const poplar::FieldData &f, const poplar::Target &t, std::uint8_t c) {
  auto out=std::make_unique<FieldValues>();
  switch(c) {
  case 0: throw std::invalid_argument("Poplar bool vector initial-value API uses std::vector<bool> and has no writable bool* storage");
  case 3: store_field_values<std::int32_t>(f,t,*out); break;
  case 4: store_field_values<long long>(f,t,*out); break;
  case 5: store_field_values<std::uint8_t>(f,t,*out); break;
  case 7: store_field_values<std::uint32_t>(f,t,*out); break;
  case 8: store_field_values<unsigned long long>(f,t,*out); break;
  case 10: store_field_values<float>(f,t,*out); break;
  default: throw std::invalid_argument("initial values support bool, i32, i64, u8, u32, u64, and f32");
  }
  return out;
}
std::size_t field_values_rows(const FieldValues &v) { return v.sizes.size(); }
std::size_t field_values_row_size(const FieldValues &v,std::size_t i) { return v.sizes.at(i); }
rust::Vec<std::uint8_t> field_values_bytes(const FieldValues &v) { rust::Vec<std::uint8_t> out; for(auto b:v.bytes) out.push_back(b); return out; }

} }
