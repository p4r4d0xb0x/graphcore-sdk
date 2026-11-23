#include "core_types.h"
#include <map>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <vector>
namespace poplar_shim { namespace core_types {
std::uint32_t vertex_ref_get_id(const poplar::VertexRef &vertex) { return vertex.getId(); }
std::unique_ptr<poplar::FieldRef> vertex_ref_field(const poplar::VertexRef &vertex, rust::Str field) {
  return std::make_unique<poplar::FieldRef>(vertex[poplar::StringRef(field.data(), field.size())]);
}
std::unique_ptr<poplar::FieldRef> field_ref_index(const poplar::FieldRef &field, std::size_t index) {
  return std::make_unique<poplar::FieldRef>(field[index]);
}
bool field_ref_is_indexed(const poplar::FieldRef &field) { return field.isIndexed(); }
std::size_t field_ref_get_index(const poplar::FieldRef &field) { return field.getIndex(); }
std::unique_ptr<poplar::ComputeSet> compute_set_new(std::uint32_t id) { return std::make_unique<poplar::ComputeSet>(id); }
std::uint32_t compute_set_get_id(const poplar::ComputeSet &set) { return set.getId(); }
bool compute_set_eq(const poplar::ComputeSet &lhs, const poplar::ComputeSet &rhs) { return lhs == rhs; }
bool function_eq(const poplar::Function &lhs, const poplar::Function &rhs) { return lhs == rhs; }
bool function_buffer_eq(const poplar::FunctionBuffer &lhs, const poplar::FunctionBuffer &rhs) { return lhs == rhs; }
std::unique_ptr<poplar::program::Program> program_new() { return std::make_unique<poplar::program::Program>(); }
std::unique_ptr<poplar::program::Program> program_clone(const poplar::program::Program &program) { return std::make_unique<poplar::program::Program>(program); }
bool program_equal(const poplar::program::Program &lhs, const poplar::program::Program &rhs) { return lhs == rhs; }
void program_assign_copy(poplar::program::Program &lhs, const poplar::program::Program &rhs) { lhs = rhs; }
void program_assign_move(poplar::program::Program &lhs, poplar::program::Program &rhs) { lhs = std::move(rhs); }
std::unique_ptr<poplar::program::Program> program_execute_new(const poplar::ComputeSet &set, rust::Str debug_id) { return std::make_unique<poplar::program::Execute>(set, poplar::DebugContext(std::string(debug_id))); }
std::unique_ptr<poplar::program::Program> program_copy_tensor_new(const poplar::Tensor &src, const poplar::Tensor &dst, bool dont_outline, rust::Str debug_id) { return std::make_unique<poplar::program::Copy>(src,dst,dont_outline,poplar::DebugContext(std::string(debug_id))); }
std::unique_ptr<poplar::program::Program> program_copy_stream_to_tensor_new(const poplar::DataStream &stream, const poplar::Tensor &dst, bool optimise_memory, rust::Str debug_id) { return std::make_unique<poplar::program::Copy>(stream,dst,optimise_memory,poplar::DebugContext(std::string(debug_id))); }
std::unique_ptr<poplar::program::Program> program_copy_tensor_to_stream_new(const poplar::Tensor &src, const poplar::DataStream &stream, bool optimise_memory, rust::Str debug_id) { return std::make_unique<poplar::program::Copy>(src,stream,optimise_memory,poplar::DebugContext(std::string(debug_id))); }
std::unique_ptr<poplar::program::Program> program_copy_remote_to_tensor_new(const poplar::RemoteBuffer &buffer, const poplar::Tensor &dst, rust::Str debug_id) {
  return std::make_unique<poplar::program::Copy>(buffer,dst,poplar::DebugContext(std::string(debug_id)));
}
std::unique_ptr<poplar::program::Program> program_copy_remote_range_to_tensor_new(const poplar::RemoteBuffer &buffer, const poplar::Tensor &dst, const poplar::Tensor &offset, rust::Str debug_id) {
  return std::make_unique<poplar::program::Copy>(buffer,dst,offset,poplar::DebugContext(std::string(debug_id)));
}
std::unique_ptr<poplar::program::Program> program_copy_tensor_to_remote_new(const poplar::Tensor &src, const poplar::RemoteBuffer &buffer, rust::Str debug_id) {
  return std::make_unique<poplar::program::Copy>(src,buffer,poplar::DebugContext(std::string(debug_id)));
}
std::unique_ptr<poplar::program::Program> program_copy_tensor_range_to_remote_new(const poplar::Tensor &src, const poplar::RemoteBuffer &buffer, const poplar::Tensor &offset, rust::Str debug_id) {
  return std::make_unique<poplar::program::Copy>(src,buffer,offset,poplar::DebugContext(std::string(debug_id)));
}
std::unique_ptr<poplar::program::Program> program_copy_function_buffer_new(const poplar::FunctionBuffer &buffer, const poplar::Function &function, rust::Str debug_id) { return std::make_unique<poplar::program::Copy>(buffer,function,poplar::DebugContext(std::string(debug_id))); }
std::unique_ptr<poplar::program::Program> program_cross_replica_copy_new(const poplar::Tensor &src, const poplar::Tensor &dst, rust::Slice<const std::uint32_t> from, rust::Slice<const std::uint32_t> to, rust::Str debug_id) {
  if (from.size() != to.size()) throw std::invalid_argument("replica map key/value lengths differ");
  std::map<unsigned,unsigned> replica_map;
  for (std::size_t i=0;i<from.size();++i) if (!replica_map.emplace(from[i],to[i]).second) throw std::invalid_argument("duplicate source replica in map");
  return std::make_unique<poplar::program::CrossReplicaCopy>(src,dst,std::move(replica_map),poplar::DebugContext(std::string(debug_id)));
}
std::unique_ptr<poplar::program::Program> program_assume_equal_new(const poplar::Tensor &tensor, rust::Str debug_id) { return std::make_unique<poplar::program::AssumeEqualAcrossReplicas>(tensor,poplar::DebugContext(std::string(debug_id))); }
std::unique_ptr<poplar::program::Program> program_block_new(const poplar::program::Program &body, rust::Str debug_id) { return std::make_unique<poplar::program::Block>(body,poplar::DebugContext(std::string(debug_id))); }
std::unique_ptr<poplar::program::Program> program_abort_new(rust::Str debug_id) { return std::make_unique<poplar::program::Abort>(poplar::DebugContext(std::string(debug_id))); }
std::unique_ptr<poplar::program::Program> program_abort_message_new(rust::Str message, rust::Str debug_id) { return std::make_unique<poplar::program::Abort>(std::string(message),poplar::DebugContext(std::string(debug_id))); }
std::unique_ptr<poplar::program::Program> program_abort_on_condition_new(const poplar::Tensor &predicate, rust::Str debug_id) { return std::make_unique<poplar::program::AbortOnCondition>(predicate,poplar::DebugContext(std::string(debug_id))); }
std::unique_ptr<poplar::program::Program> program_abort_on_condition_message_new(const poplar::Tensor &predicate, rust::Str message, rust::Str debug_id) { return std::make_unique<poplar::program::AbortOnCondition>(predicate,std::string(message),poplar::DebugContext(std::string(debug_id))); }
std::unique_ptr<poplar::program::Program> program_error_new(rust::Str message, const poplar::Tensor &debug_tensor, rust::Str debug_id) { return std::make_unique<poplar::program::ErrorProgram>(poplar::StringRef(message.data(),message.size()),debug_tensor,poplar::DebugContext(std::string(debug_id))); }
std::unique_ptr<poplar::PrintTensorFmt> print_tensor_fmt_new(std::uint32_t summary, std::uint32_t edge, std::uint32_t width, std::uint32_t digits, std::uint32_t float_format, std::uint8_t separator, std::uint8_t open, std::uint8_t close) { return std::make_unique<poplar::PrintTensorFmt>(summary,edge,width,digits,static_cast<poplar::PrintTensorFmt::FloatFormat>(float_format),static_cast<char>(separator),static_cast<char>(open),static_cast<char>(close)); }
std::unique_ptr<poplar::PrintTensorFmt> print_tensor_fmt_disable_new() { return std::make_unique<poplar::PrintTensorFmt>(poplar::PrintTensorFmt::disableFormatting()); }
std::unique_ptr<poplar::program::Program> program_print_tensor_new(const poplar::Tensor &tensor, rust::Str debug_id) { return std::make_unique<poplar::program::PrintTensor>(tensor,poplar::DebugContext(std::string(debug_id))); }
std::unique_ptr<poplar::program::Program> program_print_tensor_title_new(rust::Str title, const poplar::Tensor &tensor, rust::Str debug_id) { return std::make_unique<poplar::program::PrintTensor>(poplar::StringRef(title.data(),title.size()),tensor,poplar::DebugContext(std::string(debug_id))); }
std::unique_ptr<poplar::program::Program> program_print_tensor_fmt_new(const poplar::Tensor &tensor, const poplar::PrintTensorFmt &fmt, rust::Str debug_id) { return std::make_unique<poplar::program::PrintTensor>(tensor,fmt,poplar::DebugContext(std::string(debug_id))); }
std::unique_ptr<poplar::program::Program> program_print_tensor_title_fmt_new(rust::Str title, const poplar::Tensor &tensor, const poplar::PrintTensorFmt &fmt, rust::Str debug_id) { return std::make_unique<poplar::program::PrintTensor>(poplar::StringRef(title.data(),title.size()),tensor,fmt,poplar::DebugContext(std::string(debug_id))); }
rust::String program_dump(const poplar::Graph &graph, const poplar::program::Program &program) { std::ostringstream output; poplar::program::dumpProgram(graph,program,output); return rust::String(output.str()); }
std::unique_ptr<poplar::program::Sequence> sequence_new_with_debug(rust::Str debug_id) {
  return std::make_unique<poplar::program::Sequence>(poplar::DebugContext(std::string(debug_id)));
}
SwitchBuilder::SwitchBuilder(const poplar::Tensor &c, std::string d) : control(c), debug_id(std::move(d)) {}
std::unique_ptr<SwitchBuilder> switch_builder_new(const poplar::Tensor &control, rust::Str debug_id) {
  return std::make_unique<SwitchBuilder>(control,std::string(debug_id.data(),debug_id.size()));
}
std::unique_ptr<SwitchBuilder> switch_builder_with_default_new(const poplar::Tensor &control, const poplar::program::Program &body, rust::Str debug_id) {
  auto builder=std::make_unique<SwitchBuilder>(control,std::string(debug_id.data(),debug_id.size())); builder->default_body=std::make_unique<poplar::program::Program>(body); return builder;
}
std::unique_ptr<SwitchBuilder> switch_builder_with_bounds_check_new(const poplar::Tensor &control, rust::Str debug_id) {
  auto builder=std::make_unique<SwitchBuilder>(control,std::string(debug_id.data(),debug_id.size())); builder->bounds_check=true; return builder;
}
std::unique_ptr<SwitchBuilder> switch_builder_unreachable_new(const poplar::Tensor &control, rust::Str debug_id) {
  auto builder=std::make_unique<SwitchBuilder>(control,std::string(debug_id.data(),debug_id.size())); builder->unreachable=true; return builder;
}
void switch_builder_add(SwitchBuilder &builder, std::int32_t value, const poplar::program::Program &body) {
  builder.cases.emplace_back(value,body);
}
std::unique_ptr<poplar::program::Program> switch_builder_finish(std::unique_ptr<SwitchBuilder> builder) {
  if (builder->unreachable) return std::make_unique<poplar::program::Switch>(poplar::program::Switch::switchWithUnreachableDefault(builder->control,poplar::DebugContext(builder->debug_id)));
  if (builder->bounds_check) return std::make_unique<poplar::program::Switch>(poplar::program::Switch::switchWithBoundsChecking(builder->control,builder->cases,poplar::DebugContext(builder->debug_id)));
  if (builder->default_body) return std::make_unique<poplar::program::Switch>(builder->control,builder->cases,*builder->default_body,poplar::DebugContext(builder->debug_id));
  return std::make_unique<poplar::program::Switch>(builder->control,builder->cases,poplar::DebugContext(builder->debug_id));
}
HostCallBuilder::HostCallBuilder(const poplar::HostFunction &f, std::string d) : function(f), debug_id(std::move(d)) {}
std::unique_ptr<HostCallBuilder> host_call_builder_new(const poplar::HostFunction &function, rust::Str debug_id) { return std::make_unique<HostCallBuilder>(function,std::string(debug_id.data(),debug_id.size())); }
void host_call_builder_add_input(HostCallBuilder &builder, const poplar::Tensor &tensor) { builder.inputs.push_back(tensor); }
void host_call_builder_add_output(HostCallBuilder &builder, const poplar::Tensor &tensor) { builder.outputs.push_back(tensor); }
std::unique_ptr<poplar::program::Program> host_call_builder_finish(std::unique_ptr<HostCallBuilder> builder) {
  return std::make_unique<poplar::program::Call>(builder->function,
      poplar::ArrayRef<poplar::Tensor>(builder->inputs.data(),builder->inputs.size()),
      poplar::ArrayRef<poplar::Tensor>(builder->outputs.data(),builder->outputs.size()),
      poplar::DebugContext(builder->debug_id));
}
bool program_is_empty(const poplar::program::Program &program) { return program.isEmpty(); }
void sequence_add_program(poplar::program::Sequence &sequence, const poplar::program::Program &program) { sequence.add(program); }
std::unique_ptr<poplar::program::Program> program_copy_new(const poplar::Tensor &src, const poplar::Tensor &dst, rust::Str debug_id) {
  return std::make_unique<poplar::program::Copy>(src, dst, true, poplar::DebugContext(std::string(debug_id)));
}
std::unique_ptr<poplar::program::Program> program_write_undef_new(const poplar::Tensor &tensor, rust::Str debug_id) {
  return std::make_unique<poplar::program::WriteUndef>(tensor, poplar::DebugContext(std::string(debug_id)));
}
std::unique_ptr<poplar::program::Program> program_sync_new(std::uint32_t sync_type, rust::Str debug_id) {
  return std::make_unique<poplar::program::Sync>(static_cast<poplar::SyncType>(sync_type), poplar::DebugContext(std::string(debug_id)));
}
std::unique_ptr<poplar::program::Program> program_repeat_new(std::uint32_t count, const poplar::program::Program &body, rust::Str debug_id) {
  return std::make_unique<poplar::program::Repeat>(count, body, poplar::DebugContext(std::string(debug_id)));
}
std::unique_ptr<poplar::program::Program> program_repeat_while_true_new(const poplar::program::Program &cond, const poplar::Tensor &predicate, const poplar::program::Program &body, rust::Str debug_id) {
  return std::make_unique<poplar::program::RepeatWhileTrue>(cond, predicate, body, poplar::DebugContext(std::string(debug_id)));
}
std::unique_ptr<poplar::program::Program> program_repeat_while_false_new(const poplar::program::Program &cond, const poplar::Tensor &predicate, const poplar::program::Program &body, rust::Str debug_id) {
  return std::make_unique<poplar::program::RepeatWhileFalse>(cond, predicate, body, poplar::DebugContext(std::string(debug_id)));
}
std::unique_ptr<poplar::program::Program> program_loop_new(const poplar::program::Program &body, rust::Str debug_id) {
  return std::make_unique<poplar::program::Loop>(body, poplar::DebugContext(std::string(debug_id)));
}
std::unique_ptr<poplar::program::Program> program_if_new(const poplar::Tensor &predicate, const poplar::program::Program &true_body, const poplar::program::Program &false_body, rust::Str debug_id) {
  return std::make_unique<poplar::program::If>(predicate, true_body, false_body, poplar::DebugContext(std::string(debug_id)));
}
std::unique_ptr<poplar::program::Program> program_call_function_new(const poplar::Function &function, rust::Str debug_id) {
  return std::make_unique<poplar::program::Call>(function, poplar::DebugContext(std::string(debug_id)));
}
std::unique_ptr<poplar::Function> program_function_new(std::uint32_t function_id) {
  return std::make_unique<poplar::Function>(function_id);
}
std::uint32_t function_id(const poplar::Function &function) { return function.getId(); }
std::unique_ptr<poplar::FunctionBuffer> function_buffer_new(std::uint32_t function_buffer_id) {
  return std::make_unique<poplar::FunctionBuffer>(function_buffer_id);
}
std::uint32_t function_buffer_id(const poplar::FunctionBuffer &function_buffer) { return function_buffer.getId(); }
std::unique_ptr<poplar::HostFunction> host_function_new(std::uint32_t function_id) {
  return std::make_unique<poplar::HostFunction>(function_id);
}
std::uint32_t host_function_id(const poplar::HostFunction &host_function) { return host_function.getId(); }
} }
#include "poplar-sys/src/bridge/core_types.rs.h"
#include <limits>

namespace poplar_shim { namespace core_types {
namespace {
poplar::Type type_for_kind(std::uint32_t kind) {
  switch (kind) {
  case 0: return poplar::BOOL;
  case 1: return poplar::CHAR;
  case 2: return poplar::UNSIGNED_CHAR;
  case 3: return poplar::SIGNED_CHAR;
  case 4: return poplar::UNSIGNED_SHORT;
  case 5: return poplar::SHORT;
  case 6: return poplar::UNSIGNED_INT;
  case 7: return poplar::INT;
  case 8: return poplar::UNSIGNED_LONG;
  case 9: return poplar::LONG;
  case 10: return poplar::UNSIGNED_LONGLONG;
  case 11: return poplar::LONGLONG;
  case 12: return poplar::QUARTER;
  case 13: return poplar::QUARTER_METADATA;
  case 14: return poplar::HALF;
  case 15: return poplar::FLOAT;
  default: throw std::invalid_argument("unknown Poplar type kind");
  }
}
template <typename T> TypeTraitsInfo traits_for() {
  const auto t = poplar::TypeTraits::make<T>();
  TypeTraitsInfo out;
  out.size = t.size;
  out.align = t.align;
  out.is_integral = t.isIntegral;
  out.is_float = t.isFloat;
  out.is_signed = t.isSigned;
  out.is_simple = poplar::TypeTraits::isSimpleType<T>();
  out.requires_metadata = poplar::TypeTraits::requiresMetadata<T>();
  return out;
}
TypeTraitsInfo traits_for_kind(std::uint32_t kind) {
  switch (kind) {
  case 0: return traits_for<bool>();
  case 1: return traits_for<char>();
  case 2: return traits_for<unsigned char>();
  case 3: return traits_for<signed char>();
  case 4: return traits_for<unsigned short>();
  case 5: return traits_for<short>();
  case 6: return traits_for<unsigned int>();
  case 7: return traits_for<int>();
  case 8: return traits_for<unsigned long>();
  case 9: return traits_for<long>();
  case 10: return traits_for<unsigned long long>();
  case 11: return traits_for<long long>();
  case 12: return traits_for<poplar::Quarter>();
  case 13: return traits_for<poplar::QuarterMetadata>();
  case 14: return traits_for<poplar::IeeeHalf>();
  case 15: return traits_for<float>();
  default: throw std::invalid_argument("unknown Poplar type kind");
  }
}
std::size_t type_width(const poplar::Type &type) {
  for (std::uint32_t kind = 0; kind != 16; ++kind)
    if (type == type_for_kind(kind)) return traits_for_kind(kind).size;
  throw std::invalid_argument("unsupported Poplar Type value");
}
void check_size(const poplar::Type &type, std::size_t bytes, std::size_t count) {
  const auto width = type_width(type);
  if (count && width > std::numeric_limits<std::size_t>::max() / count)
    throw std::invalid_argument("Poplar conversion size overflows usize");
  if (bytes != width * count)
    throw std::invalid_argument("Poplar conversion buffer length does not match type and element count");
}
poplar::QuarterMetadata::Format quarter_format(std::uint32_t format) {
  switch (format) {
  case 0: return poplar::QuarterMetadata::Format::F143;
  case 1: return poplar::QuarterMetadata::Format::F152;
  default: throw std::invalid_argument("unknown QuarterMetadata format");
  }
}
poplar::CostMetric cost_metric(std::uint32_t metric) {
  switch (metric) {
  case 0: return poplar::CostMetric::FORMAT_DENSITY;
  case 1: return poplar::CostMetric::MEAN_SQUARE_ERROR;
  default: throw std::invalid_argument("unknown TypeConversion cost metric");
  }
}
std::vector<poplar::Half> half_values(rust::Slice<const std::uint16_t> values) {
  std::vector<poplar::Half> out(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) out[i].data = values[i];
  return out;
}
std::unique_ptr<poplar::QuarterMetadata> metadata_ptr(poplar::QuarterMetadata value) {
  return std::make_unique<poplar::QuarterMetadata>(value);
}
} // namespace

std::unique_ptr<poplar::Type> type_from_kind(std::uint32_t kind) {
  return std::make_unique<poplar::Type>(type_for_kind(kind));
}
std::unique_ptr<poplar::Type> type_clone(const poplar::Type &value) { return std::make_unique<poplar::Type>(value); }
rust::String type_to_string(const poplar::Type &value) { auto s=value.toString(); return rust::String(s.data(),s.size()); }
rust::String type_stream_string(const poplar::Type &value) { std::ostringstream out; out << value; return rust::String(out.str()); }
bool type_equal(const poplar::Type &lhs, const poplar::Type &rhs) { return lhs == rhs; }
bool type_not_equal(const poplar::Type &lhs, const poplar::Type &rhs) { return lhs != rhs; }
bool type_less(const poplar::Type &lhs, const poplar::Type &rhs) { return lhs < rhs; }
std::size_t type_hash(const poplar::Type &value) { return value.hash(); }
bool type_is_floating_point(const poplar::Type &value) { return value.isFloatingPoint(); }
bool type_requires_metadata(const poplar::Type &value) { return value.requiresMetadata(); }
std::size_t type_byte_width(const poplar::Type &value) { return type_width(value); }
TypeTraitsInfo type_traits_for_kind(std::uint32_t kind) { return traits_for_kind(kind); }
bool half_equal_bits(std::uint16_t lhs, std::uint16_t rhs) { return poplar::Half{lhs} == poplar::Half{rhs}; }
bool half_not_equal_bits(std::uint16_t lhs, std::uint16_t rhs) { return poplar::Half{lhs} != poplar::Half{rhs}; }
void convert_from_device_half(const poplar::Type &type, rust::Slice<const std::uint8_t> src, rust::Slice<std::uint16_t> dst) {
  check_size(type, src.size(), dst.size()); if (dst.empty()) return;
  std::vector<poplar::Half> out(dst.size());
  poplar::convertFromDeviceType(type, src.data(), gccs::ArrayRef<poplar::Half>(out.data(), out.size()));
  for (std::size_t i=0;i<dst.size();++i) dst[i]=out[i].data;
}
void convert_from_device_half_metadata(const poplar::Type &type, const poplar::QuarterMetadata &metadata, rust::Slice<const std::uint8_t> src, rust::Slice<std::uint16_t> dst) {
  check_size(type, src.size(), dst.size()); if (dst.empty()) return;
  std::vector<poplar::Half> out(dst.size());
  poplar::convertFromDeviceType(type, metadata, src.data(), gccs::ArrayRef<poplar::Half>(out.data(), out.size()));
  for (std::size_t i=0;i<dst.size();++i) dst[i]=out[i].data;
}
void convert_from_device_float(const poplar::Type &type, rust::Slice<const std::uint8_t> src, rust::Slice<float> dst) {
  check_size(type, src.size(), dst.size()); if (dst.empty()) return;
  poplar::convertFromDeviceType(type, src.data(), gccs::ArrayRef<float>(dst.data(), dst.size()));
}
void convert_from_device_float_metadata(const poplar::Type &type, const poplar::QuarterMetadata &metadata, rust::Slice<const std::uint8_t> src, rust::Slice<float> dst) {
  check_size(type, src.size(), dst.size()); if (dst.empty()) return;
  poplar::convertFromDeviceType(type, metadata, src.data(), gccs::ArrayRef<float>(dst.data(), dst.size()));
}
void convert_to_device_half(const poplar::Type &type, rust::Slice<const std::uint16_t> src, rust::Slice<std::uint8_t> dst) {
  check_size(type, dst.size(), src.size()); if (src.empty()) return;
  auto values=half_values(src);
  poplar::convertToDeviceType(type, gccs::ArrayRef<const poplar::Half>(values.data(),values.size()), dst.data());
}
bool convert_to_device_half_metadata(const poplar::Type &type, const poplar::QuarterMetadata &metadata, rust::Slice<const std::uint16_t> src, rust::Slice<std::uint8_t> dst, bool nan_on_overflow) {
  check_size(type, dst.size(), src.size()); if (src.empty()) return false;
  auto values=half_values(src);
  return poplar::convertToDeviceType(type, metadata, gccs::ArrayRef<const poplar::Half>(values.data(),values.size()), dst.data(), nan_on_overflow);
}
void convert_to_device_float(const poplar::Type &type, rust::Slice<const float> src, rust::Slice<std::uint8_t> dst) {
  check_size(type, dst.size(), src.size()); if (src.empty()) return;
  poplar::convertToDeviceType(type, gccs::ArrayRef<const float>(src.data(),src.size()), dst.data());
}
bool convert_to_device_float_metadata(const poplar::Type &type, const poplar::QuarterMetadata &metadata, rust::Slice<const float> src, rust::Slice<std::uint8_t> dst, bool nan_on_overflow) {
  check_size(type, dst.size(), src.size()); if (src.empty()) return false;
  return poplar::convertToDeviceType(type, metadata, gccs::ArrayRef<const float>(src.data(),src.size()), dst.data(), nan_on_overflow);
}
void convert_to_device_double(const poplar::Type &type, rust::Slice<const double> src, rust::Slice<std::uint8_t> dst) {
  check_size(type, dst.size(), src.size()); if (src.empty()) return;
  poplar::convertToDeviceType(type, gccs::ArrayRef<const double>(src.data(),src.size()), dst.data());
}
bool convert_to_device_double_metadata(const poplar::Type &type, const poplar::QuarterMetadata &metadata, rust::Slice<const double> src, rust::Slice<std::uint8_t> dst, bool nan_on_overflow) {
  check_size(type, dst.size(), src.size()); if (src.empty()) return false;
  return poplar::convertToDeviceType(type, metadata, gccs::ArrayRef<const double>(src.data(),src.size()), dst.data(), nan_on_overflow);
}
std::unique_ptr<poplar::QuarterMetadata> calculate_metadata_half(const poplar::Type &type, rust::Slice<const std::uint16_t> src, std::uint32_t metric) {
  auto values=half_values(src); return metadata_ptr(poplar::calculateMetadataForConversion(type,gccs::ArrayRef<const poplar::Half>(values.data(),values.size()),cost_metric(metric)));
}
std::unique_ptr<poplar::QuarterMetadata> calculate_metadata_float(const poplar::Type &type, rust::Slice<const float> src, std::uint32_t metric) {
  return metadata_ptr(poplar::calculateMetadataForConversion(type,gccs::ArrayRef<const float>(src.data(),src.size()),cost_metric(metric)));
}
std::unique_ptr<poplar::QuarterMetadata> calculate_metadata_double(const poplar::Type &type, rust::Slice<const double> src, std::uint32_t metric) {
  return metadata_ptr(poplar::calculateMetadataForConversion(type,gccs::ArrayRef<const double>(src.data(),src.size()),cost_metric(metric)));
}
std::unique_ptr<poplar::QuarterMetadata> calculate_metadata_half_format(const poplar::Type &type, rust::Slice<const std::uint16_t> src, std::uint32_t format, std::uint32_t metric) {
  auto values=half_values(src); return metadata_ptr(poplar::calculateMetadataForConversion(type,gccs::ArrayRef<const poplar::Half>(values.data(),values.size()),quarter_format(format),cost_metric(metric)));
}
std::unique_ptr<poplar::QuarterMetadata> calculate_metadata_float_format(const poplar::Type &type, rust::Slice<const float> src, std::uint32_t format, std::uint32_t metric) {
  return metadata_ptr(poplar::calculateMetadataForConversion(type,gccs::ArrayRef<const float>(src.data(),src.size()),quarter_format(format),cost_metric(metric)));
}
std::unique_ptr<poplar::QuarterMetadata> calculate_metadata_double_format(const poplar::Type &type, rust::Slice<const double> src, std::uint32_t format, std::uint32_t metric) {
  return metadata_ptr(poplar::calculateMetadataForConversion(type,gccs::ArrayRef<const double>(src.data(),src.size()),quarter_format(format),cost_metric(metric)));
}
} } // namespace poplar_shim::core_types

namespace poplar_shim { namespace core_types {
namespace {
rust::String rust_string(const std::string &value) { return rust::String(value.data(), value.size()); }
}
std::uint32_t codelet_file_type_from_path(rust::Str path) {
  const std::string value(path.data(), path.size());
  return static_cast<std::uint32_t>(poplar::getCodeletFileType(value.c_str()));
}
rust::String codelet_file_type_extension(std::uint32_t kind) {
  return rust_string(poplar::getExtensionFromFileType(static_cast<poplar::CodeletFileType>(kind)));
}
rust::String codelet_file_type_language(std::uint32_t kind) {
  return rust_string(poplar::getLanguageOption(static_cast<poplar::CodeletFileType>(kind)));
}
rust::String sync_type_to_string(std::uint32_t kind) {
  std::ostringstream out;
  out << static_cast<poplar::SyncType>(kind);
  return rust_string(out.str());
}
rust::String target_type_to_string(std::uint32_t kind) {
  return rust_string(poplar::toString(static_cast<poplar::TargetType>(kind)));
}
rust::String tensor_clone_method_to_string(std::uint32_t kind) {
  const auto value=static_cast<poplar::TensorCloneMethod>(kind);
  return rust_string(poplar::toString(value));
}
rust::String tensor_clone_duplication_method_to_string(std::uint32_t kind) {
  const auto value=static_cast<poplar::TensorCloneDuplicationMethod>(kind);
  return rust_string(poplar::toString(value));
}
rust::String variable_mapping_method_to_string(std::uint32_t kind) {
  const auto value=static_cast<poplar::VariableMappingMethod>(kind);
  return rust_string(poplar::toString(value));
}
rust::String vector_layout_to_string(std::uint32_t kind) {
  return rust_string(poplar::layout::to_string(static_cast<poplar::layout::Vector>(kind)));
}
rust::String vector_layout_stream_string(std::uint32_t kind) {
  std::ostringstream out;
  out << static_cast<poplar::layout::Vector>(kind);
  return rust_string(out.str());
}
rust::String vector_list_layout_to_string(std::uint32_t kind) {
  return rust_string(poplar::layout::to_string(static_cast<poplar::layout::VectorList>(kind)));
}
rust::String vector_list_layout_stream_string(std::uint32_t kind) {
  std::ostringstream out;
  out << static_cast<poplar::layout::VectorList>(kind);
  return rust_string(out.str());
}
rust::String ipu_link_configuration_stream_string(std::uint32_t kind) {
  std::ostringstream out;
  out << static_cast<poplar::IpuLinkConfiguration>(kind);
  return rust_string(out.str());
}
rust::String ipu_link_topology_stream_string(std::uint32_t kind) {
  std::ostringstream out;
  out << static_cast<poplar::IpuLinkTopology>(kind);
  return rust_string(out.str());
}
std::unique_ptr<poplar::replication_factor> replication_factor_new(std::uint32_t value) {
  return std::make_unique<poplar::replication_factor>(value);
}
std::uint32_t replication_factor_value(const poplar::replication_factor &value) { return value.value; }
void replication_factor_increment(poplar::replication_factor &value) { ++value; }
bool replication_factor_eq(const poplar::replication_factor &lhs, const poplar::replication_factor &rhs) { return lhs == rhs; }
bool replication_factor_ne(const poplar::replication_factor &lhs, const poplar::replication_factor &rhs) { return lhs != rhs; }
bool replication_factor_lt(const poplar::replication_factor &lhs, const poplar::replication_factor &rhs) { return lhs < rhs; }
std::unique_ptr<poplar::GlobalExchangeFlow> global_flow_new(std::uint32_t src, std::uint32_t dst) {
  return std::make_unique<poplar::GlobalExchangeFlow>(src,dst);
}
std::uint32_t global_flow_src(const poplar::GlobalExchangeFlow &flow) { return flow.src; }
std::uint32_t global_flow_dst(const poplar::GlobalExchangeFlow &flow) { return flow.dst; }
bool global_flow_eq(const poplar::GlobalExchangeFlow &lhs, const poplar::GlobalExchangeFlow &rhs) { return lhs == rhs; }
bool global_flow_lt(const poplar::GlobalExchangeFlow &lhs, const poplar::GlobalExchangeFlow &rhs) { return lhs < rhs; }
std::size_t global_flow_hash(const poplar::GlobalExchangeFlow &flow) { return std::hash<poplar::GlobalExchangeFlow>{}(flow); }
std::unique_ptr<poplar::GlobalExchangeConstraint> global_constraint_new(double bandwidth, rust::Slice<const std::uint32_t> srcs, rust::Slice<const std::uint32_t> dsts) {
  if (!std::isfinite(bandwidth) || bandwidth < 0.0) throw std::invalid_argument("bandwidth must be finite and non-negative");
  if (srcs.size() != dsts.size()) throw std::invalid_argument("flow source/destination lengths differ");
  std::vector<poplar::GlobalExchangeFlow> flows;
  flows.reserve(srcs.size());
  for (std::size_t i=0;i<srcs.size();++i) flows.emplace_back(srcs[i],dsts[i]);
  return std::make_unique<poplar::GlobalExchangeConstraint>(bandwidth,poplar::ArrayRef<poplar::GlobalExchangeFlow>(flows.data(),flows.size()));
}
double global_constraint_bandwidth(const poplar::GlobalExchangeConstraint &value) { return value.bandwidth; }
std::size_t global_constraint_flow_count(const poplar::GlobalExchangeConstraint &value) { return value.flows.size(); }
std::unique_ptr<poplar::GlobalExchangeFlow> global_constraint_flow_at(const poplar::GlobalExchangeConstraint &value, std::size_t index) {
  if (index >= value.flows.size()) throw std::out_of_range("global exchange flow index out of range");
  return std::make_unique<poplar::GlobalExchangeFlow>(value.flows[index]);
}
bool global_constraint_eq(const poplar::GlobalExchangeConstraint &lhs, const poplar::GlobalExchangeConstraint &rhs) { return lhs == rhs; }
bool global_constraint_lt(const poplar::GlobalExchangeConstraint &lhs, const poplar::GlobalExchangeConstraint &rhs) { return lhs < rhs; }
std::size_t global_constraint_hash(const poplar::GlobalExchangeConstraint &value) { return std::hash<poplar::GlobalExchangeConstraint>{}(value); }
} } // namespace poplar_shim::core_types
