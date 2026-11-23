// pva/TraceReport.hpp (SDK 3.3.0) declares `const uint64_t` return types; silence that SDK-header warning.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wignored-qualifiers"
#include <pva/pva.hpp>
#pragma GCC diagnostic pop
#include <iostream>
#include "poplar-sys/src/bridge/core_runtime.rs.h"
#include <poplar/StreamCallback.hpp>
#include <stdexcept>
#include <cstdint>
#include "core_runtime.h"
#include <poplar/OptionFlags.hpp>
#include <poplar/DataStream.hpp>
#include <poplar/Engine.hpp>
#include <poplar/Executable.hpp>
#include <poplar/Device.hpp>
#include <sstream>
#include <sstream>
namespace poplar_shim { namespace core_runtime {
std::size_t option_flags_size(const poplar::OptionFlags &flags) { return flags.size(); }
rust::String option_flags_at(const poplar::OptionFlags &flags, rust::Str key) { auto v=flags.at(poplar::StringRef(key.data(),key.size())); return rust::String(v.data(),v.size()); }
void option_flags_clear(poplar::OptionFlags &flags) { flags.clear(); }
rust::Vec<rust::String> option_flags_entries(const poplar::OptionFlags &flags) { rust::Vec<rust::String> out; for(auto i=flags.begin();i!=flags.end();++i){out.push_back(rust::String(i->first));out.push_back(rust::String(i->second));} return out; }
rust::String option_flags_json(const poplar::OptionFlags &flags) { std::ostringstream s; s<<flags; return rust::String(s.str()); }
void option_flags_read_json(poplar::OptionFlags &flags, rust::Str json) { poplar::readJSON(poplar::StringRef(json.data(),json.size()),flags); }
rust::String data_stream_handle(const poplar::DataStream &s) { return rust::String(s.handle()); }
std::size_t data_stream_num_elements(const poplar::DataStream &s) { return s.numElements(); }
std::uint32_t data_stream_replication_factor(const poplar::DataStream &s) { return s.replicationFactor(); }
std::uint32_t data_stream_type(const poplar::DataStream &s) { return static_cast<std::uint32_t>(s.type()); }
std::uint32_t data_stream_replicated_mode(const poplar::DataStream &s) { return static_cast<std::uint32_t>(s.replicatedMode()); }
void engine_run_named(poplar::Engine &e, std::uint32_t p, rust::Str n) { e.run(p, std::string(n.data(), n.size())); }
void engine_prepare(poplar::Engine &e, const poplar::Device &d) { e.prepare(d); }
rust::Vec<rust::String> engine_list_streams(const poplar::Engine &e) { rust::Vec<rust::String> out; for (const auto &s : e.listStreams()) out.push_back(rust::String(s)); return out; }
std::unique_ptr<poplar::OptionFlags> engine_options(const poplar::Engine &e) { return std::make_unique<poplar::OptionFlags>(e.getEngineOptions()); }
rust::String engine_print_profile_summary(poplar::Engine &e, const poplar::OptionFlags &f) { std::ostringstream out; e.printProfileSummary(out, f); return rust::String(out.str()); }
rust::Vec<uint8_t> engine_serialize(const poplar::Engine &e) { std::ostringstream out(std::ios::binary | std::ios::out); e.serializeExecutable(out); rust::Vec<uint8_t> v; for (unsigned char c : out.str()) v.push_back(c); return v; }
rust::Vec<uint8_t> executable_serialize(const poplar::Executable &e) { std::ostringstream out(std::ios::binary | std::ios::out); e.serialize(out); rust::Vec<uint8_t> v; for (unsigned char c : out.str()) v.push_back(c); return v; }
std::unique_ptr<poplar::Executable> executable_deserialize(rust::Slice<const uint8_t> bytes, bool check) { std::istringstream in(std::string(reinterpret_cast<const char *>(bytes.data()), bytes.size()), std::ios::binary | std::ios::in); return std::make_unique<poplar::Executable>(poplar::Executable::deserialize(in, check)); }
namespace {
class RustDeviceToHostCallback final : public poplar::StreamCallback {
public:
  RustDeviceToHostCallback(std::size_t state, std::size_t nbytes) : state_(state), nbytes_(nbytes) {}
  ~RustDeviceToHostCallback() override { poplar_shim::core_runtime::d2h_callback_drop(state_); }
  Result prefetch(void *) override { return Result::NotAvailable; }
  void fetch(void *p) override {
    if (!poplar_shim::core_runtime::d2h_callback_fill(state_, rust::Slice<std::uint8_t>(static_cast<std::uint8_t *>(p), nbytes_)))
      throw std::runtime_error("Rust device-to-host stream callback failed");
  }
private:
  std::size_t state_;
  std::size_t nbytes_;
};
}
void engine_connect_stream_d2h(poplar::Engine &engine, rust::Str handle, std::size_t nbytes, std::size_t state) {
  engine.connectStreamToCallback(std::string(handle.data(), handle.size()),
      poplar::StreamCallbackHandle(std::make_unique<RustDeviceToHostCallback>(state, nbytes)));
}
std::unique_ptr<poplar::DebugNameAndId> debug_name_and_id_new(rust::Str name, std::uint64_t id, rust::Str parent) {
  return std::make_unique<poplar::DebugNameAndId>(std::string(name.data(), name.size()), id, std::string(parent.data(), parent.size()));
}
rust::String debug_name_and_id_path(const poplar::DebugNameAndId &value) { return rust::String(value.getPathName()); }
std::unique_ptr<poplar::DebugContext> debug_context_new(rust::Str name) { return std::make_unique<poplar::DebugContext>(std::string(name.data(), name.size())); }
std::unique_ptr<poplar::DebugContext> debug_context_from_name_id(const poplar::DebugNameAndId &value, rust::Str name) {
  return std::make_unique<poplar::DebugContext>(value, std::string(name.data(), name.size()));
}
rust::String debug_context_path(const poplar::DebugContext &value) { return rust::String(value.getPathName()); }
poplar::ProfileValue *profile_value_new_number(double value) { return new poplar::ProfileValue(value); }
poplar::ProfileValue *profile_value_new_bool(bool value) { return new poplar::ProfileValue(value); }
poplar::ProfileValue *profile_value_new_string(rust::Str value) { return new poplar::ProfileValue(std::string(value.data(), value.size())); }
std::uint32_t profile_value_type(const poplar::ProfileValue &value) { return static_cast<std::uint32_t>(value.type()); }
rust::String profile_value_as_string(const poplar::ProfileValue &value) { return rust::String(value.asString()); }
bool profile_value_as_bool(const poplar::ProfileValue &value) { return value.asBool(); }
std::int64_t profile_value_as_int(const poplar::ProfileValue &value) { return value.asInt(); }
std::uint64_t profile_value_as_uint(const poplar::ProfileValue &value) { return value.asUint(); }
double profile_value_as_double(const poplar::ProfileValue &value) { return value.asDouble(); }
std::size_t profile_value_size(const poplar::ProfileValue &value) { return value.size(); }
poplar::ProfileValue *profile_value_index(const poplar::ProfileValue &value, std::size_t index) { return new poplar::ProfileValue(value[index]); }
poplar::ProfileValue *profile_value_key(const poplar::ProfileValue &value, rust::Str key) { return new poplar::ProfileValue(value[poplar::StringRef(key.data(), key.size())]); }
rust::String profile_value_json(const poplar::ProfileValue &value) { std::ostringstream out; poplar::serializeToJSON(out, value); return rust::String(out.str()); }
std::unique_ptr<poplar::Module> module_new() { return std::make_unique<poplar::Module>(); }
rust::Vec<std::uint8_t> module_serialize(const poplar::Module &value) { std::ostringstream out(std::ios::binary | std::ios::out); value.serialize(out); rust::Vec<std::uint8_t> bytes; for (unsigned char c : out.str()) bytes.push_back(c); return bytes; }
std::unique_ptr<poplar::Module> module_deserialize(rust::Slice<const std::uint8_t> bytes, bool check) { std::istringstream in(std::string(reinterpret_cast<const char *>(bytes.data()), bytes.size()), std::ios::binary | std::ios::in); return std::make_unique<poplar::Module>(poplar::Module::deserialize(in, check)); }
std::unique_ptr<poplar::Preallocations> preallocations_new_target(const poplar::Target &target) { return std::make_unique<poplar::Preallocations>(target); }
std::unique_ptr<poplar::Preallocations> preallocations_new_device(const poplar::Device &device) { return std::make_unique<poplar::Preallocations>(device); }
void preallocations_add(poplar::Preallocations &value, std::uint32_t tile, std::size_t address, std::size_t size) { value.addAllocation(tile, address, size); }
void preallocations_add_named(poplar::Preallocations &value, std::uint32_t tile, std::size_t address, std::size_t size, rust::Str name) { value.addAllocation(tile, address, size, poplar::StringRef(name.data(), name.size())); }
std::unique_ptr<poplar::EngineOptions> engine_options_new(const poplar::OptionFlags &flags, const poplar::Target &target, std::uint32_t replication_factor) { return std::make_unique<poplar::EngineOptions>(flags, target, replication_factor); }
std::size_t engine_options_hash(const poplar::EngineOptions &value) { return poplar::hash_value(value); }
std::unique_ptr<poplar::RuntimeOptions> runtime_options_new(const poplar::OptionFlags &flags) { return std::make_unique<poplar::RuntimeOptions>(flags); }
bool runtime_options_equal(const poplar::RuntimeOptions &a, const poplar::RuntimeOptions &b) { poplar::RuntimeOptions copy(a); return copy == b; }
std::unique_ptr<poplar::PrintTensorFmt> print_tensor_fmt_new(std::uint32_t t, std::uint32_t e, std::uint32_t w, std::uint32_t d, std::uint32_t f, std::uint8_t s, std::uint8_t o, std::uint8_t c) {
  return std::make_unique<poplar::PrintTensorFmt>(t, e, w, d, static_cast<poplar::PrintTensorFmt::FloatFormat>(f), static_cast<char>(s), static_cast<char>(o), static_cast<char>(c));
}
std::unique_ptr<poplar::PrintTensorFmt> print_tensor_fmt_disable() { return std::make_unique<poplar::PrintTensorFmt>(poplar::PrintTensorFmt::disableFormatting()); }
bool print_tensor_fmt_equal(const poplar::PrintTensorFmt &a, const poplar::PrintTensorFmt &b) { return a == b; }
std::unique_ptr<poplar::Tensor> graph_get_hw_seeds(poplar::Graph &g, poplar::program::Sequence &s, const poplar::DebugContext &c) { return std::make_unique<poplar::Tensor>(poplar::getHwSeeds(g, s, c)); }
void graph_set_hw_seeds(poplar::Graph &g, const poplar::Tensor &seeds, poplar::program::Sequence &s, const poplar::DebugContext &c) { poplar::setHwSeeds(g, seeds, s, c); }
void graph_set_fp_behaviour(poplar::Graph &g, poplar::program::Sequence &s, bool a, bool b, bool c, bool d, bool e, const poplar::DebugContext &ctx) { poplar::setFloatingPointBehaviour(g, s, poplar::FloatingPointBehaviour(a,b,c,d,e), ctx); }
void graph_set_fp_behaviour_tensor(poplar::Graph &g, poplar::program::Sequence &s, const poplar::Tensor &b, const poplar::DebugContext &ctx) { poplar::setFloatingPointBehaviour(g, s, b, ctx); }
void graph_set_stochastic_rounding(poplar::Graph &g, poplar::program::Sequence &s, bool enabled, const poplar::DebugContext &ctx) { poplar::setStochasticRounding(g, s, enabled, ctx); }
std::unique_ptr<poplar::Tensor> graph_get_modify_fp_behaviour(poplar::Graph &g, poplar::program::Sequence &s, bool ai, bool ab, bool ao, bool ae, bool an, bool si, bool sb, bool so, bool se, bool sn, const poplar::DebugContext &ctx) {
  return std::make_unique<poplar::Tensor>(poplar::getAndModifyFloatingPointBehaviour(g, s, poplar::FloatingPointBehaviour(ai,ab,ao,ae,an), poplar::FloatingPointBehaviour(si,sb,so,se,sn), ctx));
}
bool data_stream_is_device_to_host(std::uint32_t value) { return poplar::isDeviceToHost(static_cast<poplar::DataStreamType>(value)); }
bool data_stream_is_host_to_device(std::uint32_t value) { return poplar::isHostToDevice(static_cast<poplar::DataStreamType>(value)); }
bool data_stream_is_remote_buffer(std::uint32_t value) { return poplar::isRemoteBuffer(static_cast<poplar::DataStreamType>(value)); }
std::unique_ptr<poplar::Tensor> graph_create_constant_metadata(poplar::Graph &g, std::uint32_t f, std::int32_t s, const poplar::DebugContext &c) { return std::make_unique<poplar::Tensor>(poplar::createConstantMetadataTensor(g, static_cast<poplar::QuarterMetadata::Format>(f), s, c)); }
std::unique_ptr<poplar::Tensor> graph_create_variable_metadata(poplar::Graph &g, std::uint32_t f, std::int32_t s, const poplar::DebugContext &c) { return std::make_unique<poplar::Tensor>(poplar::createVariableMetadataTensor(g, static_cast<poplar::QuarterMetadata::Format>(f), s, c)); }
std::unique_ptr<poplar::Tensor> graph_create_variable_metadata_scaled(poplar::Graph &g, std::uint32_t f, const poplar::Tensor &scale, poplar::program::Sequence &s, const poplar::DebugContext &c) { return std::make_unique<poplar::Tensor>(poplar::createVariableMetadataTensor(g, static_cast<poplar::QuarterMetadata::Format>(f), scale, s, c)); }
void graph_set_metadata(poplar::Graph &g, std::uint32_t f, const poplar::Tensor &scale, const poplar::Tensor &output, poplar::program::Sequence &s, const poplar::DebugContext &c) { poplar::setMetadataTensor(g, static_cast<poplar::QuarterMetadata::Format>(f), scale, output, s, c); }
std::unique_ptr<poplar::SourceLocation> source_location_current() { return std::make_unique<poplar::SourceLocation>(poplar::SourceLocation::Current()); }
rust::String source_location_function(const poplar::SourceLocation &v) { return rust::String(v.getFunctionName()); }
rust::String source_location_file(const poplar::SourceLocation &v) { return rust::String(v.getFileName()); }
std::uint32_t source_location_line(const poplar::SourceLocation &v) { return v.getLineNumber(); }
bool source_location_valid(const poplar::SourceLocation &v) { return v.isValid(); }
std::unique_ptr<poplar::DebugNameAndId> debug_name_and_id_from_id(std::uint64_t id) { return std::make_unique<poplar::DebugNameAndId>(id); }
std::unique_ptr<poplar::DebugNameAndId> debug_name_and_id_from_info(const poplar::DebugInfo &info, rust::Str name) { return std::make_unique<poplar::DebugNameAndId>(info, std::string(name.data(), name.size())); }
std::unique_ptr<poplar::DebugNameAndId> debug_name_and_id_child(const poplar::DebugNameAndId &value, rust::Str name) { return std::make_unique<poplar::DebugNameAndId>(value, poplar::StringRef(name.data(), name.size())); }
rust::String debug_name_and_id_string(const poplar::DebugNameAndId &value) { std::ostringstream out; out << value; return rust::String(out.str()); }
std::unique_ptr<poplar::DebugContext> debug_context_from_info(const poplar::DebugInfo &info, rust::Str name) { return std::make_unique<poplar::DebugContext>(info, std::string(name.data(), name.size())); }
std::unique_ptr<poplar::DebugContext> debug_context_child(const poplar::DebugContext &value, rust::Str name) { return std::make_unique<poplar::DebugContext>(value, poplar::StringRef(name.data(), name.size())); }
rust::String debug_context_string(const poplar::DebugContext &value) { std::ostringstream out; out << value; return rust::String(out.str()); }
std::unique_ptr<poplar::DebugInfo> debug_info_new(const poplar::DebugContext &context, rust::Str layer) { return std::make_unique<poplar::DebugInfo>(context, std::string(layer.data(), layer.size())); }
std::uint64_t debug_info_id(const poplar::DebugInfo &value) { return value.getId(); }
rust::String debug_info_path(const poplar::DebugInfo &value) { return rust::String(value.getPathName()); }
bool debug_info_set_value(poplar::DebugInfo &value, rust::Str name, const poplar::ProfileValue &item) { return value.setValue(std::string(name.data(), name.size()), item); }
void debug_info_initialize(rust::Str filename, std::uint32_t format) { poplar::DebugInfo::initializeStreamer(std::string(filename.data(), filename.size()), static_cast<poplar::DebugSerializationFormat>(format)); }
void debug_info_close() { poplar::DebugInfo::closeStreamer(); }
std::unique_ptr<poplar::Tensor> graph_cycle_count(poplar::Graph &g, poplar::program::Sequence &s, std::uint32_t tile, std::uint32_t sync, const poplar::DebugContext &c) { return std::make_unique<poplar::Tensor>(poplar::cycleCount(g, s, tile, static_cast<poplar::SyncType>(sync), c)); }
std::unique_ptr<poplar::Tensor> graph_cycle_stamp(poplar::Graph &g, poplar::program::Sequence &s, std::uint32_t tile, std::uint32_t sync, const poplar::DebugContext &c) { return std::make_unique<poplar::Tensor>(poplar::cycleStamp(g, s, tile, static_cast<poplar::SyncType>(sync), c)); }
bool option_flags_contains(const poplar::OptionFlags &flags, rust::Str key) { return flags.find(poplar::StringRef(key.data(), key.size())) != flags.end(); }
bool option_flags_equal(const poplar::OptionFlags &a, const poplar::OptionFlags &b) { return a == b; }
std::unique_ptr<poplar::OptionFlags> option_flags_from_pairs(rust::Vec<rust::String> pairs) {
  if (pairs.size() % 2 != 0) throw std::invalid_argument("option pairs must contain key/value pairs");
  auto flags = std::make_unique<poplar::OptionFlags>();
  for (std::size_t i = 0; i < pairs.size(); i += 2) flags->set(poplar::StringRef(pairs[i].data(), pairs[i].size()), poplar::StringRef(pairs[i + 1].data(), pairs[i + 1].size()));
  return flags;
}
void option_flags_read_json_stream(poplar::OptionFlags &flags, rust::Str json) { std::istringstream input(std::string(json.data(), json.size())); poplar::readJSON(input, flags); }
void option_flags_read_json_env(poplar::OptionFlags &flags, rust::Str name) { poplar::readJSONFromEnv(poplar::StringRef(name.data(), name.size()), flags); }
poplar::ProfileValue *option_flags_get_profile_value(const poplar::OptionFlags &flags) { return new poplar::ProfileValue(poplar::getAsProfileValue(flags)); }
void option_flags_set_pairs(poplar::OptionFlags &flags, rust::Vec<rust::String> pairs) {
  if (pairs.size() % 2 != 0) throw std::invalid_argument("option pairs must contain key/value pairs");
  for (std::size_t i = 0; i < pairs.size(); i += 2) flags.set(poplar::StringRef(pairs[i].data(), pairs[i].size()), poplar::StringRef(pairs[i + 1].data(), pairs[i + 1].size()));
}
rust::String data_stream_element_type(const poplar::DataStream &stream) { auto t = stream.elementType().toString(); return rust::String(t.data(), t.size()); }
std::unique_ptr<poplar::DataStream> data_stream_clone(const poplar::DataStream &stream) { return std::make_unique<poplar::DataStream>(stream); }
namespace {
class RustHostCallback final : public poplar::HostCallback {
public:
  explicit RustHostCallback(std::size_t state) : state_(state) {}
  ~RustHostCallback() override { poplar_shim::core_runtime::host_callback_drop(state_); }
  void operator()(poplar::ArrayRef<const void *> inputs, poplar::ArrayRef<void *> outputs) override {
    std::vector<std::size_t> in, out;
    for (auto p : inputs) in.push_back(reinterpret_cast<std::size_t>(p));
    for (auto p : outputs) out.push_back(reinterpret_cast<std::size_t>(p));
    if (!poplar_shim::core_runtime::host_callback_run(state_, rust::Slice<const std::size_t>(in.data(), in.size()), rust::Slice<std::size_t>(out.data(), out.size())))
      throw std::runtime_error("Rust host function callback failed");
  }
private:
  std::size_t state_;
};
}
void engine_connect_host_function(poplar::Engine &engine, rust::Str handle, std::uint32_t index, std::size_t state) {
  engine.connectHostFunction(std::string(handle.data(), handle.size()), index, poplar::HostCallbackHandle(std::make_unique<RustHostCallback>(state)));
}
std::unique_ptr<poplar::RemoteBuffer> remote_buffer_new() { return std::make_unique<poplar::RemoteBuffer>(); }
std::unique_ptr<poplar::RemoteBuffer> remote_buffer_clone(const poplar::RemoteBuffer &v) { return std::make_unique<poplar::RemoteBuffer>(v); }
rust::String remote_buffer_handle(const poplar::RemoteBuffer &v) { return rust::String(v.handle()); }
std::unique_ptr<poplar::DataStream> remote_buffer_ipu_to_host_stream(const poplar::RemoteBuffer &v) { return std::make_unique<poplar::DataStream>(v.getIpuToHostStream()); }
std::unique_ptr<poplar::DataStream> remote_buffer_host_to_ipu_stream(const poplar::RemoteBuffer &v) { return std::make_unique<poplar::DataStream>(v.getHostToIpuStream()); }
std::size_t remote_buffer_num_elements(const poplar::RemoteBuffer &v) { return v.numElements(); }
std::size_t remote_buffer_repeats(const poplar::RemoteBuffer &v) { return v.getRepeats(); }
rust::String remote_buffer_element_type(const poplar::RemoteBuffer &v) { auto t = v.elementType().toString(); return rust::String(t.data(), t.size()); }
bool remote_buffer_rearrange_on_host(const poplar::RemoteBuffer &v) { return v.isRearrangeOnHost(); }
bool remote_buffer_optimised_for_memory(const poplar::RemoteBuffer &v) { return v.isOptimisedForMemory(); }
bool remote_buffer_equal(const poplar::RemoteBuffer &a, const poplar::RemoteBuffer &b) { return a == b; }
namespace {
poplar::Type remote_type_from_code(std::uint8_t code) {
  switch (code) { case 0: return poplar::BOOL; case 1: return poplar::SIGNED_CHAR; case 2: return poplar::SHORT; case 3: return poplar::INT; case 4: return poplar::LONGLONG; case 5: return poplar::UNSIGNED_CHAR; case 6: return poplar::UNSIGNED_SHORT; case 7: return poplar::UNSIGNED_INT; case 8: return poplar::UNSIGNED_LONGLONG; case 9: return poplar::HALF; case 10: return poplar::FLOAT; default: throw std::invalid_argument("unknown Element code"); }
}
std::size_t remote_type_size(std::uint8_t code) { switch (code) { case 0: case 1: case 5: return 1; case 2: case 6: case 9: return 2; case 3: case 7: case 10: return 4; case 4: case 8: return 8; default: throw std::invalid_argument("unknown Element code"); } }
void check_remote_buffer(const poplar::RemoteBuffer &b, std::size_t bytes, std::uint8_t code) {
  if (b.elementType() != remote_type_from_code(code) || bytes != b.numElements() * remote_type_size(code)) throw std::invalid_argument("remote buffer type or byte length mismatch");
}
}
void engine_copy_from_remote_buffer(poplar::Engine &e, const poplar::RemoteBuffer &b, rust::Slice<std::uint8_t> bytes, std::uint8_t code, std::uint64_t repeat, std::uint32_t replica) {
  check_remote_buffer(b, bytes.size(), code); e.copyFromRemoteBuffer(b.handle(), bytes.data(), repeat, replica);
}
void engine_copy_to_remote_buffer(poplar::Engine &e, const poplar::RemoteBuffer &b, rust::Slice<const std::uint8_t> bytes, std::uint8_t code, std::uint64_t repeat, std::uint32_t replica) {
  check_remote_buffer(b, bytes.size(), code); e.copyToRemoteBuffer(const_cast<std::uint8_t *>(bytes.data()), b.handle(), repeat, replica);
}
std::unique_ptr<poplar::Engine> engine_from_executable(const poplar::Executable &exe, const poplar::OptionFlags &flags) { return std::make_unique<poplar::Engine>(exe, flags); }
void engine_prepare_runtime(poplar::Engine &e, const poplar::Device &d, const poplar::RuntimeOptions &o) { e.prepare(d, o); }
void engine_run_runtime(poplar::Engine &e, std::uint32_t p, rust::Str n, const poplar::RuntimeOptions &o) { e.run(p, std::string(n.data(), n.size()), o); }
void engine_load_and_run(poplar::Engine &e, const poplar::Device &d, std::uint32_t p) { e.loadAndRun(d, p); }
#define ENGINE_VOID_API_TABLE(X) X(engine_stop, stop) X(engine_deploy, deploy) X(engine_disable_execution_profiling, disableExecutionProfiling) X(engine_enable_execution_profiling, enableExecutionProfiling)
#define DEFINE_ENGINE_PROFILE_TOGGLE(name, method) void name(poplar::Engine &e) { e.method(); }
ENGINE_VOID_API_TABLE(DEFINE_ENGINE_PROFILE_TOGGLE)
#undef DEFINE_ENGINE_PROFILE_TOGGLE
#undef ENGINE_VOID_API_TABLE
rust::String engine_report_intervals(poplar::Engine &e) { std::ostringstream out; e.reportIntervals(out); return rust::String(out.str()); }
std::unique_ptr<poplar::Engine::TimerTimePoint> timer_time_point_new() { return std::make_unique<poplar::Engine::TimerTimePoint>(); }
std::unique_ptr<poplar::Engine::TimerTimePoint> engine_get_timestamp(poplar::Engine &e) { return std::make_unique<poplar::Engine::TimerTimePoint>(e.getTimeStamp()); }
rust::String engine_report_timing(const poplar::Engine::TimerTimePoint &start, const poplar::Engine::TimerTimePoint &end) { return rust::String(poplar::Engine::reportTiming(start, end)); }
namespace {
std::vector<poplar::program::Program> programs_from_addresses(rust::Slice<const std::size_t> addresses) {
  std::vector<poplar::program::Program> programs; programs.reserve(addresses.size());
  for (auto address : addresses) { if (!address) throw std::invalid_argument("null program pointer"); programs.push_back(*reinterpret_cast<const poplar::program::Program *>(address)); }
  return programs;
}
struct ProgressStateGuard { std::size_t state; ~ProgressStateGuard() { poplar_shim::core_runtime::progress_callback_drop(state); } };
poplar::ProgressFunc progress_function(std::size_t state) { return [state](int current, int total) { if (!poplar_shim::core_runtime::progress_callback_run(state, current, total)) throw std::runtime_error("Rust compileGraph progress callback failed"); }; }
std::unique_ptr<poplar::Executable> own_executable(poplar::Executable value) { return std::make_unique<poplar::Executable>(std::move(value)); }
}
std::unique_ptr<poplar::Executable> compile_graph(const poplar::Graph &g, rust::Slice<const std::size_t> addresses, const poplar::OptionFlags &flags, std::size_t state, const poplar::DebugContext &context) {
  ProgressStateGuard guard{state}; auto programs=programs_from_addresses(addresses); auto progress=progress_function(state);
  return own_executable(poplar::compileGraph(g, poplar::ArrayRef<poplar::program::Program>(programs.data(), programs.size()), flags, progress, context));
}
std::unique_ptr<poplar::Executable> compile_graph_checked(const poplar::Graph &g, rust::Slice<const std::size_t> addresses, bool check, const poplar::OptionFlags &flags, std::size_t state, const poplar::DebugContext &context) {
  ProgressStateGuard guard{state}; auto programs=programs_from_addresses(addresses); auto progress=progress_function(state);
  return own_executable(poplar::compileGraph(g, poplar::ArrayRef<poplar::program::Program>(programs.data(), programs.size()), check, flags, progress, context));
}
std::unique_ptr<poplar::Executable> compile_graph_preallocated(const poplar::Graph &g, rust::Slice<const std::size_t> addresses, const poplar::Preallocations &pre, const poplar::OptionFlags &flags, std::size_t state, const poplar::DebugContext &context) {
  ProgressStateGuard guard{state}; auto programs=programs_from_addresses(addresses); auto progress=progress_function(state);
  return own_executable(poplar::compileGraph(g, poplar::ArrayRef<poplar::program::Program>(programs.data(), programs.size()), pre, flags, progress, context));
}
std::unique_ptr<poplar::Executable> compile_graph_preallocated_checked(const poplar::Graph &g, rust::Slice<const std::size_t> addresses, const poplar::Preallocations &pre, bool check, const poplar::OptionFlags &flags, std::size_t state, const poplar::DebugContext &context) {
  ProgressStateGuard guard{state}; auto programs=programs_from_addresses(addresses); auto progress=progress_function(state);
  return own_executable(poplar::compileGraph(g, poplar::ArrayRef<poplar::program::Program>(programs.data(), programs.size()), pre, check, flags, progress, context));
}
std::unique_ptr<poplar::VertexEdgeInfo> vertex_edge_info_new() { return std::make_unique<poplar::VertexEdgeInfo>(); }
void vertex_edge_info_add(poplar::VertexEdgeInfo &v, rust::Str f, std::uint64_t start, std::uint32_t length) { v.storage[std::string(f.data(), f.size())].push_back({start, length}); }
rust::Vec<rust::String> vertex_edge_info_fields(const poplar::VertexEdgeInfo &v) { rust::Vec<rust::String> out; for (const auto &item : v.storage) out.push_back(rust::String(item.first)); return out; }
rust::Vec<std::uint64_t> vertex_edge_info_storage(const poplar::VertexEdgeInfo &v, rust::Str field) { rust::Vec<std::uint64_t> out; auto it=v.storage.find(std::string(field.data(), field.size())); if(it!=v.storage.end()) for(const auto &entry:it->second){out.push_back(entry.startOffs);out.push_back(entry.len);} return out; }
std::unique_ptr<PrintStreamCapture> engine_capture_print_stream(poplar::Engine &engine) { auto capture=std::make_unique<PrintStreamCapture>(); engine.setPrintStream(capture->stream); return capture; }
std::unique_ptr<PrintStreamCapture> engine_capture_print_tensor_stream(poplar::Engine &engine) { auto capture=std::make_unique<PrintStreamCapture>(); engine.setPrintTensorStream(capture->stream); return capture; }
void engine_reset_print_stream(poplar::Engine &engine) { engine.setPrintStream(std::cerr); }
void engine_reset_print_tensor_stream(poplar::Engine &engine) { engine.setPrintTensorStream(std::cerr); }
rust::String print_stream_capture_text(const PrintStreamCapture &value) { return rust::String(value.stream.str()); }
std::unique_ptr<poplar::Module> compile_module(const poplar::Graph &g, std::size_t address, const poplar::OptionFlags &flags, std::size_t state, const poplar::DebugContext &context) {
  if (!address) throw std::invalid_argument("null program pointer");
  ProgressStateGuard guard{state}; auto progress=progress_function(state);
  return std::make_unique<poplar::Module>(poplar::compileModule(g, *reinterpret_cast<const poplar::program::Program *>(address), flags, progress, context));
}
std::unique_ptr<poplar::Module> compile_module_preallocated(const poplar::Graph &g, std::size_t address, const poplar::Preallocations &pre, const poplar::OptionFlags &flags, std::size_t state, const poplar::DebugContext &context) {
  if (!address) throw std::invalid_argument("null program pointer");
  ProgressStateGuard guard{state}; auto progress=progress_function(state);
  return std::make_unique<poplar::Module>(poplar::compileModule(g, *reinterpret_cast<const poplar::program::Program *>(address), pre, flags, progress, context));
}
namespace {
class RustResumableCallback final : public poplar::ResumableStreamCallback {
public:
  RustResumableCallback(std::size_t state, std::size_t nbytes) : state_(state), nbytes_(nbytes) {}
  ~RustResumableCallback() override { poplar_shim::core_runtime::resumable_callback_drop(state_); }
  Result prefetch(void *) override { return Result::NotAvailable; }
  void fetch(void *p) override {
    auto buffer = rust::Slice<std::uint8_t>(static_cast<std::uint8_t *>(p), nbytes_);
    for (;;) { const auto status = poplar_shim::core_runtime::resumable_callback_run(state_, buffer); if (status > 0) return; if (status < 0) throw std::runtime_error("Rust resumable stream callback failed"); wait(); }
  }
private:
  std::size_t state_;
  std::size_t nbytes_;
};
class RustResumableProxy final : public poplar::ResumableStreamCallback {
public:
  explicit RustResumableProxy(std::shared_ptr<RustResumableCallback> callback) : callback_(std::move(callback)) {}
  Result prefetch(void *p) override { return callback_->prefetch(p); }
  void fetch(void *p) override { callback_->fetch(p); }
private:
  std::shared_ptr<RustResumableCallback> callback_;
};
}
std::unique_ptr<ResumableControl> resumable_control_new(std::size_t state, std::size_t nbytes) { return std::make_unique<ResumableControl>(ResumableControl{std::make_shared<RustResumableCallback>(state, nbytes)}); }
void resumable_control_notify(ResumableControl &v) { std::static_pointer_cast<RustResumableCallback>(v.callback)->notify(); }
bool resumable_control_is_awaiting(const ResumableControl &v) { return std::static_pointer_cast<RustResumableCallback>(v.callback)->isAwaiting(); }
void engine_connect_resumable_stream(poplar::Engine &e, rust::Str handle, const ResumableControl &v) { e.connectStreamToCallback(std::string(handle.data(), handle.size()), poplar::StreamCallbackHandle(std::make_unique<RustResumableProxy>(std::static_pointer_cast<RustResumableCallback>(v.callback)))); }
void engine_connect_stream_d2h_indexed(poplar::Engine &engine, rust::Str handle, std::uint32_t index, std::size_t nbytes, std::size_t state) {
  engine.connectStreamToCallback(std::string(handle.data(), handle.size()), index,
      poplar::StreamCallbackHandle(std::make_unique<RustDeviceToHostCallback>(state, nbytes)));
}
void engine_connect_stream_fixed(poplar::Engine &engine, rust::Str handle, rust::Slice<std::uint8_t> bytes) { engine.connectStream(std::string(handle.data(), handle.size()), bytes.data()); }
poplar::ProfileValue *profile_value_new_default() { return new poplar::ProfileValue(); }
poplar::ProfileValue *profile_value_new_vector(const ProfileVector &v) { return new poplar::ProfileValue(v.values); }
poplar::ProfileValue *profile_value_new_map(const ProfileMap &v) { return new poplar::ProfileValue(v.values); }
poplar::ProfileValue *profile_value_clone(const poplar::ProfileValue &v) { return new poplar::ProfileValue(v); }
poplar::ProfileValue *profile_value_get_or_null(const poplar::ProfileValue &v, rust::Str key) { auto p=v.getOrNull(poplar::StringRef(key.data(),key.size())); return p ? new poplar::ProfileValue(*p) : nullptr; }
std::unique_ptr<ProfileVector> profile_value_as_vector(const poplar::ProfileValue &v) { return std::make_unique<ProfileVector>(ProfileVector{v.asVector()}); }
std::unique_ptr<ProfileMap> profile_value_as_map(const poplar::ProfileValue &v) { return std::make_unique<ProfileMap>(ProfileMap{v.asMap()}); }
rust::Vec<std::uint64_t> profile_value_to_uint_vector(const poplar::ProfileValue &v) { rust::Vec<std::uint64_t> out; for(auto value:v.toUintVector()) out.push_back(value); return out; }
double profile_value_sum_double(const poplar::ProfileValue &v) { return v.sumDouble(); }
std::int64_t profile_value_sum_int(const poplar::ProfileValue &v) { return v.sumInt(); }
std::uint64_t profile_value_sum_uint(const poplar::ProfileValue &v) { return v.sumUint(); }
std::int64_t profile_value_sum_2d_int(const poplar::ProfileValue &v) { return v.sum2DInt(); }
std::uint64_t profile_value_sum_2d_uint(const poplar::ProfileValue &v) { return v.sum2DUint(); }
bool profile_value_equal(const poplar::ProfileValue &a, const poplar::ProfileValue &b) { return a == b; }
rust::Vec<std::uint8_t> profile_value_to_cbor(const poplar::ProfileValue &v, bool tag) { std::ostringstream out(std::ios::binary | std::ios::out); poplar::serializeToCBOR(out, v, tag); rust::Vec<std::uint8_t> bytes; for(unsigned char c:out.str()) bytes.push_back(c); return bytes; }
rust::String profile_value_to_json_pretty(const poplar::ProfileValue &v, bool pretty) { std::ostringstream out; poplar::serializeToJSON(out, v, pretty); return rust::String(out.str()); }
void profile_value_assign_bool(poplar::ProfileValue &v, bool n) { v = n; }
void profile_value_assign_number(poplar::ProfileValue &v, double n) { v = n; }
void profile_value_assign_string(poplar::ProfileValue &v, rust::Str n) { v = std::string(n.data(),n.size()); }
void profile_value_assign_vector(poplar::ProfileValue &v, const ProfileVector &n) { v = n.values; }
void profile_value_assign_map(poplar::ProfileValue &v, const ProfileMap &n) { v = n.values; }
std::size_t profile_vector_size(const ProfileVector &v) { return v.values.size(); }
poplar::ProfileValue *profile_vector_get(const ProfileVector &v, std::size_t i) { return new poplar::ProfileValue(v.values.at(i)); }
std::size_t profile_map_size(const ProfileMap &v) { return v.values.size(); }
rust::Vec<rust::String> profile_map_keys(const ProfileMap &v) { rust::Vec<rust::String> out; for(const auto &item:v.values) out.push_back(rust::String(item.first)); return out; }
poplar::ProfileValue *profile_map_get(const ProfileMap &v, rust::Str key) { auto it=v.values.find(std::string(key.data(),key.size())); if(it==v.values.end()) throw std::out_of_range("ProfileValue map key not found"); return new poplar::ProfileValue(it->second); }
rust::String profile_value_print_execution_summary(rust::Str path, const poplar::OptionFlags &options) { std::ostringstream out; poplar::printExecutionSummary(out,std::string(path.data(),path.size()),options); return rust::String(out.str()); }
rust::String profile_value_print_profile_summary(rust::Str path, const poplar::OptionFlags &options) { std::ostringstream out; poplar::printProfileSummary(out,std::string(path.data(),path.size()),options); return rust::String(out.str()); }
std::unique_ptr<ProfileVector> profile_vector_new() { return std::make_unique<ProfileVector>(); }
void profile_vector_push(ProfileVector &v, const poplar::ProfileValue &child) { v.values.push_back(child); }
std::unique_ptr<ProfileMap> profile_map_new() { return std::make_unique<ProfileMap>(); }
void profile_map_insert(ProfileMap &v, rust::Str key, const poplar::ProfileValue &child) { v.values[std::string(key.data(),key.size())] = child; }
std::unique_ptr<poplar::DebugContext> debug_context_from_source_location_holder(const SourceLocationHolder &v) { return std::make_unique<poplar::DebugContext>(v.location); }
std::unique_ptr<poplar::DebugContext> debug_context_from_source_location(const poplar::SourceLocation &v) { return std::make_unique<poplar::DebugContext>(v); }
std::unique_ptr<poplar::DebugContext> debug_context_with_source_location(const poplar::DebugContext &v, const SourceLocationHolder &loc) { return std::make_unique<poplar::DebugContext>(v, loc.location); }
std::unique_ptr<SourceLocationHolder> source_location_holder_new(rust::Str fn, rust::Str file, std::uint32_t line) { return std::make_unique<SourceLocationHolder>(fn, file, line); }
std::unique_ptr<SourceLocationHolder> source_location_holder_current_at(rust::Str fn, rust::Str file, std::uint32_t line) { return std::make_unique<SourceLocationHolder>(fn, file, line, true); }
std::unique_ptr<poplar::SourceLocation> source_location_default() { return std::make_unique<poplar::SourceLocation>(); }
rust::String source_location_holder_function(const SourceLocationHolder &v) { return rust::String(v.location.getFunctionName()); }
rust::String source_location_holder_file(const SourceLocationHolder &v) { return rust::String(v.location.getFileName()); }
std::uint32_t source_location_holder_line(const SourceLocationHolder &v) { return v.location.getLineNumber(); }
std::unique_ptr<poplar::DebugNameAndId> debug_name_and_id_clone(const poplar::DebugNameAndId &v) { return std::make_unique<poplar::DebugNameAndId>(v); }
std::unique_ptr<poplar::Executable> executable_new() { return std::make_unique<poplar::Executable>(); }
std::unique_ptr<poplar::Preallocations> preallocations_clone(const poplar::Preallocations &v) { return std::make_unique<poplar::Preallocations>(v); }
std::unique_ptr<poplar::RuntimeOptions> runtime_options_clone(const poplar::RuntimeOptions &v) { return std::make_unique<poplar::RuntimeOptions>(v); }
std::size_t runtime_options_hash(const poplar::RuntimeOptions &v) { return std::hash<poplar::RuntimeOptions>{}(v); }
std::unique_ptr<poplar::PrintTensorFmt> print_tensor_fmt_clone(const poplar::PrintTensorFmt &v) { return std::make_unique<poplar::PrintTensorFmt>(v); }
namespace { struct ModuleCallbackGuard { std::size_t state; ~ModuleCallbackGuard() { poplar_shim::core_runtime::module_segment_drop(state); } }; }
void module_for_each_segment(const poplar::Module &v, std::size_t state) {
  ModuleCallbackGuard guard{state};
  v.forEachSegment([state](std::size_t tile, std::size_t address, std::size_t file_size, std::size_t memory_size, const char *data) {
    if (!poplar_shim::core_runtime::module_segment_run(state, tile, address, file_size, memory_size, reinterpret_cast<std::size_t>(data))) throw std::runtime_error("Rust Module segment callback failed");
  });
}
void module_for_each_loadable_segment(const poplar::Module &v, std::size_t state) {
  ModuleCallbackGuard guard{state};
  v.forEachLoadableSegment([state](std::size_t tile, std::size_t address, std::size_t size, const char *data) {
    if (!poplar_shim::core_runtime::module_loadable_segment_run(state, tile, address, size, reinterpret_cast<std::size_t>(data))) throw std::runtime_error("Rust Module loadable segment callback failed");
  });
}
rust::Vec<std::size_t> graph_cycle_stamp_many(poplar::Graph &g, poplar::program::Sequence &s, rust::Slice<const std::uint32_t> tile_values, std::uint32_t sync, const poplar::DebugContext &c) {
  std::vector<unsigned> tiles(tile_values.begin(), tile_values.end());
  auto tensors=poplar::cycleStamp(g,s,tiles,static_cast<poplar::SyncType>(sync),c);
  rust::Vec<std::size_t> out; for(auto &tensor:tensors) out.push_back(reinterpret_cast<std::size_t>(new poplar::Tensor(std::move(tensor)))); return out;
}
namespace {
class RustMetadataStreamCallback final : public poplar::StreamCallbackWithMetadata {
public:
  RustMetadataStreamCallback(std::size_t state, std::size_t bytes) : state_(state), nbytes_(bytes) {}
  ~RustMetadataStreamCallback() override { poplar_shim::core_runtime::metadata_callback_drop(state_); }
  Result prefetch(void *) override { return Result::NotAvailable; }
  void fetch(void *p) override {
    auto packed=poplar_shim::core_runtime::metadata_callback_run(state_, rust::Slice<std::uint8_t>(static_cast<std::uint8_t *>(p), nbytes_));
    if (packed == UINT64_MAX) throw std::runtime_error("Rust metadata stream callback failed");
    auto fmt=static_cast<poplar::QuarterMetadata::Format>(packed & 0xff);
    auto scale=static_cast<signed char>((packed >> 8) & 0xff);
    setMetadata(poplar::QuarterMetadata(fmt, scale));
  }
private:
  std::size_t state_;
  std::size_t nbytes_;
};
}
void engine_connect_stream_metadata(poplar::Engine &e, rust::Str handle, std::size_t nbytes, std::size_t state) {
  e.connectStreamToCallback(std::string(handle.data(), handle.size()), poplar::StreamCallbackHandle(std::make_unique<RustMetadataStreamCallback>(state, nbytes)));
}
void engine_read_quarter(poplar::Engine &e, rust::Str h, poplar::QuarterMetadata &m, rust::Slice<std::uint8_t> bytes) { e.readTensor(std::string(h.data(),h.size()),m,bytes.data(),bytes.data()+bytes.size()); }
void engine_write_quarter(poplar::Engine &e, rust::Str h, const poplar::QuarterMetadata &m, rust::Slice<const std::uint8_t> bytes) { e.writeTensor(std::string(h.data(),h.size()),m,bytes.data(),bytes.data()+bytes.size()); }
void engine_connect_quarter_stream(poplar::Engine &e, rust::Str h, rust::Slice<const std::size_t> addresses, rust::Slice<std::uint8_t> bytes) { std::vector<poplar::QuarterMetadata> metadata; metadata.reserve(addresses.size()); for(auto address:addresses){if(!address)throw std::invalid_argument("null quarter metadata pointer");metadata.push_back(*reinterpret_cast<const poplar::QuarterMetadata *>(address));} e.connectStream(std::string(h.data(),h.size()),gccs::ArrayRef<poplar::QuarterMetadata>(metadata.data(),metadata.size()),bytes.data(),bytes.data()+bytes.size()); }
std::size_t error_location_new() { return reinterpret_cast<std::size_t>(new poplar::ErrorLocation()); }
bool error_location_is_valid(std::size_t address) { return static_cast<bool>(*reinterpret_cast<const poplar::ErrorLocation *>(address)); }
std::uint32_t error_location_tile(std::size_t address) { return reinterpret_cast<const poplar::ErrorLocation *>(address)->getTile(); }
bool error_location_equal(std::size_t a, std::size_t b) { return *reinterpret_cast<const poplar::ErrorLocation *>(a) == *reinterpret_cast<const poplar::ErrorLocation *>(b); }
void engine_insert_simulated_error(poplar::Engine &e, std::uint32_t code, std::size_t address) { e.insertSimulatedError(static_cast<poplar::ErrorCode>(code), *reinterpret_cast<const poplar::ErrorLocation *>(address)); }
void engine_erase_simulated_error(poplar::Engine &e, std::size_t address) { e.eraseSimulatedError(*reinterpret_cast<const poplar::ErrorLocation *>(address)); }
void engine_clear_simulated_errors(poplar::Engine &e) { e.clearSimulatedErrors(); }
std::unique_ptr<ErrorLocationList> engine_simulated_error_locations(const poplar::Engine &e, std::uint32_t p, std::uint32_t tile) { return std::make_unique<ErrorLocationList>(ErrorLocationList{e.getSimulatedErrorLocations(p,tile)}); }
std::unique_ptr<ErrorLocationList> engine_vertex_error_locations(const poplar::Engine &e, rust::Str name, std::uint32_t tile) { return std::make_unique<ErrorLocationList>(ErrorLocationList{e.getSimulatedErrorLocations(poplar::StringRef(name.data(),name.size()),tile)}); }
std::size_t error_location_list_size(const ErrorLocationList &v) { return v.items.size(); }
std::size_t error_location_list_get(const ErrorLocationList &v, std::size_t i) { return reinterpret_cast<std::size_t>(new poplar::ErrorLocation(v.items.at(i))); }
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
void engine_reset_execution_profile(poplar::Engine &engine) { engine.resetExecutionProfile(); }
#pragma GCC diagnostic pop
std::unique_ptr<pva::Report> engine_get_report(poplar::Engine &engine, bool report_execution) { return std::make_unique<pva::Report>(engine.getReport(report_execution)); }
rust::String engine_report_to_string(const pva::Report &value) { std::ostringstream out; out << value; return rust::String(out.str()); }
void error_location_delete(std::size_t address) { delete reinterpret_cast<poplar::ErrorLocation *>(address); }
} }
#include <poplar/DeviceManager.hpp>
#include <poplar/IPUModel.hpp>
namespace poplar_shim { namespace core_runtime {
namespace {
std::unique_ptr<poplar::Device> own_device(poplar::Device value) { return std::make_unique<poplar::Device>(std::move(value)); }
std::unique_ptr<DeviceList> own_devices(std::vector<poplar::Device> values) { auto list = std::make_unique<DeviceList>(); list->items = std::move(values); return list; }
}
rust::Vec<std::uint32_t> device_driver_version(const poplar::Device &d) { unsigned major = 0, minor = 0, point = 0; d.getDriverVersion(major, minor, point); rust::Vec<std::uint32_t> out; out.push_back(major); out.push_back(minor); out.push_back(point); return out; }
bool device_supports_remote_buffers(const poplar::Device &d) { return d.supportsRemoteBuffers(); }
bool device_has_gateway(const poplar::Device &d) { return d.hasGateway(); }
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
rust::Vec<rust::String> device_attributes(const poplar::Device &d) { rust::Vec<rust::String> out; for (const auto &item : d.getAttributes()) { out.push_back(rust::String(item.first)); out.push_back(rust::String(item.second)); } return out; }
#pragma GCC diagnostic pop
rust::String device_attribute(const poplar::Device &d, std::uint32_t id) { return rust::String(d.getAttribute(static_cast<::IPUAttributes::AttributeId>(id))); }
rust::Vec<std::int32_t> device_numa_topology(const poplar::Device &d) { rust::Vec<std::int32_t> out; for (int v : d.getNumaTopology()) out.push_back(v); return out; }
rust::Vec<std::int32_t> device_numa_nodes_used_for_ipus(const poplar::Device &d) { rust::Vec<std::int32_t> out; for (int v : d.getNumaNodesUsedForIPUs()) out.push_back(v); return out; }
rust::Vec<std::uint32_t> device_driver_ids(const poplar::Device &d) { rust::Vec<std::uint32_t> out; for (unsigned v : d.getDriverIDs()) out.push_back(v); return out; }
void device_reset(const poplar::Device &d) { d.reset(); }
std::unique_ptr<poplar::Device> device_create_virtual(poplar::Device &d, std::uint32_t tiles) { return own_device(d.createVirtualDevice(tiles)); }
std::unique_ptr<poplar::Device> device_create_cpu(std::uint32_t n) { return own_device(::poplar::Device::createCPUDevice(n)); }
std::unique_ptr<poplar::Device> device_create_simulator(const poplar::Target &t, const poplar::OptionFlags &o) { return own_device(::poplar::Device::createSimulatorDevice(t, o)); }
std::unique_ptr<poplar::DeviceManager> device_manager_create() { return std::make_unique<poplar::DeviceManager>(::poplar::DeviceManager::createDeviceManager()); }
std::size_t device_manager_num_devices(const poplar::DeviceManager &m) { return m.getNumDevices(); }
std::unique_ptr<poplar::Device> device_manager_get_device(const poplar::DeviceManager &m, std::uint32_t id, const poplar::OptionFlags &o) { return own_device(m.getDevice(id, o)); }
std::unique_ptr<DeviceList> device_manager_get_devices(const poplar::DeviceManager &m, const poplar::OptionFlags &o) { return own_devices(m.getDevices(o)); }
std::unique_ptr<DeviceList> device_manager_get_devices_typed(const poplar::DeviceManager &m, std::uint32_t t, std::uint32_t n, const poplar::OptionFlags &o) {
  if (t > static_cast<std::uint32_t>(::poplar::TargetType::CPU)) throw std::invalid_argument("unknown poplar::TargetType");
  return own_devices(m.getDevices(static_cast<::poplar::TargetType>(t), n, o));
}
rust::Vec<std::uint32_t> device_manager_child_device_ids(const poplar::DeviceManager &m, std::uint32_t parent, std::uint32_t n) { rust::Vec<std::uint32_t> out; for (unsigned v : m.getChildDeviceIds(parent, n)) out.push_back(v); return out; }
std::size_t device_list_size(const DeviceList &l) { return l.items.size(); }
std::unique_ptr<poplar::Device> device_list_take(DeviceList &l, std::size_t i) { return own_device(std::move(l.items.at(i))); }
} }
namespace poplar_shim { namespace core_runtime {
std::unique_ptr<poplar::IPUModel> ipu_model_new(rust::Str v) { std::string version(v.data(), v.size()); return std::make_unique<poplar::IPUModel>(version.c_str()); }
bool ipu_model_equal(const poplar::IPUModel &a, const poplar::IPUModel &b) { return a == b; }
bool ipu_model_not_equal(const poplar::IPUModel &a, const poplar::IPUModel &b) { return a != b; }
rust::String ipu_model_version(const poplar::IPUModel &m) { return rust::String(m.IPUVersion); }
std::uint32_t ipu_model_num_ipus(const poplar::IPUModel &m) { return m.numIPUs; }
void ipu_model_set_num_ipus(poplar::IPUModel &m, std::uint32_t v) { m.numIPUs = v; }
std::uint32_t ipu_model_tiles_per_ipu(const poplar::IPUModel &m) { return m.tilesPerIPU; }
void ipu_model_set_tiles_per_ipu(poplar::IPUModel &m, std::uint32_t v) { m.tilesPerIPU = v; }
bool ipu_model_compile_ipu_code(const poplar::IPUModel &m) { return m.compileIPUCode; }
void ipu_model_set_compile_ipu_code(poplar::IPUModel &m, bool v) { m.compileIPUCode = v; }
std::uint32_t ipu_model_relative_sync_delay(const poplar::IPUModel &m) { return static_cast<std::uint32_t>(m.relativeSyncDelay); }
void ipu_model_set_relative_sync_delay(poplar::IPUModel &m, std::uint32_t v) {
  if (v > static_cast<std::uint32_t>(::poplar::IPUModel::RelativeSyncDelayType::NO_DELAY)) throw std::invalid_argument("unknown IPUModel::RelativeSyncDelayType");
  m.relativeSyncDelay = static_cast<::poplar::IPUModel::RelativeSyncDelayType>(v);
}
std::unique_ptr<poplar::Device> ipu_model_create_device(const poplar::IPUModel &m, const poplar::OptionFlags &o, bool accurate_half, std::uint32_t id) { return own_device(m.createDevice(o, accurate_half, id)); }
} }
