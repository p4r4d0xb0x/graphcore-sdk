#pragma once
#include <memory>
#include <cstdint>
#include <string>
#include <sstream>
#include "rust/cxx.h"
#include <poplar/Graph.hpp>
#include <poplar/Program.hpp>
#include <poplar/Tensor.hpp>
#include <poplar/OptionFlags.hpp>
#include <poplar/DataStream.hpp>
#include <poplar/StreamCallback.hpp>
#include <poplar/HostFunctionCallback.hpp>
#include <poplar/LateInitCallback.hpp>
#include <poplar/Error.hpp>
#include <vector>
#include <poplar/DebugContext.hpp>
#include <poplar/CycleCount.hpp>
#include <poplar/ProfileValue.hpp>
#include <map>
#include <vector>
#include <poplar/Module.hpp>
#include <poplar/Preallocations.hpp>
#include <poplar/EngineOptions.hpp>
#include <poplar/RuntimeOptions.hpp>
#include <poplar/PrintTensor.hpp>
#include <poplar/RandomSeed.hpp>
#include <poplar/CSRFunctions.hpp>
#include <poplar/MetadataCreation.hpp>
#include <poplar/DebugContext.hpp>
#include <poplar/CycleCount.hpp>
#include <poplar/Engine.hpp>
// pva/TraceReport.hpp (SDK 3.3.0) declares `const uint64_t` return types; silence that SDK-header warning.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wignored-qualifiers"
#include <pva/pva.hpp>
#pragma GCC diagnostic pop
#include <poplar/Executable.hpp>
#include <poplar/Device.hpp>
namespace poplar_shim { namespace core_runtime {
struct ProfileVector { std::vector<poplar::ProfileValue> values; };
struct ProfileMap { std::map<std::string, poplar::ProfileValue> values; };
using TimerTimePoint = poplar::Engine::TimerTimePoint;
void engine_connect_stream_d2h(poplar::Engine &engine, rust::Str handle, std::size_t nbytes, std::size_t state);
std::size_t option_flags_size(const poplar::OptionFlags &flags);
rust::String option_flags_at(const poplar::OptionFlags &flags, rust::Str key);
void option_flags_clear(poplar::OptionFlags &flags);
rust::Vec<rust::String> option_flags_entries(const poplar::OptionFlags &flags);
rust::String option_flags_json(const poplar::OptionFlags &flags);
void option_flags_read_json(poplar::OptionFlags &flags, rust::Str json);
rust::String data_stream_handle(const poplar::DataStream &stream);
std::size_t data_stream_num_elements(const poplar::DataStream &stream);
std::uint32_t data_stream_replication_factor(const poplar::DataStream &stream);
std::uint32_t data_stream_type(const poplar::DataStream &stream);
std::uint32_t data_stream_replicated_mode(const poplar::DataStream &stream);
void engine_run_named(poplar::Engine &engine, std::uint32_t program, rust::Str debug_name);
void engine_stop(poplar::Engine &engine);
void engine_deploy(poplar::Engine &engine);
void engine_prepare(poplar::Engine &engine, const poplar::Device &device);
rust::Vec<rust::String> engine_list_streams(const poplar::Engine &engine);
std::unique_ptr<poplar::OptionFlags> engine_options(const poplar::Engine &engine);
rust::String engine_print_profile_summary(poplar::Engine &engine, const poplar::OptionFlags &flags);
rust::Vec<uint8_t> engine_serialize(const poplar::Engine &engine);
rust::Vec<uint8_t> executable_serialize(const poplar::Executable &executable);
std::unique_ptr<poplar::Executable> executable_deserialize(rust::Slice<const uint8_t> bytes, bool check_package_hash);
std::unique_ptr<poplar::DebugNameAndId> debug_name_and_id_new(rust::Str name, std::uint64_t debug_id, rust::Str parent);
rust::String debug_name_and_id_path(const poplar::DebugNameAndId &value);
std::unique_ptr<poplar::DebugContext> debug_context_new(rust::Str name);
std::unique_ptr<poplar::DebugContext> debug_context_from_name_id(const poplar::DebugNameAndId &value, rust::Str name);
rust::String debug_context_path(const poplar::DebugContext &value);
poplar::ProfileValue *profile_value_new_number(double value);
poplar::ProfileValue *profile_value_new_bool(bool value);
poplar::ProfileValue *profile_value_new_string(rust::Str value);
std::uint32_t profile_value_type(const poplar::ProfileValue &value);
rust::String profile_value_as_string(const poplar::ProfileValue &value);
bool profile_value_as_bool(const poplar::ProfileValue &value);
std::int64_t profile_value_as_int(const poplar::ProfileValue &value);
std::uint64_t profile_value_as_uint(const poplar::ProfileValue &value);
double profile_value_as_double(const poplar::ProfileValue &value);
std::size_t profile_value_size(const poplar::ProfileValue &value);
poplar::ProfileValue *profile_value_index(const poplar::ProfileValue &value, std::size_t index);
poplar::ProfileValue *profile_value_key(const poplar::ProfileValue &value, rust::Str key);
rust::String profile_value_json(const poplar::ProfileValue &value);
std::unique_ptr<poplar::Module> module_new();
rust::Vec<std::uint8_t> module_serialize(const poplar::Module &value);
std::unique_ptr<poplar::Module> module_deserialize(rust::Slice<const std::uint8_t> bytes, bool check_package_hash);
std::unique_ptr<poplar::Preallocations> preallocations_new_target(const poplar::Target &target);
std::unique_ptr<poplar::Preallocations> preallocations_new_device(const poplar::Device &device);
void preallocations_add(poplar::Preallocations &value, std::uint32_t tile, std::size_t address, std::size_t size);
void preallocations_add_named(poplar::Preallocations &value, std::uint32_t tile, std::size_t address, std::size_t size, rust::Str name);
std::unique_ptr<poplar::EngineOptions> engine_options_new(const poplar::OptionFlags &flags, const poplar::Target &target, std::uint32_t replication_factor);
std::size_t engine_options_hash(const poplar::EngineOptions &value);
std::unique_ptr<poplar::RuntimeOptions> runtime_options_new(const poplar::OptionFlags &flags);
bool runtime_options_equal(const poplar::RuntimeOptions &a, const poplar::RuntimeOptions &b);
std::unique_ptr<poplar::PrintTensorFmt> print_tensor_fmt_new(std::uint32_t threshold, std::uint32_t edge_items, std::uint32_t width, std::uint32_t digits, std::uint32_t float_format, std::uint8_t separator, std::uint8_t open_bracket, std::uint8_t close_bracket);
std::unique_ptr<poplar::PrintTensorFmt> print_tensor_fmt_disable();
bool print_tensor_fmt_equal(const poplar::PrintTensorFmt &a, const poplar::PrintTensorFmt &b);
std::unique_ptr<poplar::Tensor> graph_get_hw_seeds(poplar::Graph &graph, poplar::program::Sequence &sequence, const poplar::DebugContext &context);
void graph_set_hw_seeds(poplar::Graph &graph, const poplar::Tensor &seeds, poplar::program::Sequence &sequence, const poplar::DebugContext &context);
void graph_set_fp_behaviour(poplar::Graph &graph, poplar::program::Sequence &sequence, bool inv, bool div0, bool oflo, bool esr, bool nanoo, const poplar::DebugContext &context);
void graph_set_fp_behaviour_tensor(poplar::Graph &graph, poplar::program::Sequence &sequence, const poplar::Tensor &behaviour, const poplar::DebugContext &context);
void graph_set_stochastic_rounding(poplar::Graph &graph, poplar::program::Sequence &sequence, bool enabled, const poplar::DebugContext &context);
std::unique_ptr<poplar::Tensor> graph_get_modify_fp_behaviour(poplar::Graph &graph, poplar::program::Sequence &sequence, bool clear_inv, bool clear_div0, bool clear_oflo, bool clear_esr, bool clear_nanoo, bool set_inv, bool set_div0, bool set_oflo, bool set_esr, bool set_nanoo, const poplar::DebugContext &context);
bool data_stream_is_device_to_host(std::uint32_t value);
bool data_stream_is_host_to_device(std::uint32_t value);
bool data_stream_is_remote_buffer(std::uint32_t value);
std::unique_ptr<poplar::Tensor> graph_create_constant_metadata(poplar::Graph &graph, std::uint32_t format, std::int32_t scale, const poplar::DebugContext &context);
std::unique_ptr<poplar::Tensor> graph_create_variable_metadata(poplar::Graph &graph, std::uint32_t format, std::int32_t scale, const poplar::DebugContext &context);
std::unique_ptr<poplar::Tensor> graph_create_variable_metadata_scaled(poplar::Graph &graph, std::uint32_t format, const poplar::Tensor &scale, poplar::program::Sequence &sequence, const poplar::DebugContext &context);
void graph_set_metadata(poplar::Graph &graph, std::uint32_t format, const poplar::Tensor &scale, const poplar::Tensor &output, poplar::program::Sequence &sequence, const poplar::DebugContext &context);
std::unique_ptr<poplar::SourceLocation> source_location_current();
rust::String source_location_function(const poplar::SourceLocation &value);
rust::String source_location_file(const poplar::SourceLocation &value);
std::uint32_t source_location_line(const poplar::SourceLocation &value);
bool source_location_valid(const poplar::SourceLocation &value);
std::unique_ptr<poplar::DebugNameAndId> debug_name_and_id_from_id(std::uint64_t debug_id);
std::unique_ptr<poplar::DebugNameAndId> debug_name_and_id_from_info(const poplar::DebugInfo &info, rust::Str name);
std::unique_ptr<poplar::DebugNameAndId> debug_name_and_id_child(const poplar::DebugNameAndId &value, rust::Str name);
rust::String debug_name_and_id_string(const poplar::DebugNameAndId &value);
std::unique_ptr<poplar::DebugContext> debug_context_from_info(const poplar::DebugInfo &info, rust::Str name);
std::unique_ptr<poplar::DebugContext> debug_context_child(const poplar::DebugContext &value, rust::Str name);
rust::String debug_context_string(const poplar::DebugContext &value);
std::unique_ptr<poplar::DebugInfo> debug_info_new(const poplar::DebugContext &context, rust::Str layer);
std::uint64_t debug_info_id(const poplar::DebugInfo &value);
rust::String debug_info_path(const poplar::DebugInfo &value);
bool debug_info_set_value(poplar::DebugInfo &value, rust::Str name, const poplar::ProfileValue &item);
void debug_info_initialize(rust::Str filename, std::uint32_t format);
void debug_info_close();
std::unique_ptr<poplar::Tensor> graph_cycle_count(poplar::Graph &graph, poplar::program::Sequence &sequence, std::uint32_t tile, std::uint32_t sync_type, const poplar::DebugContext &context);
std::unique_ptr<poplar::Tensor> graph_cycle_stamp(poplar::Graph &graph, poplar::program::Sequence &sequence, std::uint32_t tile, std::uint32_t sync_type, const poplar::DebugContext &context);
bool option_flags_contains(const poplar::OptionFlags &flags, rust::Str key);
bool option_flags_equal(const poplar::OptionFlags &a, const poplar::OptionFlags &b);
std::unique_ptr<poplar::OptionFlags> option_flags_from_pairs(rust::Vec<rust::String> pairs);
void option_flags_read_json_stream(poplar::OptionFlags &flags, rust::Str json);
void option_flags_read_json_env(poplar::OptionFlags &flags, rust::Str env_name);
poplar::ProfileValue *option_flags_get_profile_value(const poplar::OptionFlags &flags);
void option_flags_set_pairs(poplar::OptionFlags &flags, rust::Vec<rust::String> pairs);
rust::String data_stream_element_type(const poplar::DataStream &stream);
std::unique_ptr<poplar::DataStream> data_stream_clone(const poplar::DataStream &stream);
void engine_connect_host_function(poplar::Engine &engine, rust::Str handle, std::uint32_t index, std::size_t state);
std::unique_ptr<poplar::RemoteBuffer> remote_buffer_new();
std::unique_ptr<poplar::RemoteBuffer> remote_buffer_clone(const poplar::RemoteBuffer &value);
rust::String remote_buffer_handle(const poplar::RemoteBuffer &value);
std::unique_ptr<poplar::DataStream> remote_buffer_ipu_to_host_stream(const poplar::RemoteBuffer &value);
std::unique_ptr<poplar::DataStream> remote_buffer_host_to_ipu_stream(const poplar::RemoteBuffer &value);
std::size_t remote_buffer_num_elements(const poplar::RemoteBuffer &value);
std::size_t remote_buffer_repeats(const poplar::RemoteBuffer &value);
rust::String remote_buffer_element_type(const poplar::RemoteBuffer &value);
bool remote_buffer_rearrange_on_host(const poplar::RemoteBuffer &value);
bool remote_buffer_optimised_for_memory(const poplar::RemoteBuffer &value);
bool remote_buffer_equal(const poplar::RemoteBuffer &a, const poplar::RemoteBuffer &b);
void engine_copy_from_remote_buffer(poplar::Engine &engine, const poplar::RemoteBuffer &buffer, rust::Slice<std::uint8_t> bytes, std::uint8_t code, std::uint64_t repeat, std::uint32_t replica);
void engine_copy_to_remote_buffer(poplar::Engine &engine, const poplar::RemoteBuffer &buffer, rust::Slice<const std::uint8_t> bytes, std::uint8_t code, std::uint64_t repeat, std::uint32_t replica);
std::unique_ptr<poplar::Engine> engine_from_executable(const poplar::Executable &executable, const poplar::OptionFlags &flags);
void engine_prepare_runtime(poplar::Engine &engine, const poplar::Device &device, const poplar::RuntimeOptions &options);
void engine_run_runtime(poplar::Engine &engine, std::uint32_t program, rust::Str debug_name, const poplar::RuntimeOptions &options);
void engine_load_and_run(poplar::Engine &engine, const poplar::Device &device, std::uint32_t program);
void engine_disable_execution_profiling(poplar::Engine &engine);
void engine_enable_execution_profiling(poplar::Engine &engine);
rust::String engine_report_intervals(poplar::Engine &engine);
std::unique_ptr<poplar::Engine::TimerTimePoint> timer_time_point_new();
std::unique_ptr<poplar::Engine::TimerTimePoint> engine_get_timestamp(poplar::Engine &engine);
rust::String engine_report_timing(const poplar::Engine::TimerTimePoint &start, const poplar::Engine::TimerTimePoint &end);
std::unique_ptr<poplar::Executable> compile_graph(const poplar::Graph &graph, rust::Slice<const std::size_t> program_addresses, const poplar::OptionFlags &flags, std::size_t progress_state, const poplar::DebugContext &context);
std::unique_ptr<poplar::Executable> compile_graph_checked(const poplar::Graph &graph, rust::Slice<const std::size_t> program_addresses, bool check_option_flags, const poplar::OptionFlags &flags, std::size_t progress_state, const poplar::DebugContext &context);
std::unique_ptr<poplar::Executable> compile_graph_preallocated(const poplar::Graph &graph, rust::Slice<const std::size_t> program_addresses, const poplar::Preallocations &preallocations, const poplar::OptionFlags &flags, std::size_t progress_state, const poplar::DebugContext &context);
std::unique_ptr<poplar::Executable> compile_graph_preallocated_checked(const poplar::Graph &graph, rust::Slice<const std::size_t> program_addresses, const poplar::Preallocations &preallocations, bool check_option_flags, const poplar::OptionFlags &flags, std::size_t progress_state, const poplar::DebugContext &context);
std::unique_ptr<poplar::VertexEdgeInfo> vertex_edge_info_new();
void vertex_edge_info_add(poplar::VertexEdgeInfo &value, rust::Str field, std::uint64_t start_offset, std::uint32_t length);
rust::Vec<rust::String> vertex_edge_info_fields(const poplar::VertexEdgeInfo &value);
rust::Vec<std::uint64_t> vertex_edge_info_storage(const poplar::VertexEdgeInfo &value, rust::Str field);
struct PrintStreamCapture { std::ostringstream stream; };
std::unique_ptr<PrintStreamCapture> engine_capture_print_stream(poplar::Engine &engine);
std::unique_ptr<PrintStreamCapture> engine_capture_print_tensor_stream(poplar::Engine &engine);
void engine_reset_print_stream(poplar::Engine &engine);
void engine_reset_print_tensor_stream(poplar::Engine &engine);
rust::String print_stream_capture_text(const PrintStreamCapture &value);
std::unique_ptr<poplar::Module> compile_module(const poplar::Graph &graph, std::size_t program_address, const poplar::OptionFlags &flags, std::size_t progress_state, const poplar::DebugContext &context);
std::unique_ptr<poplar::Module> compile_module_preallocated(const poplar::Graph &graph, std::size_t program_address, const poplar::Preallocations &preallocations, const poplar::OptionFlags &flags, std::size_t progress_state, const poplar::DebugContext &context);
struct ResumableControl { std::shared_ptr<void> callback; };
std::unique_ptr<ResumableControl> resumable_control_new(std::size_t state, std::size_t nbytes);
void resumable_control_notify(ResumableControl &value);
bool resumable_control_is_awaiting(const ResumableControl &value);
void engine_connect_resumable_stream(poplar::Engine &engine, rust::Str handle, const ResumableControl &value);
void engine_connect_stream_d2h_indexed(poplar::Engine &engine, rust::Str handle, std::uint32_t index, std::size_t nbytes, std::size_t state);
void engine_connect_stream_fixed(poplar::Engine &engine, rust::Str handle, rust::Slice<std::uint8_t> bytes);
poplar::ProfileValue *profile_value_new_default();
poplar::ProfileValue *profile_value_new_vector(const ProfileVector &value);
poplar::ProfileValue *profile_value_new_map(const ProfileMap &value);
poplar::ProfileValue *profile_value_clone(const poplar::ProfileValue &value);
poplar::ProfileValue *profile_value_get_or_null(const poplar::ProfileValue &value, rust::Str key);
std::unique_ptr<ProfileVector> profile_value_as_vector(const poplar::ProfileValue &value);
std::unique_ptr<ProfileMap> profile_value_as_map(const poplar::ProfileValue &value);
rust::Vec<std::uint64_t> profile_value_to_uint_vector(const poplar::ProfileValue &value);
double profile_value_sum_double(const poplar::ProfileValue &value);
std::int64_t profile_value_sum_int(const poplar::ProfileValue &value);
std::uint64_t profile_value_sum_uint(const poplar::ProfileValue &value);
std::int64_t profile_value_sum_2d_int(const poplar::ProfileValue &value);
std::uint64_t profile_value_sum_2d_uint(const poplar::ProfileValue &value);
bool profile_value_equal(const poplar::ProfileValue &a, const poplar::ProfileValue &b);
rust::Vec<std::uint8_t> profile_value_to_cbor(const poplar::ProfileValue &value, bool with_tag);
rust::String profile_value_to_json_pretty(const poplar::ProfileValue &value, bool pretty);
void profile_value_assign_bool(poplar::ProfileValue &value, bool new_value);
void profile_value_assign_number(poplar::ProfileValue &value, double new_value);
void profile_value_assign_string(poplar::ProfileValue &value, rust::Str new_value);
void profile_value_assign_vector(poplar::ProfileValue &value, const ProfileVector &new_value);
void profile_value_assign_map(poplar::ProfileValue &value, const ProfileMap &new_value);
std::size_t profile_vector_size(const ProfileVector &value);
poplar::ProfileValue *profile_vector_get(const ProfileVector &value, std::size_t index);
std::size_t profile_map_size(const ProfileMap &value);
rust::Vec<rust::String> profile_map_keys(const ProfileMap &value);
poplar::ProfileValue *profile_map_get(const ProfileMap &value, rust::Str key);
rust::String profile_value_print_execution_summary(rust::Str path, const poplar::OptionFlags &options);
rust::String profile_value_print_profile_summary(rust::Str path, const poplar::OptionFlags &options);
std::unique_ptr<ProfileVector> profile_vector_new();
void profile_vector_push(ProfileVector &value, const poplar::ProfileValue &child);
std::unique_ptr<ProfileMap> profile_map_new();
void profile_map_insert(ProfileMap &value, rust::Str key, const poplar::ProfileValue &child);
struct SourceLocationHolder { std::string function_name; std::string file_name; poplar::SourceLocation location; SourceLocationHolder(rust::Str function, rust::Str file, std::uint32_t line, bool current = false) : function_name(function.data(),function.size()), file_name(file.data(),file.size()), location(current ? poplar::SourceLocation::Current(function_name.c_str(),file_name.c_str(),line) : poplar::SourceLocation(function_name.c_str(),file_name.c_str(),line)) {} };
std::unique_ptr<poplar::DebugContext> debug_context_from_source_location_holder(const SourceLocationHolder &value);
std::unique_ptr<poplar::DebugContext> debug_context_from_source_location(const poplar::SourceLocation &value);
std::unique_ptr<poplar::DebugContext> debug_context_with_source_location(const poplar::DebugContext &value, const SourceLocationHolder &location);
std::unique_ptr<SourceLocationHolder> source_location_holder_new(rust::Str function, rust::Str file, std::uint32_t line);
std::unique_ptr<SourceLocationHolder> source_location_holder_current_at(rust::Str function, rust::Str file, std::uint32_t line);
std::unique_ptr<poplar::SourceLocation> source_location_default();
rust::String source_location_holder_function(const SourceLocationHolder &value);
rust::String source_location_holder_file(const SourceLocationHolder &value);
std::uint32_t source_location_holder_line(const SourceLocationHolder &value);
std::unique_ptr<poplar::DebugNameAndId> debug_name_and_id_clone(const poplar::DebugNameAndId &value);
std::unique_ptr<poplar::Executable> executable_new();
std::unique_ptr<poplar::Preallocations> preallocations_clone(const poplar::Preallocations &value);
std::unique_ptr<poplar::RuntimeOptions> runtime_options_clone(const poplar::RuntimeOptions &value);
std::size_t runtime_options_hash(const poplar::RuntimeOptions &value);
std::unique_ptr<poplar::PrintTensorFmt> print_tensor_fmt_clone(const poplar::PrintTensorFmt &value);
void module_for_each_segment(const poplar::Module &value, std::size_t state);
void module_for_each_loadable_segment(const poplar::Module &value, std::size_t state);
rust::Vec<std::size_t> graph_cycle_stamp_many(poplar::Graph &graph, poplar::program::Sequence &sequence, rust::Slice<const std::uint32_t> tiles, std::uint32_t sync_type, const poplar::DebugContext &context);
void engine_connect_stream_metadata(poplar::Engine &engine, rust::Str handle, std::size_t nbytes, std::size_t state);
void engine_read_quarter(poplar::Engine &engine, rust::Str handle, poplar::QuarterMetadata &metadata, rust::Slice<std::uint8_t> bytes);
void engine_write_quarter(poplar::Engine &engine, rust::Str handle, const poplar::QuarterMetadata &metadata, rust::Slice<const std::uint8_t> bytes);
void engine_connect_quarter_stream(poplar::Engine &engine, rust::Str handle, rust::Slice<const std::size_t> metadata_addresses, rust::Slice<std::uint8_t> bytes);
struct ErrorLocationList { std::vector<poplar::ErrorLocation> items; };
std::size_t error_location_new();
bool error_location_is_valid(std::size_t address);
std::uint32_t error_location_tile(std::size_t address);
bool error_location_equal(std::size_t a, std::size_t b);
void engine_insert_simulated_error(poplar::Engine &engine, std::uint32_t code, std::size_t location);
void engine_erase_simulated_error(poplar::Engine &engine, std::size_t location);
void engine_clear_simulated_errors(poplar::Engine &engine);
std::unique_ptr<ErrorLocationList> engine_simulated_error_locations(const poplar::Engine &engine, std::uint32_t program, std::uint32_t tile);
std::unique_ptr<ErrorLocationList> engine_vertex_error_locations(const poplar::Engine &engine, rust::Str name, std::uint32_t tile);
std::size_t error_location_list_size(const ErrorLocationList &value);
std::size_t error_location_list_get(const ErrorLocationList &value, std::size_t index);
void engine_reset_execution_profile(poplar::Engine &engine);
std::unique_ptr<pva::Report> engine_get_report(poplar::Engine &engine, bool report_execution);
rust::String engine_report_to_string(const pva::Report &value);
void error_location_delete(std::size_t address);
} }
#include <poplar/DeviceManager.hpp>
#include <poplar/IPUModel.hpp>
namespace poplar_shim { namespace core_runtime {
struct DeviceList { std::vector<poplar::Device> items; };
rust::Vec<std::uint32_t> device_driver_version(const poplar::Device &device);
bool device_supports_remote_buffers(const poplar::Device &device);
bool device_has_gateway(const poplar::Device &device);
rust::Vec<rust::String> device_attributes(const poplar::Device &device);
rust::String device_attribute(const poplar::Device &device, std::uint32_t id);
rust::Vec<std::int32_t> device_numa_topology(const poplar::Device &device);
rust::Vec<std::int32_t> device_numa_nodes_used_for_ipus(const poplar::Device &device);
rust::Vec<std::uint32_t> device_driver_ids(const poplar::Device &device);
void device_reset(const poplar::Device &device);
std::unique_ptr<poplar::Device> device_create_virtual(poplar::Device &device, std::uint32_t tiles_per_ipu);
std::unique_ptr<poplar::Device> device_create_cpu(std::uint32_t num_ipus);
std::unique_ptr<poplar::Device> device_create_simulator(const poplar::Target &target, const poplar::OptionFlags &options);
std::unique_ptr<poplar::DeviceManager> device_manager_create();
std::size_t device_manager_num_devices(const poplar::DeviceManager &manager);
std::unique_ptr<poplar::Device> device_manager_get_device(const poplar::DeviceManager &manager, std::uint32_t id, const poplar::OptionFlags &options);
std::unique_ptr<DeviceList> device_manager_get_devices(const poplar::DeviceManager &manager, const poplar::OptionFlags &options);
std::unique_ptr<DeviceList> device_manager_get_devices_typed(const poplar::DeviceManager &manager, std::uint32_t target_type, std::uint32_t num_ipus, const poplar::OptionFlags &options);
rust::Vec<std::uint32_t> device_manager_child_device_ids(const poplar::DeviceManager &manager, std::uint32_t parent_id, std::uint32_t num_child_ipus);
std::size_t device_list_size(const DeviceList &list);
std::unique_ptr<poplar::Device> device_list_take(DeviceList &list, std::size_t index);
} }
namespace poplar_shim { namespace core_runtime {
std::unique_ptr<poplar::IPUModel> ipu_model_new(rust::Str version);
bool ipu_model_equal(const poplar::IPUModel &a, const poplar::IPUModel &b);
bool ipu_model_not_equal(const poplar::IPUModel &a, const poplar::IPUModel &b);
rust::String ipu_model_version(const poplar::IPUModel &model);
std::uint32_t ipu_model_num_ipus(const poplar::IPUModel &model);
void ipu_model_set_num_ipus(poplar::IPUModel &model, std::uint32_t value);
std::uint32_t ipu_model_tiles_per_ipu(const poplar::IPUModel &model);
void ipu_model_set_tiles_per_ipu(poplar::IPUModel &model, std::uint32_t value);
bool ipu_model_compile_ipu_code(const poplar::IPUModel &model);
void ipu_model_set_compile_ipu_code(poplar::IPUModel &model, bool value);
std::uint32_t ipu_model_relative_sync_delay(const poplar::IPUModel &model);
void ipu_model_set_relative_sync_delay(poplar::IPUModel &model, std::uint32_t value);
std::unique_ptr<poplar::Device> ipu_model_create_device(const poplar::IPUModel &model, const poplar::OptionFlags &options, bool accurate_half, std::uint32_t device_manager_id);
} }
