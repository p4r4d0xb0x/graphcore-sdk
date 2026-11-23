#include "core_graph.h"
#include "poplar-sys/src/bridge/core_graph.rs.h"
#include <poplar/Type.hpp>
#include <cstring>
#include <stdexcept>
#include <memory>
#include <sstream>
#include <vector>
#include <poplar/CodeletFileType.hpp>
#include <map>
namespace poplar_shim { namespace core_graph {
namespace {
std::string to_std(rust::Str value) { return std::string(value.data(), value.size()); }
poplar::Type type_for(std::uint8_t code);
rust::Vec<std::uint8_t> bytes_to_rust(const std::string &value) {
  rust::Vec<std::uint8_t> bytes; bytes.reserve(value.size());
  for (unsigned char c : value) bytes.push_back(c);
  return bytes;
}
}
rust::String core_graph_version_string() {
  auto value = poplar::versionString();
  return rust::String(std::string(value.data(), value.size()));
}
rust::String core_graph_package_hash() {
  auto value = poplar::packageHash();
  return rust::String(std::string(value.data(), value.size()));
}
std::unique_ptr<poplar::Graph> core_graph_new_default_graph() {
  return std::make_unique<poplar::Graph>();
}
std::unique_ptr<poplar::Graph> core_graph_new_target_graph(
    const poplar::Target &target, std::uint32_t replication) {
  return std::make_unique<poplar::Graph>(
      target, poplar::replication_factor(replication));
}
void core_graph_set_field_size(poplar::Graph &graph, const poplar::VertexRef &vertex,
    rust::Str field, std::size_t size) {
  graph.setFieldSize(vertex[to_std(field)], size);
}
std::size_t core_graph_get_field_size(const poplar::Graph &graph, const poplar::VertexRef &vertex,
    rust::Str field) {
  return graph.getFieldSize(vertex[to_std(field)]);
}
double core_graph_get_max_vertex_field_value(const poplar::Graph &graph, rust::Str vertex, rust::Str field) {
  return graph.getMaxVertexFieldValueAs<double>(to_std(vertex), to_std(field));
}
std::uint64_t core_graph_get_max_vertex_field_value_u64(const poplar::Graph &graph, rust::Str vertex, rust::Str field) {
  return graph.getMaxVertexFieldValueAs<std::uint64_t>(to_std(vertex), to_std(field));
}
std::int64_t core_graph_get_max_vertex_field_value_i64(const poplar::Graph &graph, rust::Str vertex, rust::Str field) {
  return graph.getMaxVertexFieldValueAs<std::int64_t>(to_std(vertex), to_std(field));
}
std::uint32_t core_graph_convert_tile_to_top(const poplar::Graph &graph, std::uint32_t tile) {
  return graph.convertTileToTopLevelGraphTile(tile);
}
std::uint32_t core_graph_convert_top_to_tile(const poplar::Graph &graph, std::uint32_t tile) {
  return graph.convertTopLevelGraphTileToTile(tile);
}
std::uint32_t core_graph_convert_virtual_to_physical(const poplar::Graph &graph, std::uint32_t tile) {
  return graph.convertVirtualTileToPhysicalTile(tile);
}
std::uint32_t core_graph_convert_physical_to_virtual(const poplar::Graph &graph, std::uint32_t tile) {
  return graph.convertPhysicalTileToVirtualTile(tile);
}
std::uint32_t core_graph_convert_physical_to_virtual_ipu(const poplar::Graph &graph,
    std::uint32_t ipu, std::uint32_t tile) {
  return graph.convertPhysicalTileToVirtualTile(ipu, tile);
}
std::unique_ptr<poplar_shim::TileMapping> core_graph_get_variable_tile_mapping(
    const poplar::Graph &graph, const poplar::Tensor &tensor) {
  auto mapping = std::make_unique<poplar_shim::TileMapping>();
  mapping->tiles = graph.getVariableTileMapping(tensor); return mapping;
}
std::unique_ptr<poplar_shim::TileMapping> core_graph_get_tile_mapping_full(
    const poplar::Graph &graph, const poplar::Tensor &tensor, bool complete, bool external) {
  auto mapping = std::make_unique<poplar_shim::TileMapping>();
  mapping->tiles = graph.getTileMapping(tensor, complete, external); return mapping;
}
std::unique_ptr<poplar_shim::TileMapping> core_graph_get_tile_mapping_with_status(
    const poplar::Graph &graph, const poplar::Tensor &tensor, bool &complete, bool external) {
  auto mapping = std::make_unique<poplar_shim::TileMapping>();
  mapping->tiles = graph.getTileMapping(tensor, &complete, external); return mapping;
}
bool core_graph_get_tile_mapping_complete(const poplar::Graph &graph, const poplar::Tensor &tensor,
    bool external) {
  bool complete = false; (void)graph.getTileMapping(tensor, &complete, external); return complete;
}
std::unique_ptr<SortedRegions> core_graph_get_sorted_regions(const poplar::Graph &graph,
    const poplar::Tensor &tensor, const poplar_shim::IntervalList &regions, bool remove_aliases) {
  auto result = std::make_unique<SortedRegions>();
  result->items = graph.getSortedContiguousRegions(tensor, regions.items, remove_aliases);
  return result;
}
std::unique_ptr<SortedRegions> core_graph_get_sorted_regions_with_aliases(
    const poplar::Graph &graph, const poplar::Tensor &tensor,
    const poplar_shim::IntervalList &regions, bool remove_aliases) {
  auto result = std::make_unique<SortedRegions>();
  result->items = graph.getSortedContiguousRegions(
      tensor, regions.items, remove_aliases, &result->aliases);
  return result;
}
std::unique_ptr<poplar::TensorRearranger> core_graph_get_simplifying_rearranger(
    const poplar::Graph &graph, const poplar::Tensor &tensor) {
  return std::make_unique<poplar::TensorRearranger>(
      graph.getSimplifyingRearranger(tensor));
}
void core_graph_reorder_to_simplify(const poplar::Graph &graph,
    poplar::Tensor &tensor, rust::Slice<const std::size_t> others,
    bool require_simplest_order) {
  std::vector<poplar::Tensor *> tensors;
  tensors.reserve(others.size());
  for (auto address : others)
    tensors.push_back(reinterpret_cast<poplar::Tensor *>(address));
  graph.reorderToSimplify(&tensor, tensors, require_simplest_order);
}
std::size_t core_graph_sorted_region_count(const SortedRegions &regions) { return regions.items.size(); }
std::size_t core_graph_sorted_region_interval_count(const SortedRegions &regions, std::size_t region) {
  if (region >= regions.items.size()) throw std::out_of_range("sorted region index is out of range");
  return regions.items[region].size();
}
std::size_t core_graph_sorted_region_interval_begin(const SortedRegions &regions, std::size_t region, std::size_t interval) {
  if (region >= regions.items.size() || interval >= regions.items[region].size())
    throw std::out_of_range("sorted region interval index is out of range");
  return regions.items[region][interval].begin();
}
std::size_t core_graph_sorted_region_interval_end(const SortedRegions &regions, std::size_t region, std::size_t interval) {
  if (region >= regions.items.size() || interval >= regions.items[region].size())
    throw std::out_of_range("sorted region interval index is out of range");
  return regions.items[region][interval].end();
}
std::size_t core_graph_sorted_region_alias_count(const SortedRegions &regions) {
  return regions.aliases.size();
}
std::size_t core_graph_sorted_region_alias(const SortedRegions &regions, std::size_t index) {
  if (index >= regions.aliases.size()) throw std::out_of_range("sorted region alias index is out of range");
  return regions.aliases[index];
}
rust::Vec<std::uint8_t> core_graph_serialize(const poplar::Graph &graph, std::uint32_t format) {
  std::ostringstream out;
  graph.serialize(out, static_cast<poplar::SerializationFormat>(format));
  return bytes_to_rust(out.str());
}
rust::Vec<std::uint8_t> core_graph_serialize_with_programs(
    const poplar::Graph &graph, rust::Slice<const std::size_t> addresses,
    std::uint32_t format) {
  std::vector<poplar::program::Program> programs;
  programs.reserve(addresses.size());
  for (auto address : addresses) {
    const auto *program = reinterpret_cast<const poplar::program::Program *>(address);
    programs.push_back(*program);
  }
  std::ostringstream out;
  graph.serialize(out, programs,
      static_cast<poplar::SerializationFormat>(format));
  return bytes_to_rust(out.str());
}
rust::Vec<std::uint8_t> core_graph_serialize_tensors(const poplar::Graph &graph,
    const poplar_shim::TensorList &tensors, std::uint32_t format) {
  std::ostringstream out;
  graph.serializeTensors(out, tensors.items, static_cast<poplar::SerializationFormat>(format));
  return bytes_to_rust(out.str());
}
std::unique_ptr<poplar_shim::TensorList> core_graph_deserialize_tensors(poplar::Graph &graph,
    rust::Slice<const std::uint8_t> data, std::uint32_t format) {
  auto *begin = reinterpret_cast<const char *>(data.data());
  std::istringstream in(std::string(begin, data.size()));
  auto list = std::make_unique<poplar_shim::TensorList>();
  list->items = graph.deserializeTensors(in, static_cast<poplar::SerializationFormat>(format));
  return list;
}
std::unique_ptr<poplar::VertexPerfEstimate> core_graph_get_perf_estimate(
    const poplar::Graph &graph, const poplar::VertexRef &vertex) {
  return std::make_unique<poplar::VertexPerfEstimate>(graph.getPerfEstimate(vertex));
}
std::uint64_t core_graph_perf_estimate_cycles(const poplar::VertexPerfEstimate &estimate) { return estimate.cycles; }
std::uint64_t core_graph_perf_estimate_flops(const poplar::VertexPerfEstimate &estimate) { return estimate.flops; }
void core_graph_set_perf_estimate_value(poplar::Graph &graph, const poplar::VertexRef &vertex,
    const poplar::VertexPerfEstimate &estimate) { graph.setPerfEstimate(vertex, estimate); }
void core_graph_create_host_write_rearranged(poplar::Graph &graph, rust::Str handle,
    const poplar::Tensor &tensor, bool rearrange) {
  graph.createHostWrite(to_std(handle), tensor, rearrange);
}
void core_graph_create_host_read_rearranged(poplar::Graph &graph, rust::Str handle,
    const poplar::Tensor &tensor, bool rearrange) {
  graph.createHostRead(to_std(handle), tensor, rearrange);
}
std::unique_ptr<poplar::VertexRef> core_graph_add_vertex_with_connections(poplar::Graph &graph,
    const poplar::ComputeSet &set, rust::Str name, const rust::Vec<rust::String> &fields,
    const poplar_shim::TensorList &tensors) {
  if (fields.size() != tensors.items.size())
    throw std::invalid_argument("vertex connection field/tensor lengths differ");
  std::vector<poplar::Graph::ConnectionDesc> connections;
  connections.reserve(fields.size());
  for (std::size_t i = 0; i < fields.size(); ++i)
    connections.emplace_back(to_std(fields[i]), tensors.items[i]);
  return std::make_unique<poplar::VertexRef>(graph.addVertex(set, to_std(name), connections));
}
std::unique_ptr<poplar::VertexRef> core_graph_add_external_exchange_vertex(poplar::Graph &graph,
    const poplar::ComputeSet &set, rust::Str name, std::uint32_t count, bool east, bool xreq) {
  return std::make_unique<poplar::VertexRef>(graph.addExternalExchangeVertex(
      set, to_std(name), count, east, xreq));
}
std::unique_ptr<ConnectionDesc> core_graph_connection_desc_tensor(
    rust::Str field, const poplar::Tensor &tensor) {
  auto desc = std::make_unique<ConnectionDesc>();
  desc->kind = ConnectionDesc::Kind::Tensor;
  desc->field = to_std(field);
  desc->tensors.push_back(tensor);
  return desc;
}
std::unique_ptr<ConnectionDesc> core_graph_connection_desc_tensors(
    rust::Str field, const poplar_shim::TensorList &tensors) {
  auto desc = std::make_unique<ConnectionDesc>();
  desc->kind = ConnectionDesc::Kind::Tensors;
  desc->field = to_std(field);
  desc->tensors = tensors.items;
  return desc;
}
std::unique_ptr<ConnectionDesc> core_graph_connection_desc_scalar(
    rust::Str field, std::uint8_t code, rust::Slice<const std::uint8_t> value) {
  auto desc = std::make_unique<ConnectionDesc>();
  desc->kind = ConnectionDesc::Kind::Scalar;
  desc->field = to_std(field);
  desc->code = code;
  desc->value.assign(value.begin(), value.end());
  return desc;
}
template<class T>
void append_connection_scalar(std::vector<poplar::Graph::ConnectionDesc> &out,
                              const ConnectionDesc &desc) {
  if (desc.value.size() != sizeof(T))
    throw std::invalid_argument("ConnectionDesc scalar byte size mismatch");
  T scalar{};
  std::memcpy(&scalar, desc.value.data(), sizeof(T));
  out.emplace_back(desc.field, scalar);
}
std::unique_ptr<poplar::VertexRef> core_graph_add_vertex_descriptions(
    poplar::Graph &graph, const poplar::ComputeSet &set, rust::Str name,
    rust::Slice<const std::size_t> descriptions) {
  std::vector<poplar::Graph::ConnectionDesc> native;
  native.reserve(descriptions.size());
  for (auto address : descriptions) {
    const auto &desc = *reinterpret_cast<const ConnectionDesc *>(address);
    switch (desc.kind) {
    case ConnectionDesc::Kind::Tensor:
      if (desc.tensors.size() != 1)
        throw std::invalid_argument("tensor ConnectionDesc requires one tensor");
      native.emplace_back(desc.field, desc.tensors.front());
      break;
    case ConnectionDesc::Kind::Tensors:
      native.emplace_back(desc.field, poplar::ArrayRef<poplar::Tensor>(
          desc.tensors.data(), desc.tensors.size()));
      break;
    case ConnectionDesc::Kind::Scalar:
      switch (desc.code) {
      case 0: append_connection_scalar<bool>(native, desc); break;
      case 3: append_connection_scalar<std::int32_t>(native, desc); break;
      case 4: append_connection_scalar<long long>(native, desc); break;
      case 5: append_connection_scalar<std::uint8_t>(native, desc); break;
      case 7: append_connection_scalar<std::uint32_t>(native, desc); break;
      case 8: append_connection_scalar<unsigned long long>(native, desc); break;
      case 10: append_connection_scalar<float>(native, desc); break;
      default: throw std::invalid_argument("unsupported ConnectionDesc scalar Element code");
      }
      break;
    }
  }
  return std::make_unique<poplar::VertexRef>(
      graph.addVertex(set, to_std(name), native));
}
std::unique_ptr<poplar::DataStream> core_graph_add_host_to_device_fifo(poplar::Graph &graph,
    rust::Str handle, std::uint8_t code, std::size_t count, std::uint32_t mode,
    const poplar::OptionFlags &options) {
  return std::make_unique<poplar::DataStream>(graph.addHostToDeviceFIFO(to_std(handle),
      type_for(code), count, static_cast<poplar::ReplicatedStreamMode>(mode), options));
}
std::unique_ptr<poplar::DataStream> core_graph_add_device_to_host_fifo(poplar::Graph &graph,
    rust::Str handle, std::uint8_t code, std::size_t count,
    const poplar::OptionFlags &options) {
  return std::make_unique<poplar::DataStream>(graph.addDeviceToHostFIFO(to_std(handle),
      type_for(code), count, options));
}
std::unique_ptr<poplar::RemoteBuffer> core_graph_add_remote_buffer(poplar::Graph &graph,
    rust::Str handle, std::uint8_t code, std::size_t count, std::size_t repeats,
    bool rearrange, bool optimise_memory) {
  return std::make_unique<poplar::RemoteBuffer>(graph.addRemoteBuffer(to_std(handle),
      type_for(code), count, repeats, rearrange, optimise_memory));
}
rust::String core_graph_error_code_to_string(std::uint32_t code) {
  auto value = ::poplar::errorCodeToString(static_cast<::poplar::ErrorCode>(code));
  return rust::String(std::string(value.data(), value.size()));
}
std::uint32_t core_graph_error_code_from_string(rust::Str name) {
  return static_cast<std::uint32_t>(::poplar::errorCodeFromString(to_std(name)));
}
rust::String core_graph_error_code_to_stream(std::uint32_t code) {
  std::ostringstream out; out << static_cast<::poplar::ErrorCode>(code); return rust::String(out.str());
}
std::uint32_t core_graph_error_code_from_stream(rust::Str text) {
  std::istringstream in(to_std(text)); ::poplar::ErrorCode code = ::poplar::ErrorCode::UNKNOWN;
  if (!(in >> code)) throw std::invalid_argument("invalid ErrorCode stream");
  return static_cast<std::uint32_t>(code);
}
std::unique_ptr<::poplar::ErrorLocation> core_graph_error_location_new() {
  return std::make_unique<::poplar::ErrorLocation>();
}
std::unique_ptr<::poplar::ErrorLocation> core_graph_error_location_clone(const ::poplar::ErrorLocation &location) {
  return std::make_unique<::poplar::ErrorLocation>(location);
}
void core_graph_error_location_assign(::poplar::ErrorLocation &location, const ::poplar::ErrorLocation &other) {
  location = other;
}
bool core_graph_error_location_eq(const ::poplar::ErrorLocation &lhs, const ::poplar::ErrorLocation &rhs) { return lhs == rhs; }
bool core_graph_error_location_ne(const ::poplar::ErrorLocation &lhs, const ::poplar::ErrorLocation &rhs) { return lhs != rhs; }
std::size_t core_graph_error_location_hash(const ::poplar::ErrorLocation &location) {
  return ::poplar::ErrorLocationHash{}(location);
}
bool core_graph_error_location_is_set(const ::poplar::ErrorLocation &location) {
  return static_cast<bool>(location);
}
std::uint32_t core_graph_error_location_tile(const ::poplar::ErrorLocation &location) {
  return location.getTile();
}
rust::String core_graph_error_location_to_string(const ::poplar::ErrorLocation &location) {
  std::ostringstream out; out << location; return rust::String(out.str());
}
std::unique_ptr<::poplar::VariableRef> core_graph_variable_ref_new(std::uint32_t id) {
  return std::make_unique<::poplar::VariableRef>(id);
}
std::size_t core_graph_variable_ref_hash(const ::poplar::VariableRef &variable) { return variable.hash(); }
std::size_t core_graph_variable_ref_std_hash(const ::poplar::VariableRef &variable) {
  return std::hash<::poplar::VariableRef>{}(variable);
}
std::unique_ptr<::poplar::VariableRef> core_graph_variable_ref_clone(const ::poplar::VariableRef &variable) {
  return std::make_unique<::poplar::VariableRef>(variable);
}
void core_graph_variable_ref_assign(::poplar::VariableRef &variable,
                                    const ::poplar::VariableRef &other) {
  variable = other;
}
bool core_graph_variable_ref_eq(const ::poplar::VariableRef &lhs, const ::poplar::VariableRef &rhs) { return lhs == rhs; }
bool core_graph_variable_ref_lt(const ::poplar::VariableRef &lhs, const ::poplar::VariableRef &rhs) { return lhs < rhs; }
std::unique_ptr<::poplar::VariableInterval> core_graph_variable_interval_new(
    const ::poplar::VariableRef &variable, std::size_t begin, std::size_t end) {
  return std::make_unique<::poplar::VariableInterval>(variable, ::poplar::Interval(begin, end));
}
bool core_graph_variable_interval_eq(const ::poplar::VariableInterval &lhs,
                                     const ::poplar::VariableInterval &rhs) { return lhs == rhs; }
bool core_graph_variable_interval_lt(const ::poplar::VariableInterval &lhs,
                                     const ::poplar::VariableInterval &rhs) { return lhs < rhs; }
std::unique_ptr<::poplar::VariableInterval> core_graph_variable_interval_default() {
  return std::make_unique<::poplar::VariableInterval>();
}
std::unique_ptr<::poplar::VariableInterval> core_graph_variable_interval_clone(const ::poplar::VariableInterval &interval) {
  return std::make_unique<::poplar::VariableInterval>(interval);
}
void core_graph_variable_interval_assign(::poplar::VariableInterval &interval,
                                         const ::poplar::VariableInterval &other) {
  interval = other;
}
std::unique_ptr<::poplar::Tensor> core_graph_get_variable(const ::poplar::Graph &graph,
    const ::poplar::VariableRef &variable) {
  return std::make_unique<::poplar::Tensor>(graph.getVariable(variable));
}
bool core_graph_is_constant(const ::poplar::Graph &graph, const ::poplar::VariableRef &variable) {
  return graph.isConstant(variable);
}
std::unique_ptr<poplar::Graph> core_graph_create_virtual_graph_tiles(poplar::Graph &g,
                                                                     std::uint32_t count) {
  return std::make_unique<poplar::Graph>(g.createVirtualGraph(count));
}
std::unique_ptr<poplar::Graph> core_graph_create_virtual_graph_range(poplar::Graph &g,
    std::uint32_t lower, std::uint32_t upper) {
  return std::make_unique<poplar::Graph>(g.createVirtualGraph(lower, upper));
}
std::unique_ptr<poplar::Graph> core_graph_create_virtual_graph_tiles_list(poplar::Graph &g,
    rust::Slice<const std::uint32_t> tiles) {
  std::vector<unsigned> values(tiles.begin(), tiles.end());
  return std::make_unique<poplar::Graph>(g.createVirtualGraph(values));
}
std::unique_ptr<poplar::Graph> core_graph_get_top_level_graph(poplar::Graph &g) {
  return std::make_unique<poplar::Graph>(g.getTopLevelGraph());
}
const poplar::Target &core_graph_target(const poplar::Graph &g) { return g.getTarget(); }
template<class T> void connect_scalar(poplar::Graph &g, const poplar::VertexRef &vertex,
    const std::string &field, rust::Slice<const std::uint8_t> bytes) {
  if (bytes.size() != sizeof(T)) throw std::invalid_argument("connection scalar has invalid byte length");
  T value{}; std::memcpy(&value, bytes.data(), sizeof(T));
  g.connect(vertex[field], value);
}
void core_graph_connect_scalar(poplar::Graph &g, const poplar::VertexRef &vertex,
    rust::Str field_name, std::uint8_t code, rust::Slice<const std::uint8_t> value) {
  auto field = to_std(field_name);
  switch(code) {
  case 0: connect_scalar<bool>(g,vertex,field,value); break;
  case 3: connect_scalar<std::int32_t>(g,vertex,field,value); break;
  case 4: connect_scalar<long long>(g,vertex,field,value); break;
  case 5: connect_scalar<std::uint8_t>(g,vertex,field,value); break;
  case 7: connect_scalar<std::uint32_t>(g,vertex,field,value); break;
  case 8: connect_scalar<std::uint64_t>(g,vertex,field,value); break;
  case 10: connect_scalar<float>(g,vertex,field,value); break;
  default: throw std::invalid_argument("unsupported Element code for scalar connect");
  }
}
rust::String core_graph_add_codelets_source(poplar::Graph &g, rust::Str source, std::uint32_t kind,
                                            rust::Str flags, rust::Str target) {
  std::ostringstream output;
  bool added = g.addCodelets(to_std(source), static_cast<poplar::CodeletFileType>(kind),
                             to_std(flags), output, to_std(target));
  return rust::String(std::string(added ? "added\n" : "already-present\n") + output.str());
}
rust::String core_graph_add_codelets_array(poplar::Graph &g, const rust::Vec<rust::String> &sources,
                                           rust::Str flags, rust::Str target) {
  std::vector<std::string> values;
  values.reserve(sources.size());
  for (const auto &source : sources) values.push_back(to_std(source));
  bool added = g.addCodelets(values, to_std(flags), to_std(target));
  return rust::String(added ? "added" : "already-present");
}
rust::String core_graph_add_codelets_stream(poplar::Graph &g, rust::Str source, rust::Str flags,
                                              std::uint32_t kind, rust::Str target) {
  std::stringstream input(to_std(source));
  std::ostringstream output;
  g.addCodelets(input, to_std(flags), output, static_cast<poplar::CodeletFileType>(kind), to_std(target));
  return rust::String(output.str());
}
void core_graph_add_codelets_stream_quiet(poplar::Graph &g, rust::Str source,
    rust::Str flags, std::uint32_t kind, rust::Str target) {
  std::stringstream input(to_std(source));
  g.addCodelets(input, to_std(flags), static_cast<poplar::CodeletFileType>(kind),
      to_std(target));
}
void core_graph_add_codelet_placeholder(poplar::Graph &g, rust::Str source, rust::Str target) {
  std::istringstream input(to_std(source));
  g.addCodeletPlaceholder(input, to_std(target));
}
template<class T> static void set_initial_field(poplar::Graph &g, poplar::FieldRef field,
    rust::Slice<const std::uint8_t> bytes, bool scalar) {
  if (scalar) {
    if (bytes.size() != sizeof(T)) throw std::invalid_argument("initial scalar has invalid byte length");
    T value{}; std::memcpy(&value, bytes.data(), sizeof(T));
    g.setInitialValue(field, value);
  } else {
    if (bytes.size() % sizeof(T)) throw std::invalid_argument("initial values have invalid byte length");
    auto values = std::make_unique<T[]>(bytes.size() / sizeof(T));
    if (!bytes.empty()) std::memcpy(values.get(), bytes.data(), bytes.size());
    g.setInitialValue(field, poplar::ArrayRef<T>(values.get(), bytes.size() / sizeof(T)));
  }
}
template<class T> static void set_initial_tensor(poplar::Graph &g, const poplar::Tensor &tensor,
    rust::Slice<const std::uint8_t> bytes, bool scalar) {
  if (scalar) {
    if (bytes.size() != sizeof(T)) throw std::invalid_argument("initial scalar has invalid byte length");
    T value{}; std::memcpy(&value, bytes.data(), sizeof(T));
    g.setInitialValue(tensor, value);
  } else {
    if (bytes.size() % sizeof(T)) throw std::invalid_argument("initial values have invalid byte length");
    auto values = std::make_unique<T[]>(bytes.size() / sizeof(T));
    if (!bytes.empty()) std::memcpy(values.get(), bytes.data(), bytes.size());
    g.setInitialValue(tensor, poplar::ArrayRef<T>(values.get(), bytes.size() / sizeof(T)));
  }
}
template<class T> static void dispatch_initial(poplar::Graph &g, const poplar::VertexRef &v,
    const std::string &field, rust::Slice<const std::uint8_t> bytes, bool scalar) {
  set_initial_field<T>(g, v[field], bytes, scalar);
}
static void dispatch_initial_vertex(poplar::Graph &g, const poplar::VertexRef &v,
    rust::Str field_name, std::uint8_t code, rust::Slice<const std::uint8_t> bytes, bool scalar) {
  auto field = to_std(field_name);
  switch(code) {
  case 0: dispatch_initial<bool>(g,v,field,bytes,scalar); break;
  case 3: dispatch_initial<std::int32_t>(g,v,field,bytes,scalar); break;
  case 4: dispatch_initial<long long>(g,v,field,bytes,scalar); break;
  case 5: dispatch_initial<std::uint8_t>(g,v,field,bytes,scalar); break;
  case 7: dispatch_initial<std::uint32_t>(g,v,field,bytes,scalar); break;
  case 8: dispatch_initial<std::uint64_t>(g,v,field,bytes,scalar); break;
  case 10: dispatch_initial<float>(g,v,field,bytes,scalar); break;
  default: throw std::invalid_argument("unsupported Element code for setInitialValue");
  }
}
static void dispatch_initial_tensor(poplar::Graph &g, const poplar::Tensor &t,
    std::uint8_t code, rust::Slice<const std::uint8_t> bytes, bool scalar) {
  switch(code) {
  case 0: set_initial_tensor<bool>(g,t,bytes,scalar); break;
  case 3: set_initial_tensor<std::int32_t>(g,t,bytes,scalar); break;
  case 4: set_initial_tensor<long long>(g,t,bytes,scalar); break;
  case 5: set_initial_tensor<std::uint8_t>(g,t,bytes,scalar); break;
  case 7: set_initial_tensor<std::uint32_t>(g,t,bytes,scalar); break;
  case 8: set_initial_tensor<std::uint64_t>(g,t,bytes,scalar); break;
  case 10: set_initial_tensor<float>(g,t,bytes,scalar); break;
  default: throw std::invalid_argument("unsupported Element code for setInitialValue");
  }
}
void core_graph_set_initial_vertex(poplar::Graph &g, const poplar::VertexRef &v, rust::Str field,
    std::uint8_t code, rust::Slice<const std::uint8_t> values, bool scalar) {
  dispatch_initial_vertex(g,v,field,code,values,scalar);
}
void core_graph_set_initial_tensor(poplar::Graph &g, const poplar::Tensor &t, std::uint8_t code,
    rust::Slice<const std::uint8_t> values, bool scalar) {
  dispatch_initial_tensor(g,t,code,values,scalar);
}
void core_graph_set_initial_tensor_replicas(poplar::Graph &g, const poplar::Tensor &t,
    rust::Slice<const std::uint32_t> replicas, rust::Slice<const std::uint32_t> values) {
  if (replicas.size() != values.size())
    throw std::invalid_argument("replica and initial-value lengths differ");
  std::map<unsigned, unsigned> by_replica;
  for (std::size_t i = 0; i < replicas.size(); ++i)
    by_replica.emplace(replicas[i], values[i]);
  g.setInitialValue(t, by_replica);
}
unsigned core_graph_get_num_vertices(const poplar::Graph &g) { return g.getNumVertices(); }
bool core_graph_has_codelet(const poplar::Graph &g, rust::Str name) {
  return g.hasCodelet(std::string(name.data(), name.size()));
}
void core_graph_set_perf_estimate(poplar::Graph &g, const poplar::VertexRef &v,
                                  std::uint64_t cycles, std::uint64_t flops) {
  g.setPerfEstimate(v, cycles, flops);
}
std::size_t core_graph_get_max_field_dim(const poplar::Graph &g, rust::Str vertex,
                                         rust::Str field, std::uint32_t dim) {
  return g.getMaxFieldDim(std::string(vertex.data(), vertex.size()),
                          std::string(field.data(), field.size()), dim);
}
rust::String core_graph_output_vertex_graph(const poplar::Graph &g) {
  std::ostringstream out; g.outputVertexGraph(out); return out.str();
}
rust::String core_graph_output_compute_graph(const poplar::Graph &g) {
  std::ostringstream out; g.outputComputeGraph(out); return out.str();
}
unsigned core_graph_replication_factor(const poplar::Graph &g) { return g.getReplicationFactor(); }
std::unique_ptr<poplar::Tensor> core_graph_add_replication_index_constant(poplar::Graph &g) {
  return std::make_unique<poplar::Tensor>(g.addReplicationIndexConstant());
}
std::unique_ptr<poplar::Tensor> core_graph_find_unbroadcast_tensor(const poplar::Graph &g,
                                                                   const poplar::Tensor &t) {
  return std::make_unique<poplar::Tensor>(g.findUnbroadcastTensor(t));
}
namespace {
poplar::Type type_for(std::uint8_t code) {
  switch (code) {
  case 0: return poplar::BOOL;
  case 3: return poplar::INT;
  case 4: return poplar::LONGLONG;
  case 5: return poplar::UNSIGNED_CHAR;
  case 7: return poplar::UNSIGNED_INT;
  case 8: return poplar::UNSIGNED_LONGLONG;
  case 9: return poplar::HALF;
  case 10: return poplar::FLOAT;
  default: throw std::invalid_argument("unsupported Element code for core graph API");
  }
}
template<class T> poplar::Tensor constant(poplar::Graph &g, const poplar::Type &type,
    rust::Slice<const std::size_t> shape, rust::Slice<const std::uint8_t> bytes) {
  if (bytes.size() % sizeof(T)) throw std::invalid_argument("constant byte length is not element aligned");
  auto values = std::make_unique<T[]>(bytes.size() / sizeof(T));
  if (!bytes.empty()) std::memcpy(values.get(), bytes.data(), bytes.size());
  return g.addConstant(type, poplar::ArrayRef<std::size_t>(shape.data(), shape.size()),
                       poplar::ArrayRef<T>(values.get(), bytes.size() / sizeof(T)));
}
template<class T>
void register_late_init(poplar::Graph &graph, const poplar::VertexRef &vertex,
                        rust::Str field, std::size_t state) {
  auto owner = std::shared_ptr<std::size_t>(
      new std::size_t(state), [](std::size_t *value) {
        drop_late_init_callback_state(*value);
        delete value;
      });
  graph.setInitCallback<T>(vertex[to_std(field)],
      [owner](const poplar::VertexEdgeInfo &info) -> T {
        rust::Vec<rust::String> fields;
        rust::Vec<std::size_t> counts;
        rust::Vec<std::uint64_t> starts;
        rust::Vec<std::uint32_t> lengths;
        for (const auto &entry : info.storage) {
          fields.push_back(rust::String(entry.first));
          counts.push_back(entry.second.size());
          for (const auto &storage : entry.second) {
            starts.push_back(storage.startOffs);
            lengths.push_back(storage.len);
          }
        }
        std::vector<std::uint8_t> output(sizeof(T));
        if (!run_late_init_callback_state(*owner, std::move(fields),
                std::move(counts), std::move(starts), std::move(lengths),
                rust::Slice<std::uint8_t>(output.data(), output.size()))) {
          auto message = take_late_init_callback_error(*owner);
          throw std::runtime_error(std::string(message.data(), message.size()));
        }
        T result{};
        std::memcpy(&result, output.data(), sizeof(T));
        return result;
      });
}
}
void core_graph_set_init_callback(poplar::Graph &graph,
    const poplar::VertexRef &vertex, rust::Str field, std::uint8_t code,
    std::size_t state) {
  switch (code) {
  case 0: throw std::invalid_argument("Poplar SDK does not link setInitCallback<bool>");
  case 3: register_late_init<std::int32_t>(graph, vertex, field, state); break;
  case 4: register_late_init<long>(graph, vertex, field, state); break;
  case 5: register_late_init<std::uint8_t>(graph, vertex, field, state); break;
  case 7: register_late_init<std::uint32_t>(graph, vertex, field, state); break;
  case 8: register_late_init<unsigned long>(graph, vertex, field, state); break;
  case 10: register_late_init<float>(graph, vertex, field, state); break;
  default: throw std::invalid_argument("unsupported Element code for setInitCallback");
  }
}
std::unique_ptr<poplar::Function> core_graph_add_function(poplar::Graph &graph,
    const poplar::program::Program &program) {
  return std::make_unique<poplar::Function>(graph.addFunction(program));
}
std::unique_ptr<poplar::FunctionBuffer> core_graph_add_function_buffer(poplar::Graph &graph,
    const poplar::Function &function, std::uint32_t mapping) {
  return std::make_unique<poplar::FunctionBuffer>(graph.addFunctionBuffer(function,
      static_cast<poplar::FunctionBufferMappingType>(mapping)));
}
std::unique_ptr<poplar::HostFunction> core_graph_add_host_function(poplar::Graph &graph,
    rust::Str handle, rust::Slice<const std::uint8_t> input_codes,
    rust::Slice<const std::size_t> input_sizes, rust::Slice<const std::uint8_t> output_codes,
    rust::Slice<const std::size_t> output_sizes) {
  if (input_codes.size() != input_sizes.size() || output_codes.size() != output_sizes.size())
    throw std::invalid_argument("host function argument type/count lengths differ");
  std::vector<std::tuple<poplar::Type, std::size_t>> inputs, outputs;
  inputs.reserve(input_codes.size()); outputs.reserve(output_codes.size());
  for (std::size_t i = 0; i < input_codes.size(); ++i) inputs.emplace_back(type_for(input_codes[i]), input_sizes[i]);
  for (std::size_t i = 0; i < output_codes.size(); ++i) outputs.emplace_back(type_for(output_codes[i]), output_sizes[i]);
  return std::make_unique<poplar::HostFunction>(graph.addHostFunction(to_std(handle), inputs, outputs));
}
std::unique_ptr<poplar::Tensor> core_graph_add_variable(poplar::Graph &g, std::uint8_t code,
    rust::Slice<const std::size_t> shape, std::uint32_t mapping) {
  auto type = type_for(code);
  auto dimensions = poplar::ArrayRef<std::size_t>(shape.data(), shape.size());
  if (mapping == 0) return std::make_unique<poplar::Tensor>(g.addVariable(type, dimensions));
  return std::make_unique<poplar::Tensor>(g.addVariable(type, dimensions, static_cast<poplar::VariableMappingMethod>(mapping)));
}
std::unique_ptr<poplar::Tensor> core_graph_add_variable_metadata(poplar::Graph &g, std::uint8_t code,
    const poplar::Tensor &metadata, rust::Slice<const std::size_t> shape, std::uint32_t mapping) {
  auto dimensions = poplar::ArrayRef<std::size_t>(shape.data(), shape.size());
  if (mapping == 0) return std::make_unique<poplar::Tensor>(g.addVariable(type_for(code), metadata, dimensions));
  return std::make_unique<poplar::Tensor>(g.addVariable(type_for(code), metadata, dimensions,
      static_cast<poplar::VariableMappingMethod>(mapping)));
}
std::unique_ptr<poplar::Tensor> core_graph_add_external_variable(poplar::Graph &g, std::uint8_t code,
    rust::Slice<const std::size_t> shape, rust::Str symbol) {
  auto dimensions = poplar::ArrayRef<std::size_t>(shape.data(), shape.size());
  return std::make_unique<poplar::Tensor>(g.addExternalVariable(type_for(code), dimensions,
      std::string(symbol.data(), symbol.size())));
}
std::unique_ptr<poplar::Tensor> core_graph_add_constant(poplar::Graph &g, std::uint8_t code,
    rust::Slice<const std::size_t> shape, rust::Slice<const std::uint8_t> bytes) {
  auto type = type_for(code);
  switch (code) {
  case 0: return std::make_unique<poplar::Tensor>(constant<bool>(g,type,shape,bytes));
  case 3: return std::make_unique<poplar::Tensor>(constant<std::int32_t>(g,type,shape,bytes));
  case 4: return std::make_unique<poplar::Tensor>(constant<long long>(g,type,shape,bytes));
  case 5: return std::make_unique<poplar::Tensor>(constant<std::uint8_t>(g,type,shape,bytes));
  case 7: return std::make_unique<poplar::Tensor>(constant<std::uint32_t>(g,type,shape,bytes));
  case 8: return std::make_unique<poplar::Tensor>(constant<std::uint64_t>(g,type,shape,bytes));
  case 10: return std::make_unique<poplar::Tensor>(constant<float>(g,type,shape,bytes));
  default: throw std::invalid_argument("unsupported Element code for addConstant");
  }
}
std::unique_ptr<poplar::Tensor> core_graph_add_constant_half(poplar::Graph &g,
    rust::Slice<const std::size_t> shape, rust::Slice<const std::uint8_t> bytes) {
  if (bytes.size() % sizeof(std::uint16_t))
    throw std::invalid_argument("Half constant byte length is not element aligned");
  auto values = std::make_unique<std::uint16_t[]>(bytes.size() / sizeof(std::uint16_t));
  if (!bytes.empty()) std::memcpy(values.get(), bytes.data(), bytes.size());
  return std::make_unique<poplar::Tensor>(g.addConstantHalf(
      poplar::HALF, poplar::ArrayRef<std::size_t>(shape.data(), shape.size()), values.get()));
}
template<class T> static poplar::Tensor constant_with_metadata(poplar::Graph &g, std::uint8_t code,
    const poplar::Tensor &metadata, rust::Slice<const std::size_t> shape,
    rust::Slice<const std::uint8_t> bytes) {
  if (bytes.size() % sizeof(T)) throw std::invalid_argument("constant byte length is not element aligned");
  auto values = std::make_unique<T[]>(bytes.size() / sizeof(T));
  if (!bytes.empty()) std::memcpy(values.get(), bytes.data(), bytes.size());
  return g.addConstant(type_for(code), metadata,
      poplar::ArrayRef<std::size_t>(shape.data(), shape.size()),
      poplar::ArrayRef<T>(values.get(), bytes.size() / sizeof(T)));
}
std::unique_ptr<poplar::Tensor> core_graph_add_constant_metadata(poplar::Graph &g, std::uint8_t code,
    const poplar::Tensor &metadata, rust::Slice<const std::size_t> shape,
    rust::Slice<const std::uint8_t> bytes) {
  switch (code) {
  case 0: return std::make_unique<poplar::Tensor>(constant_with_metadata<bool>(g,code,metadata,shape,bytes));
  case 3: return std::make_unique<poplar::Tensor>(constant_with_metadata<std::int32_t>(g,code,metadata,shape,bytes));
  case 4: return std::make_unique<poplar::Tensor>(constant_with_metadata<long long>(g,code,metadata,shape,bytes));
  case 5: return std::make_unique<poplar::Tensor>(constant_with_metadata<std::uint8_t>(g,code,metadata,shape,bytes));
  case 7: return std::make_unique<poplar::Tensor>(constant_with_metadata<std::uint32_t>(g,code,metadata,shape,bytes));
  case 8: return std::make_unique<poplar::Tensor>(constant_with_metadata<std::uint64_t>(g,code,metadata,shape,bytes));
  case 10: return std::make_unique<poplar::Tensor>(constant_with_metadata<float>(g,code,metadata,shape,bytes));
  default: throw std::invalid_argument("unsupported Element code for metadata addConstant");
  }
}
template<class T> static poplar::Tensor scalar_constant(poplar::Graph &g, const poplar::Type &type,
    rust::Slice<const std::size_t> shape, rust::Slice<const std::uint8_t> bytes,
    const poplar::Tensor *metadata) {
  if (bytes.size() != sizeof(T)) throw std::invalid_argument("scalar constant has wrong byte length");
  T value{}; std::memcpy(&value, bytes.data(), sizeof(T));
  auto dimensions = poplar::ArrayRef<std::size_t>(shape.data(), shape.size());
  return metadata ? g.addConstant(type, *metadata, dimensions, value) : g.addConstant(type, dimensions, value);
}
template<class T> static std::unique_ptr<poplar::Tensor> scalar_dispatch(poplar::Graph &g,
    std::uint8_t code, rust::Slice<const std::size_t> shape, rust::Slice<const std::uint8_t> bytes,
    const poplar::Tensor *metadata) {
  return std::make_unique<poplar::Tensor>(scalar_constant<T>(g, type_for(code), shape, bytes, metadata));
}
static std::unique_ptr<poplar::Tensor> dispatch_scalar(poplar::Graph &g, std::uint8_t code,
    rust::Slice<const std::size_t> shape, rust::Slice<const std::uint8_t> bytes,
    const poplar::Tensor *metadata) {
  switch(code) {
  case 0: return scalar_dispatch<bool>(g,code,shape,bytes,metadata);
  case 3: return scalar_dispatch<std::int32_t>(g,code,shape,bytes,metadata);
  case 4: return scalar_dispatch<long long>(g,code,shape,bytes,metadata);
  case 5: return scalar_dispatch<std::uint8_t>(g,code,shape,bytes,metadata);
  case 7: return scalar_dispatch<std::uint32_t>(g,code,shape,bytes,metadata);
  case 8: return scalar_dispatch<std::uint64_t>(g,code,shape,bytes,metadata);
  case 10: return scalar_dispatch<float>(g,code,shape,bytes,metadata);
  default: throw std::invalid_argument("unsupported Element code for scalar constant");
  }
}
std::unique_ptr<poplar::Tensor> core_graph_add_constant_scalar(poplar::Graph &g, std::uint8_t code,
    rust::Slice<const std::size_t> shape, rust::Slice<const std::uint8_t> value) {
  return dispatch_scalar(g,code,shape,value,nullptr);
}
std::unique_ptr<poplar::Tensor> core_graph_add_constant_scalar_metadata(poplar::Graph &g,
    std::uint8_t code, const poplar::Tensor &metadata, rust::Slice<const std::size_t> shape,
    rust::Slice<const std::uint8_t> value) {
  return dispatch_scalar(g,code,shape,value,&metadata);
}
std::unique_ptr<poplar::Tensor> core_graph_clone_typed(poplar::Graph &g, std::uint8_t code,
    const poplar::Tensor &t, std::uint32_t method) {
  return std::make_unique<poplar::Tensor>(g.clone(type_for(code), t, {},
      static_cast<poplar::TensorCloneMethod>(method)));
}
std::unique_ptr<poplar::Tensor> core_graph_clone_typed_metadata(poplar::Graph &g, std::uint8_t code,
    const poplar::Tensor &metadata, const poplar::Tensor &t, std::uint32_t method) {
  return std::make_unique<poplar::Tensor>(g.clone(type_for(code), metadata, t, {},
      static_cast<poplar::TensorCloneMethod>(method)));
}
std::unique_ptr<poplar::Tensor> core_graph_clone_n_typed(poplar::Graph &g, std::uint8_t code,
    const poplar::Tensor &t, std::size_t count, std::uint32_t method, std::uint32_t duplication) {
  return std::make_unique<poplar::Tensor>(g.cloneN(type_for(code), t, count, {},
      static_cast<poplar::TensorCloneMethod>(method),
      static_cast<poplar::TensorCloneDuplicationMethod>(duplication)));
}
std::unique_ptr<poplar::Tensor> core_graph_clone_n_typed_metadata(poplar::Graph &g, std::uint8_t code,
    const poplar::Tensor &metadata, const poplar::Tensor &t, std::size_t count,
    std::uint32_t method, std::uint32_t duplication) {
  return std::make_unique<poplar::Tensor>(g.cloneN(type_for(code), metadata, t, count, {},
      static_cast<poplar::TensorCloneMethod>(method),
      static_cast<poplar::TensorCloneDuplicationMethod>(duplication)));
}
std::unique_ptr<poplar::Tensor> core_graph_clone(poplar::Graph &g, const poplar::Tensor &t,
    std::uint8_t code, std::size_t count) {
  (void)code;
  if (count == 1) return std::make_unique<poplar::Tensor>(g.clone(t));
  return std::make_unique<poplar::Tensor>(g.cloneN(t, count));
}
} }
