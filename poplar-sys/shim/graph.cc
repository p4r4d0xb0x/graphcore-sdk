#include "graph.h"

#include <stdexcept>
#include <vector>

namespace poplar_shim {

namespace {
std::string to_std(rust::Str s) { return std::string(s.data(), s.size()); }
} // namespace

bool device_attach(const poplar::Device &device) { return device.attach(); }

void device_detach(const poplar::Device &device) { device.detach(); }

rust::String target_arch(const poplar::Target &target) {
  return rust::String(target.getTargetArchString().cloneAsString());
}

std::unique_ptr<poplar::Graph> graph_new(const poplar::Device &device) {
  return std::make_unique<poplar::Graph>(device);
}

std::unique_ptr<poplar::Tensor> graph_add_variable(poplar::Graph &graph, rust::Str name,
                                                   rust::Slice<const std::size_t> shape) {
  const std::vector<std::size_t> dims(shape.begin(), shape.end());
  const poplar::ArrayRef<std::size_t> dims_ref(dims.data(), dims.size());
  return std::make_unique<poplar::Tensor>(
      graph.addVariable(poplar::FLOAT, dims_ref, poplar::DebugContext(to_std(name))));
}

void graph_set_tile_mapping(poplar::Graph &graph, const poplar::Tensor &tensor, std::uint32_t tile) {
  graph.setTileMapping(tensor, tile);
}

void graph_create_host_write(poplar::Graph &graph, rust::Str handle, const poplar::Tensor &tensor) {
  graph.createHostWrite(to_std(handle), tensor);
}

void graph_create_host_read(poplar::Graph &graph, rust::Str handle, const poplar::Tensor &tensor) {
  graph.createHostRead(to_std(handle), tensor);
}

bool graph_add_codelets(poplar::Graph &graph, rust::Str path) {
  return graph.addCodelets(to_std(path), poplar::CodeletFileType::Object);
}

std::unique_ptr<poplar::ComputeSet> graph_add_compute_set(poplar::Graph &graph) {
  return std::make_unique<poplar::ComputeSet>(graph.addComputeSet());
}

std::unique_ptr<poplar::VertexRef> graph_add_vertex(poplar::Graph &graph,
                                                    const poplar::ComputeSet &set,
                                                    rust::Str vertex_type) {
  return std::make_unique<poplar::VertexRef>(graph.addVertex(set, to_std(vertex_type)));
}

void graph_connect_vertex(poplar::Graph &graph, poplar::VertexRef &vertex, rust::Str field,
                          const poplar::Tensor &tensor) {
  poplar::FieldRef field_ref = vertex[to_std(field)];
  graph.connect(field_ref, tensor);
}

void graph_set_vertex_tile(poplar::Graph &graph, const poplar::VertexRef &vertex, std::uint32_t tile) {
  graph.setTileMapping(vertex, tile);
}

std::unique_ptr<poplar::DataStream> graph_add_host_to_device_fifo(poplar::Graph &graph,
                                                                  rust::Str handle, std::size_t n) {
  return std::make_unique<poplar::DataStream>(
      graph.addHostToDeviceFIFO(to_std(handle), poplar::FLOAT, n));
}

std::unique_ptr<poplar::DataStream> graph_add_device_to_host_fifo(poplar::Graph &graph,
                                                                  rust::Str handle, std::size_t n) {
  return std::make_unique<poplar::DataStream>(
      graph.addDeviceToHostFIFO(to_std(handle), poplar::FLOAT, n));
}

std::unique_ptr<poplar::program::Sequence> sequence_new() {
  return std::make_unique<poplar::program::Sequence>();
}

void sequence_add_copy(poplar::program::Sequence &seq, const poplar::Tensor &src,
                       const poplar::Tensor &dst) {
  seq.add(poplar::program::Copy(src, dst));
}

void sequence_add_execute(poplar::program::Sequence &seq, const poplar::ComputeSet &set) {
  seq.add(poplar::program::Execute(set));
}

void sequence_copy_from_stream(poplar::program::Sequence &seq, const poplar::DataStream &stream,
                               const poplar::Tensor &dst) {
  seq.add(poplar::program::Copy(stream, dst));
}

void sequence_copy_to_stream(poplar::program::Sequence &seq, const poplar::Tensor &src,
                             const poplar::DataStream &stream) {
  seq.add(poplar::program::Copy(src, stream));
}

std::unique_ptr<poplar::Engine> engine_compile(const poplar::Graph &graph,
                                               const poplar::program::Sequence &seq) {
  const poplar::program::Program program = seq;
  return std::make_unique<poplar::Engine>(graph, program);
}

void engine_load(poplar::Engine &engine, const poplar::Device &device) { engine.load(device); }

void engine_run(poplar::Engine &engine, std::uint32_t program) { engine.run(program); }

void engine_write_f32(poplar::Engine &engine, rust::Str handle, rust::Slice<const float> data) {
  const void *begin = data.data();
  const void *end = data.data() + data.size();
  engine.writeTensor(to_std(handle), begin, end);
}

void engine_read_f32(poplar::Engine &engine, rust::Str handle, rust::Slice<float> data) {
  void *begin = data.data();
  void *end = data.data() + data.size();
  engine.readTensor(to_std(handle), begin, end);
}

void engine_connect_stream_f32(poplar::Engine &engine, rust::Str handle, rust::Slice<float> data) {
  void *begin = data.data();
  void *end = data.data() + data.size();
  engine.connectStream(to_std(handle), begin, end);
}

} // namespace poplar_shim

namespace poplar_shim {

poplar::Type element_type(std::uint8_t code) {
  switch (code) {
  case 0:
    return poplar::BOOL;
  case 1:
    return poplar::SIGNED_CHAR;
  case 2:
    return poplar::SHORT;
  case 3:
    return poplar::INT;
  case 4:
    return poplar::LONGLONG;
  case 5:
    return poplar::UNSIGNED_CHAR;
  case 6:
    return poplar::UNSIGNED_SHORT;
  case 7:
    return poplar::UNSIGNED_INT;
  case 8:
    return poplar::UNSIGNED_LONGLONG;
  case 9:
    return poplar::HALF;
  case 10:
    return poplar::FLOAT;
  default:
    throw std::invalid_argument("unknown element type code");
  }
}

std::unique_ptr<poplar::Tensor> graph_add_variable_typed(poplar::Graph &graph, rust::Str name,
                                                         std::uint8_t code,
                                                         rust::Slice<const std::size_t> shape) {
  const std::vector<std::size_t> dims(shape.begin(), shape.end());
  const poplar::ArrayRef<std::size_t> dims_ref(dims.data(), dims.size());
  return std::make_unique<poplar::Tensor>(
      graph.addVariable(element_type(code), dims_ref, poplar::DebugContext(to_std(name))));
}

std::unique_ptr<poplar::DataStream> graph_add_host_to_device_fifo_typed(poplar::Graph &graph,
                                                                        rust::Str handle,
                                                                        std::uint8_t code,
                                                                        std::size_t n) {
  return std::make_unique<poplar::DataStream>(
      graph.addHostToDeviceFIFO(to_std(handle), element_type(code), n));
}

std::unique_ptr<poplar::DataStream> graph_add_device_to_host_fifo_typed(poplar::Graph &graph,
                                                                        rust::Str handle,
                                                                        std::uint8_t code,
                                                                        std::size_t n) {
  return std::make_unique<poplar::DataStream>(
      graph.addDeviceToHostFIFO(to_std(handle), element_type(code), n));
}

void engine_write_bytes(poplar::Engine &engine, rust::Str handle, rust::Slice<const std::uint8_t> data) {
  const void *begin = data.data();
  const void *end = data.data() + data.size();
  engine.writeTensor(to_std(handle), begin, end);
}

void engine_read_bytes(poplar::Engine &engine, rust::Str handle, rust::Slice<std::uint8_t> data) {
  void *begin = data.data();
  void *end = data.data() + data.size();
  engine.readTensor(to_std(handle), begin, end);
}

void engine_connect_stream_bytes(poplar::Engine &engine, rust::Str handle,
                                 rust::Slice<std::uint8_t> data) {
  void *begin = data.data();
  void *end = data.data() + data.size();
  engine.connectStream(to_std(handle), begin, end);
}

} // namespace poplar_shim

namespace poplar_shim {

std::unique_ptr<TensorList> tensor_list_new() { return std::make_unique<TensorList>(); }

void tensor_list_push(TensorList &list, const poplar::Tensor &tensor) { list.items.push_back(tensor); }

std::size_t tensor_list_len(const TensorList &list) { return list.items.size(); }

void graph_connect_list(poplar::Graph &graph, poplar::VertexRef &vertex, rust::Str field,
                        const TensorList &list) {
  poplar::FieldRef field_ref = vertex[to_std(field)];
  graph.connect(field_ref, poplar::ArrayRef<poplar::Tensor>(list.items.data(), list.items.size()));
}

} // namespace poplar_shim

namespace poplar_shim {

rust::Vec<std::size_t> tensor_shape(const poplar::Tensor &tensor) {
  rust::Vec<std::size_t> out;
  for (std::size_t dim : tensor.shape()) {
    out.push_back(dim);
  }
  return out;
}

std::size_t tensor_rank(const poplar::Tensor &tensor) { return tensor.rank(); }

std::size_t tensor_num_elements(const poplar::Tensor &tensor) { return tensor.numElements(); }

bool tensor_is_contiguous(const poplar::Tensor &tensor) { return tensor.isContiguous(); }

rust::String tensor_element_type(const poplar::Tensor &tensor) {
  return rust::String(tensor.elementType().toString().cloneAsString());
}

std::unique_ptr<poplar::Tensor> tensor_flatten(const poplar::Tensor &tensor) {
  return std::make_unique<poplar::Tensor>(tensor.flatten());
}

std::unique_ptr<poplar::Tensor> tensor_reshape(const poplar::Tensor &tensor,
                                               rust::Slice<const std::size_t> shape) {
  const std::vector<std::size_t> dims(shape.begin(), shape.end());
  return std::make_unique<poplar::Tensor>(
      tensor.reshape(poplar::ArrayRef<std::size_t>(dims.data(), dims.size())));
}

std::unique_ptr<poplar::Tensor> tensor_dim_shuffle(const poplar::Tensor &tensor,
                                                   rust::Slice<const std::uint32_t> permutation) {
  const std::vector<unsigned> order(permutation.begin(), permutation.end());
  return std::make_unique<poplar::Tensor>(
      tensor.dimShuffle(poplar::ArrayRef<unsigned>(order.data(), order.size())));
}

std::unique_ptr<poplar::Tensor> tensor_slice(const poplar::Tensor &tensor, std::size_t begin,
                                             std::size_t end, std::uint32_t dimension) {
  return std::make_unique<poplar::Tensor>(tensor.slice(begin, end, dimension));
}

} // namespace poplar_shim

namespace poplar_shim {

namespace {
std::vector<std::size_t> to_dims(rust::Slice<const std::size_t> values) {
  return std::vector<std::size_t>(values.begin(), values.end());
}
} // namespace

std::unique_ptr<poplar::Tensor> tensor_expand(const poplar::Tensor &tensor,
                                              rust::Slice<const std::size_t> indices) {
  const auto dims = to_dims(indices);
  return std::make_unique<poplar::Tensor>(
      tensor.expand(poplar::ArrayRef<std::size_t>(dims.data(), dims.size())));
}

std::unique_ptr<poplar::Tensor> tensor_squeeze(const poplar::Tensor &tensor,
                                               rust::Slice<const std::size_t> indices) {
  const auto dims = to_dims(indices);
  return std::make_unique<poplar::Tensor>(
      tensor.squeeze(poplar::ArrayRef<std::size_t>(dims.data(), dims.size())));
}

std::unique_ptr<poplar::Tensor> tensor_index(const poplar::Tensor &tensor,
                                             rust::Slice<const std::size_t> indices) {
  const auto dims = to_dims(indices);
  return std::make_unique<poplar::Tensor>(
      tensor.index(poplar::ArrayRef<std::size_t>(dims.data(), dims.size())));
}

std::unique_ptr<poplar::Tensor> tensor_sub_sample(const poplar::Tensor &tensor, std::uint32_t stride,
                                                  std::uint32_t dimension) {
  return std::make_unique<poplar::Tensor>(tensor.subSample(stride, dimension));
}

std::unique_ptr<poplar::Tensor> tensor_broadcast(const poplar::Tensor &tensor, std::uint32_t count,
                                                 std::uint32_t dimension) {
  return std::make_unique<poplar::Tensor>(tensor.broadcast(count, dimension));
}

std::unique_ptr<poplar::Tensor> tensor_reverse(const poplar::Tensor &tensor, std::uint32_t dimension) {
  return std::make_unique<poplar::Tensor>(tensor.reverse(dimension));
}

std::unique_ptr<poplar::Tensor> tensor_subscript(const poplar::Tensor &tensor, std::size_t index) {
  return std::make_unique<poplar::Tensor>(tensor[index]);
}

std::unique_ptr<poplar::Tensor> tensor_slice_nd(const poplar::Tensor &tensor,
                                                rust::Slice<const std::size_t> begin,
                                                rust::Slice<const std::size_t> end) {
  const auto lo = to_dims(begin);
  const auto hi = to_dims(end);
  return std::make_unique<poplar::Tensor>(tensor.slice(
      poplar::ArrayRef<std::size_t>(lo.data(), lo.size()),
      poplar::ArrayRef<std::size_t>(hi.data(), hi.size())));
}

std::unique_ptr<poplar::Tensor> tensor_list_concat(const TensorList &list, std::uint32_t dimension) {
  return std::make_unique<poplar::Tensor>(poplar::concat(
      poplar::ArrayRef<poplar::Tensor>(list.items.data(), list.items.size()), dimension));
}

} // namespace poplar_shim
