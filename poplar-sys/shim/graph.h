#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "rust/cxx.h"
#include <poplar/DataStream.hpp>
#include <poplar/Device.hpp>
#include <poplar/Engine.hpp>
#include <poplar/Graph.hpp>
#include <poplar/GraphElements.hpp>
#include <poplar/Program.hpp>
#include <poplar/Target.hpp>
#include <poplar/Tensor.hpp>

namespace poplar_shim {

bool device_attach(const poplar::Device &device);
void device_detach(const poplar::Device &device);
rust::String target_arch(const poplar::Target &target);

std::unique_ptr<poplar::Graph> graph_new(const poplar::Device &device);
std::unique_ptr<poplar::Tensor> graph_add_variable(poplar::Graph &graph, rust::Str name,
                                                   rust::Slice<const std::size_t> shape);
void graph_set_tile_mapping(poplar::Graph &graph, const poplar::Tensor &tensor, std::uint32_t tile);
void graph_create_host_write(poplar::Graph &graph, rust::Str handle, const poplar::Tensor &tensor);
void graph_create_host_read(poplar::Graph &graph, rust::Str handle, const poplar::Tensor &tensor);
bool graph_add_codelets(poplar::Graph &graph, rust::Str path);
std::unique_ptr<poplar::ComputeSet> graph_add_compute_set(poplar::Graph &graph);
std::unique_ptr<poplar::VertexRef> graph_add_vertex(poplar::Graph &graph,
                                                    const poplar::ComputeSet &set,
                                                    rust::Str vertex_type);
void graph_connect_vertex(poplar::Graph &graph, poplar::VertexRef &vertex, rust::Str field,
                          const poplar::Tensor &tensor);
void graph_set_vertex_tile(poplar::Graph &graph, const poplar::VertexRef &vertex, std::uint32_t tile);
std::unique_ptr<poplar::DataStream> graph_add_host_to_device_fifo(poplar::Graph &graph,
                                                                  rust::Str handle, std::size_t n);
std::unique_ptr<poplar::DataStream> graph_add_device_to_host_fifo(poplar::Graph &graph,
                                                                  rust::Str handle, std::size_t n);

std::unique_ptr<poplar::program::Sequence> sequence_new();
void sequence_add_copy(poplar::program::Sequence &seq, const poplar::Tensor &src,
                       const poplar::Tensor &dst);
void sequence_add_execute(poplar::program::Sequence &seq, const poplar::ComputeSet &set);
void sequence_copy_from_stream(poplar::program::Sequence &seq, const poplar::DataStream &stream,
                               const poplar::Tensor &dst);
void sequence_copy_to_stream(poplar::program::Sequence &seq, const poplar::Tensor &src,
                             const poplar::DataStream &stream);

std::unique_ptr<poplar::Engine> engine_compile(const poplar::Graph &graph,
                                               const poplar::program::Sequence &seq);
void engine_load(poplar::Engine &engine, const poplar::Device &device);
void engine_run(poplar::Engine &engine, std::uint32_t program);
void engine_write_f32(poplar::Engine &engine, rust::Str handle, rust::Slice<const float> data);
void engine_read_f32(poplar::Engine &engine, rust::Str handle, rust::Slice<float> data);
void engine_connect_stream_f32(poplar::Engine &engine, rust::Str handle, rust::Slice<float> data);

} // namespace poplar_shim

namespace poplar_shim {

// Element type codes shared with rust/poplar/src/element.rs. Unknown codes throw std::invalid_argument.
poplar::Type element_type(std::uint8_t code);
std::unique_ptr<poplar::Tensor> graph_add_variable_typed(poplar::Graph &graph, rust::Str name,
                                                         std::uint8_t code,
                                                         rust::Slice<const std::size_t> shape);
std::unique_ptr<poplar::DataStream> graph_add_host_to_device_fifo_typed(poplar::Graph &graph,
                                                                        rust::Str handle,
                                                                        std::uint8_t code,
                                                                        std::size_t n);
std::unique_ptr<poplar::DataStream> graph_add_device_to_host_fifo_typed(poplar::Graph &graph,
                                                                        rust::Str handle,
                                                                        std::uint8_t code,
                                                                        std::size_t n);
void engine_write_bytes(poplar::Engine &engine, rust::Str handle, rust::Slice<const std::uint8_t> data);
void engine_read_bytes(poplar::Engine &engine, rust::Str handle, rust::Slice<std::uint8_t> data);
void engine_connect_stream_bytes(poplar::Engine &engine, rust::Str handle,
                                 rust::Slice<std::uint8_t> data);

} // namespace poplar_shim

namespace poplar_shim {

// Opaque list of tensors used for vertex fields that take ArrayRef<Tensor>.
struct TensorList {
  std::vector<poplar::Tensor> items;
};

std::unique_ptr<TensorList> tensor_list_new();
void tensor_list_push(TensorList &list, const poplar::Tensor &tensor);
std::size_t tensor_list_len(const TensorList &list);
void graph_connect_list(poplar::Graph &graph, poplar::VertexRef &vertex, rust::Str field,
                        const TensorList &list);

} // namespace poplar_shim

namespace poplar_shim {

// Tensor introspection and view ops (T1). Views are new tensors on the same graph.
rust::Vec<std::size_t> tensor_shape(const poplar::Tensor &tensor);
std::size_t tensor_rank(const poplar::Tensor &tensor);
std::size_t tensor_num_elements(const poplar::Tensor &tensor);
bool tensor_is_contiguous(const poplar::Tensor &tensor);
rust::String tensor_element_type(const poplar::Tensor &tensor);
std::unique_ptr<poplar::Tensor> tensor_flatten(const poplar::Tensor &tensor);
std::unique_ptr<poplar::Tensor> tensor_reshape(const poplar::Tensor &tensor,
                                               rust::Slice<const std::size_t> shape);
std::unique_ptr<poplar::Tensor> tensor_dim_shuffle(const poplar::Tensor &tensor,
                                                   rust::Slice<const std::uint32_t> permutation);
std::unique_ptr<poplar::Tensor> tensor_slice(const poplar::Tensor &tensor, std::size_t begin,
                                             std::size_t end, std::uint32_t dimension);

} // namespace poplar_shim

namespace poplar_shim {

std::unique_ptr<poplar::Tensor> tensor_expand(const poplar::Tensor &tensor,
                                              rust::Slice<const std::size_t> indices);
std::unique_ptr<poplar::Tensor> tensor_squeeze(const poplar::Tensor &tensor,
                                               rust::Slice<const std::size_t> indices);
std::unique_ptr<poplar::Tensor> tensor_index(const poplar::Tensor &tensor,
                                             rust::Slice<const std::size_t> indices);
std::unique_ptr<poplar::Tensor> tensor_sub_sample(const poplar::Tensor &tensor, std::uint32_t stride,
                                                  std::uint32_t dimension);
std::unique_ptr<poplar::Tensor> tensor_broadcast(const poplar::Tensor &tensor, std::uint32_t count,
                                                 std::uint32_t dimension);
std::unique_ptr<poplar::Tensor> tensor_reverse(const poplar::Tensor &tensor, std::uint32_t dimension);
std::unique_ptr<poplar::Tensor> tensor_subscript(const poplar::Tensor &tensor, std::size_t index);
std::unique_ptr<poplar::Tensor> tensor_slice_nd(const poplar::Tensor &tensor,
                                                rust::Slice<const std::size_t> begin,
                                                rust::Slice<const std::size_t> end);
std::unique_ptr<poplar::Tensor> tensor_list_concat(const TensorList &list, std::uint32_t dimension);

} // namespace poplar_shim
