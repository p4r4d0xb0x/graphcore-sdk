#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "rust/cxx.h"
#include <poplar/Interval.hpp>
#include <poplar/Graph.hpp>
#include <poplar/Tensor.hpp>

namespace poplar_shim {

// Opaque list of intervals (a tile-mapping region set). Shared structs would clash with poplar::Interval.
struct IntervalList {
  std::vector<poplar::Interval> items;
};

std::unique_ptr<poplar::Interval> interval_new(std::size_t begin, std::size_t end);
std::size_t interval_begin(const poplar::Interval &interval);
std::size_t interval_end(const poplar::Interval &interval);
std::unique_ptr<IntervalList> interval_list_new();
void interval_list_push(IntervalList &list, const poplar::Interval &interval);
std::size_t interval_list_len(const IntervalList &list);
std::unique_ptr<poplar::Tensor> tensor_slice_interval(const poplar::Tensor &tensor,
                                                      const poplar::Interval &region,
                                                      std::uint32_t dimension);

} // namespace poplar_shim

namespace poplar_shim {

// Nested tile mapping (poplar::TileToTensorMapping = std::vector<std::vector<Interval>>), host-side value type.
struct TileMapping {
  std::vector<std::vector<poplar::Interval>> tiles;
};

std::unique_ptr<TileMapping> tile_mapping_new();
void tile_mapping_add(TileMapping &mapping, std::size_t tile, std::size_t begin, std::size_t end);
std::size_t tile_mapping_num_tiles(const TileMapping &mapping);
std::size_t tile_mapping_intervals_on_tile(const TileMapping &mapping, std::size_t tile);
void graph_set_tile_mapping_nested(poplar::Graph &graph, const poplar::Tensor &tensor,
                                   const TileMapping &mapping);
std::unique_ptr<TileMapping> graph_get_tile_mapping(poplar::Graph &graph, const poplar::Tensor &tensor);

} // namespace poplar_shim
