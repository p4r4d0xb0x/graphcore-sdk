#include "interval.h"

namespace poplar_shim {

std::unique_ptr<poplar::Interval> interval_new(std::size_t begin, std::size_t end) {
  return std::make_unique<poplar::Interval>(begin, end);
}

std::size_t interval_begin(const poplar::Interval &interval) { return interval.begin(); }

std::size_t interval_end(const poplar::Interval &interval) { return interval.end(); }

std::unique_ptr<IntervalList> interval_list_new() { return std::make_unique<IntervalList>(); }

void interval_list_push(IntervalList &list, const poplar::Interval &interval) {
  list.items.push_back(interval);
}

std::size_t interval_list_len(const IntervalList &list) { return list.items.size(); }

std::unique_ptr<poplar::Tensor> tensor_slice_interval(const poplar::Tensor &tensor,
                                                      const poplar::Interval &region,
                                                      std::uint32_t dimension) {
  return std::make_unique<poplar::Tensor>(tensor.slice(region, dimension));
}

} // namespace poplar_shim

#include <stdexcept>

namespace poplar_shim {

std::unique_ptr<TileMapping> tile_mapping_new() { return std::make_unique<TileMapping>(); }

void tile_mapping_add(TileMapping &mapping, std::size_t tile, std::size_t begin, std::size_t end) {
  if (tile >= mapping.tiles.size()) {
    mapping.tiles.resize(tile + 1);
  }
  mapping.tiles[tile].push_back(poplar::Interval(begin, end));
}

std::size_t tile_mapping_num_tiles(const TileMapping &mapping) { return mapping.tiles.size(); }

std::size_t tile_mapping_intervals_on_tile(const TileMapping &mapping, std::size_t tile) {
  if (tile >= mapping.tiles.size()) {
    throw std::out_of_range("tile index is outside the mapping");
  }
  return mapping.tiles[tile].size();
}

void graph_set_tile_mapping_nested(poplar::Graph &graph, const poplar::Tensor &tensor,
                                   const TileMapping &mapping) {
  graph.setTileMapping(tensor, mapping.tiles);
}

std::unique_ptr<TileMapping> graph_get_tile_mapping(poplar::Graph &graph, const poplar::Tensor &tensor) {
  auto mapping = std::make_unique<TileMapping>();
  mapping->tiles = graph.getTileMapping(tensor);
  return mapping;
}

} // namespace poplar_shim
