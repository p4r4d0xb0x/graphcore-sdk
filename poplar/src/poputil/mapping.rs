//! Nested tile mappings and interval regions (`poputil/TileMapping.hpp`, `poputil/Util.hpp`).
//! `TileToTensorMapping` is the core `TileMapping`; regions are the core `IntervalList`.

use poplar_sys::bridge::poputil::ffi as po;
use poplar_sys::UniquePtr;

use super::ensure_on;
use crate::device::Target;
use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, Tensor};
use crate::interval::IntervalList;
use crate::tile_mapping::TileMapping;

/// `calcLinearTileMapping(const Graph &, std::vector<std::size_t>, unsigned, unsigned)`.
pub fn calc_linear_tile_mapping(
    graph: &Graph,
    shape: &[usize],
    min_elements_per_tile: u32,
    grain_size: u32,
) -> Result<TileMapping, Error> {
    let raw_graph = graph.cell.borrow();
    Ok(TileMapping {
        raw: po::calc_linear_tile_mapping_graph(&raw_graph, shape, min_elements_per_tile, grain_size)?,
    })
}

/// `calcLinearTileMapping(const Target &, std::vector<std::size_t>, unsigned, unsigned)`.
pub fn calc_linear_tile_mapping_target(
    target: &Target<'_>,
    shape: &[usize],
    min_elements_per_tile: u32,
    grain_size: u32,
) -> Result<TileMapping, Error> {
    Ok(TileMapping {
        raw: po::calc_linear_tile_mapping_target(target.raw(), shape, min_elements_per_tile, grain_size)?,
    })
}

/// `calcLinearTileMapping(const Graph &, const Tensor &, unsigned offset, bool ascending)`.
pub fn calc_linear_tile_mapping_tensor(
    graph: &Graph,
    t: &Tensor,
    offset: u32,
    ascending: bool,
) -> Result<TileMapping, Error> {
    ensure_on(graph, &[t])?;
    let raw_graph = graph.cell.borrow();
    Ok(TileMapping {
        raw: po::calc_linear_tile_mapping_tensor(&raw_graph, &t.raw, offset, ascending)?,
    })
}

/// `calcLinearTileMapping(const Target &, shape, Type, unsigned, bool)`. The element type comes from `T`.
pub fn calc_linear_tile_mapping_typed<T: Element>(
    target: &Target<'_>,
    shape: &[usize],
    offset: u32,
    ascending: bool,
) -> Result<TileMapping, Error> {
    Ok(TileMapping {
        raw: po::calc_linear_tile_mapping_typed(target.raw(), shape, T::CODE, offset, ascending)?,
    })
}

/// `calcLinearTileMappingAndNewOffset`: the mapping and the new offset (the pair's `unsigned`).
pub fn calc_linear_tile_mapping_and_new_offset(
    graph: &Graph,
    t: &Tensor,
    offset: u32,
) -> Result<(TileMapping, u32), Error> {
    ensure_on(graph, &[t])?;
    let raw_graph = graph.cell.borrow();
    let mut new_offset = 0_u32;
    let raw = po::calc_linear_tile_mapping_and_new_offset(&raw_graph, &t.raw, offset, &mut new_offset)?;
    Ok((TileMapping { raw }, new_offset))
}

/// `getTileImbalance(const TileToTensorMapping &, unsigned, unsigned)`.
pub fn tile_imbalance_of_mapping(mapping: &TileMapping, min_elements_per_tile: u32, grain_size: u32) -> Result<u32, Error> {
    Ok(po::tile_imbalance_of_mapping(&mapping.raw, min_elements_per_tile, grain_size)?)
}

/// `mergeAdjacentRegions(std::vector<Interval> &)`.
pub fn merge_adjacent_regions(list: &mut IntervalList) -> Result<(), Error> {
    Ok(po::merge_adjacent_regions_flat(list.raw.pin_mut())?)
}

/// `mergeAdjacentRegions(std::vector<std::vector<Interval>> &)`.
pub fn merge_adjacent_regions_nested(mapping: &mut TileMapping) -> Result<(), Error> {
    Ok(po::merge_adjacent_regions_nested(mapping.raw.pin_mut())?)
}

/// `flattenIntervals(const std::vector<std::vector<Interval>> &)`.
pub fn flatten_intervals(mapping: &TileMapping) -> Result<IntervalList, Error> {
    Ok(IntervalList {
        raw: po::flatten_intervals(&mapping.raw)?,
    })
}

/// `splitRegions(const std::vector<Interval> &, grain, maxPartitions, minElems, maxElems, maxPerRegion)`.
pub fn split_regions(
    regions: &IntervalList,
    grain_size: u32,
    max_partitions: u32,
    min_elements: u32,
    max_elements: u32,
    max_per_region: u32,
) -> Result<TileMapping, Error> {
    Ok(TileMapping {
        raw: po::split_regions_flat(&regions.raw, grain_size, max_partitions, min_elements, max_elements, max_per_region)?,
    })
}

/// `splitRegionsBetweenWorkers(const Target &, const std::vector<Interval> &, ...)`.
pub fn split_regions_between_workers(
    target: &Target<'_>,
    regions: &IntervalList,
    grain_size: u32,
    min_elements: u32,
    max_elements: u32,
    max_per_region: u32,
) -> Result<TileMapping, Error> {
    Ok(TileMapping {
        raw: po::split_regions_between_workers_flat(
            target.raw(),
            &regions.raw,
            grain_size,
            min_elements,
            max_elements,
            max_per_region,
        )?,
    })
}

/// `splitRegions(const std::vector<std::vector<Interval>> &, ...)`: three-level result.
pub fn split_regions_nested(
    regions: &TileMapping,
    grain_size: u32,
    max_partitions: u32,
    min_elements: u32,
    max_elements: u32,
    max_per_region: u32,
) -> Result<RegionGroups, Error> {
    Ok(RegionGroups {
        raw: po::split_regions_nested(&regions.raw, grain_size, max_partitions, min_elements, max_elements, max_per_region)?,
    })
}

/// `splitRegionsBetweenWorkers(const Target &, const std::vector<std::vector<Interval>> &, ...)`: three-level result.
pub fn split_regions_between_workers_nested(
    target: &Target<'_>,
    regions: &TileMapping,
    grain_size: u32,
    min_elements: u32,
    max_elements: u32,
    max_per_region: u32,
) -> Result<RegionGroups, Error> {
    Ok(RegionGroups {
        raw: po::split_regions_between_workers_nested(
            target.raw(),
            &regions.raw,
            grain_size,
            min_elements,
            max_elements,
            max_per_region,
        )?,
    })
}

/// `intervalSequenceNumElements(const std::vector<std::vector<Interval>> &)`.
pub fn interval_sequence_num_elements(mapping: &TileMapping) -> Result<usize, Error> {
    Ok(po::interval_sequence_num_elements(&mapping.raw)?)
}

/// `calculateUnshufflingIntervals(const std::vector<Interval> &)`.
pub fn calculate_unshuffling_intervals(list: &IntervalList) -> Result<IntervalList, Error> {
    Ok(IntervalList {
        raw: po::calculate_unshuffling_intervals(&list.raw)?,
    })
}

/// Three-level grouping of regions (`std::vector<std::vector<std::vector<Interval>>>`).
pub struct RegionGroups {
    raw: UniquePtr<po::RegionGroups>,
}

impl RegionGroups {
    /// Number of groups (the outer vector).
    pub fn len(&self) -> Result<usize, Error> {
        Ok(po::region_groups_len(&self.raw)?)
    }

    /// Copies group `index` as a nested mapping.
    pub fn mapping(&self, index: usize) -> Result<TileMapping, Error> {
        Ok(TileMapping {
            raw: po::region_groups_mapping(&self.raw, index)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval::Interval;

    fn list_of(ranges: &[(usize, usize)]) -> IntervalList {
        let mut list = IntervalList::new().expect("list");
        for &(begin, end) in ranges {
            let interval = Interval::new(begin, end).expect("interval");
            list.push(&interval).expect("push");
        }
        list
    }

    #[test]
    fn merge_joins_touching_intervals() {
        let mut list = list_of(&[(0, 2), (2, 4)]);
        merge_adjacent_regions(&mut list).expect("merge");
        assert_eq!(list.len().expect("len"), 1);
    }

    #[test]
    fn split_regions_keeps_every_element() {
        let regions = list_of(&[(0, 10)]);
        let mapping = split_regions(&regions, 1, 2, 0, u32::MAX, u32::MAX).expect("split");
        assert_eq!(interval_sequence_num_elements(&mapping).expect("count"), 10);
    }
}
