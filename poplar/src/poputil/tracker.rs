//! `poputil::TensorUseTracker` (`poputil/TileMapping.hpp`).

use poplar_sys::bridge::poputil::ffi;
use poplar_sys::UniquePtr;

use super::ensure_on;
use crate::error::Error;
use crate::graph::{Graph, Tensor};

/// `TensorUseTracker::MappingMethod`. Codes are mapped in `shim/poputil.cc`. Default is `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MappingMethod {
    OptimizeHaloRegions,
    ConstrainMappingToUsedTiles,
    #[default]
    None,
}

impl MappingMethod {
    fn code(self) -> u8 {
        match self {
            Self::OptimizeHaloRegions => 0,
            Self::ConstrainMappingToUsedTiles => 1,
            Self::None => 2,
        }
    }
}

/// Owned `TensorUseTracker`. Moves into `merge` consume the other tracker.
pub struct TensorUseTracker {
    pub(crate) raw: UniquePtr<ffi::TensorUseTracker>,
}

impl TensorUseTracker {
    /// `TensorUseTracker(unsigned numTiles, unsigned startTile, bool ascendingMappingOrder)`.
    pub fn new(num_tiles: u32, start_tile: u32, ascending_mapping_order: bool) -> Result<Self, Error> {
        Ok(Self {
            raw: ffi::tensor_use_tracker_new(num_tiles, start_tile, ascending_mapping_order)?,
        })
    }

    /// `TensorUseTracker(const TensorUseTracker &)`.
    pub fn try_clone(&self) -> Result<Self, Error> {
        Ok(Self {
            raw: ffi::tensor_use_tracker_clone(&self.raw)?,
        })
    }

    /// `add(const Graph &, unsigned tile, const Tensor &)`.
    pub fn add(&mut self, graph: &Graph, tile: u32, t: &Tensor) -> Result<(), Error> {
        ensure_on(graph, &[t])?;
        let raw_graph = graph.cell.borrow();
        Ok(ffi::tensor_use_tracker_add(self.raw.pin_mut(), &raw_graph, tile, &t.raw)?)
    }

    /// `add(TensorUseTracker other)`: merges `other` into `self`.
    pub fn merge(&mut self, other: TensorUseTracker) -> Result<(), Error> {
        Ok(ffi::tensor_use_tracker_merge(self.raw.pin_mut(), other.raw)?)
    }

    /// `resolve(const Graph &, grain, minElementsPerTile, extendPartialUsage, mappingMethod)`.
    pub fn resolve(
        &mut self,
        graph: &Graph,
        grain_size: u32,
        min_elements_per_tile: u32,
        extend_partial_usage: bool,
        method: MappingMethod,
    ) -> Result<(), Error> {
        let raw_graph = graph.cell.borrow();
        Ok(ffi::tensor_use_tracker_resolve(
            self.raw.pin_mut(),
            &raw_graph,
            grain_size,
            min_elements_per_tile,
            extend_partial_usage,
            method.code(),
        )?)
    }

    /// `mapTensorsByUse(Graph &, grain, minElementsPerTile, extendPartialUsage, mappingMethod)`.
    pub fn map_tensors_by_use(
        &mut self,
        graph: &Graph,
        grain_size: u32,
        min_elements_per_tile: u32,
        extend_partial_usage: bool,
        method: MappingMethod,
    ) -> Result<(), Error> {
        let mut raw_graph = graph.cell.borrow_mut();
        Ok(ffi::tensor_use_tracker_map_by_use(
            self.raw.pin_mut(),
            raw_graph.pin_mut(),
            grain_size,
            min_elements_per_tile,
            extend_partial_usage,
            method.code(),
        )?)
    }

    /// `empty()`.
    pub fn is_empty(&self) -> Result<bool, Error> {
        Ok(ffi::tensor_use_tracker_is_empty(&self.raw)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_tracker_is_empty_and_clone_merges() {
        let mut tracker = TensorUseTracker::new(4, 0, true).expect("new");
        assert!(tracker.is_empty().expect("empty"));
        let copy = tracker.try_clone().expect("clone");
        tracker.merge(copy).expect("merge");
        assert!(tracker.is_empty().expect("still empty"));
    }
}
