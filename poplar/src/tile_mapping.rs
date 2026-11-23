//! Nested tile mapping (`poplar::Graph::TileToTensorMapping`): for each tile, the intervals of a
//! tensor it holds.

use poplar_sys::{ffi, UniquePtr};

use crate::error::Error;

pub struct TileMapping {
    pub(crate) raw: UniquePtr<ffi::TileMapping>,
}

impl TileMapping {
    pub fn new() -> Result<Self, Error> {
        Ok(Self {
            raw: ffi::tile_mapping_new()?,
        })
    }

    /// Adds the interval `begin..end` to `tile`'s mapping. Tiles are created up to `tile` as needed.
    pub fn add(&mut self, tile: usize, begin: usize, end: usize) -> Result<(), Error> {
        if begin > end {
            return Err(Error::invalid_input("TileMapping::add: begin is greater than end"));
        }
        Ok(ffi::tile_mapping_add(self.raw.pin_mut(), tile, begin, end)?)
    }

    /// Number of tiles covered (one past the highest tile index used).
    pub fn num_tiles(&self) -> Result<usize, Error> {
        Ok(ffi::tile_mapping_num_tiles(&self.raw)?)
    }

    pub fn intervals_on_tile(&self, tile: usize) -> Result<usize, Error> {
        Ok(ffi::tile_mapping_intervals_on_tile(&self.raw, tile)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_creates_tiles_and_counts_intervals() {
        let mut mapping = TileMapping::new().expect("mapping");
        mapping.add(2, 0, 4).expect("add");
        mapping.add(2, 4, 8).expect("add");
        assert_eq!(mapping.num_tiles().expect("tiles"), 3);
        assert_eq!(mapping.intervals_on_tile(2).expect("intervals"), 2);
        assert_eq!(mapping.intervals_on_tile(0).expect("empty tile"), 0);
    }

    #[test]
    fn tile_outside_mapping_is_an_error() {
        let mapping = TileMapping::new().expect("mapping");
        assert!(mapping.intervals_on_tile(7).is_err());
    }

    #[test]
    fn inverted_interval_is_rejected_before_ffi() {
        let mut mapping = TileMapping::new().expect("mapping");
        assert!(mapping.add(0, 5, 2).is_err());
    }
}
