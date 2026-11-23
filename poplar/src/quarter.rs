//! `poplar::QuarterMetadata`: format and scale metadata for the FP8 (`QUARTER`) element type.

use poplar_sys::{ffi, UniquePtr};

use crate::error::Error;

/// Opaque Poplar quarter metadata (format and scale for quarter tensors).
pub struct QuarterMetadata {
    // Read by the Quarter Element family (next round); allowed until then.
    #[allow(dead_code)]
    pub(crate) raw: UniquePtr<ffi::QuarterMetadata>,
}

impl QuarterMetadata {
    /// Default-constructed metadata (`poplar::QuarterMetadata()`).
    pub fn new() -> Result<Self, Error> {
        Ok(Self {
            raw: ffi::quarter_metadata_new()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_quarter_metadata_constructs_on_host() {
        assert!(QuarterMetadata::new().is_ok());
    }
}
