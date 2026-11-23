//! `poplar::OptionFlags`: string key/value options passed to graph, engine and PopLibs calls.

use poplar_sys::{ffi, UniquePtr};

use crate::error::Error;

/// `poplar::OptionFlags`: string key/value engine and tool options.
pub struct OptionFlags {
    pub(crate) raw: UniquePtr<ffi::OptionFlags>,
}

impl OptionFlags {
    pub fn new() -> Self {
        Self {
            raw: ffi::new_option_flags(),
        }
    }

    pub fn set(&mut self, key: &str, value: &str) -> Result<(), Error> {
        Ok(ffi::option_flags_set(self.raw.pin_mut(), key, value)?)
    }

    pub(crate) fn raw(&self) -> &ffi::OptionFlags {
        &self.raw
    }
}

impl Default for OptionFlags {
    fn default() -> Self {
        Self::new()
    }
}
