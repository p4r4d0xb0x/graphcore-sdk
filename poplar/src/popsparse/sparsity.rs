//! Host-side sparsity descriptors (`popsparse/SparsityParams.hpp`). `PartialEq`/`PartialOrd` are derived
//! here and cross-checked against the C++ `operator==` / `operator<` in the tests below. `operator<<` text
//! comes from C++ through `to_cpp_string`.

use std::fmt;

use poplar_sys::bridge::popsparse::ffi;

use super::write_cpp_text;
use crate::error::Error;

/// `popsparse::dynamic::SparsityStructure`. Poplar 3.3.0 declares only `Unstructured`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SparsityStructure {
    Unstructured,
}

/// `popsparse::dynamic::SparsityType`, derived from the block size: a 1x1 block is `Element`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SparsityType {
    Element,
    Block,
}

/// `popsparse::dynamic::SparsityParams`. `!=` is `!(==)` through `PartialEq`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SparsityParams {
    structure: SparsityStructure,
    block_dimensions: [usize; 2],
}

impl SparsityParams {
    /// C++ `SparsityParams(type, structure, blockDimensions)`. The C++ `type` argument is ignored by
    /// Poplar and derived from `block_dimensions`, so it is not a parameter here.
    pub fn new(structure: SparsityStructure, block_dimensions: [usize; 2]) -> Self {
        Self {
            structure,
            block_dimensions,
        }
    }

    pub fn structure(&self) -> SparsityStructure {
        self.structure
    }

    pub fn block_dimensions(&self) -> [usize; 2] {
        self.block_dimensions
    }

    pub fn sparsity_type(&self) -> SparsityType {
        if self.block_dimensions[0] * self.block_dimensions[1] == 1 {
            SparsityType::Element
        } else {
            SparsityType::Block
        }
    }

    /// C++ `operator<<(std::ostream&, const SparsityParams&)`.
    pub fn to_cpp_string(&self) -> Result<String, Error> {
        let [rows, cols] = self.block_dimensions;
        Ok(ffi::sparsity_params_to_string(rows, cols)?)
    }
}

impl SparsityType {
    fn code(self) -> u8 {
        match self {
            Self::Element => 0,
            Self::Block => 1,
        }
    }

    /// C++ `operator<<(std::ostream&, const SparsityType&)`.
    pub fn to_cpp_string(self) -> Result<String, Error> {
        Ok(ffi::sparsity_type_to_string(self.code())?)
    }
}

impl SparsityStructure {
    fn code(self) -> u8 {
        match self {
            Self::Unstructured => 0,
        }
    }

    /// C++ `operator<<(std::ostream&, const SparsityStructure&)`.
    pub fn to_cpp_string(self) -> Result<String, Error> {
        Ok(ffi::sparsity_structure_to_string(self.code())?)
    }
}

impl Default for SparsityParams {
    fn default() -> Self {
        Self::new(SparsityStructure::Unstructured, [1, 1])
    }
}

impl fmt::Display for SparsityParams {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_cpp_text(f, self.to_cpp_string())
    }
}

impl fmt::Display for SparsityType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_cpp_text(f, (*self).to_cpp_string())
    }
}

impl fmt::Display for SparsityStructure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_cpp_text(f, (*self).to_cpp_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLES: [[usize; 2]; 6] = [[1, 1], [1, 2], [2, 1], [2, 2], [4, 2], [2, 4]];

    #[test]
    fn unit_block_is_element_sparsity() {
        let params = SparsityParams::new(SparsityStructure::Unstructured, [1, 1]);
        assert_eq!(params.sparsity_type(), SparsityType::Element);
    }

    #[test]
    fn larger_block_is_block_sparsity() {
        let params = SparsityParams::new(SparsityStructure::Unstructured, [4, 2]);
        assert_eq!(params.sparsity_type(), SparsityType::Block);
        assert_eq!(params.block_dimensions(), [4, 2]);
    }

    #[test]
    fn default_matches_cpp_defaults() {
        let params = SparsityParams::default();
        assert_eq!(params.block_dimensions(), [1, 1]);
        assert_eq!(params.structure(), SparsityStructure::Unstructured);
    }

    #[test]
    fn equality_and_ordering_match_cpp_operators() {
        for a in SAMPLES {
            for b in SAMPLES {
                let rust_a = SparsityParams::new(SparsityStructure::Unstructured, a);
                let rust_b = SparsityParams::new(SparsityStructure::Unstructured, b);
                assert_eq!(
                    rust_a == rust_b,
                    ffi::sparsity_params_eq(a[0], a[1], b[0], b[1]),
                    "operator== for {a:?} vs {b:?}"
                );
                assert_eq!(
                    rust_a < rust_b,
                    ffi::sparsity_params_lt(a[0], a[1], b[0], b[1]),
                    "operator< for {a:?} vs {b:?}"
                );
            }
        }
    }

    #[test]
    fn cpp_text_is_available_for_params_and_enums() {
        let params = SparsityParams::default();
        assert!(!params.to_cpp_string().expect("operator<< params").is_empty());
        assert!(!SparsityType::Element.to_cpp_string().expect("operator<< type").is_empty());
        assert!(!SparsityStructure::Unstructured
            .to_cpp_string()
            .expect("operator<< structure")
            .is_empty());
    }
}

#[cfg(test)]
mod display_cpp_text_tests {
    use super::*;

    #[test]
    fn sparsity_display_matches_cpp_text() {
        let text = SparsityType::Element.to_cpp_string().expect("cpp text");
        assert!(!text.is_empty());
        assert_eq!(SparsityType::Element.to_string(), text);
        let structure = SparsityStructure::Unstructured.to_cpp_string().expect("cpp text");
        assert_eq!(SparsityStructure::Unstructured.to_string(), structure);
    }
}
