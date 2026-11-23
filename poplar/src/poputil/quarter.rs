//! Quarter (FP8) metadata tensors from `poputil/Util.hpp` (`QuarterMetadata::Format`).

use poplar_sys::bridge::poputil::ffi as po;

use super::ensure_on;
use crate::error::Error;
use crate::graph::{Graph, Tensor};

/// `poplar::QuarterMetadata::Format`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuarterFormat {
    /// 1 sign bit, 4 exponent bits, 3 mantissa bits.
    F143,
    /// 1 sign bit, 5 exponent bits, 2 mantissa bits.
    F152,
}

impl QuarterFormat {
    fn code(self) -> u8 {
        match self {
            Self::F143 => 0,
            Self::F152 => 1,
        }
    }
}

/// `createConstantMetadataTensor(Graph &, QuarterMetadata::Format, int)`.
pub fn create_constant_metadata_tensor(graph: &Graph, format: QuarterFormat, scale: i32) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = po::create_constant_metadata_tensor(raw_graph.pin_mut(), format.code(), scale)?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `createVariableMetadataTensor(Graph &, QuarterMetadata::Format, int)`.
pub fn create_variable_metadata_tensor(graph: &Graph, format: QuarterFormat, scale: i32) -> Result<Tensor, Error> {
    ensure_on(graph, &[])?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = po::create_variable_metadata_tensor(raw_graph.pin_mut(), format.code(), scale)?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}
