//! Safe wrappers for Poplar graph element references.
use poplar_sys::bridge::core_types::ffi;
use poplar_sys::UniquePtr;

pub use super::{Function, FunctionBuffer, HostFunction};

/// Stable identifier of a vertex within its graph.
pub type VertexId = u32;

/// Reference to a vertex field, optionally selecting one field element.
pub struct FieldRef {
    pub(crate) raw: UniquePtr<ffi::FieldRef>,
}

impl FieldRef {
    /// Select an element from a vector field.
    pub fn index(&self, index: usize) -> Self {
        Self {
            raw: ffi::field_ref_index(&self.raw, index),
        }
    }

    pub fn is_indexed(&self) -> bool {
        ffi::field_ref_is_indexed(&self.raw)
    }

    pub fn index_value(&self) -> usize {
        ffi::field_ref_get_index(&self.raw)
    }
}

impl crate::graph::Vertex {
    pub fn id(&self) -> VertexId {
        ffi::vertex_ref_get_id(&self.raw)
    }

    /// Obtain a named field reference for use with graph connection APIs.
    pub fn field(&self, name: &str) -> FieldRef {
        FieldRef {
            raw: ffi::vertex_ref_field(&self.raw, name),
        }
    }
}

impl crate::graph::ComputeSet {
    pub fn id(&self) -> u32 {
        ffi::compute_set_get_id(&self.raw)
    }
}

impl PartialEq for crate::graph::ComputeSet {
    fn eq(&self, other: &Self) -> bool {
        ffi::compute_set_eq(&self.raw, &other.raw)
    }
}
impl Eq for crate::graph::ComputeSet {}
