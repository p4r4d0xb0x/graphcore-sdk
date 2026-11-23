//! Non-element-wise PopOps operators: casts, dynamic slicing, gather/scatter, sort, top-k,
//! histograms, one-hot encoding, padding, reductions, scaled adds, counted loops and callback-based
//! helpers.
mod generated;
pub use generated::*;
mod cast;
mod dynamic_slice;
mod zero;
mod scaled_add;
pub use cast::{cast_into, cast_with_output};
pub use dynamic_slice::{gather, sort_in_place, sort_key_value, sort_key_value_in_place, embedding_plan, multi_slice, multi_update, pad_f32, sort, SlicePlan};
pub use zero::zero_on_tile;
pub use scaled_add::{scaled_add_to_two_tensor_scales, scaled_subtract_from_two_tensor_scales, scaled_subtract_from_two_float_scales, scaled_add_to_tensor_scale, scaled_add_to_value, scaled_subtract_from_tensor_scale, scaled_subtract_from_value};

mod small;
pub use small::*;

mod batch2;
pub use batch2::*;

mod batch3;
pub use batch3::*;

mod batch4;
pub use batch4::*;

mod callbacks;
pub use callbacks::*;
