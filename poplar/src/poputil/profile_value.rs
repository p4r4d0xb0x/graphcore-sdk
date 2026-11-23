//! `poputil/DebugInfo.hpp` `toProfileValue` overloads.
//! Each constructor is one C++ overload; `ProfileValue` is the core opaque type.

use poplar_sys::bridge::poputil::ffi as po;
use poplar_sys::UniquePtr;

use super::CloneMethod;
use crate::element::Element;
use crate::error::Error;
use crate::graph::{ComputeSet, Tensor};
use crate::options::OptionFlags;
use crate::program::Sequence;

/// `poplar::ProfileValue`, built by the matching `toProfileValue` overload.
pub struct ProfileValue {
    pub(crate) raw: UniquePtr<po::ProfileValue>,
}

impl ProfileValue {
    /// `toProfileValue(const int &)`.
    pub fn from_i32(value: i32) -> Result<Self, Error> {
        Ok(Self { raw: po::pv_i32(value)? })
    }

    /// `toProfileValue(const unsigned int &)`.
    pub fn from_u32(value: u32) -> Result<Self, Error> {
        Ok(Self { raw: po::pv_u32(value)? })
    }

    /// `toProfileValue(const unsigned long &)`.
    pub fn from_u64(value: u64) -> Result<Self, Error> {
        Ok(Self { raw: po::pv_u64(value)? })
    }

    /// `toProfileValue(const unsigned long long &)`.
    pub fn from_u64_long_long(value: u64) -> Result<Self, Error> {
        Ok(Self { raw: po::pv_u64_ll(value)? })
    }

    /// `toProfileValue(const long long &)`.
    pub fn from_i64_long_long(value: i64) -> Result<Self, Error> {
        Ok(Self { raw: po::pv_i64_ll(value)? })
    }

    /// `toProfileValue(const unsigned char &)`.
    pub fn from_u8(value: u8) -> Result<Self, Error> {
        Ok(Self { raw: po::pv_u8(value)? })
    }

    /// `toProfileValue(const bool &)`.
    pub fn from_bool(value: bool) -> Result<Self, Error> {
        Ok(Self { raw: po::pv_bool(value)? })
    }

    /// `toProfileValue(const float &)`.
    pub fn from_f32(value: f32) -> Result<Self, Error> {
        Ok(Self { raw: po::pv_f32(value)? })
    }

    /// `toProfileValue(const double &)`.
    pub fn from_f64(value: f64) -> Result<Self, Error> {
        Ok(Self { raw: po::pv_f64(value)? })
    }

    /// `toProfileValue(const std::string &)`.
    pub fn from_text(value: &str) -> Result<Self, Error> {
        Ok(Self { raw: po::pv_text(value)? })
    }

    /// `toProfileValue(const std::vector<bool> &)`.
    pub fn from_bool_slice(value: &[bool]) -> Result<Self, Error> {
        Ok(Self { raw: po::pv_bool_slice(value)? })
    }

    /// `toProfileValue(const poplar::ComputeSet &)`.
    pub fn from_compute_set(set: &ComputeSet) -> Result<Self, Error> {
        Ok(Self { raw: po::pv_compute_set(&set.raw)? })
    }

    /// `toProfileValue(const poplar::OptionFlags &)`.
    pub fn from_option_flags(flags: &OptionFlags) -> Result<Self, Error> {
        Ok(Self { raw: po::pv_option_flags(flags.raw())? })
    }

    /// `toProfileValue(const poplar::program::Sequence &)`.
    pub fn from_sequence(seq: &Sequence) -> Result<Self, Error> {
        Ok(Self { raw: po::pv_sequence(&seq.raw)? })
    }

    /// `toProfileValue(const poplar::Tensor &)`.
    pub fn from_tensor(t: &Tensor) -> Result<Self, Error> {
        Ok(Self { raw: po::pv_tensor(&t.raw)? })
    }

    /// `toProfileValue(const poplar::Type &)`, with the type taken from `T`.
    pub fn from_type<T: Element>() -> Result<Self, Error> {
        Ok(Self { raw: po::pv_type(T::CODE)? })
    }

    /// `toProfileValue(const poplar::TensorCloneMethod &)`.
    pub fn from_clone_method(method: CloneMethod) -> Result<Self, Error> {
        Ok(Self { raw: po::pv_clone_method(method.code())? })
    }
    /// `toProfileValue(const poplar::program::Copy &)`: a `Copy` of `src` to `dst` named `debug_id`.
    pub fn from_copy(src: &Tensor, dst: &Tensor, debug_id: &str) -> Result<Self, Error> {
        Ok(Self {
            raw: po::pv_copy(&src.raw, &dst.raw, debug_id)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_and_text_values_construct() {
        assert!(ProfileValue::from_i32(3).is_ok());
        assert!(ProfileValue::from_u64(7).is_ok());
        assert!(ProfileValue::from_text("abc").is_ok());
        assert!(ProfileValue::from_bool_slice(&[true, false]).is_ok());
    }
}
