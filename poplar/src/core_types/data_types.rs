//! Poplar data types, type traits, and host/device conversion helpers.
use std::fmt;
use std::hash::{Hash, Hasher};

use poplar_sys::bridge::core_types::ffi;
use poplar_sys::UniquePtr;

use crate::error::Error;

/// Poplar's concrete device data type constants (Type.hpp).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u32)]
pub enum DeviceTypeKind {
    Bool = 0,
    Char = 1,
    UnsignedChar = 2,
    SignedChar = 3,
    UnsignedShort = 4,
    Short = 5,
    UnsignedInt = 6,
    Int = 7,
    UnsignedLong = 8,
    Long = 9,
    UnsignedLongLong = 10,
    LongLong = 11,
    Quarter = 12,
    QuarterMetadata = 13,
    Half = 14,
    Float = 15,
}

/// A Poplar `Type` value.
pub struct PoplarType {
    kind: DeviceTypeKind,
    raw: UniquePtr<ffi::Type>,
}

impl PoplarType {
    pub fn new(kind: DeviceTypeKind) -> Result<Self, Error> {
        Ok(Self {
            kind,
            raw: ffi::type_from_kind(kind as u32)?,
        })
    }

    /// Select the Poplar type corresponding to a supported host element type.
    pub fn for_element<T: crate::element::Element>() -> Result<Self, Error> {
        let kind = match T::CODE {
            0 => DeviceTypeKind::Bool,
            1 => DeviceTypeKind::SignedChar,
            2 => DeviceTypeKind::Short,
            3 => DeviceTypeKind::Int,
            4 => DeviceTypeKind::LongLong,
            5 => DeviceTypeKind::UnsignedChar,
            6 => DeviceTypeKind::UnsignedShort,
            7 => DeviceTypeKind::UnsignedInt,
            8 => DeviceTypeKind::UnsignedLongLong,
            9 => DeviceTypeKind::Half,
            10 => DeviceTypeKind::Float,
            _ => return Err(Error::invalid_input("unsupported Element type code")),
        };
        Self::new(kind)
    }

    pub fn kind(&self) -> DeviceTypeKind {
        self.kind
    }
    pub fn to_string(&self) -> String {
        ffi::type_to_string(&self.raw)
    }
    pub fn stream_string(&self) -> String {
        ffi::type_stream_string(&self.raw)
    }
    pub fn byte_width(&self) -> usize {
        ffi::type_byte_width(&self.raw)
    }
    pub fn hash_value(&self) -> usize {
        ffi::type_hash(&self.raw)
    }
    pub fn is_floating_point(&self) -> bool {
        ffi::type_is_floating_point(&self.raw)
    }
    pub fn requires_metadata(&self) -> bool {
        ffi::type_requires_metadata(&self.raw)
    }

    fn check_byte_len(&self, count: usize, bytes: usize) -> Result<(), Error> {
        let expected = count
            .checked_mul(self.byte_width())
            .ok_or_else(|| Error::invalid_input("type conversion byte length overflow"))?;
        if expected == bytes {
            Ok(())
        } else {
            Err(Error::invalid_input(
                "type conversion buffer length does not match element count",
            ))
        }
    }
}

impl Clone for PoplarType {
    fn clone(&self) -> Self {
        Self {
            kind: self.kind,
            raw: ffi::type_clone(&self.raw),
        }
    }
}
impl PartialEq for PoplarType {
    fn eq(&self, other: &Self) -> bool {
        ffi::type_equal(&self.raw, &other.raw)
    }
    fn ne(&self, other: &Self) -> bool {
        ffi::type_not_equal(&self.raw, &other.raw)
    }
}
impl Eq for PoplarType {}
impl PartialOrd for PoplarType {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        if self == other {
            Some(std::cmp::Ordering::Equal)
        } else if ffi::type_less(&self.raw, &other.raw) {
            Some(std::cmp::Ordering::Less)
        } else {
            Some(std::cmp::Ordering::Greater)
        }
    }
}
impl Hash for PoplarType {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_usize(self.hash_value());
    }
}
impl fmt::Display for PoplarType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.stream_string())
    }
}

/// Runtime size and arithmetic properties from Poplar `TypeTraits`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TypeTraits {
    pub size: usize,
    pub align: usize,
    pub is_integral: bool,
    pub is_float: bool,
    pub is_signed: bool,
    pub is_simple: bool,
    pub requires_metadata: bool,
}

pub fn type_traits(kind: DeviceTypeKind) -> Result<TypeTraits, Error> {
    let t = ffi::type_traits_for_kind(kind as u32)?;
    Ok(TypeTraits {
        size: t.size,
        align: t.align,
        is_integral: t.is_integral,
        is_float: t.is_float,
        is_signed: t.is_signed,
        is_simple: t.is_simple,
        requires_metadata: t.requires_metadata,
    })
}

/// Poplar TypeConversion's optimization metric.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum CostMetric {
    FormatDensity = 0,
    MeanSquareError = 1,
}

/// Quarter floating-point storage format.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum QuarterFormat {
    F143 = 0,
    F152 = 1,
}

/// Compare Poplar Half values by their stored bit patterns.
pub fn half_equal(lhs: crate::element::Half, rhs: crate::element::Half) -> bool {
    ffi::half_equal_bits(lhs.to_bits(), rhs.to_bits())
}

/// Compare Poplar Half values by their stored bit patterns.
pub fn half_not_equal(lhs: crate::element::Half, rhs: crate::element::Half) -> bool {
    ffi::half_not_equal_bits(lhs.to_bits(), rhs.to_bits())
}

fn quarter_metadata(raw: UniquePtr<ffi::QuarterMetadata>) -> crate::quarter::QuarterMetadata {
    crate::quarter::QuarterMetadata { raw }
}

pub fn convert_from_device_half(
    value: &PoplarType,
    src: &[u8],
    dst: &mut [crate::element::Half],
) -> Result<(), Error> {
    value.check_byte_len(dst.len(), src.len())?;
    let mut bits = vec![0_u16; dst.len()];
    ffi::convert_from_device_half(&value.raw, src, &mut bits)?;
    for (out, raw) in dst.iter_mut().zip(bits) {
        *out = crate::element::Half::from_bits(raw);
    }
    Ok(())
}

pub fn convert_from_device_half_with_metadata(
    value: &PoplarType,
    metadata: &crate::quarter::QuarterMetadata,
    src: &[u8],
    dst: &mut [crate::element::Half],
) -> Result<(), Error> {
    value.check_byte_len(dst.len(), src.len())?;
    let mut bits = vec![0_u16; dst.len()];
    ffi::convert_from_device_half_metadata(&value.raw, &metadata.raw, src, &mut bits)?;
    for (out, raw) in dst.iter_mut().zip(bits) {
        *out = crate::element::Half::from_bits(raw);
    }
    Ok(())
}

pub fn convert_from_device_float(
    value: &PoplarType,
    src: &[u8],
    dst: &mut [f32],
) -> Result<(), Error> {
    value.check_byte_len(dst.len(), src.len())?;
    Ok(ffi::convert_from_device_float(&value.raw, src, dst)?)
}

pub fn convert_from_device_float_with_metadata(
    value: &PoplarType,
    metadata: &crate::quarter::QuarterMetadata,
    src: &[u8],
    dst: &mut [f32],
) -> Result<(), Error> {
    value.check_byte_len(dst.len(), src.len())?;
    Ok(ffi::convert_from_device_float_metadata(
        &value.raw,
        &metadata.raw,
        src,
        dst,
    )?)
}

fn half_bits(src: &[crate::element::Half]) -> Vec<u16> {
    src.iter()
        .copied()
        .map(crate::element::Half::to_bits)
        .collect()
}

pub fn convert_to_device_half(
    value: &PoplarType,
    src: &[crate::element::Half],
    dst: &mut [u8],
) -> Result<(), Error> {
    value.check_byte_len(src.len(), dst.len())?;
    Ok(ffi::convert_to_device_half(
        &value.raw,
        &half_bits(src),
        dst,
    )?)
}

pub fn convert_to_device_half_with_metadata(
    value: &PoplarType,
    metadata: &crate::quarter::QuarterMetadata,
    src: &[crate::element::Half],
    dst: &mut [u8],
    nan_on_overflow: bool,
) -> Result<bool, Error> {
    value.check_byte_len(src.len(), dst.len())?;
    Ok(ffi::convert_to_device_half_metadata(
        &value.raw,
        &metadata.raw,
        &half_bits(src),
        dst,
        nan_on_overflow,
    )?)
}

pub fn convert_to_device_float(
    value: &PoplarType,
    src: &[f32],
    dst: &mut [u8],
) -> Result<(), Error> {
    value.check_byte_len(src.len(), dst.len())?;
    Ok(ffi::convert_to_device_float(&value.raw, src, dst)?)
}

pub fn convert_to_device_float_with_metadata(
    value: &PoplarType,
    metadata: &crate::quarter::QuarterMetadata,
    src: &[f32],
    dst: &mut [u8],
    nan_on_overflow: bool,
) -> Result<bool, Error> {
    value.check_byte_len(src.len(), dst.len())?;
    Ok(ffi::convert_to_device_float_metadata(
        &value.raw,
        &metadata.raw,
        src,
        dst,
        nan_on_overflow,
    )?)
}

pub fn convert_to_device_double(
    value: &PoplarType,
    src: &[f64],
    dst: &mut [u8],
) -> Result<(), Error> {
    value.check_byte_len(src.len(), dst.len())?;
    Ok(ffi::convert_to_device_double(&value.raw, src, dst)?)
}

pub fn convert_to_device_double_with_metadata(
    value: &PoplarType,
    metadata: &crate::quarter::QuarterMetadata,
    src: &[f64],
    dst: &mut [u8],
    nan_on_overflow: bool,
) -> Result<bool, Error> {
    value.check_byte_len(src.len(), dst.len())?;
    Ok(ffi::convert_to_device_double_metadata(
        &value.raw,
        &metadata.raw,
        src,
        dst,
        nan_on_overflow,
    )?)
}

pub fn calculate_metadata_half(
    value: &PoplarType,
    src: &[crate::element::Half],
    metric: CostMetric,
) -> Result<crate::quarter::QuarterMetadata, Error> {
    Ok(quarter_metadata(ffi::calculate_metadata_half(
        &value.raw,
        &half_bits(src),
        metric as u32,
    )?))
}

pub fn calculate_metadata_float(
    value: &PoplarType,
    src: &[f32],
    metric: CostMetric,
) -> Result<crate::quarter::QuarterMetadata, Error> {
    Ok(quarter_metadata(ffi::calculate_metadata_float(
        &value.raw,
        src,
        metric as u32,
    )?))
}

pub fn calculate_metadata_double(
    value: &PoplarType,
    src: &[f64],
    metric: CostMetric,
) -> Result<crate::quarter::QuarterMetadata, Error> {
    Ok(quarter_metadata(ffi::calculate_metadata_double(
        &value.raw,
        src,
        metric as u32,
    )?))
}

pub fn calculate_metadata_half_with_format(
    value: &PoplarType,
    src: &[crate::element::Half],
    format: QuarterFormat,
    metric: CostMetric,
) -> Result<crate::quarter::QuarterMetadata, Error> {
    Ok(quarter_metadata(ffi::calculate_metadata_half_format(
        &value.raw,
        &half_bits(src),
        format as u32,
        metric as u32,
    )?))
}

pub fn calculate_metadata_float_with_format(
    value: &PoplarType,
    src: &[f32],
    format: QuarterFormat,
    metric: CostMetric,
) -> Result<crate::quarter::QuarterMetadata, Error> {
    Ok(quarter_metadata(ffi::calculate_metadata_float_format(
        &value.raw,
        src,
        format as u32,
        metric as u32,
    )?))
}

pub fn calculate_metadata_double_with_format(
    value: &PoplarType,
    src: &[f64],
    format: QuarterFormat,
    metric: CostMetric,
) -> Result<crate::quarter::QuarterMetadata, Error> {
    Ok(quarter_metadata(ffi::calculate_metadata_double_format(
        &value.raw,
        src,
        format as u32,
        metric as u32,
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::hash_map::DefaultHasher;

    #[test]
    fn type_values_round_trip_and_hash_consistently() {
        let ty = PoplarType::new(DeviceTypeKind::Float).expect("Float Type");
        let cloned = ty.clone();
        assert!(ty == cloned);
        assert_eq!(ty.to_string(), ty.stream_string());
        assert!(!ty.to_string().is_empty());
        assert!(ty.is_floating_point());
        let mut a = DefaultHasher::new();
        let mut b = DefaultHasher::new();
        ty.hash(&mut a);
        cloned.hash(&mut b);
        assert_eq!(a.finish(), b.finish());
    }

    #[test]
    fn every_declared_device_type_has_runtime_traits() {
        let kinds = [
            DeviceTypeKind::Bool,
            DeviceTypeKind::Char,
            DeviceTypeKind::UnsignedChar,
            DeviceTypeKind::SignedChar,
            DeviceTypeKind::UnsignedShort,
            DeviceTypeKind::Short,
            DeviceTypeKind::UnsignedInt,
            DeviceTypeKind::Int,
            DeviceTypeKind::UnsignedLong,
            DeviceTypeKind::Long,
            DeviceTypeKind::UnsignedLongLong,
            DeviceTypeKind::LongLong,
            DeviceTypeKind::Quarter,
            DeviceTypeKind::QuarterMetadata,
            DeviceTypeKind::Half,
            DeviceTypeKind::Float,
        ];
        for kind in kinds {
            let ty = PoplarType::new(kind).expect("device Type");
            let traits = type_traits(kind).expect("TypeTraits");
            assert!(!ty.to_string().is_empty(), "{kind:?}");
            assert!(traits.size > 0 && traits.align > 0, "{kind:?}: {traits:?}");
        }
    }

    #[test]
    fn type_traits_match_host_layout_for_basic_types() {
        let float = type_traits(DeviceTypeKind::Float).expect("float traits");
        assert_eq!(float.size, std::mem::size_of::<f32>());
        assert_eq!(float.align, std::mem::align_of::<f32>());
        assert!(float.is_float && float.is_signed && float.is_simple);
        let quarter = type_traits(DeviceTypeKind::Quarter).expect("quarter traits");
        assert!(quarter.requires_metadata);
        assert_eq!(quarter.size, 1);
    }

    #[test]
    fn conversion_enum_codes_are_exhaustive() {
        assert_eq!(CostMetric::FormatDensity as u32, 0);
        assert_eq!(CostMetric::MeanSquareError as u32, 1);
        assert_eq!(QuarterFormat::F143 as u32, 0);
        assert_eq!(QuarterFormat::F152 as u32, 1);
    }

    #[test]
    fn cxx_half_conversion_matches_existing_half_bits() {
        let ty = PoplarType::new(DeviceTypeKind::Half).expect("Half Type");
        let expected = [
            crate::element::Half::from_f32(1.5),
            crate::element::Half::from_f32(-2.0),
        ];
        assert!(half_equal(expected[0], expected[0]));
        assert!(half_not_equal(expected[0], expected[1]));
        let src: Vec<u8> = expected
            .iter()
            .flat_map(|h| h.to_bits().to_ne_bytes())
            .collect();
        let mut out = [crate::element::Half::from_bits(0); 2];
        convert_from_device_half(&ty, &src, &mut out).expect("convert from device Half");
        assert_eq!(out, expected);
        let mut bytes = [0_u8; 4];
        convert_to_device_half(&ty, &expected, &mut bytes).expect("convert to device Half");
        assert_eq!(bytes.as_slice(), src.as_slice());
    }
}
