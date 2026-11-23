//! Element types for typed tensors, host buffers and streams.
//!
//! The [`Element`] trait is sealed: only the types in this module are supported. Host
//! buffers are raw bytes in native endianness; `encode`/`decode` are the only conversions, so no C++
//! templates cross the FFI boundary.

mod sealed {
    pub trait Sealed {}
}

/// Supported element type. `CODE` is the type code understood by `poplar-sys/shim/graph.cc`.
pub trait Element: sealed::Sealed + Copy + 'static {
    const CODE: u8;
    /// Bytes per element in host and device memory.
    const SIZE: usize;
    fn encode(values: &[Self]) -> Vec<u8>;
    /// Decodes `bytes` into `out`. `bytes.len()` must equal `out.len() * SIZE`; otherwise `out` is untouched.
    fn decode(bytes: &[u8], out: &mut [Self]);
}

macro_rules! impl_int_element {
    ($ty:ty, $code:expr) => {
        impl sealed::Sealed for $ty {}
        impl Element for $ty {
            const CODE: u8 = $code;
            const SIZE: usize = std::mem::size_of::<$ty>();

            fn encode(values: &[Self]) -> Vec<u8> {
                values.iter().flat_map(|v| v.to_ne_bytes()).collect()
            }

            fn decode(bytes: &[u8], out: &mut [Self]) {
                if bytes.len() != out.len() * Self::SIZE {
                    return;
                }
                for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(Self::SIZE)) {
                    let mut raw = [0u8; std::mem::size_of::<$ty>()];
                    raw.copy_from_slice(chunk);
                    *dst = <$ty>::from_ne_bytes(raw);
                }
            }
        }
    };
}

impl_int_element!(i8, 1);
impl_int_element!(i16, 2);
impl_int_element!(i32, 3);
impl_int_element!(i64, 4);
impl_int_element!(u8, 5);
impl_int_element!(u16, 6);
impl_int_element!(u32, 7);
impl_int_element!(u64, 8);
impl_int_element!(f32, 10);

impl sealed::Sealed for bool {}
impl Element for bool {
    const CODE: u8 = 0;
    const SIZE: usize = 1;

    fn encode(values: &[Self]) -> Vec<u8> {
        values.iter().map(|v| u8::from(*v)).collect()
    }

    fn decode(bytes: &[u8], out: &mut [Self]) {
        if bytes.len() != out.len() {
            return;
        }
        for (dst, byte) in out.iter_mut().zip(bytes) {
            *dst = *byte != 0;
        }
    }
}

/// IEEE-754 binary16 stored as its bit pattern. Conversions round to nearest, ties to even.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct Half(u16);

impl Half {
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    pub const fn to_bits(self) -> u16 {
        self.0
    }

    pub fn from_f32(value: f32) -> Self {
        let x = value.to_bits();
        let sign = ((x >> 16) & 0x8000) as u16;
        let exp = ((x >> 23) & 0xff) as i32;
        let man = x & 0x007f_ffff;
        if exp == 0xff {
            // Infinity or NaN; keep NaN non-zero in the mantissa.
            return Self(sign | 0x7c00 | if man != 0 { 0x200 } else { 0 });
        }
        let e = exp - 127 + 15;
        if e >= 0x1f {
            return Self(sign | 0x7c00);
        }
        if e <= 0 {
            if e < -10 {
                return Self(sign);
            }
            // Subnormal: 24-bit significand shifted to units of 2^-24, rounded to nearest even.
            let significand = man | 0x0080_0000;
            let shift = (14 - e) as u32;
            let mut out = significand >> shift;
            let rem = significand & ((1u32 << shift) - 1);
            let halfway = 1u32 << (shift - 1);
            if rem > halfway || (rem == halfway && out & 1 == 1) {
                out += 1;
            }
            return Self(sign | out as u16);
        }
        let mut out = ((e as u32) << 10) | (man >> 13);
        let rem = man & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && out & 1 == 1) {
            // A carry may move into the exponent field, which is the correct rounding result.
            out += 1;
        }
        Self(sign | out as u16)
    }

    pub fn to_f32(self) -> f32 {
        let sign = (u32::from(self.0) & 0x8000) << 16;
        let exp = u32::from((self.0 >> 10) & 0x1f);
        let man = u32::from(self.0 & 0x3ff);
        let bits = match (exp, man) {
            (0, 0) => sign,
            (0, _) => {
                // Subnormal: normalise the significand.
                let mut e: i32 = -14;
                let mut m = man;
                while m & 0x400 == 0 {
                    m <<= 1;
                    e -= 1;
                }
                let biased = (e + 127) as u32;
                sign | (biased << 23) | ((m & 0x3ff) << 13)
            }
            (0x1f, 0) => sign | 0x7f80_0000,
            (0x1f, _) => sign | 0x7fc0_0000 | (man << 13),
            _ => sign | ((exp + 112) << 23) | (man << 13),
        };
        f32::from_bits(bits)
    }
}

impl sealed::Sealed for Half {}
impl Element for Half {
    const CODE: u8 = 9;
    const SIZE: usize = 2;

    fn encode(values: &[Self]) -> Vec<u8> {
        values.iter().flat_map(|v| v.0.to_ne_bytes()).collect()
    }

    fn decode(bytes: &[u8], out: &mut [Self]) {
        if bytes.len() != out.len() * Self::SIZE {
            return;
        }
        let (chunks, _) = bytes.as_chunks::<2>();
        for (dst, chunk) in out.iter_mut().zip(chunks) {
            *dst = Half(u16::from_ne_bytes(*chunk));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_exact_values_round_trip() {
        for value in [0.0_f32, 1.0, -2.5, 65504.0, 6.103_515_6e-5, 5.960_464_5e-8, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(Half::from_f32(value).to_f32(), value, "value {value}");
        }
        assert_eq!(Half::from_f32(-0.0).to_bits(), 0x8000);
        assert!(Half::from_f32(f32::NAN).to_f32().is_nan());
    }

    #[test]
    fn half_rounding_is_nearest_even() {
        // 1 + 2^-11 is halfway between 1.0 and 1 + 2^-10: ties to even -> 1.0.
        assert_eq!(Half::from_f32(1.0 + 2.0_f32.powi(-11)).to_bits(), 0x3c00);
        // 1 + 3*2^-11 is halfway between 1+2^-10 (odd) and 1+2^-9 (even): rounds up.
        assert_eq!(Half::from_f32(1.0 + 3.0 * 2.0_f32.powi(-11)).to_bits(), 0x3c02);
        // Overflow boundary: 65520 rounds to infinity, 65519 stays at 65504.
        assert_eq!(Half::from_f32(65520.0).to_f32(), f32::INFINITY);
        assert_eq!(Half::from_f32(65519.0).to_f32(), 65504.0);
    }

    #[test]
    fn half_bits_round_trip_for_all_finite_patterns() {
        for bits in 0..=u16::MAX {
            let half = Half::from_bits(bits);
            if half.to_f32().is_nan() {
                continue;
            }
            assert_eq!(Half::from_f32(half.to_f32()).to_bits(), bits, "bits {bits:#06x}");
        }
    }

    #[test]
    fn integer_encode_decode_is_native_endian() {
        let values = [i32::MIN, -1, 0, 7, i32::MAX];
        let bytes = i32::encode(&values);
        assert_eq!(bytes.len(), values.len() * i32::SIZE);
        let mut out = [0_i32; 5];
        i32::decode(&bytes, &mut out);
        assert_eq!(out, values);
    }

    #[test]
    fn decode_rejects_length_mismatch_without_writing() {
        let mut out = [9_u16; 2];
        u16::decode(&[1, 2, 3], &mut out);
        assert_eq!(out, [9, 9]);
    }

    #[test]
    fn bool_is_one_byte_and_nonzero_is_true() {
        assert_eq!(bool::encode(&[true, false]), vec![1, 0]);
        let mut out = [false; 2];
        bool::decode(&[2, 0], &mut out);
        assert_eq!(out, [true, false]);
    }
}
