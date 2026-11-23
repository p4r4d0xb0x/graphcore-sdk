//! Half-open intervals (`begin..end`) and interval lists, used by tile mappings and slices.

use poplar_sys::{ffi, UniquePtr};

use crate::error::Error;

/// Half-open interval `begin..end` along one dimension.
pub struct Interval {
    pub(crate) raw: UniquePtr<ffi::Interval>,
}

impl Interval {
    pub fn new(begin: usize, end: usize) -> Result<Self, Error> {
        if begin > end {
            return Err(Error::invalid_input("Interval: begin is greater than end"));
        }
        Ok(Self {
            raw: ffi::interval_new(begin, end)?,
        })
    }

    pub fn begin(&self) -> Result<usize, Error> {
        Ok(ffi::interval_begin(&self.raw)?)
    }

    pub fn end(&self) -> Result<usize, Error> {
        Ok(ffi::interval_end(&self.raw)?)
    }
}

/// Ordered list of intervals (for example one tile's mapped regions).
pub struct IntervalList {
    pub(crate) raw: UniquePtr<ffi::IntervalList>,
}

impl IntervalList {
    pub fn new() -> Result<Self, Error> {
        Ok(Self {
            raw: ffi::interval_list_new()?,
        })
    }

    pub fn push(&mut self, interval: &Interval) -> Result<(), Error> {
        Ok(ffi::interval_list_push(self.raw.pin_mut(), &interval.raw)?)
    }

    pub fn len(&self) -> Result<usize, Error> {
        Ok(ffi::interval_list_len(&self.raw)?)
    }

    pub fn is_empty(&self) -> Result<bool, Error> {
        Ok(self.len()? == 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interval_round_trips_bounds() {
        let interval = Interval::new(2, 5).expect("interval");
        assert_eq!(interval.begin().expect("begin"), 2);
        assert_eq!(interval.end().expect("end"), 5);
    }

    #[test]
    fn interval_rejects_inverted_bounds_before_ffi() {
        assert!(Interval::new(5, 2).is_err());
    }

    #[test]
    fn interval_list_counts_pushed_items() {
        let mut list = IntervalList::new().expect("list");
        assert!(list.is_empty().expect("empty"));
        list.push(&Interval::new(0, 4).expect("interval")).expect("push");
        assert_eq!(list.len().expect("len"), 1);
    }
}
