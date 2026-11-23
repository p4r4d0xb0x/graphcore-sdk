//! `poputil/DebugInfo.hpp`: `ArgType`, `PoplibsOpDebugInfo` and `OpDebugInfo` members.

use poplar_sys::bridge::poputil::ffi as po;
use poplar_sys::UniquePtr;

use super::profile_value::ProfileValue;
use crate::error::Error;
use crate::graph::Tensor;

/// `poputil::ArgType`: a named profile value. Named `DebugArgType` to avoid the graphfn `ArgType`.
pub struct DebugArgType {
    pub(crate) raw: UniquePtr<po::ArgType>,
}

impl DebugArgType {
    /// `ArgType(const std::string &, const ProfileValue &)`.
    pub fn new(name: &str, value: &ProfileValue) -> Result<Self, Error> {
        Ok(Self {
            raw: po::arg_type_new(name, &value.raw)?,
        })
    }

    /// `ArgType(const std::pair<std::string, const ProfileValue> &)`.
    pub fn from_pair(name: &str, value: &ProfileValue) -> Result<Self, Error> {
        Ok(Self {
            raw: po::arg_type_from_pair(name, &value.raw)?,
        })
    }
}

/// `std::vector<ArgType>` for the list-taking constructors and `add`.
pub struct ArgTypeList {
    pub(crate) raw: UniquePtr<po::ArgTypeList>,
}

impl ArgTypeList {
    pub fn new() -> Result<Self, Error> {
        Ok(Self {
            raw: po::arg_type_list_new()?,
        })
    }

    pub fn push(&mut self, arg: &DebugArgType) -> Result<(), Error> {
        Ok(po::arg_type_list_push(self.raw.pin_mut(), &arg.raw)?)
    }
}

/// `poputil::OpDebugInfo`. Records op debug information against a named debug context.
pub struct OpDebugInfo {
    pub(crate) raw: UniquePtr<po::OpDebugInfo>,
}

impl OpDebugInfo {
    /// `OpDebugInfo(const DebugContext &, std::string)`; the context is built from `context_name`.
    pub fn new(context_name: &str, op_name: &str) -> Result<Self, Error> {
        Ok(Self {
            raw: po::op_debug_info_new(context_name, op_name)?,
        })
    }

    /// `add(std::string, ProfileValue)`.
    pub fn add_value(&mut self, name: &str, value: &ProfileValue) -> Result<(), Error> {
        Ok(po::op_debug_info_add_value(self.raw.pin_mut(), name, &value.raw)?)
    }

    /// `add(std::string, const std::vector<ArgType> &)`.
    pub fn add_args(&mut self, name: &str, args: &ArgTypeList) -> Result<(), Error> {
        Ok(po::op_debug_info_add_args(self.raw.pin_mut(), name, &args.raw)?)
    }
}

/// `poputil::PoplibsOpDebugInfo`.
pub struct PoplibsOpDebugInfo {
    pub(crate) raw: UniquePtr<po::PoplibsOpDebugInfo>,
}

impl PoplibsOpDebugInfo {
    /// `PoplibsOpDebugInfo(const DebugContext &, const std::vector<ArgType> &, const std::string &)`.
    pub fn new(context_name: &str, args: &ArgTypeList, op_name: &str) -> Result<Self, Error> {
        Ok(Self {
            raw: po::poplibs_op_debug_info_new(context_name, &args.raw, op_name)?,
        })
    }

    /// `addOutputs(const std::vector<ArgType> &)`.
    pub fn add_outputs(&mut self, args: &ArgTypeList) -> Result<(), Error> {
        Ok(po::poplibs_op_debug_info_add_outputs(self.raw.pin_mut(), &args.raw)?)
    }

    /// `addOutput(const Tensor &)`.
    pub fn add_output(&mut self, t: &Tensor) -> Result<(), Error> {
        Ok(po::poplibs_op_debug_info_add_output(self.raw.pin_mut(), &t.raw)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructs_with_context_and_op_name() {
        assert!(OpDebugInfo::new("ctx", "op").is_ok());
    }

    #[test]
    fn arg_type_list_accepts_named_values() {
        let value = ProfileValue::from_i32(1).expect("value");
        let arg = DebugArgType::new("n", &value).expect("arg");
        let mut list = ArgTypeList::new().expect("list");
        list.push(&arg).expect("push");
    }
}
