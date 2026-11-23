//! Small Poplar enums and value-like graph configuration handles.
use std::fmt;
use std::hash::{Hash, Hasher};

use poplar_sys::bridge::core_types::ffi;
use poplar_sys::UniquePtr;

use crate::error::Error;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum CodeletFileType {
    PreprocessedAsmSource = 0,
    AsmSource = 1,
    CSource = 2,
    CppSource = 3,
    IrSource = 4,
    Object = 5,
    Auto = 6,
}

impl CodeletFileType {
    pub fn from_path(path: &str) -> Result<Self, Error> {
        match ffi::codelet_file_type_from_path(path)? {
            0 => Ok(Self::PreprocessedAsmSource),
            1 => Ok(Self::AsmSource),
            2 => Ok(Self::CSource),
            3 => Ok(Self::CppSource),
            4 => Ok(Self::IrSource),
            5 => Ok(Self::Object),
            6 => Ok(Self::Auto),
            _ => Err(Error::invalid_input(
                "Poplar returned an unknown CodeletFileType",
            )),
        }
    }

    pub fn extension(self) -> Result<String, Error> {
        Ok(ffi::codelet_file_type_extension(self as u32)?)
    }
    pub fn language_option(self) -> Result<String, Error> {
        Ok(ffi::codelet_file_type_language(self as u32)?)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum FunctionBufferMappingType {
    Remote = 0,
}

impl super::SyncType {
    pub fn to_string(self) -> String {
        ffi::sync_type_to_string(self as u32)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum TargetType {
    Ipu = 0,
    IpuModel = 1,
    Cpu = 2,
}
impl TargetType {
    pub fn to_string(self) -> Result<String, Error> {
        Ok(ffi::target_type_to_string(self as u32)?)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum TensorCloneMethod {
    PreserveOrderAndAliases = 0,
    CreateNewOrder = 1,
    PreserveOrderUnlessAliases = 2,
    GatherAndPreserveTileOrderAndAliases = 3,
}
impl TensorCloneMethod {
    pub fn to_string(self) -> Result<String, Error> {
        Ok(ffi::tensor_clone_method_to_string(self as u32)?)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum TensorCloneDuplicationMethod {
    DuplicateByOuterDimension = 0,
    DuplicateByTileContiguousRegion = 1,
}
impl TensorCloneDuplicationMethod {
    pub fn to_string(self) -> Result<String, Error> {
        Ok(ffi::tensor_clone_duplication_method_to_string(self as u32)?)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum VariableMappingMethod {
    None = 0,
    Linear = 1,
}
impl VariableMappingMethod {
    pub fn to_string(self) -> Result<String, Error> {
        Ok(ffi::variable_mapping_method_to_string(self as u32)?)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum VectorLayout {
    NotAVector = 0,
    Span = 1,
    ShortSpan = 2,
    OnePtr = 3,
    ScaledPtr32 = 4,
    ScaledPtr64 = 5,
    ScaledPtr128 = 6,
}
impl VectorLayout {
    pub fn to_string(self) -> Result<String, Error> {
        Ok(ffi::vector_layout_to_string(self as u32)?)
    }
    pub fn stream_string(self) -> Result<String, Error> {
        Ok(ffi::vector_layout_stream_string(self as u32)?)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum VectorListLayout {
    NotAVector = 0,
    OnePtr = 1,
    ScaledPtr32 = 2,
    ScaledPtr64 = 3,
    ScaledPtr128 = 4,
    DeltaN = 5,
    DeltaNElements = 6,
}
impl VectorListLayout {
    pub fn to_string(self) -> Result<String, Error> {
        Ok(ffi::vector_list_layout_to_string(self as u32)?)
    }
    pub fn stream_string(self) -> Result<String, Error> {
        Ok(ffi::vector_list_layout_stream_string(self as u32)?)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum IpuLinkConfiguration {
    Default = 0,
    SlidingWindow = 1,
    BarleyTwist = 2,
}
impl IpuLinkConfiguration {
    pub fn stream_string(self) -> Result<String, Error> {
        Ok(ffi::ipu_link_configuration_stream_string(self as u32)?)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum IpuLinkTopology {
    Mesh = 0,
    Torus = 1,
    Line = 2,
}
impl IpuLinkTopology {
    pub fn stream_string(self) -> Result<String, Error> {
        Ok(ffi::ipu_link_topology_stream_string(self as u32)?)
    }
}

/// A Poplar replication factor with C++-equivalent increment and comparison operations.
pub struct ReplicationFactor {
    raw: UniquePtr<ffi::ReplicationFactor>,
}
impl ReplicationFactor {
    pub fn new(value: u32) -> Result<Self, Error> {
        Ok(Self {
            raw: ffi::replication_factor_new(value)?,
        })
    }
    pub fn value(&self) -> u32 {
        ffi::replication_factor_value(&self.raw)
    }
    pub fn increment(&mut self) {
        ffi::replication_factor_increment(self.raw.pin_mut());
    }
}
impl PartialEq for ReplicationFactor {
    fn eq(&self, other: &Self) -> bool {
        ffi::replication_factor_eq(&self.raw, &other.raw)
    }
    fn ne(&self, other: &Self) -> bool {
        ffi::replication_factor_ne(&self.raw, &other.raw)
    }
}
impl Eq for ReplicationFactor {}
impl PartialOrd for ReplicationFactor {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        if self == other {
            Some(std::cmp::Ordering::Equal)
        } else if ffi::replication_factor_lt(&self.raw, &other.raw) {
            Some(std::cmp::Ordering::Less)
        } else {
            Some(std::cmp::Ordering::Greater)
        }
    }
}
impl fmt::Debug for ReplicationFactor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ReplicationFactor")
            .field(&self.value())
            .finish()
    }
}

/// A source/destination replica pair for a global exchange constraint.
pub struct GlobalExchangeFlow {
    raw: UniquePtr<ffi::GlobalExchangeFlow>,
}
impl GlobalExchangeFlow {
    pub fn new(src: u32, dst: u32) -> Result<Self, Error> {
        Ok(Self {
            raw: ffi::global_flow_new(src, dst)?,
        })
    }
    pub fn src(&self) -> u32 {
        ffi::global_flow_src(&self.raw)
    }
    pub fn dst(&self) -> u32 {
        ffi::global_flow_dst(&self.raw)
    }
}
impl PartialEq for GlobalExchangeFlow {
    fn eq(&self, other: &Self) -> bool {
        ffi::global_flow_eq(&self.raw, &other.raw)
    }
}
impl Eq for GlobalExchangeFlow {}
impl PartialOrd for GlobalExchangeFlow {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        if self == other {
            Some(std::cmp::Ordering::Equal)
        } else if ffi::global_flow_lt(&self.raw, &other.raw) {
            Some(std::cmp::Ordering::Less)
        } else {
            Some(std::cmp::Ordering::Greater)
        }
    }
}
impl Hash for GlobalExchangeFlow {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_usize(ffi::global_flow_hash(&self.raw));
    }
}
impl fmt::Debug for GlobalExchangeFlow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlobalExchangeFlow")
            .field("src", &self.src())
            .field("dst", &self.dst())
            .finish()
    }
}

/// Bandwidth constraint over a list of replica flows.
pub struct GlobalExchangeConstraint {
    raw: UniquePtr<ffi::GlobalExchangeConstraint>,
}
impl GlobalExchangeConstraint {
    pub fn new(bandwidth: f64, flows: &[GlobalExchangeFlow]) -> Result<Self, Error> {
        if !bandwidth.is_finite() || bandwidth < 0.0 {
            return Err(Error::invalid_input(
                "bandwidth must be finite and non-negative",
            ));
        }
        let srcs: Vec<_> = flows.iter().map(GlobalExchangeFlow::src).collect();
        let dsts: Vec<_> = flows.iter().map(GlobalExchangeFlow::dst).collect();
        Ok(Self {
            raw: ffi::global_constraint_new(bandwidth, &srcs, &dsts)?,
        })
    }

    pub fn bandwidth(&self) -> f64 {
        ffi::global_constraint_bandwidth(&self.raw)
    }
    pub fn flows(&self) -> Result<Vec<GlobalExchangeFlow>, Error> {
        (0..ffi::global_constraint_flow_count(&self.raw))
            .map(|index| {
                Ok(GlobalExchangeFlow {
                    raw: ffi::global_constraint_flow_at(&self.raw, index)?,
                })
            })
            .collect()
    }
}
impl PartialEq for GlobalExchangeConstraint {
    fn eq(&self, other: &Self) -> bool {
        ffi::global_constraint_eq(&self.raw, &other.raw)
    }
}
impl Eq for GlobalExchangeConstraint {}
impl PartialOrd for GlobalExchangeConstraint {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        if self == other {
            Some(std::cmp::Ordering::Equal)
        } else if ffi::global_constraint_lt(&self.raw, &other.raw) {
            Some(std::cmp::Ordering::Less)
        } else {
            Some(std::cmp::Ordering::Greater)
        }
    }
}
impl Hash for GlobalExchangeConstraint {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_usize(ffi::global_constraint_hash(&self.raw));
    }
}
impl fmt::Debug for GlobalExchangeConstraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlobalExchangeConstraint")
            .field("bandwidth", &self.bandwidth())
            .field("flow_count", &ffi::global_constraint_flow_count(&self.raw))
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enum_discriminants_match_poplar_order() {
        assert_eq!(CodeletFileType::Auto as u32, 6);
        assert_eq!(TargetType::Cpu as u32, 2);
        assert_eq!(
            TensorCloneMethod::GatherAndPreserveTileOrderAndAliases as u32,
            3
        );
        assert_eq!(
            TensorCloneDuplicationMethod::DuplicateByTileContiguousRegion as u32,
            1
        );
        assert_eq!(VariableMappingMethod::Linear as u32, 1);
        assert_eq!(VectorLayout::ScaledPtr128 as u32, 6);
        assert_eq!(VectorListLayout::DeltaNElements as u32, 6);
        assert_eq!(IpuLinkConfiguration::BarleyTwist as u32, 2);
        assert_eq!(IpuLinkTopology::Line as u32, 2);
        assert_eq!(FunctionBufferMappingType::Remote as u32, 0);
    }

    #[test]
    fn wrapped_enum_text_converters_accept_every_variant() {
        for value in [
            CodeletFileType::PreprocessedAsmSource,
            CodeletFileType::AsmSource,
            CodeletFileType::CSource,
            CodeletFileType::CppSource,
            CodeletFileType::IrSource,
            CodeletFileType::Object,
            CodeletFileType::Auto,
        ] {
            if value != CodeletFileType::Auto {
                value.extension().expect("codelet extension");
            }
            if matches!(
                value,
                CodeletFileType::PreprocessedAsmSource
                    | CodeletFileType::AsmSource
                    | CodeletFileType::CSource
                    | CodeletFileType::CppSource
                    | CodeletFileType::IrSource
            ) {
                value.language_option().expect("codelet language option");
            } else {
                assert!(
                    value.language_option().is_err(),
                    "{value:?} has no compiler language"
                );
            }
        }
        for value in [TargetType::Ipu, TargetType::IpuModel, TargetType::Cpu] {
            value.to_string().expect("target type text");
        }
        for value in [
            TensorCloneMethod::PreserveOrderAndAliases,
            TensorCloneMethod::CreateNewOrder,
            TensorCloneMethod::PreserveOrderUnlessAliases,
            TensorCloneMethod::GatherAndPreserveTileOrderAndAliases,
        ] {
            value.to_string().expect("tensor clone method text");
        }
        for value in [
            TensorCloneDuplicationMethod::DuplicateByOuterDimension,
            TensorCloneDuplicationMethod::DuplicateByTileContiguousRegion,
        ] {
            value.to_string().expect("tensor clone duplication text");
        }
        for value in [VariableMappingMethod::None, VariableMappingMethod::Linear] {
            value.to_string().expect("variable mapping text");
        }
        for value in [
            VectorLayout::NotAVector,
            VectorLayout::Span,
            VectorLayout::ShortSpan,
            VectorLayout::OnePtr,
            VectorLayout::ScaledPtr32,
            VectorLayout::ScaledPtr64,
            VectorLayout::ScaledPtr128,
        ] {
            value.to_string().expect("vector layout text");
            value.stream_string().expect("vector layout stream text");
        }
        for value in [
            VectorListLayout::NotAVector,
            VectorListLayout::OnePtr,
            VectorListLayout::ScaledPtr32,
            VectorListLayout::ScaledPtr64,
            VectorListLayout::ScaledPtr128,
            VectorListLayout::DeltaN,
            VectorListLayout::DeltaNElements,
        ] {
            value.to_string().expect("vector-list layout text");
            value
                .stream_string()
                .expect("vector-list layout stream text");
        }
        for value in [
            IpuLinkConfiguration::Default,
            IpuLinkConfiguration::SlidingWindow,
            IpuLinkConfiguration::BarleyTwist,
        ] {
            value.stream_string().expect("IPU link configuration text");
        }
        for value in [
            IpuLinkTopology::Mesh,
            IpuLinkTopology::Torus,
            IpuLinkTopology::Line,
        ] {
            value.stream_string().expect("IPU link topology text");
        }
        for value in [
            super::super::SyncType::Internal,
            super::super::SyncType::External,
            super::super::SyncType::Global,
        ] {
            assert!(!value.to_string().is_empty());
        }
    }

    #[test]
    fn replication_factor_comparison_and_increment_match_value_semantics() {
        let mut factor = ReplicationFactor::new(3).expect("replication factor");
        assert_eq!(factor.value(), 3);
        factor.increment();
        assert_eq!(factor.value(), 4);
        let other = ReplicationFactor::new(4).expect("replication factor");
        assert!(factor == other);
        assert!(factor.partial_cmp(&other) == Some(std::cmp::Ordering::Equal));
    }

    #[test]
    fn global_exchange_handles_preserve_flows_and_reject_invalid_bandwidth() {
        let flows = [
            GlobalExchangeFlow::new(1, 3).expect("flow"),
            GlobalExchangeFlow::new(2, 0).expect("flow"),
        ];
        let constraint = GlobalExchangeConstraint::new(10.0, &flows).expect("constraint");
        assert_eq!(constraint.bandwidth(), 10.0);
        assert_eq!(
            constraint
                .flows()
                .expect("flows")
                .iter()
                .map(|f| (f.src(), f.dst()))
                .collect::<Vec<_>>(),
            vec![(1, 3), (2, 0)]
        );
        assert!(GlobalExchangeConstraint::new(f64::NAN, &flows).is_err());
        assert!(GlobalExchangeConstraint::new(-1.0, &flows).is_err());
    }
}
