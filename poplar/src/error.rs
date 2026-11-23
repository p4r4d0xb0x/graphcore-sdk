//! Error type for every fallible call.
//!
//! The C++ shim catches every exception thrown by Poplar or PopLibs and encodes it as
//! `POPLAR|<C++ type>|<RecoveryAction or ->|<what()>`. [`Error`] parses that text into an
//! [`ErrorKind`] (the C++ exception type), an optional
//! [`RecoveryAction`] and the original message. Errors raised on the Rust side
//! use the same type, for example [`ErrorKind::ForeignGraph`] when
//! objects of two different root graphs are combined.

use std::fmt;

macro_rules! error_kinds {
    ($($variant:ident = $cpp:literal),* $(,)?) => {
        /// Poplar C++ exception type that produced an [`Error`].
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum ErrorKind {
            $($variant,)*
            /// Error text that did not carry a Poplar encoding.
            Unknown,
        }

        impl ErrorKind {
            fn from_cpp_name(name: &str) -> Self {
                match name {
                    $($cpp => Self::$variant,)*
                    _ => Self::Unknown,
                }
            }
        }
    };
}

error_kinds! {
    GraphProgramCompilationError = "graph_program_compilation_error",
    GraphObjectCreationError = "graph_object_creation_error",
    GraphObjectLoadError = "graph_object_load_error",
    NoEnvironment = "no_environment",
    UnknownVertexType = "unknown_vertex_type",
    UnknownField = "unknown_field",
    ControlProgramError = "control_program_error",
    TypeError = "type_error",
    IndexError = "index_error",
    NoSizeSpecified = "no_size_specified",
    GraphConnectionError = "graph_connection_error",
    GraphCycleError = "graph_cycle_error",
    GraphRecursionError = "graph_recursion_error",
    GraphReplicationError = "graph_replication_error",
    ProfilingDisabled = "profiling_disabled",
    MissingProfileData = "missing_profile_data",
    MissingGraphProfile = "missing_graph_profile",
    MissingPerfEstimate = "missing_perf_estimate",
    InvalidTileMapping = "invalid_tile_mapping",
    TensorCreationError = "tensor_creation_error",
    TensorIoStateError = "tensor_io_state_error",
    TensorMetadataError = "tensor_metadata_error",
    StreamConnectionError = "stream_connection_error",
    OverflowError = "overflow_error",
    MemoryElemConstraintsError = "memory_elem_constraints_error",
    GraphMemoryAllocationError = "graph_memory_allocation_error",
    StreamMemoryAllocationError = "stream_memory_allocation_error",
    InvalidMachineModel = "invalid_machine_model",
    InvalidOption = "invalid_option",
    LinkError = "link_error",
    RuntimeError = "runtime_error",
    ApplicationRuntimeError = "application_runtime_error",
    SystemRuntimeError = "system_runtime_error",
    RecoverableRuntimeError = "recoverable_runtime_error",
    UnrecoverableRuntimeError = "unrecoverable_runtime_error",
    UnknownRuntimeError = "unknown_runtime_error",
    SymbolError = "symbol_error",
    FileLoadError = "file_load_error",
    ParseError = "parse_error",
    PoplarError = "poplar_error",
    PoplibsError = "poplibs_error",
    StdException = "std_exception",
    ForeignGraph = "foreign_graph",
    CallbackFailed = "callback_failed",
    InvalidInput = "invalid_input",
}

/// `poplar::RecoveryAction` as reported by `recoverable_runtime_error`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryAction {
    IpuReset,
    LinkReset,
    PartitionReset,
    FullReset,
}

impl RecoveryAction {
    fn from_cpp_name(name: &str) -> Option<Self> {
        match name {
            "IPU_RESET" => Some(Self::IpuReset),
            "LINK_RESET" => Some(Self::LinkReset),
            "PARTITION_RESET" => Some(Self::PartitionReset),
            "FULL_RESET" => Some(Self::FullReset),
            _ => None,
        }
    }
}

/// Error raised by the Poplar C++ layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    kind: ErrorKind,
    recovery: Option<RecoveryAction>,
    message: String,
}

impl Error {
    /// Builds an error from the `POPLAR|<kind>|<recovery or ->|<what>` encoding.
    pub(crate) fn from_encoded(encoded: &str) -> Self {
        let mut parts = encoded.splitn(4, '|');
        match (parts.next(), parts.next(), parts.next(), parts.next()) {
            (Some("POPLAR"), Some(kind), Some(recovery), Some(message)) => Self {
                kind: ErrorKind::from_cpp_name(kind),
                recovery: RecoveryAction::from_cpp_name(recovery),
                message: message.to_owned(),
            },
            _ => Self {
                kind: ErrorKind::Unknown,
                recovery: None,
                message: encoded.to_owned(),
            },
        }
    }

    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    pub fn recovery(&self) -> Option<RecoveryAction> {
        self.recovery
    }

    /// The C++ `what()` text.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl From<poplar_sys::Exception> for Error {
    fn from(exception: poplar_sys::Exception) -> Self {
        Self::from_encoded(exception.what())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_poplar_encoding_with_recovery() {
        let error = Error::from_encoded("POPLAR|recoverable_runtime_error|IPU_RESET|ipu lost");
        assert_eq!(error.kind(), ErrorKind::RecoverableRuntimeError);
        assert_eq!(error.recovery(), Some(RecoveryAction::IpuReset));
        assert_eq!(error.message(), "ipu lost");
    }

    #[test]
    fn parses_encoding_without_recovery() {
        let error = Error::from_encoded("POPLAR|graph_cycle_error|-|cycle at vertex 3|x");
        assert_eq!(error.kind(), ErrorKind::GraphCycleError);
        assert_eq!(error.recovery(), None);
        assert_eq!(error.message(), "cycle at vertex 3|x");
    }

    #[test]
    fn unknown_kind_is_kept_as_unknown() {
        let error = Error::from_encoded("POPLAR|not_a_kind|-|msg");
        assert_eq!(error.kind(), ErrorKind::Unknown);
    }

    #[test]
    fn unencoded_text_is_unknown_with_full_message() {
        let error = Error::from_encoded("plain failure");
        assert_eq!(error.kind(), ErrorKind::Unknown);
        assert_eq!(error.message(), "plain failure");
    }
}

impl Error {
    /// Raised before any FFI call when objects from different root graphs are combined.
    pub(crate) fn foreign_graph() -> Self {
        Self {
            kind: ErrorKind::ForeignGraph,
            recovery: None,
            message: "objects belong to different root graphs".to_owned(),
        }
    }
}

impl Error {
    /// Raised when `Graph::add_codelets` reports that the codelet object could not be loaded.
    pub(crate) fn codelet_load() -> Self {
        Self {
            kind: ErrorKind::Unknown,
            recovery: None,
            message: "codelet object could not be loaded".to_owned(),
        }
    }
}

impl Error {
    /// A Rust stream callback failed (panicked) during a device run.
    pub(crate) fn callback_failed(message: String) -> Self {
        Self {
            kind: ErrorKind::CallbackFailed,
            recovery: None,
            message,
        }
    }
}

impl Error {
    /// An argument that the Rust layer rejects before any FFI call (for example an empty list).
    pub(crate) fn invalid_input(message: &str) -> Self {
        Self {
            kind: ErrorKind::InvalidInput,
            recovery: None,
            message: message.to_owned(),
        }
    }
}

impl RecoveryAction {
    /// Poplar `toString(RecoveryAction)` spelling, for example `IPU_RESET`.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::IpuReset => "IPU_RESET",
            Self::LinkReset => "LINK_RESET",
            Self::PartitionReset => "PARTITION_RESET",
            Self::FullReset => "FULL_RESET",
        }
    }
}

#[cfg(test)]
mod recovery_tests {
    use super::*;

    #[test]
    fn recovery_action_spelling_matches_poplar() {
        assert_eq!(RecoveryAction::IpuReset.as_str(), "IPU_RESET");
        assert_eq!(RecoveryAction::FullReset.as_str(), "FULL_RESET");
    }
}
