//! Core types and program bridge.
#[cxx::bridge(namespace = "poplar_shim::core_types")]
pub mod ffi {
    struct TypeTraitsInfo {
        size: usize,
        align: usize,
        is_integral: bool,
        is_float: bool,
        is_signed: bool,
        is_simple: bool,
        requires_metadata: bool,
    }

    unsafe extern "C++" {
        include!("error.h");
        include!("core_types.h");
        #[namespace = "poplar"]
        type Graph = crate::ffi::Graph;
        #[namespace = "poplar"]
        type Tensor = crate::ffi::Tensor;
        #[namespace = "poplar"]
        type ComputeSet = crate::ffi::ComputeSet;
        #[namespace = "poplar"]
        type VertexRef = crate::ffi::VertexRef;
        #[namespace = "poplar"]
        type FieldRef;
        #[namespace = "poplar"]
        type DataStream = crate::ffi::DataStream;
        #[namespace = "poplar"]
        type RemoteBuffer = crate::bridge::core_runtime::ffi::RemoteBuffer;
        #[namespace = "poplar"]
        type PrintTensorFmt = crate::bridge::core_runtime::ffi::PrintTensorFmt;
        #[namespace = "poplar"]
        type Function;
        #[namespace = "poplar"]
        type FunctionBuffer;
        #[namespace = "poplar"]
        type HostFunction;
        #[namespace = "poplar"]
        type Type;
        #[namespace = "poplar"]
        #[cxx_name = "replication_factor"]
        type ReplicationFactor;
        #[namespace = "poplar"]
        type GlobalExchangeFlow;
        #[namespace = "poplar"]
        type GlobalExchangeConstraint;
        #[namespace = "poplar"]
        type QuarterMetadata = crate::ffi::QuarterMetadata;
        #[namespace = "poplar::program"]
        type Sequence = crate::ffi::Sequence;
        #[namespace = "poplar::program"]
        type Program;
        type SwitchBuilder;
        type HostCallBuilder;
        fn vertex_ref_get_id(vertex: &VertexRef) -> u32;
        fn vertex_ref_field(vertex: &VertexRef, field: &str) -> UniquePtr<FieldRef>;
        fn field_ref_index(field: &FieldRef, index: usize) -> UniquePtr<FieldRef>;
        fn field_ref_is_indexed(field: &FieldRef) -> bool;
        fn field_ref_get_index(field: &FieldRef) -> usize;
        fn compute_set_new(id: u32) -> UniquePtr<ComputeSet>;
        fn compute_set_get_id(set: &ComputeSet) -> u32;
        fn compute_set_eq(lhs: &ComputeSet, rhs: &ComputeSet) -> bool;
        fn function_eq(lhs: &Function, rhs: &Function) -> bool;
        fn function_buffer_eq(lhs: &FunctionBuffer, rhs: &FunctionBuffer) -> bool;
        fn program_new() -> UniquePtr<Program>;
        fn program_clone(program: &Program) -> UniquePtr<Program>;
        fn program_equal(lhs: &Program, rhs: &Program) -> bool;
        fn program_assign_copy(lhs: Pin<&mut Program>, rhs: &Program) -> Result<()>;
        fn program_assign_move(lhs: Pin<&mut Program>, rhs: Pin<&mut Program>) -> Result<()>;
        fn program_execute_new(set: &ComputeSet, debug_id: &str) -> Result<UniquePtr<Program>>;
        fn program_copy_tensor_new(
            src: &Tensor,
            dst: &Tensor,
            dont_outline: bool,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn program_copy_stream_to_tensor_new(
            stream: &DataStream,
            dst: &Tensor,
            optimise_memory: bool,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn program_copy_tensor_to_stream_new(
            src: &Tensor,
            stream: &DataStream,
            optimise_memory: bool,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn program_copy_function_buffer_new(
            buffer: &FunctionBuffer,
            function: &Function,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn program_cross_replica_copy_new(
            src: &Tensor,
            dst: &Tensor,
            from_replicas: &[u32],
            to_replicas: &[u32],
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn program_assume_equal_new(tensor: &Tensor, debug_id: &str) -> Result<UniquePtr<Program>>;
        fn program_block_new(body: &Program, debug_id: &str) -> Result<UniquePtr<Program>>;
        fn program_abort_new(debug_id: &str) -> Result<UniquePtr<Program>>;
        fn program_abort_message_new(message: &str, debug_id: &str) -> Result<UniquePtr<Program>>;
        fn program_abort_on_condition_new(
            predicate: &Tensor,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn program_abort_on_condition_message_new(
            predicate: &Tensor,
            message: &str,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn program_error_new(
            message: &str,
            debug_tensor: &Tensor,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn print_tensor_fmt_new(
            summary_threshold: u32,
            edge_items: u32,
            max_line_width: u32,
            digits: u32,
            float_format: u32,
            separator: u8,
            open_bracket: u8,
            close_bracket: u8,
        ) -> UniquePtr<PrintTensorFmt>;
        fn print_tensor_fmt_disable_new() -> UniquePtr<PrintTensorFmt>;
        fn program_print_tensor_new(tensor: &Tensor, debug_id: &str) -> Result<UniquePtr<Program>>;
        fn program_print_tensor_title_new(
            title: &str,
            tensor: &Tensor,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn program_print_tensor_fmt_new(
            tensor: &Tensor,
            fmt: &PrintTensorFmt,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn program_print_tensor_title_fmt_new(
            title: &str,
            tensor: &Tensor,
            fmt: &PrintTensorFmt,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn program_dump(graph: &Graph, program: &Program) -> String;
        fn sequence_new_with_debug(debug_id: &str) -> Result<UniquePtr<Sequence>>;

        fn type_from_kind(kind: u32) -> Result<UniquePtr<Type>>;
        fn type_clone(value: &Type) -> UniquePtr<Type>;
        fn type_to_string(value: &Type) -> String;
        fn type_stream_string(value: &Type) -> String;
        fn type_equal(lhs: &Type, rhs: &Type) -> bool;
        fn type_not_equal(lhs: &Type, rhs: &Type) -> bool;
        fn type_less(lhs: &Type, rhs: &Type) -> bool;
        fn type_hash(value: &Type) -> usize;
        fn type_is_floating_point(value: &Type) -> bool;
        fn type_requires_metadata(value: &Type) -> bool;
        fn type_byte_width(value: &Type) -> usize;
        fn type_traits_for_kind(kind: u32) -> Result<TypeTraitsInfo>;
        fn half_equal_bits(lhs: u16, rhs: u16) -> bool;
        fn half_not_equal_bits(lhs: u16, rhs: u16) -> bool;
        fn convert_from_device_half(value: &Type, src: &[u8], dst: &mut [u16]) -> Result<()>;
        fn convert_from_device_half_metadata(
            value: &Type,
            metadata: &QuarterMetadata,
            src: &[u8],
            dst: &mut [u16],
        ) -> Result<()>;
        fn convert_from_device_float(value: &Type, src: &[u8], dst: &mut [f32]) -> Result<()>;
        fn convert_from_device_float_metadata(
            value: &Type,
            metadata: &QuarterMetadata,
            src: &[u8],
            dst: &mut [f32],
        ) -> Result<()>;
        fn convert_to_device_half(value: &Type, src: &[u16], dst: &mut [u8]) -> Result<()>;
        fn convert_to_device_half_metadata(
            value: &Type,
            metadata: &QuarterMetadata,
            src: &[u16],
            dst: &mut [u8],
            nan_on_overflow: bool,
        ) -> Result<bool>;
        fn convert_to_device_float(value: &Type, src: &[f32], dst: &mut [u8]) -> Result<()>;
        fn convert_to_device_float_metadata(
            value: &Type,
            metadata: &QuarterMetadata,
            src: &[f32],
            dst: &mut [u8],
            nan_on_overflow: bool,
        ) -> Result<bool>;
        fn convert_to_device_double(value: &Type, src: &[f64], dst: &mut [u8]) -> Result<()>;
        fn convert_to_device_double_metadata(
            value: &Type,
            metadata: &QuarterMetadata,
            src: &[f64],
            dst: &mut [u8],
            nan_on_overflow: bool,
        ) -> Result<bool>;
        fn calculate_metadata_half(
            value: &Type,
            src: &[u16],
            metric: u32,
        ) -> Result<UniquePtr<QuarterMetadata>>;
        fn calculate_metadata_float(
            value: &Type,
            src: &[f32],
            metric: u32,
        ) -> Result<UniquePtr<QuarterMetadata>>;
        fn calculate_metadata_double(
            value: &Type,
            src: &[f64],
            metric: u32,
        ) -> Result<UniquePtr<QuarterMetadata>>;
        fn calculate_metadata_half_format(
            value: &Type,
            src: &[u16],
            format: u32,
            metric: u32,
        ) -> Result<UniquePtr<QuarterMetadata>>;
        fn calculate_metadata_float_format(
            value: &Type,
            src: &[f32],
            format: u32,
            metric: u32,
        ) -> Result<UniquePtr<QuarterMetadata>>;
        fn calculate_metadata_double_format(
            value: &Type,
            src: &[f64],
            format: u32,
            metric: u32,
        ) -> Result<UniquePtr<QuarterMetadata>>;
        fn codelet_file_type_from_path(path: &str) -> Result<u32>;
        fn codelet_file_type_extension(kind: u32) -> Result<String>;
        fn codelet_file_type_language(kind: u32) -> Result<String>;
        fn sync_type_to_string(kind: u32) -> String;
        fn target_type_to_string(kind: u32) -> Result<String>;
        fn tensor_clone_method_to_string(kind: u32) -> Result<String>;
        fn tensor_clone_duplication_method_to_string(kind: u32) -> Result<String>;
        fn variable_mapping_method_to_string(kind: u32) -> Result<String>;
        fn vector_layout_to_string(kind: u32) -> Result<String>;
        fn vector_layout_stream_string(kind: u32) -> Result<String>;
        fn vector_list_layout_to_string(kind: u32) -> Result<String>;
        fn vector_list_layout_stream_string(kind: u32) -> Result<String>;
        fn ipu_link_configuration_stream_string(kind: u32) -> Result<String>;
        fn ipu_link_topology_stream_string(kind: u32) -> Result<String>;
        fn replication_factor_new(value: u32) -> Result<UniquePtr<ReplicationFactor>>;
        fn replication_factor_value(value: &ReplicationFactor) -> u32;
        fn replication_factor_increment(value: Pin<&mut ReplicationFactor>);
        fn replication_factor_eq(lhs: &ReplicationFactor, rhs: &ReplicationFactor) -> bool;
        fn replication_factor_ne(lhs: &ReplicationFactor, rhs: &ReplicationFactor) -> bool;
        fn replication_factor_lt(lhs: &ReplicationFactor, rhs: &ReplicationFactor) -> bool;
        fn global_flow_new(src: u32, dst: u32) -> Result<UniquePtr<GlobalExchangeFlow>>;
        fn global_flow_src(flow: &GlobalExchangeFlow) -> u32;
        fn global_flow_dst(flow: &GlobalExchangeFlow) -> u32;
        fn global_flow_eq(lhs: &GlobalExchangeFlow, rhs: &GlobalExchangeFlow) -> bool;
        fn global_flow_lt(lhs: &GlobalExchangeFlow, rhs: &GlobalExchangeFlow) -> bool;
        fn global_flow_hash(flow: &GlobalExchangeFlow) -> usize;
        fn global_constraint_new(
            bandwidth: f64,
            srcs: &[u32],
            dsts: &[u32],
        ) -> Result<UniquePtr<GlobalExchangeConstraint>>;
        fn global_constraint_bandwidth(value: &GlobalExchangeConstraint) -> f64;
        fn global_constraint_flow_count(value: &GlobalExchangeConstraint) -> usize;
        fn global_constraint_flow_at(
            value: &GlobalExchangeConstraint,
            index: usize,
        ) -> Result<UniquePtr<GlobalExchangeFlow>>;
        fn global_constraint_eq(
            lhs: &GlobalExchangeConstraint,
            rhs: &GlobalExchangeConstraint,
        ) -> bool;
        fn global_constraint_lt(
            lhs: &GlobalExchangeConstraint,
            rhs: &GlobalExchangeConstraint,
        ) -> bool;
        fn global_constraint_hash(value: &GlobalExchangeConstraint) -> usize;
        fn program_copy_remote_to_tensor_new(
            buffer: &RemoteBuffer,
            dst: &Tensor,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn program_copy_remote_range_to_tensor_new(
            buffer: &RemoteBuffer,
            dst: &Tensor,
            offset: &Tensor,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn program_copy_tensor_to_remote_new(
            src: &Tensor,
            buffer: &RemoteBuffer,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn program_copy_tensor_range_to_remote_new(
            src: &Tensor,
            buffer: &RemoteBuffer,
            offset: &Tensor,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn program_is_empty(program: &Program) -> bool;
        fn sequence_add_program(sequence: Pin<&mut Sequence>, program: &Program) -> Result<()>;
        fn program_copy_new(
            src: &Tensor,
            dst: &Tensor,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn program_write_undef_new(tensor: &Tensor, debug_id: &str) -> Result<UniquePtr<Program>>;
        fn program_sync_new(sync_type: u32, debug_id: &str) -> Result<UniquePtr<Program>>;
        fn program_repeat_new(
            count: u32,
            body: &Program,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn program_repeat_while_true_new(
            cond: &Program,
            predicate: &Tensor,
            body: &Program,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn program_repeat_while_false_new(
            cond: &Program,
            predicate: &Tensor,
            body: &Program,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn program_loop_new(body: &Program, debug_id: &str) -> Result<UniquePtr<Program>>;
        fn program_if_new(
            predicate: &Tensor,
            true_body: &Program,
            false_body: &Program,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn switch_builder_new(control: &Tensor, debug_id: &str) -> UniquePtr<SwitchBuilder>;
        fn switch_builder_with_default_new(
            control: &Tensor,
            default_body: &Program,
            debug_id: &str,
        ) -> UniquePtr<SwitchBuilder>;
        fn switch_builder_with_bounds_check_new(
            control: &Tensor,
            debug_id: &str,
        ) -> UniquePtr<SwitchBuilder>;
        fn switch_builder_unreachable_new(
            control: &Tensor,
            debug_id: &str,
        ) -> UniquePtr<SwitchBuilder>;
        fn switch_builder_add(
            program: Pin<&mut SwitchBuilder>,
            value: i32,
            body: &Program,
        ) -> Result<()>;
        fn switch_builder_finish(program: UniquePtr<SwitchBuilder>) -> Result<UniquePtr<Program>>;

        fn program_call_function_new(
            function: &Function,
            debug_id: &str,
        ) -> Result<UniquePtr<Program>>;
        fn host_call_builder_new(
            function: &HostFunction,
            debug_id: &str,
        ) -> UniquePtr<HostCallBuilder>;
        fn host_call_builder_add_input(
            builder: Pin<&mut HostCallBuilder>,
            tensor: &Tensor,
        ) -> Result<()>;
        fn host_call_builder_add_output(
            builder: Pin<&mut HostCallBuilder>,
            tensor: &Tensor,
        ) -> Result<()>;
        fn host_call_builder_finish(
            builder: UniquePtr<HostCallBuilder>,
        ) -> Result<UniquePtr<Program>>;
        fn program_function_new(function_id: u32) -> UniquePtr<Function>;
        fn function_id(function: &Function) -> u32;
        fn function_buffer_new(function_buffer_id: u32) -> UniquePtr<FunctionBuffer>;
        fn function_buffer_id(function_buffer: &FunctionBuffer) -> u32;
        fn host_function_new(function_id: u32) -> UniquePtr<HostFunction>;
        fn host_function_id(host_function: &HostFunction) -> u32;
    }
}
