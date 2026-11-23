//! Poplar core value types and programs: element `Type`s and their traits, small configuration
//! enums, graph element references, and every `poplar::program` kind (copy, execute, repeat, loop,
//! if/switch, sync, call, host functions, remote-buffer copies, cross-replica copies and aborts).

pub mod data_types;
pub mod graph_elements;
pub mod small_types;
use poplar_sys::bridge::core_types::ffi;

/// Opaque Poplar program returned by core-types program constructors.
pub type Program = poplar_sys::UniquePtr<ffi::Program>;

/// Opaque Poplar `Function` handle (GraphElements.hpp:148). Produced by `Graph::addFunction`.
pub type Function = poplar_sys::UniquePtr<ffi::Function>;

/// Opaque Poplar `FunctionBuffer` handle (GraphElements.hpp:164).
pub type FunctionBuffer = poplar_sys::UniquePtr<ffi::FunctionBuffer>;

/// Opaque Poplar `HostFunction` handle (GraphElements.hpp:179).
pub type HostFunction = poplar_sys::UniquePtr<ffi::HostFunction>;

/// Build a tensor copy program. `debug_id` is the Poplar debug identifier.
pub fn copy_program(
    src: &crate::graph::Tensor,
    dst: &crate::graph::Tensor,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_copy_new(&src.raw, &dst.raw, debug_id)?)
}

/// Build a write-undefined program for a tensor.
pub fn write_undef_program(
    tensor: &crate::graph::Tensor,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_write_undef_new(&tensor.raw, debug_id)?)
}

/// Check whether an opaque Poplar program contains instructions.
pub fn program_is_empty(program: &Program) -> bool {
    ffi::program_is_empty(program)
}

impl crate::program::Sequence {
    /// Append an opaque Poplar program to this sequence.
    pub fn add_program(&mut self, program: &Program) -> Result<(), crate::error::Error> {
        Ok(ffi::sequence_add_program(self.raw.pin_mut(), program)?)
    }
}

/// Synchronisation scope for a Poplar `Sync` program.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum SyncType {
    Internal = 0,
    External = 1,
    Global = 2,
}

/// SDK `operator<<(std::ostream &, const SyncType &)` (SyncType.hpp:22).
impl std::fmt::Display for SyncType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&ffi::sync_type_to_string(*self as u32))
    }
}

/// Build a synchronization program.
pub fn sync_program(sync_type: SyncType, debug_id: &str) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_sync_new(sync_type as u32, debug_id)?)
}

/// Wrap an existing `Function` id (`Function::getId()`); `Graph::addFunction` is the producer.
/// The id of a `Function` handle (Poplar `Function::getId`, GraphElements.hpp:155).
/// Construct a Function handle from a Poplar function id. Prefer `Graph::add_function` for valid graph-owned ids.
pub fn function_from_id(id: u32) -> Function {
    ffi::program_function_new(id)
}

pub fn function_id(function: &Function) -> u32 {
    ffi::function_id(function)
}

/// Wrap an existing `FunctionBuffer` id; `Graph::addFunctionBuffer` is the producer.
/// The id of a `FunctionBuffer` handle (Poplar `FunctionBuffer::getId`, GraphElements.hpp:170).
/// Construct a FunctionBuffer handle from a Poplar id. Prefer `Graph::add_function_buffer`.
pub fn function_buffer_from_id(id: u32) -> FunctionBuffer {
    ffi::function_buffer_new(id)
}

pub fn function_buffer_id(function_buffer: &FunctionBuffer) -> u32 {
    ffi::function_buffer_id(function_buffer)
}

/// Wrap an existing `HostFunction` id; `Graph::addHostFunction` is the producer.
/// The id of a `HostFunction` handle (Poplar `HostFunction::getId`, GraphElements.hpp:184).
/// Construct a HostFunction handle from a Poplar id. Prefer `Graph::add_host_function`.
pub fn host_function_from_id(id: u32) -> HostFunction {
    ffi::host_function_new(id)
}

pub fn host_function_id(host_function: &HostFunction) -> u32 {
    ffi::host_function_id(host_function)
}

/// Build a call to a host function with cloned tensor handles for its input/output arrays.
pub fn call_host_function_program(
    function: &HostFunction,
    inputs: &[&crate::graph::Tensor],
    outputs: &[&crate::graph::Tensor],
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    let mut builder = ffi::host_call_builder_new(function, debug_id);
    for tensor in inputs {
        ffi::host_call_builder_add_input(builder.pin_mut(), &tensor.raw)?;
    }
    for tensor in outputs {
        ffi::host_call_builder_add_output(builder.pin_mut(), &tensor.raw)?;
    }
    Ok(ffi::host_call_builder_finish(builder)?)
}

/// Build a function-call program (Poplar `program::Call(Function)`, Program.hpp:589).
pub fn call_function_program(
    function: &Function,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_call_function_new(function, debug_id)?)
}

/// Build a fixed-count repeat program (Poplar `Repeat`, Program.hpp:136).
pub fn repeat_program(
    body: &Program,
    count: u32,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_repeat_new(count, body, debug_id)?)
}

/// Build a repeat-while-true program (Poplar `RepeatWhileTrue`, Program.hpp:188). `predicate` is a
/// scalar tensor; any non-zero value is true.
pub fn repeat_while_true_program(
    cond: &Program,
    predicate: &crate::graph::Tensor,
    body: &Program,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_repeat_while_true_new(
        cond,
        &predicate.raw,
        body,
        debug_id,
    )?)
}

/// Build a repeat-while-false program (Poplar `RepeatWhileFalse`, Program.hpp:162).
pub fn repeat_while_false_program(
    cond: &Program,
    predicate: &crate::graph::Tensor,
    body: &Program,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_repeat_while_false_new(
        cond,
        &predicate.raw,
        body,
        debug_id,
    )?)
}

/// Build a program that repeats indefinitely (Poplar `Loop`, Program.hpp:200).
pub fn loop_program(body: &Program, debug_id: &str) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_loop_new(body, debug_id)?)
}

/// Build a two-branch conditional program (Poplar `If`, Program.hpp:219). `predicate` is a scalar tensor.
pub fn if_program(
    predicate: &crate::graph::Tensor,
    true_body: &Program,
    false_body: &Program,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_if_new(
        &predicate.raw,
        true_body,
        false_body,
        debug_id,
    )?)
}

/// Poplar `Switch` (Program.hpp:233) under construction.
///
/// `Switch::add` (Program.hpp:271) needs the concrete class, so cases are added here and
/// `into_program` hands the finished program to `Sequence::add_program`.
pub struct Switch {
    raw: poplar_sys::UniquePtr<ffi::SwitchBuilder>,
}

impl Switch {
    /// Switch with no cases and an empty default case (Program.hpp:258). `control` is a scalar tensor.
    pub fn new(
        control: &crate::graph::Tensor,
        debug_id: &str,
    ) -> Result<Self, crate::error::Error> {
        Ok(Self {
            raw: ffi::switch_builder_new(&control.raw, debug_id),
        })
    }

    /// Switch with an empty case list and the given default case body (Program.hpp:264).
    pub fn with_default(
        control: &crate::graph::Tensor,
        default_body: &Program,
        debug_id: &str,
    ) -> Result<Self, crate::error::Error> {
        Ok(Self {
            raw: ffi::switch_builder_with_default_new(&control.raw, default_body, debug_id),
        })
    }

    /// Add a case with `value` and `body` (Poplar `Switch::add`).
    pub fn add(&mut self, value: i32, body: &Program) -> Result<(), crate::error::Error> {
        ffi::switch_builder_add(self.raw.pin_mut(), value, body)?;
        Ok(())
    }

    /// The finished program, ready for `Sequence::add_program`.
    pub fn into_program(self) -> Result<Program, crate::error::Error> {
        Ok(ffi::switch_builder_finish(self.raw)?)
    }
}

/// Construct a standalone C++ VertexRef value. Graph-created vertices should use `Graph::add_vertex`.
/// Construct a standalone C++ FieldRef value.
/// Construct a ComputeSet handle by its Poplar id.
pub fn compute_set_from_id(id: u32) -> poplar_sys::UniquePtr<ffi::ComputeSet> {
    ffi::compute_set_new(id)
}

/// Compare standalone ComputeSet handles using Poplar equality.
pub fn compute_set_equal(
    lhs: &poplar_sys::UniquePtr<ffi::ComputeSet>,
    rhs: &poplar_sys::UniquePtr<ffi::ComputeSet>,
) -> bool {
    ffi::compute_set_eq(lhs, rhs)
}

/// Compare Function handles using Poplar equality.
pub fn function_equal(lhs: &Function, rhs: &Function) -> bool {
    ffi::function_eq(lhs, rhs)
}

/// Compare FunctionBuffer handles using Poplar equality.
pub fn function_buffer_equal(lhs: &FunctionBuffer, rhs: &FunctionBuffer) -> bool {
    ffi::function_buffer_eq(lhs, rhs)
}

/// Construct an empty C++ Program handle.
pub fn empty_program() -> Program {
    ffi::program_new()
}

/// Clone a C++ Program value.
pub fn clone_program(program: &Program) -> Program {
    ffi::program_clone(program)
}

/// Compare Program values using Poplar equality.
pub fn program_equal(lhs: &Program, rhs: &Program) -> bool {
    ffi::program_equal(lhs, rhs)
}

pub fn assign_program_copy(lhs: &mut Program, rhs: &Program) -> Result<(), crate::error::Error> {
    Ok(ffi::program_assign_copy(lhs.pin_mut(), rhs)?)
}

pub fn assign_program_move(
    lhs: &mut Program,
    rhs: &mut Program,
) -> Result<(), crate::error::Error> {
    Ok(ffi::program_assign_move(lhs.pin_mut(), rhs.pin_mut())?)
}

/// Build an Execute program for a compute set.
pub fn execute_program(
    set: &crate::graph::ComputeSet,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_execute_new(&set.raw, debug_id)?)
}

/// Build a tensor copy with an explicit outlining choice.
pub fn copy_tensor_program(
    src: &crate::graph::Tensor,
    dst: &crate::graph::Tensor,
    dont_outline: bool,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_copy_tensor_new(
        &src.raw,
        &dst.raw,
        dont_outline,
        debug_id,
    )?)
}

/// Copy a data stream to a tensor.
pub fn copy_stream_to_tensor_program(
    stream: &crate::graph::DataStream,
    dst: &crate::graph::Tensor,
    optimise_memory: bool,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_copy_stream_to_tensor_new(
        &stream.raw,
        &dst.raw,
        optimise_memory,
        debug_id,
    )?)
}

/// Copy a tensor to a data stream.
pub fn copy_tensor_to_stream_program(
    src: &crate::graph::Tensor,
    stream: &crate::graph::DataStream,
    optimise_memory: bool,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_copy_tensor_to_stream_new(
        &src.raw,
        &stream.raw,
        optimise_memory,
        debug_id,
    )?)
}

/// Copy a remote buffer into a tensor.
pub fn copy_remote_buffer_to_tensor_program(
    buffer: &crate::core_runtime::RemoteBuffer,
    dst: &crate::graph::Tensor,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_copy_remote_to_tensor_new(
        &buffer.raw, &dst.raw, debug_id,
    )?)
}

/// Copy selected rows from a remote buffer into a tensor.
pub fn copy_remote_buffer_range_to_tensor_program(
    buffer: &crate::core_runtime::RemoteBuffer,
    dst: &crate::graph::Tensor,
    offset: &crate::graph::Tensor,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_copy_remote_range_to_tensor_new(
        &buffer.raw,
        &dst.raw,
        &offset.raw,
        debug_id,
    )?)
}

/// Copy a tensor into a remote buffer.
pub fn copy_tensor_to_remote_buffer_program(
    src: &crate::graph::Tensor,
    buffer: &crate::core_runtime::RemoteBuffer,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_copy_tensor_to_remote_new(
        &src.raw, &buffer.raw, debug_id,
    )?)
}

/// Copy selected tensor rows into a remote buffer.
pub fn copy_tensor_range_to_remote_buffer_program(
    src: &crate::graph::Tensor,
    buffer: &crate::core_runtime::RemoteBuffer,
    offset: &crate::graph::Tensor,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_copy_tensor_range_to_remote_new(
        &src.raw,
        &buffer.raw,
        &offset.raw,
        debug_id,
    )?)
}

/// Copy a FunctionBuffer into its Function.
pub fn copy_function_buffer_program(
    buffer: &FunctionBuffer,
    function: &Function,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_copy_function_buffer_new(
        buffer, function, debug_id,
    )?)
}

/// Build a Sequence from a list of programs using the provided graph context.
pub fn sequence_from_programs(
    graph: &crate::graph::Graph,
    programs: Vec<Program>,
    debug_id: &str,
) -> Result<crate::program::Sequence, crate::error::Error> {
    let raw = ffi::sequence_new_with_debug(debug_id)?;
    let mut sequence = crate::program::Sequence {
        graph: graph.cell.clone(),
        raw,
    };
    for program in &programs {
        sequence.add_program(program)?;
    }
    Ok(sequence)
}

/// Build a cross-replica tensor copy from parallel source/destination replica lists.
pub fn cross_replica_copy_program(
    src: &crate::graph::Tensor,
    dst: &crate::graph::Tensor,
    replicas: &[(u32, u32)],
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    let (from, to): (Vec<_>, Vec<_>) = replicas.iter().copied().unzip();
    Ok(ffi::program_cross_replica_copy_new(
        &src.raw, &dst.raw, &from, &to, debug_id,
    )?)
}

/// Build a program marking a tensor equal across replicas.
pub fn assume_equal_across_replicas_program(
    tensor: &crate::graph::Tensor,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_assume_equal_new(&tensor.raw, debug_id)?)
}

/// Scope a child program in a Poplar block.
pub fn block_program(body: &Program, debug_id: &str) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_block_new(body, debug_id)?)
}

/// Build an unconditional abort program.
pub fn abort_program(debug_id: &str) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_abort_new(debug_id)?)
}

/// Build an unconditional abort program with a message.
pub fn abort_with_message_program(
    message: &str,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_abort_message_new(message, debug_id)?)
}

/// Build a conditional abort program.
pub fn abort_on_condition_program(
    predicate: &crate::graph::Tensor,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_abort_on_condition_new(
        &predicate.raw,
        debug_id,
    )?)
}

/// Build a conditional abort program with a message.
pub fn abort_on_condition_with_message_program(
    predicate: &crate::graph::Tensor,
    message: &str,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_abort_on_condition_message_new(
        &predicate.raw,
        message,
        debug_id,
    )?)
}

/// Build an ErrorProgram that reports `message` and a debug tensor.
pub fn error_program(
    message: &str,
    debug_tensor: &crate::graph::Tensor,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_error_new(
        message,
        &debug_tensor.raw,
        debug_id,
    )?)
}

/// Format used for floating-point elements in PrintTensor output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum PrintFloatFormat {
    Auto = 0,
    Fixed = 1,
    Scientific = 2,
    None = 3,
}

/// PrintTensor formatting options.
pub struct PrintTensorFmt {
    raw: poplar_sys::UniquePtr<ffi::PrintTensorFmt>,
}

impl PrintTensorFmt {
    pub fn new(
        summary_threshold: u32,
        edge_items: u32,
        max_line_width: u32,
        digits: u32,
        float_format: PrintFloatFormat,
        separator: u8,
        open_bracket: u8,
        close_bracket: u8,
    ) -> Self {
        Self {
            raw: ffi::print_tensor_fmt_new(
                summary_threshold,
                edge_items,
                max_line_width,
                digits,
                float_format as u32,
                separator,
                open_bracket,
                close_bracket,
            ),
        }
    }

    pub fn disable_formatting() -> Self {
        Self {
            raw: ffi::print_tensor_fmt_disable_new(),
        }
    }
}

pub fn print_tensor_program(
    tensor: &crate::graph::Tensor,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_print_tensor_new(&tensor.raw, debug_id)?)
}

pub fn print_tensor_title_program(
    title: &str,
    tensor: &crate::graph::Tensor,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_print_tensor_title_new(
        title,
        &tensor.raw,
        debug_id,
    )?)
}

pub fn print_tensor_with_format_program(
    tensor: &crate::graph::Tensor,
    fmt: &PrintTensorFmt,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_print_tensor_fmt_new(
        &tensor.raw,
        &fmt.raw,
        debug_id,
    )?)
}

pub fn print_tensor_title_with_format_program(
    title: &str,
    tensor: &crate::graph::Tensor,
    fmt: &PrintTensorFmt,
    debug_id: &str,
) -> Result<Program, crate::error::Error> {
    Ok(ffi::program_print_tensor_title_fmt_new(
        title,
        &tensor.raw,
        &fmt.raw,
        debug_id,
    )?)
}

/// Dump a lowered program through an in-memory C++ stream.
pub fn dump_program(graph: &crate::graph::Graph, program: &Program) -> String {
    ffi::program_dump(&graph.cell.borrow(), program)
}

impl Switch {
    /// Construct a switch from cases. The default case is empty unless provided by `with_default`.
    pub fn with_cases(
        control: &crate::graph::Tensor,
        cases: Vec<(i32, Program)>,
        bounds_check: bool,
        debug_id: &str,
    ) -> Result<Self, crate::error::Error> {
        let mut switch = if bounds_check {
            Self {
                raw: ffi::switch_builder_with_bounds_check_new(&control.raw, debug_id),
            }
        } else {
            Self {
                raw: ffi::switch_builder_new(&control.raw, debug_id),
            }
        };
        for (value, body) in cases {
            switch.add(value, &body)?;
        }
        Ok(switch)
    }

    /// Construct a switch from cases and an explicit default program.
    pub fn with_cases_and_default(
        control: &crate::graph::Tensor,
        cases: Vec<(i32, Program)>,
        default_body: &Program,
        debug_id: &str,
    ) -> Result<Self, crate::error::Error> {
        let mut switch = Self {
            raw: ffi::switch_builder_with_default_new(&control.raw, default_body, debug_id),
        };
        for (value, body) in cases {
            switch.add(value, &body)?;
        }
        Ok(switch)
    }

    /// Construct a switch that marks the default case unreachable.
    pub fn with_unreachable_default(
        control: &crate::graph::Tensor,
        debug_id: &str,
    ) -> Result<Self, crate::error::Error> {
        Ok(Self {
            raw: ffi::switch_builder_unreachable_new(&control.raw, debug_id),
        })
    }
}

#[cfg(test)]
mod print_tensor_fmt_tests {
    use super::PrintFloatFormat;

    #[test]
    fn print_float_format_codes_are_exhaustive() {
        assert_eq!(PrintFloatFormat::Auto as u32, 0);
        assert_eq!(PrintFloatFormat::Fixed as u32, 1);
        assert_eq!(PrintFloatFormat::Scientific as u32, 2);
        assert_eq!(PrintFloatFormat::None as u32, 3);
    }
}
