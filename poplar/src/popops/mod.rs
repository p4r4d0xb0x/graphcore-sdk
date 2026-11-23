//! PopOps: tensor operations (`popops/*.hpp`).
//!
//! Element-wise maps built from [`Expr`] trees, reductions, casts, scaled adds,
//! dynamic slicing, gather/scatter, sort, top-k, padding, encoding and loops. The non-element-wise
//! operators are in [`ops`].

pub mod expr;
pub mod ops;

use std::rc::Rc;

use poplar_sys::bridge::popops::ffi;

use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, GraphCell, Tensor};
use crate::program::Sequence;
use crate::tensor_list::TensorList;

pub use expr::{BinaryOp, Expr, TernaryOp, UnaryOp};

/// `popops::expr::UnaryOpType` (ExprOp.hpp); discriminant = declaration order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOpType {
    Absolute,
    Asin,
    BitwiseNot,
    Cbrt,
    Ceil,
    Cos,
    CountLeadingZeros,
    Erf,
    Exponent,
    ExponentMinusOne,
    Exponent2,
    Floor,
    GeluErf,
    Inverse,
    IsFinite,
    IsInf,
    IsNan,
    Logarithm,
    LogarithmOnePlus,
    LogicalNot,
    Negate,
    NearbyInt,
    Popcount,
    Relu,
    Signum,
    Sin,
    Tan,
    Tanh,
    Round,
    Sqrt,
    Square,
    Sigmoid,
    Rsqrt,
    Trunc,
}

/// `popops::expr::BinaryOpType` (ExprOp.hpp); discriminant = declaration order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOpType {
    Add,
    Atan2,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    BitwiseXnor,
    Divide,
    Equal,
    GreaterThanEqual,
    GreaterThan,
    InvStdDevToVariance,
    LessThanEqual,
    LogicalAnd,
    LogicalOr,
    LessThan,
    Maximum,
    Minimum,
    Multiply,
    NotEqual,
    Power,
    Remainder,
    ShiftLeft,
    ShiftRight,
    ShiftRightSignExtend,
    Subtract,
    VarianceToInvStdDev,
}

/// `popops::expr::TernaryOpType` (ExprOp.hpp); discriminant = declaration order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TernaryOpType {
    Clamp,
    Select,
}

/// `popops::Operation` (OperationDef.hpp); discriminant = declaration order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operation {
    Add,
    Mul,
    Min,
    Max,
    LogicalAnd,
    LogicalOr,
    SquareAdd,
    LogAdd,
}

impl UnaryOpType {
    /// `popops::expr::ostream_ext::operator<<` text (ExprOpUtils.hpp).
    pub fn to_cpp_string(self) -> Result<String, Error> {
        Ok(ffi::expr_unary_op_name(self as u32)?)
    }

    /// Returns the JSON representation of `poputil::toProfileValue(this)`.
    pub fn profile_value_json(self) -> Result<String, Error> {
        Ok(ffi::profile_value_expr_unary(self as u32)?)
    }
}

impl BinaryOpType {
    /// `popops::expr::ostream_ext::operator<<` text (ExprOpUtils.hpp).
    pub fn to_cpp_string(self) -> Result<String, Error> {
        Ok(ffi::expr_binary_op_name(self as u32)?)
    }

    /// Returns the JSON representation of `poputil::toProfileValue(this)`.
    pub fn profile_value_json(self) -> Result<String, Error> {
        Ok(ffi::profile_value_expr_binary(self as u32)?)
    }
}

impl TernaryOpType {
    /// `popops::expr::ostream_ext::operator<<` text (ExprOpUtils.hpp).
    pub fn to_cpp_string(self) -> Result<String, Error> {
        Ok(ffi::expr_ternary_op_name(self as u32)?)
    }

    /// Returns the JSON representation of `poputil::toProfileValue(this)`.
    pub fn profile_value_json(self) -> Result<String, Error> {
        Ok(ffi::profile_value_expr_ternary(self as u32)?)
    }
}

impl Operation {
    /// `popops::operator<<` text (Operation.hpp). `operator>>` is excluded: not expressible in cxx: istream extraction.
    pub fn to_cpp_string(self) -> Result<String, Error> {
        Ok(ffi::operation_name(self as u32)?)
    }

    /// `poputil::asString` (OperationDefUtil.hpp).
    pub fn as_string(self) -> Result<String, Error> {
        Ok(ffi::operation_as_string(self as u32)?)
    }

    /// `poputil::VertexTemplateToString<popops::Operation>::to_string` (OperationDefUtil.hpp).
    /// Calls only that static specialization method; the C++ template type is not reified.
    pub fn vertex_template_string(self) -> Result<String, Error> {
        Ok(ffi::operation_vertex_template(self as u32)?)
    }
}


/// `popops::Operation` values accepted by `reduce`. Codes are mapped in `shim/popops.cc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Add,
    Mul,
    Min,
    Max,
}

impl ReduceOp {
    fn code(self) -> u8 {
        match self {
            Self::Add => 0,
            Self::Mul => 1,
            Self::Min => 2,
            Self::Max => 3,
        }
    }
}

/// Registers popops vertex codelets with `graph`. Call once per graph before using popops ops.
pub fn add_codelets(graph: &Graph) -> Result<(), Error> {
    let mut raw = graph.cell.borrow_mut();
    Ok(ffi::add_codelets(raw.pin_mut())?)
}

/// Element-wise `a + b` appended to `seq`; returns the result tensor on the same graph.
pub fn add(graph: &Graph, a: &Tensor, b: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_same_graph(graph, &[&a.graph, &b.graph], &seq.graph)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::add(raw_graph.pin_mut(), &a.raw, &b.raw, seq.raw.pin_mut())?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// Adds tensors into the first tensor in place.
pub fn add_in_place(graph: &Graph, a: &Tensor, b: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check_same_graph(graph, &[&a.graph, &b.graph], &seq.graph)?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::add_in_place(raw_graph.pin_mut(), &a.raw, &b.raw, seq.raw.pin_mut())?)
}

/// Adds tensors into `out`.
pub fn add_with_output(graph: &Graph, a: &Tensor, b: &Tensor, out: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check_same_graph(graph, &[&a.graph, &b.graph, &out.graph], &seq.graph)?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::add_with_output(raw_graph.pin_mut(), &a.raw, &b.raw, &out.raw, seq.raw.pin_mut())?)
}

/// Adds a scalar to a tensor.
pub fn add_scalar<T: ScalarElement>(graph: &Graph, a: &Tensor, value: T, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_same_graph(graph, &[&a.graph], &seq.graph)?;
    let bytes = T::encode(&[value]);
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::add_scalar(raw_graph.pin_mut(), &a.raw, &bytes, T::CODE, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// Adds a scalar to a tensor, with the scalar as the left operand.
pub fn add_scalar_l<T: ScalarElement>(graph: &Graph, value: T, b: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_same_graph(graph, &[&b.graph], &seq.graph)?;
    let bytes = T::encode(&[value]);
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::add_scalar_l(raw_graph.pin_mut(), &bytes, T::CODE, &b.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// Adds a scalar to a tensor in place.
pub fn add_scalar_in_place<T: ScalarElement>(graph: &Graph, a: &Tensor, value: T, seq: &mut Sequence) -> Result<(), Error> {
    check_same_graph(graph, &[&a.graph], &seq.graph)?;
    let bytes = T::encode(&[value]);
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::add_scalar_in_place(raw_graph.pin_mut(), &a.raw, &bytes, T::CODE, seq.raw.pin_mut())?)
}

/// Adds a scalar to `a` and writes to `out`.
pub fn add_scalar_with_output<T: ScalarElement>(graph: &Graph, a: &Tensor, value: T, out: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check_same_graph(graph, &[&a.graph, &out.graph], &seq.graph)?;
    let bytes = T::encode(&[value]);
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::add_scalar_with_output(raw_graph.pin_mut(), &a.raw, &bytes, T::CODE, &out.raw, seq.raw.pin_mut())?)
}

/// Adds `value` to `b` and writes to `out`.
pub fn add_scalar_l_with_output<T: ScalarElement>(graph: &Graph, value: T, b: &Tensor, out: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check_same_graph(graph, &[&b.graph, &out.graph], &seq.graph)?;
    let bytes = T::encode(&[value]);
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::add_scalar_l_with_output(raw_graph.pin_mut(), &bytes, T::CODE, &b.raw, &out.raw, seq.raw.pin_mut())?)
}

/// Casts `src` to element type `T`, appended to `seq`; returns the cast tensor on the same graph.
pub fn cast<T: Element>(graph: &Graph, src: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_same_graph(graph, &[&src.graph], &seq.graph)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::cast(raw_graph.pin_mut(), &src.raw, T::CODE, seq.raw.pin_mut())?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// Reduces `input` over `dims` with `op`, output element type `T`, appended to `seq`.
pub fn reduce<T: Element>(
    graph: &Graph,
    input: &Tensor,
    dims: &[usize],
    op: ReduceOp,
    seq: &mut Sequence,
) -> Result<Tensor, Error> {
    check_same_graph(graph, &[&input.graph], &seq.graph)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::reduce(
        raw_graph.pin_mut(),
        &input.raw,
        T::CODE,
        dims,
        op.code(),
        seq.raw.pin_mut(),
    )?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// In-place `a = scale_a * a + scale_b * b` (float scales), appended to `seq`.
pub fn scaled_add_to(
    graph: &Graph,
    a: &Tensor,
    scale_a: f32,
    b: &Tensor,
    scale_b: f32,
    seq: &mut Sequence,
) -> Result<(), Error> {
    check_same_graph(graph, &[&a.graph, &b.graph], &seq.graph)?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::scaled_add_to(
        raw_graph.pin_mut(),
        &a.raw,
        scale_a,
        &b.raw,
        scale_b,
        seq.raw.pin_mut(),
    )?)
}

/// Checks whether a scalar type is compatible with the selected tensor element type.
pub fn check_types<T: Element, C: ScalarElement>(constant: C) -> Result<(), Error> {
    let bytes = C::encode(&[constant]);
    Ok(ffi::check_types(T::CODE, &bytes, C::CODE)?)
}

macro_rules! variance_conversion_api {
    ($tensor_with_type:ident, $tensor_default:ident, $scalar_f32_with_type:ident,
     $scalar:ident, $scalar_left:ident, $in_place:ident,
     $in_place_scalar:ident, $with_output:ident, $with_output_scalar:ident,
     $with_output_scalar_left:ident, $direction:expr) => {
        pub fn $tensor_with_type<T: Element>(
            graph: &Graph, src: &Tensor, epsilon: &Tensor, seq: &mut Sequence,
        ) -> Result<Tensor, Error> {
            check_same_graph(graph, &[&src.graph, &epsilon.graph], &seq.graph)?;
            let mut raw_graph = graph.cell.borrow_mut();
            let raw = ffi::convert_variance(
                raw_graph.pin_mut(), $direction, &src.raw, &epsilon.raw, T::CODE, seq.raw.pin_mut(),
            )?;
            Ok(Tensor { graph: graph.cell.clone(), raw })
        }

        pub fn $tensor_default(
            graph: &Graph, src: &Tensor, epsilon: &Tensor, seq: &mut Sequence,
        ) -> Result<Tensor, Error> {
            check_same_graph(graph, &[&src.graph, &epsilon.graph], &seq.graph)?;
            let mut raw_graph = graph.cell.borrow_mut();
            let raw = ffi::convert_variance_default(
                raw_graph.pin_mut(), $direction, &src.raw, &epsilon.raw, seq.raw.pin_mut(),
            )?;
            Ok(Tensor { graph: graph.cell.clone(), raw })
        }

        pub fn $scalar_f32_with_type<T: Element>(
            graph: &Graph, src: &Tensor, epsilon: f32, seq: &mut Sequence,
        ) -> Result<Tensor, Error> {
            check_same_graph(graph, &[&src.graph], &seq.graph)?;
            let mut raw_graph = graph.cell.borrow_mut();
            let raw = ffi::convert_variance_f32_with_type(
                raw_graph.pin_mut(), $direction, &src.raw, epsilon, T::CODE, seq.raw.pin_mut(),
            )?;
            Ok(Tensor { graph: graph.cell.clone(), raw })
        }

        pub fn $scalar<C: ScalarElement>(
            graph: &Graph, src: &Tensor, epsilon: C, seq: &mut Sequence,
        ) -> Result<Tensor, Error> {
            check_same_graph(graph, &[&src.graph], &seq.graph)?;
            let bytes = C::encode(&[epsilon]);
            let mut raw_graph = graph.cell.borrow_mut();
            let raw = ffi::convert_variance_scalar(
                raw_graph.pin_mut(), $direction, &src.raw, &bytes, C::CODE, seq.raw.pin_mut(),
            )?;
            Ok(Tensor { graph: graph.cell.clone(), raw })
        }

        pub fn $scalar_left<C: ScalarElement>(
            graph: &Graph, src: C, epsilon: &Tensor, seq: &mut Sequence,
        ) -> Result<Tensor, Error> {
            check_same_graph(graph, &[&epsilon.graph], &seq.graph)?;
            let bytes = C::encode(&[src]);
            let mut raw_graph = graph.cell.borrow_mut();
            let raw = ffi::convert_variance_scalar_left(
                raw_graph.pin_mut(), $direction, &bytes, C::CODE, &epsilon.raw, seq.raw.pin_mut(),
            )?;
            Ok(Tensor { graph: graph.cell.clone(), raw })
        }

        pub fn $in_place(
            graph: &Graph, src: &Tensor, epsilon: &Tensor, seq: &mut Sequence,
        ) -> Result<(), Error> {
            check_same_graph(graph, &[&src.graph, &epsilon.graph], &seq.graph)?;
            let mut raw_graph = graph.cell.borrow_mut();
            Ok(ffi::convert_variance_in_place(
                raw_graph.pin_mut(), $direction, &src.raw, &epsilon.raw, seq.raw.pin_mut(),
            )?)
        }

        pub fn $in_place_scalar<C: ScalarElement>(
            graph: &Graph, src: &Tensor, epsilon: C, seq: &mut Sequence,
        ) -> Result<(), Error> {
            check_same_graph(graph, &[&src.graph], &seq.graph)?;
            let bytes = C::encode(&[epsilon]);
            let mut raw_graph = graph.cell.borrow_mut();
            Ok(ffi::convert_variance_in_place_scalar(
                raw_graph.pin_mut(), $direction, &src.raw, &bytes, C::CODE, seq.raw.pin_mut(),
            )?)
        }

        pub fn $with_output(
            graph: &Graph, src: &Tensor, epsilon: &Tensor, out: &Tensor,
            seq: &mut Sequence,
        ) -> Result<(), Error> {
            check_same_graph(graph, &[&src.graph, &epsilon.graph, &out.graph], &seq.graph)?;
            let mut raw_graph = graph.cell.borrow_mut();
            Ok(ffi::convert_variance_with_output(
                raw_graph.pin_mut(), $direction, &src.raw, &epsilon.raw, &out.raw, seq.raw.pin_mut(),
            )?)
        }

        pub fn $with_output_scalar<C: ScalarElement>(
            graph: &Graph, src: &Tensor, epsilon: C, out: &Tensor,
            seq: &mut Sequence,
        ) -> Result<(), Error> {
            check_same_graph(graph, &[&src.graph, &out.graph], &seq.graph)?;
            let bytes = C::encode(&[epsilon]);
            let mut raw_graph = graph.cell.borrow_mut();
            Ok(ffi::convert_variance_with_output_scalar(
                raw_graph.pin_mut(), $direction, &src.raw, &bytes, C::CODE, &out.raw, seq.raw.pin_mut(),
            )?)
        }

        pub fn $with_output_scalar_left<C: ScalarElement>(
            graph: &Graph, src: C, epsilon: &Tensor, out: &Tensor,
            seq: &mut Sequence,
        ) -> Result<(), Error> {
            check_same_graph(graph, &[&epsilon.graph, &out.graph], &seq.graph)?;
            let bytes = C::encode(&[src]);
            let mut raw_graph = graph.cell.borrow_mut();
            Ok(ffi::convert_variance_with_output_scalar_left(
                raw_graph.pin_mut(), $direction, &bytes, C::CODE, &epsilon.raw, &out.raw,
                seq.raw.pin_mut(),
            )?)
        }
    };
}

variance_conversion_api!(
    variance_to_inv_std_dev_with_type,
    variance_to_inv_std_dev,
    variance_to_inv_std_dev_f32_with_type,
    variance_to_inv_std_dev_scalar,
    variance_to_inv_std_dev_scalar_left,
    variance_to_inv_std_dev_in_place,
    variance_to_inv_std_dev_in_place_scalar,
    variance_to_inv_std_dev_with_output,
    variance_to_inv_std_dev_with_output_scalar,
    variance_to_inv_std_dev_with_output_scalar_left,
    0
);
variance_conversion_api!(
    inv_std_dev_to_variance_with_type,
    inv_std_dev_to_variance,
    inv_std_dev_to_variance_f32_with_type,
    inv_std_dev_to_variance_scalar,
    inv_std_dev_to_variance_scalar_left,
    inv_std_dev_to_variance_in_place,
    inv_std_dev_to_variance_in_place_scalar,
    inv_std_dev_to_variance_with_output,
    inv_std_dev_to_variance_with_output_scalar,
    inv_std_dev_to_variance_with_output_scalar_left,
    1
);

/// Emits the generated codelet text for `expr` and `inputs` on `graph`'s target.
pub fn output_generated_codelet(
    graph: &Graph,
    expr: &Expr,
    inputs: &[&Tensor],
) -> Result<String, Error> {
    if inputs.is_empty() {
        return Err(Error::invalid_input("output_generated_codelet requires at least one input"));
    }
    let mut list = TensorList::new()?;
    for input in inputs {
        if !Rc::ptr_eq(&graph.cell, &input.graph) {
            return Err(Error::foreign_graph());
        }
        list.push(input)?;
    }
    let flat = expr::flatten(expr);
    let raw_graph = graph.cell.borrow();
    let raw_graph = raw_graph
        .as_ref()
        .ok_or_else(|| Error::invalid_input("graph pointer is null"))?;
    Ok(ffi::output_generated_codelet(
        raw_graph,
        &flat.nodes,
        &flat.values,
        &list.raw,
    )?)
}

/// Evaluates `expr` element-wise over `inputs` (`Placeholder(i)` is `inputs[i-1]`); returns the
/// result tensor on the same graph. `inputs` must be non-empty and all on `graph`.
pub fn map(graph: &Graph, expr: &Expr, inputs: &[&Tensor], seq: &mut Sequence) -> Result<Tensor, Error> {
    let list = input_list(graph, inputs, seq)?;
    let flat = expr::flatten(expr);
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::map_expr(
        raw_graph.pin_mut(),
        &flat.nodes,
        &flat.values,
        &list.raw,
        seq.raw.pin_mut(),
    )?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// Writes `expr` element-wise over `inputs` back into the first input's storage (`mapInPlace`).
pub fn map_in_place(graph: &Graph, expr: &Expr, inputs: &[&Tensor], seq: &mut Sequence) -> Result<(), Error> {
    let list = input_list(graph, inputs, seq)?;
    let flat = expr::flatten(expr);
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::map_expr_in_place(
        raw_graph.pin_mut(),
        &flat.nodes,
        &flat.values,
        &list.raw,
        seq.raw.pin_mut(),
    )?)
}

/// Writes `expr` element-wise over `inputs` into the existing tensor `out` (`mapWithOutput`).
pub fn map_with_output(
    graph: &Graph,
    expr: &Expr,
    inputs: &[&Tensor],
    out: &Tensor,
    seq: &mut Sequence,
) -> Result<(), Error> {
    check_same_graph(graph, &[&out.graph], &seq.graph)?;
    let list = input_list(graph, inputs, seq)?;
    let flat = expr::flatten(expr);
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::map_expr_with_output(
        raw_graph.pin_mut(),
        &flat.nodes,
        &flat.values,
        &list.raw,
        &out.raw,
        seq.raw.pin_mut(),
    )?)
}

/// Applies several expressions in one `popops::map(vector<expr::Any>)` call.
pub fn map_many(
    graph: &Graph,
    expressions: &[Expr],
    inputs: &[&Tensor],
    seq: &mut Sequence,
) -> Result<Vec<Tensor>, Error> {
    let list = input_list(graph, inputs, seq)?;
    let flat = expr::flatten_many(expressions);
    let mut raw_graph = graph.cell.borrow_mut();
    let raw_results = ffi::map_expr_many(
        raw_graph.pin_mut(),
        &flat.nodes,
        &flat.values,
        &flat.roots,
        &list.raw,
        seq.raw.pin_mut(),
    )?;
    let count = ffi::popops_tensor_list_len(&raw_results)?;
    let mut results = Vec::with_capacity(count);
    for index in 0..count {
        results.push(Tensor {
            graph: graph.cell.clone(),
            raw: ffi::popops_tensor_list_get(&raw_results, index)?,
        });
    }
    Ok(results)
}

/// Applies several expressions in one `popops::mapInPlace(vector<expr::Any>)` call.
pub fn map_many_in_place(
    graph: &Graph,
    expressions: &[Expr],
    inputs: &[&Tensor],
    seq: &mut Sequence,
) -> Result<(), Error> {
    let list = input_list(graph, inputs, seq)?;
    let flat = expr::flatten_many(expressions);
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::map_expr_many_in_place(
        raw_graph.pin_mut(),
        &flat.nodes,
        &flat.values,
        &flat.roots,
        &list.raw,
        seq.raw.pin_mut(),
    )?)
}

/// Writes several expressions using one `popops::mapWithOutput(vector<expr::Any>)` call.
pub fn map_many_with_output(
    graph: &Graph,
    expressions: &[Expr],
    inputs: &[&Tensor],
    outputs: &[&Tensor],
    seq: &mut Sequence,
) -> Result<(), Error> {
    if outputs.len() != expressions.len() {
        return Err(Error::invalid_input(
            "map_many_with_output needs one output tensor per expression",
        ));
    }
    let input_tensors = input_list(graph, inputs, seq)?;
    let output_tensors = input_list(graph, outputs, seq)?;
    let flat = expr::flatten_many(expressions);
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::map_expr_many_with_output(
        raw_graph.pin_mut(),
        &flat.nodes,
        &flat.values,
        &flat.roots,
        &input_tensors.raw,
        &output_tensors.raw,
        seq.raw.pin_mut(),
    )?)
}

fn map_op_tensor(
    graph: &Graph,
    op_kind: u8,
    ordinal: u32,
    inputs: &[&Tensor],
    seq: &mut Sequence,
) -> Result<Tensor, Error> {
    let list = input_list(graph, inputs, seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::map_op(raw_graph.pin_mut(), op_kind, ordinal, &list.raw, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

fn map_op_in_place(
    graph: &Graph,
    op_kind: u8,
    ordinal: u32,
    inputs: &[&Tensor],
    seq: &mut Sequence,
) -> Result<(), Error> {
    let list = input_list(graph, inputs, seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::map_op_in_place(
        raw_graph.pin_mut(), op_kind, ordinal, &list.raw, seq.raw.pin_mut(),
    )?)
}

fn map_op_with_output(
    graph: &Graph,
    op_kind: u8,
    ordinal: u32,
    inputs: &[&Tensor],
    out: &Tensor,
    seq: &mut Sequence,
) -> Result<(), Error> {
    check_same_graph(graph, &[&out.graph], &seq.graph)?;
    let list = input_list(graph, inputs, seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::map_op_with_output(
        raw_graph.pin_mut(), op_kind, ordinal, &list.raw, &out.raw, seq.raw.pin_mut(),
    )?)
}

macro_rules! unary_op_map_api {
    ($map:ident, $in_place:ident, $with_output:ident) => {
        pub fn $map(graph: &Graph, op: UnaryOpType, a: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
            map_op_tensor(graph, 0, op as u32, &[a], seq)
        }
        pub fn $in_place(graph: &Graph, op: UnaryOpType, a: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
            map_op_in_place(graph, 0, op as u32, &[a], seq)
        }
        pub fn $with_output(graph: &Graph, op: UnaryOpType, a: &Tensor, out: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
            map_op_with_output(graph, 0, op as u32, &[a], out, seq)
        }
    };
}

macro_rules! binary_op_map_api {
    ($map:ident, $in_place:ident, $with_output:ident) => {
        pub fn $map(graph: &Graph, op: BinaryOpType, a: &Tensor, b: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
            map_op_tensor(graph, 1, op as u32, &[a, b], seq)
        }
        pub fn $in_place(graph: &Graph, op: BinaryOpType, a: &Tensor, b: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
            map_op_in_place(graph, 1, op as u32, &[a, b], seq)
        }
        pub fn $with_output(graph: &Graph, op: BinaryOpType, a: &Tensor, b: &Tensor, out: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
            map_op_with_output(graph, 1, op as u32, &[a, b], out, seq)
        }
    };
}

macro_rules! ternary_op_map_api {
    ($map:ident, $in_place:ident, $with_output:ident) => {
        pub fn $map(graph: &Graph, op: TernaryOpType, a: &Tensor, b: &Tensor, c: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
            map_op_tensor(graph, 2, op as u32, &[a, b, c], seq)
        }
        pub fn $in_place(graph: &Graph, op: TernaryOpType, a: &Tensor, b: &Tensor, c: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
            map_op_in_place(graph, 2, op as u32, &[a, b, c], seq)
        }
        pub fn $with_output(graph: &Graph, op: TernaryOpType, a: &Tensor, b: &Tensor, c: &Tensor, out: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
            map_op_with_output(graph, 2, op as u32, &[a, b, c], out, seq)
        }
    };
}

unary_op_map_api!(map_unary_op, map_unary_op_in_place, map_unary_op_with_output);
binary_op_map_api!(map_binary_op, map_binary_op_in_place, map_binary_op_with_output);
ternary_op_map_api!(map_ternary_op, map_ternary_op_in_place, map_ternary_op_with_output);

/// Applies the element-wise `SELECT` operation.
pub fn select(graph: &Graph, condition: &Tensor, on_true: &Tensor, on_false: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    map_ternary_op(graph, TernaryOpType::Select, condition, on_true, on_false, seq)
}

/// Applies `SELECT` in place to the first input.
pub fn select_in_place(graph: &Graph, condition: &Tensor, on_true: &Tensor, on_false: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    map_ternary_op_in_place(graph, TernaryOpType::Select, condition, on_true, on_false, seq)
}

/// Applies `SELECT` and writes the result to `out`.
pub fn select_with_output(graph: &Graph, condition: &Tensor, on_true: &Tensor, on_false: &Tensor, out: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    map_ternary_op_with_output(graph, TernaryOpType::Select, condition, on_true, on_false, out, seq)
}

/// Applies the element-wise `CLAMP` operation.
pub fn clamp(graph: &Graph, value: &Tensor, lower: &Tensor, upper: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
    map_ternary_op(graph, TernaryOpType::Clamp, value, lower, upper, seq)
}

/// Applies `CLAMP` in place to the first input.
pub fn clamp_in_place(graph: &Graph, value: &Tensor, lower: &Tensor, upper: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    map_ternary_op_in_place(graph, TernaryOpType::Clamp, value, lower, upper, seq)
}

/// Applies `CLAMP` and writes the result to `out`.
pub fn clamp_with_output(graph: &Graph, value: &Tensor, lower: &Tensor, upper: &Tensor, out: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    map_ternary_op_with_output(graph, TernaryOpType::Clamp, value, lower, upper, out, seq)
}

/// Element-wise family over one tensor (`popops::<op>`, `<op>InPlace`, `<op>WithOutput`).
macro_rules! unary_elementwise {
    ($($name:ident, $in_place:ident, $with_output:ident, $ffi:ident, $ffi_in_place:ident, $ffi_with_output:ident;)*) => {
        $(
            pub fn $name(graph: &Graph, a: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
                check_same_graph(graph, &[&a.graph], &seq.graph)?;
                let mut raw_graph = graph.cell.borrow_mut();
                let raw = ffi::$ffi(raw_graph.pin_mut(), &a.raw, seq.raw.pin_mut())?;
                Ok(Tensor {
                    graph: graph.cell.clone(),
                    raw,
                })
            }

            pub fn $in_place(graph: &Graph, a: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
                check_same_graph(graph, &[&a.graph], &seq.graph)?;
                let mut raw_graph = graph.cell.borrow_mut();
                Ok(ffi::$ffi_in_place(raw_graph.pin_mut(), &a.raw, seq.raw.pin_mut())?)
            }

            pub fn $with_output(graph: &Graph, a: &Tensor, out: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
                check_same_graph(graph, &[&a.graph, &out.graph], &seq.graph)?;
                let mut raw_graph = graph.cell.borrow_mut();
                Ok(ffi::$ffi_with_output(raw_graph.pin_mut(), &a.raw, &out.raw, seq.raw.pin_mut())?)
            }
        )*
    };
}

/// Element-wise family over two tensors (`popops::<op>(a, b)`, `<op>InPlace`, `<op>WithOutput`).
macro_rules! binary_elementwise {
    ($($name:ident, $in_place:ident, $with_output:ident, $ffi:ident, $ffi_in_place:ident, $ffi_with_output:ident;)*) => {
        $(
            pub fn $name(graph: &Graph, a: &Tensor, b: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
                check_same_graph(graph, &[&a.graph, &b.graph], &seq.graph)?;
                let mut raw_graph = graph.cell.borrow_mut();
                let raw = ffi::$ffi(raw_graph.pin_mut(), &a.raw, &b.raw, seq.raw.pin_mut())?;
                Ok(Tensor {
                    graph: graph.cell.clone(),
                    raw,
                })
            }

            pub fn $in_place(graph: &Graph, a: &Tensor, b: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
                check_same_graph(graph, &[&a.graph, &b.graph], &seq.graph)?;
                let mut raw_graph = graph.cell.borrow_mut();
                Ok(ffi::$ffi_in_place(raw_graph.pin_mut(), &a.raw, &b.raw, seq.raw.pin_mut())?)
            }

            pub fn $with_output(
                graph: &Graph,
                a: &Tensor,
                b: &Tensor,
                out: &Tensor,
                seq: &mut Sequence,
            ) -> Result<(), Error> {
                check_same_graph(graph, &[&a.graph, &b.graph, &out.graph], &seq.graph)?;
                let mut raw_graph = graph.cell.borrow_mut();
                Ok(ffi::$ffi_with_output(
                    raw_graph.pin_mut(),
                    &a.raw,
                    &b.raw,
                    &out.raw,
                    seq.raw.pin_mut(),
                )?)
            }
        )*
    };
}

/// Element-wise family over one tensor with only value and WithOutput forms (e.g. `isFinite`).
macro_rules! unary_value_out_elementwise {
    ($($name:ident, $with_output:ident, $ffi:ident, $ffi_with_output:ident;)*) => {
        $(
            pub fn $name(graph: &Graph, a: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
                check_same_graph(graph, &[&a.graph], &seq.graph)?;
                let mut raw_graph = graph.cell.borrow_mut();
                let raw = ffi::$ffi(raw_graph.pin_mut(), &a.raw, seq.raw.pin_mut())?;
                Ok(Tensor {
                    graph: graph.cell.clone(),
                    raw,
                })
            }

            pub fn $with_output(graph: &Graph, a: &Tensor, out: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
                check_same_graph(graph, &[&a.graph, &out.graph], &seq.graph)?;
                let mut raw_graph = graph.cell.borrow_mut();
                Ok(ffi::$ffi_with_output(raw_graph.pin_mut(), &a.raw, &out.raw, seq.raw.pin_mut())?)
            }
        )*
    };
}

unary_elementwise! {
    abs, abs_in_place, abs_with_output, ew_abs, ew_abs_in_place, ew_abs_with_output;
    neg, neg_in_place, neg_with_output, ew_neg, ew_neg_in_place, ew_neg_with_output;
    exp, exp_in_place, exp_with_output, ew_exp, ew_exp_in_place, ew_exp_with_output;
    log, log_in_place, log_with_output, ew_log, ew_log_in_place, ew_log_with_output;
    sqrt, sqrt_in_place, sqrt_with_output, ew_sqrt, ew_sqrt_in_place, ew_sqrt_with_output;
    sigmoid, sigmoid_in_place, sigmoid_with_output, ew_sigmoid, ew_sigmoid_in_place, ew_sigmoid_with_output;
    tanh, tanh_in_place, tanh_with_output, ew_tanh, ew_tanh_in_place, ew_tanh_with_output;
    asin, asin_in_place, asin_with_output, ew_asin, ew_asin_in_place, ew_asin_with_output;
    cbrt, cbrt_in_place, cbrt_with_output, ew_cbrt, ew_cbrt_in_place, ew_cbrt_with_output;
    ceil, ceil_in_place, ceil_with_output, ew_ceil, ew_ceil_in_place, ew_ceil_with_output;
    cos, cos_in_place, cos_with_output, ew_cos, ew_cos_in_place, ew_cos_with_output;
    erf, erf_in_place, erf_with_output, ew_erf, ew_erf_in_place, ew_erf_with_output;
    exp2, exp2_in_place, exp2_with_output, ew_exp2, ew_exp2_in_place, ew_exp2_with_output;
    expm1, expm1_in_place, expm1_with_output, ew_expm1, ew_expm1_in_place, ew_expm1_with_output;
    floor, floor_in_place, floor_with_output, ew_floor, ew_floor_in_place, ew_floor_with_output;
    gelu_erf, gelu_erf_in_place, gelu_erf_with_output, ew_gelu_erf, ew_gelu_erf_in_place, ew_gelu_erf_with_output;
    inv, inv_in_place, inv_with_output, ew_inv, ew_inv_in_place, ew_inv_with_output;
    log1p, log1p_in_place, log1p_with_output, ew_log1p, ew_log1p_in_place, ew_log1p_with_output;
    logical_not, logical_not_in_place, logical_not_with_output, ew_logical_not, ew_logical_not_in_place, ew_logical_not_with_output;
    nearbyint, nearbyint_in_place, nearbyint_with_output, ew_nearbyint, ew_nearbyint_in_place, ew_nearbyint_with_output;
    popcount, popcount_in_place, popcount_with_output, ew_popcount, ew_popcount_in_place, ew_popcount_with_output;
    round, round_in_place, round_with_output, ew_round, ew_round_in_place, ew_round_with_output;
    rsqrt, rsqrt_in_place, rsqrt_with_output, ew_rsqrt, ew_rsqrt_in_place, ew_rsqrt_with_output;
    signum, signum_in_place, signum_with_output, ew_signum, ew_signum_in_place, ew_signum_with_output;
    sin, sin_in_place, sin_with_output, ew_sin, ew_sin_in_place, ew_sin_with_output;
    square, square_in_place, square_with_output, ew_square, ew_square_in_place, ew_square_with_output;
    tan, tan_in_place, tan_with_output, ew_tan, ew_tan_in_place, ew_tan_with_output;
    bitwise_not, bitwise_not_in_place, bitwise_not_with_output, ew_bitwise_not, ew_bitwise_not_in_place, ew_bitwise_not_with_output;
    count_leading_zeros, count_leading_zeros_in_place, count_leading_zeros_with_output, ew_count_leading_zeros, ew_count_leading_zeros_in_place, ew_count_leading_zeros_with_output;
}

unary_value_out_elementwise! {
    is_finite, is_finite_with_output, ew_is_finite, ew_is_finite_with_output;
}

binary_elementwise! {
    sub, sub_in_place, sub_with_output, ew_sub, ew_sub_in_place, ew_sub_with_output;
    mul, mul_in_place, mul_with_output, ew_mul, ew_mul_in_place, ew_mul_with_output;
    div, div_in_place, div_with_output, ew_div, ew_div_in_place, ew_div_with_output;
    pow, pow_in_place, pow_with_output, ew_pow, ew_pow_in_place, ew_pow_with_output;
    max, max_in_place, max_with_output, ew_max, ew_max_in_place, ew_max_with_output;
    min, min_in_place, min_with_output, ew_min, ew_min_in_place, ew_min_with_output;
    atan2, atan2_in_place, atan2_with_output, ew_atan2, ew_atan2_in_place, ew_atan2_with_output;
    bitwise_and, bitwise_and_in_place, bitwise_and_with_output, ew_bitwise_and, ew_bitwise_and_in_place, ew_bitwise_and_with_output;
    bitwise_or, bitwise_or_in_place, bitwise_or_with_output, ew_bitwise_or, ew_bitwise_or_in_place, ew_bitwise_or_with_output;
    bitwise_xnor, bitwise_xnor_in_place, bitwise_xnor_with_output, ew_bitwise_xnor, ew_bitwise_xnor_in_place, ew_bitwise_xnor_with_output;
    bitwise_xor, bitwise_xor_in_place, bitwise_xor_with_output, ew_bitwise_xor, ew_bitwise_xor_in_place, ew_bitwise_xor_with_output;
    eq, eq_in_place, eq_with_output, ew_eq, ew_eq_in_place, ew_eq_with_output;
    gt, gt_in_place, gt_with_output, ew_gt, ew_gt_in_place, ew_gt_with_output;
    gteq, gteq_in_place, gteq_with_output, ew_gteq, ew_gteq_in_place, ew_gteq_with_output;
    logical_and, logical_and_in_place, logical_and_with_output, ew_logical_and, ew_logical_and_in_place, ew_logical_and_with_output;
    logical_or, logical_or_in_place, logical_or_with_output, ew_logical_or, ew_logical_or_in_place, ew_logical_or_with_output;
    lt, lt_in_place, lt_with_output, ew_lt, ew_lt_in_place, ew_lt_with_output;
    lteq, lteq_in_place, lteq_with_output, ew_lteq, ew_lteq_in_place, ew_lteq_with_output;
    neq, neq_in_place, neq_with_output, ew_neq, ew_neq_in_place, ew_neq_with_output;
    rem, rem_in_place, rem_with_output, ew_rem, ew_rem_in_place, ew_rem_with_output;
    shift_left, shift_left_in_place, shift_left_with_output, ew_shift_left, ew_shift_left_in_place, ew_shift_left_with_output;
    shift_right, shift_right_in_place, shift_right_with_output, ew_shift_right, ew_shift_right_in_place, ew_shift_right_with_output;
    shift_right_sign_extend, shift_right_sign_extend_in_place, shift_right_sign_extend_with_output, ew_shift_right_sign_extend, ew_shift_right_sign_extend_in_place, ew_shift_right_sign_extend_with_output;
}

mod scalar_sealed {
    pub trait Sealed {}
}

/// Element types instantiated by popops' scalar (`constType`) overloads and `fill`.
///
/// Included: bool, i32, i64 (dispatched as C++ `long long`), u8, u32, u64, f32. Excluded (compile error if used):
/// i8, i16, u16 — `poputil::toProfileValue<signed char|short|unsigned short>` is neither specialized in
/// `poputil/DebugInfo.hpp:34-43` nor exported by `libpoputil.so` (`nm -DC --defined-only`), so the popops
/// instantiation does not link. Half — no `equivalent_device_type<poplar::Half>` (`Type.hpp:212-225`).
pub trait ScalarElement: Element + scalar_sealed::Sealed {}

macro_rules! impl_scalar_element {
    ($($ty:ty),* $(,)?) => {
        $(
            impl scalar_sealed::Sealed for $ty {}
            impl ScalarElement for $ty {}
        )*
    };
}

impl_scalar_element!(bool, i32, i64, u8, u32, u64, f32);

/// Scalar (constType) overloads of a binary element-wise family, generic over `ScalarElement`
/// (see `gen_scalar2.sh`).
macro_rules! binary_scalar_elementwise {
    ($($scalar:ident, $scalar_l:ident, $scalar_in_place:ident, $scalar_with_output:ident, $scalar_l_with_output:ident, $ffi_scalar:ident, $ffi_scalar_l:ident, $ffi_scalar_in_place:ident, $ffi_scalar_with_output:ident, $ffi_scalar_l_with_output:ident;)*) => {
        $(
            pub fn $scalar<T: ScalarElement>(graph: &Graph, a: &Tensor, b: T, seq: &mut Sequence) -> Result<Tensor, Error> {
                check_same_graph(graph, &[&a.graph], &seq.graph)?;
                let value = T::encode(&[b]);
                let mut raw_graph = graph.cell.borrow_mut();
                let raw = ffi::$ffi_scalar(raw_graph.pin_mut(), &a.raw, &value, T::CODE, seq.raw.pin_mut())?;
                Ok(Tensor {
                    graph: graph.cell.clone(),
                    raw,
                })
            }

            pub fn $scalar_l<T: ScalarElement>(graph: &Graph, a: T, b: &Tensor, seq: &mut Sequence) -> Result<Tensor, Error> {
                check_same_graph(graph, &[&b.graph], &seq.graph)?;
                let value = T::encode(&[a]);
                let mut raw_graph = graph.cell.borrow_mut();
                let raw = ffi::$ffi_scalar_l(raw_graph.pin_mut(), &value, T::CODE, &b.raw, seq.raw.pin_mut())?;
                Ok(Tensor {
                    graph: graph.cell.clone(),
                    raw,
                })
            }

            pub fn $scalar_in_place<T: ScalarElement>(graph: &Graph, a: &Tensor, b: T, seq: &mut Sequence) -> Result<(), Error> {
                check_same_graph(graph, &[&a.graph], &seq.graph)?;
                let value = T::encode(&[b]);
                let mut raw_graph = graph.cell.borrow_mut();
                Ok(ffi::$ffi_scalar_in_place(raw_graph.pin_mut(), &a.raw, &value, T::CODE, seq.raw.pin_mut())?)
            }

            pub fn $scalar_with_output<T: ScalarElement>(graph: &Graph, a: &Tensor, b: T, out: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
                check_same_graph(graph, &[&a.graph, &out.graph], &seq.graph)?;
                let value = T::encode(&[b]);
                let mut raw_graph = graph.cell.borrow_mut();
                Ok(ffi::$ffi_scalar_with_output(raw_graph.pin_mut(), &a.raw, &value, T::CODE, &out.raw, seq.raw.pin_mut())?)
            }

            pub fn $scalar_l_with_output<T: ScalarElement>(graph: &Graph, a: T, b: &Tensor, out: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
                check_same_graph(graph, &[&b.graph, &out.graph], &seq.graph)?;
                let value = T::encode(&[a]);
                let mut raw_graph = graph.cell.borrow_mut();
                Ok(ffi::$ffi_scalar_l_with_output(raw_graph.pin_mut(), &value, T::CODE, &b.raw, &out.raw, seq.raw.pin_mut())?)
            }
        )*
    };
}

binary_scalar_elementwise! {
    sub_scalar, sub_scalar_l, sub_scalar_in_place, sub_scalar_with_output, sub_scalar_l_with_output, ew_sub_scalar, ew_sub_scalar_l, ew_sub_scalar_in_place, ew_sub_scalar_with_output, ew_sub_scalar_l_with_output;
    mul_scalar, mul_scalar_l, mul_scalar_in_place, mul_scalar_with_output, mul_scalar_l_with_output, ew_mul_scalar, ew_mul_scalar_l, ew_mul_scalar_in_place, ew_mul_scalar_with_output, ew_mul_scalar_l_with_output;
    div_scalar, div_scalar_l, div_scalar_in_place, div_scalar_with_output, div_scalar_l_with_output, ew_div_scalar, ew_div_scalar_l, ew_div_scalar_in_place, ew_div_scalar_with_output, ew_div_scalar_l_with_output;
    pow_scalar, pow_scalar_l, pow_scalar_in_place, pow_scalar_with_output, pow_scalar_l_with_output, ew_pow_scalar, ew_pow_scalar_l, ew_pow_scalar_in_place, ew_pow_scalar_with_output, ew_pow_scalar_l_with_output;
    max_scalar, max_scalar_l, max_scalar_in_place, max_scalar_with_output, max_scalar_l_with_output, ew_max_scalar, ew_max_scalar_l, ew_max_scalar_in_place, ew_max_scalar_with_output, ew_max_scalar_l_with_output;
    min_scalar, min_scalar_l, min_scalar_in_place, min_scalar_with_output, min_scalar_l_with_output, ew_min_scalar, ew_min_scalar_l, ew_min_scalar_in_place, ew_min_scalar_with_output, ew_min_scalar_l_with_output;
    atan2_scalar, atan2_scalar_l, atan2_scalar_in_place, atan2_scalar_with_output, atan2_scalar_l_with_output, ew_atan2_scalar, ew_atan2_scalar_l, ew_atan2_scalar_in_place, ew_atan2_scalar_with_output, ew_atan2_scalar_l_with_output;
    bitwise_and_scalar, bitwise_and_scalar_l, bitwise_and_scalar_in_place, bitwise_and_scalar_with_output, bitwise_and_scalar_l_with_output, ew_bitwise_and_scalar, ew_bitwise_and_scalar_l, ew_bitwise_and_scalar_in_place, ew_bitwise_and_scalar_with_output, ew_bitwise_and_scalar_l_with_output;
    bitwise_or_scalar, bitwise_or_scalar_l, bitwise_or_scalar_in_place, bitwise_or_scalar_with_output, bitwise_or_scalar_l_with_output, ew_bitwise_or_scalar, ew_bitwise_or_scalar_l, ew_bitwise_or_scalar_in_place, ew_bitwise_or_scalar_with_output, ew_bitwise_or_scalar_l_with_output;
    bitwise_xnor_scalar, bitwise_xnor_scalar_l, bitwise_xnor_scalar_in_place, bitwise_xnor_scalar_with_output, bitwise_xnor_scalar_l_with_output, ew_bitwise_xnor_scalar, ew_bitwise_xnor_scalar_l, ew_bitwise_xnor_scalar_in_place, ew_bitwise_xnor_scalar_with_output, ew_bitwise_xnor_scalar_l_with_output;
    bitwise_xor_scalar, bitwise_xor_scalar_l, bitwise_xor_scalar_in_place, bitwise_xor_scalar_with_output, bitwise_xor_scalar_l_with_output, ew_bitwise_xor_scalar, ew_bitwise_xor_scalar_l, ew_bitwise_xor_scalar_in_place, ew_bitwise_xor_scalar_with_output, ew_bitwise_xor_scalar_l_with_output;
    eq_scalar, eq_scalar_l, eq_scalar_in_place, eq_scalar_with_output, eq_scalar_l_with_output, ew_eq_scalar, ew_eq_scalar_l, ew_eq_scalar_in_place, ew_eq_scalar_with_output, ew_eq_scalar_l_with_output;
    gt_scalar, gt_scalar_l, gt_scalar_in_place, gt_scalar_with_output, gt_scalar_l_with_output, ew_gt_scalar, ew_gt_scalar_l, ew_gt_scalar_in_place, ew_gt_scalar_with_output, ew_gt_scalar_l_with_output;
    gteq_scalar, gteq_scalar_l, gteq_scalar_in_place, gteq_scalar_with_output, gteq_scalar_l_with_output, ew_gteq_scalar, ew_gteq_scalar_l, ew_gteq_scalar_in_place, ew_gteq_scalar_with_output, ew_gteq_scalar_l_with_output;
    logical_and_scalar, logical_and_scalar_l, logical_and_scalar_in_place, logical_and_scalar_with_output, logical_and_scalar_l_with_output, ew_logical_and_scalar, ew_logical_and_scalar_l, ew_logical_and_scalar_in_place, ew_logical_and_scalar_with_output, ew_logical_and_scalar_l_with_output;
    logical_or_scalar, logical_or_scalar_l, logical_or_scalar_in_place, logical_or_scalar_with_output, logical_or_scalar_l_with_output, ew_logical_or_scalar, ew_logical_or_scalar_l, ew_logical_or_scalar_in_place, ew_logical_or_scalar_with_output, ew_logical_or_scalar_l_with_output;
    lt_scalar, lt_scalar_l, lt_scalar_in_place, lt_scalar_with_output, lt_scalar_l_with_output, ew_lt_scalar, ew_lt_scalar_l, ew_lt_scalar_in_place, ew_lt_scalar_with_output, ew_lt_scalar_l_with_output;
    lteq_scalar, lteq_scalar_l, lteq_scalar_in_place, lteq_scalar_with_output, lteq_scalar_l_with_output, ew_lteq_scalar, ew_lteq_scalar_l, ew_lteq_scalar_in_place, ew_lteq_scalar_with_output, ew_lteq_scalar_l_with_output;
    neq_scalar, neq_scalar_l, neq_scalar_in_place, neq_scalar_with_output, neq_scalar_l_with_output, ew_neq_scalar, ew_neq_scalar_l, ew_neq_scalar_in_place, ew_neq_scalar_with_output, ew_neq_scalar_l_with_output;
    rem_scalar, rem_scalar_l, rem_scalar_in_place, rem_scalar_with_output, rem_scalar_l_with_output, ew_rem_scalar, ew_rem_scalar_l, ew_rem_scalar_in_place, ew_rem_scalar_with_output, ew_rem_scalar_l_with_output;
    shift_left_scalar, shift_left_scalar_l, shift_left_scalar_in_place, shift_left_scalar_with_output, shift_left_scalar_l_with_output, ew_shift_left_scalar, ew_shift_left_scalar_l, ew_shift_left_scalar_in_place, ew_shift_left_scalar_with_output, ew_shift_left_scalar_l_with_output;
    shift_right_scalar, shift_right_scalar_l, shift_right_scalar_in_place, shift_right_scalar_with_output, shift_right_scalar_l_with_output, ew_shift_right_scalar, ew_shift_right_scalar_l, ew_shift_right_scalar_in_place, ew_shift_right_scalar_with_output, ew_shift_right_scalar_l_with_output;
    shift_right_sign_extend_scalar, shift_right_sign_extend_scalar_l, shift_right_sign_extend_scalar_in_place, shift_right_sign_extend_scalar_with_output, shift_right_sign_extend_scalar_l_with_output, ew_shift_right_sign_extend_scalar, ew_shift_right_sign_extend_scalar_l, ew_shift_right_sign_extend_scalar_in_place, ew_shift_right_sign_extend_scalar_with_output, ew_shift_right_sign_extend_scalar_l_with_output;
}

/// Sets every element of `t` to zero, appended to `seq`.
pub fn zero(graph: &Graph, t: &Tensor, seq: &mut Sequence) -> Result<(), Error> {
    check_same_graph(graph, &[&t.graph], &seq.graph)?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::zero(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut())?)
}

/// Sets every element of `t` to `value`, appended to `seq`. Generic over every `Element` with a popops
/// `fill` instantiation (all but `Half`; dispatched in shim/popops.cc, see `fill_scalar`).
pub fn fill<T: ScalarElement>(graph: &Graph, t: &Tensor, value: T, seq: &mut Sequence) -> Result<(), Error> {
    check_same_graph(graph, &[&t.graph], &seq.graph)?;
    let bytes = T::encode(&[value]);
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::fill_scalar(raw_graph.pin_mut(), &t.raw, &bytes, T::CODE, seq.raw.pin_mut())?)
}

/// Sort direction for `TopKParams` (`popops::SortOrder`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortOrder {
    None,
    Ascending,
    Descending,
}

impl SortOrder {
    fn code(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Ascending => 1,
            Self::Descending => 2,
        }
    }
}

/// `popops::TopKParams`: `k` largest (or smallest) elements, sorted by `order`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TopKParams {
    pub k: u32,
    pub largest: bool,
    pub order: SortOrder,
    pub stable: bool,
}

/// Top-k of `t` along its last dimension, appended to `seq`; returns the result on the same graph.
pub fn top_k(graph: &Graph, t: &Tensor, params: TopKParams, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_same_graph(graph, &[&t.graph], &seq.graph)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::top_k(
        raw_graph.pin_mut(),
        &t.raw,
        params.k,
        params.largest,
        params.order.code(),
        params.stable,
        seq.raw.pin_mut(),
    )?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// Creates a tensor of element type `T` and `shape` suitable as `top_k` input for `params`.
pub fn create_top_k_input<T: Element>(graph: &Graph, shape: &[usize], params: TopKParams) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::create_top_k_input(
        raw_graph.pin_mut(),
        T::CODE,
        shape,
        params.k,
        params.largest,
        params.order.code(),
        params.stable,
    )?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// Dynamic slice of `t` at `offset` over `dims` with extents `sizes`, appended to `seq`.
pub fn dynamic_slice(
    graph: &Graph,
    t: &Tensor,
    offset: &Tensor,
    dims: &[usize],
    sizes: &[usize],
    seq: &mut Sequence,
) -> Result<Tensor, Error> {
    check_same_graph(graph, &[&t.graph, &offset.graph], &seq.graph)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::dynamic_slice(
        raw_graph.pin_mut(),
        &t.raw,
        &offset.raw,
        dims,
        sizes,
        seq.raw.pin_mut(),
    )?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// Writes `s` into `t` at `offset` over `dims` with extents `sizes`, appended to `seq`.
pub fn dynamic_update(
    graph: &Graph,
    t: &Tensor,
    s: &Tensor,
    offset: &Tensor,
    dims: &[usize],
    sizes: &[usize],
    seq: &mut Sequence,
) -> Result<(), Error> {
    check_same_graph(graph, &[&t.graph, &s.graph, &offset.graph], &seq.graph)?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::dynamic_update(
        raw_graph.pin_mut(),
        &t.raw,
        &s.raw,
        &offset.raw,
        dims,
        sizes,
        seq.raw.pin_mut(),
    )?)
}

/// Creates a sliceable tensor of element type `T` and `shape`, mapped with at least `min_grain_size`.
pub fn create_sliceable_tensor<T: Element>(
    graph: &Graph,
    shape: &[usize],
    dims: &[usize],
    sizes: &[usize],
    min_grain_size: usize,
) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::create_sliceable_tensor(raw_graph.pin_mut(), T::CODE, shape, dims, sizes, min_grain_size)?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// Creates the output tensor of element type `T` for an element-wise op over `inputs`
/// (`createOutputForElementWiseOp`). Every input must belong to `graph`.
pub fn create_output_for_elementwise_op<T: Element>(graph: &Graph, inputs: &[&Tensor], debug_name: &str) -> Result<Tensor, Error> {
    if !inputs.iter().all(|t| Rc::ptr_eq(&graph.cell, &t.graph)) {
        return Err(Error::foreign_graph());
    }
    let mut list = TensorList::new()?;
    for tensor in inputs {
        list.push(tensor)?;
    }
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::create_output_for_elementwise_op(raw_graph.pin_mut(), &list.raw, T::CODE, debug_name)?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// Checks ownership and builds the `TensorList` shared by the map entry points.
fn input_list(graph: &Graph, inputs: &[&Tensor], seq: &Sequence) -> Result<TensorList, Error> {
    let owners: Vec<&GraphCell> = inputs.iter().map(|t| &t.graph).collect();
    check_same_graph(graph, &owners, &seq.graph)?;
    let mut list = TensorList::new()?;
    for tensor in inputs {
        list.push(tensor)?;
    }
    Ok(list)
}

/// Every operand must belong to the same root graph as `graph` (checked before any FFI call).
fn check_same_graph(graph: &Graph, operands: &[&GraphCell], seq_graph: &GraphCell) -> Result<(), Error> {
    let same = operands.iter().all(|op| Rc::ptr_eq(&graph.cell, op)) && Rc::ptr_eq(&graph.cell, seq_graph);
    if same {
        Ok(())
    } else {
        Err(Error::foreign_graph())
    }
}
