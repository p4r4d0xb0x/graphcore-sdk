//! Element-wise expression trees (`popops/Expr.hpp`).
//!
//! An [`Expr`] is flattened to a post-order node encoding; the C++ shim rebuilds the
//! `popops::expr::Expr` on the C++ side and passes it to `popops::map`.

use crate::element::Element;
use crate::error::Error;
use crate::graph::Tensor;
use crate::tensor_list::TensorList;
use poplar_sys::bridge::popops::ffi;
use super::ScalarElement;

const KIND_CONST: u32 = 0;
const KIND_PLACEHOLDER: u32 = 1;
const KIND_UNARY: u32 = 2;
const KIND_BINARY: u32 = 3;
const KIND_TERNARY: u32 = 4;
const KIND_CAST: u32 = 5;
const KIND_CONST_HALF: u32 = 6;
const KIND_CONST_SCALAR: u32 = 7;

/// `popops::expr::UnaryOpType`. Codes are fixed by `shim/popops.cc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Abs,
    Neg,
    Sqrt,
    Exp,
    Log,
    Tanh,
    Sigmoid,
    Sin,
    Cos,
    Square,
    Inverse,
    Relu,
    Floor,
    Ceil,
    LogicalNot,
    Asin,
    BitwiseNot,
    Cbrt,
    CountLeadingZeros,
    Erf,
    ExponentMinusOne,
    Exponent2,
    GeluErf,
    IsFinite,
    IsInf,
    IsNan,
    LogarithmOnePlus,
    NearbyInt,
    Popcount,
    Signum,
    Tan,
    Round,
    Trunc,
    Rsqrt,
}

impl UnaryOp {
    fn code(self) -> u32 {
        match self {
            Self::Abs => 0,
            Self::Neg => 1,
            Self::Sqrt => 2,
            Self::Exp => 3,
            Self::Log => 4,
            Self::Tanh => 5,
            Self::Sigmoid => 6,
            Self::Sin => 7,
            Self::Cos => 8,
            Self::Square => 9,
            Self::Inverse => 10,
            Self::Relu => 11,
            Self::Floor => 12,
            Self::Ceil => 13,
            Self::LogicalNot => 14,
            Self::Asin => 15,
            Self::BitwiseNot => 16,
            Self::Cbrt => 17,
            Self::CountLeadingZeros => 18,
            Self::Erf => 19,
            Self::ExponentMinusOne => 20,
            Self::Exponent2 => 21,
            Self::GeluErf => 22,
            Self::IsFinite => 23,
            Self::IsInf => 24,
            Self::IsNan => 25,
            Self::LogarithmOnePlus => 26,
            Self::NearbyInt => 27,
            Self::Popcount => 28,
            Self::Signum => 29,
            Self::Tan => 30,
            Self::Round => 31,
            Self::Trunc => 32,
            Self::Rsqrt => 33,
        }
    }
}

/// `popops::expr::BinaryOpType`. Codes are fixed by `shim/popops.cc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Subtract,
    Multiply,
    Divide,
    Power,
    Maximum,
    Minimum,
    Remainder,
    Atan2,
    GreaterThan,
    LessThan,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    ShiftLeft,
    ShiftRight,
    LogicalAnd,
    LogicalOr,
    Equal,
    NotEqual,
    GreaterThanEqual,
    LessThanEqual,
    BitwiseXnor,
    ShiftRightSignExtend,
    InvStdDevToVariance,
    VarianceToInvStdDev,
}

impl BinaryOp {
    fn code(self) -> u32 {
        match self {
            Self::Add => 0,
            Self::Subtract => 1,
            Self::Multiply => 2,
            Self::Divide => 3,
            Self::Power => 4,
            Self::Maximum => 5,
            Self::Minimum => 6,
            Self::Remainder => 7,
            Self::Atan2 => 8,
            Self::GreaterThan => 9,
            Self::LessThan => 10,
            Self::BitwiseAnd => 11,
            Self::BitwiseOr => 12,
            Self::BitwiseXor => 13,
            Self::ShiftLeft => 14,
            Self::ShiftRight => 15,
            Self::LogicalAnd => 16,
            Self::LogicalOr => 17,
            Self::Equal => 18,
            Self::NotEqual => 19,
            Self::GreaterThanEqual => 20,
            Self::LessThanEqual => 21,
            Self::BitwiseXnor => 22,
            Self::ShiftRightSignExtend => 23,
            Self::InvStdDevToVariance => 24,
            Self::VarianceToInvStdDev => 25,
        }
    }
}

/// `popops::expr::TernaryOpType`. Codes are fixed by `shim/popops.cc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TernaryOp {
    /// `CLAMP(value, lower, upper)`.
    Clamp,
    /// `SELECT(cond, on_true, on_false)`.
    Select,
}

impl TernaryOp {
    fn code(self) -> u32 {
        match self {
            Self::Clamp => 0,
            Self::Select => 1,
        }
    }
}

/// Element-wise expression over input tensors. `Placeholder(1)` is the first input (`_1`).
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// `f32` constant.
    Const(f32),
    /// Half-typed constant represented by a `f32` host value.
    ConstHalf(f32),
    /// Typed scalar constant stored in two words to preserve integer precision.
    ConstScalar { words: [u32; 2], type_code: u8 },
    /// 1-based input index.
    Placeholder(u32),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinaryOp, Box<Expr>, Box<Expr>),
    Ternary(TernaryOp, Box<Expr>, Box<Expr>, Box<Expr>),
    /// Cast to the element type `code` (`Element::CODE`).
    Cast(Box<Expr>, u8),
}

/// Concrete node kinds represented by the Rust expression tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExprKind {
    Const,
    ConstHalf,
    ConstScalar,
    Placeholder,
    Unary,
    Binary,
    Ternary,
    Cast,
}

impl Expr {
    /// Constructs a typed Popops scalar constant without losing integer precision.
    pub fn scalar<T: ScalarElement>(value: T) -> Expr {
        let bytes = T::encode(&[value]);
        let mut words = [0u32; 2];
        for (index, chunk) in bytes.chunks(4).enumerate() {
            let mut word = [0u8; 4];
            word[..chunk.len()].copy_from_slice(chunk);
            words[index] = u32::from_ne_bytes(word);
        }
        Expr::ConstScalar { words, type_code: T::CODE }
    }

    /// Casts this expression to element type `T`.
    pub fn cast<T: Element>(self) -> Expr {
        Expr::Cast(Box::new(self), T::CODE)
    }

    /// Returns C++ `Expr::name(inputs)` for this tree.
    pub fn name(&self, inputs: &[&Tensor]) -> Result<String, Error> {
        let list = expression_inputs(inputs)?;
        let flat = flatten(self);
        Ok(ffi::expr_name(&flat.nodes, &flat.values, &list.raw)?)
    }

    /// Returns C++ `operator<<(Expr)` text, distinct from the node's `print()` method.
    pub fn to_cpp_stream_string(&self) -> Result<String, Error> {
        let flat = flatten(self);
        Ok(ffi::expr_stream_print(&flat.nodes, &flat.values)?)
    }

    /// Returns `UnaryOp::exprName`, `BinaryOp::exprName`, or `TernaryOp::exprName`.
    pub fn operator_name(&self, inputs: &[&Tensor]) -> Result<String, Error> {
        let node_kind = match self {
            Self::Unary(..) => 0,
            Self::Binary(..) => 1,
            Self::Ternary(..) => 2,
            _ => {
                return Err(Error::invalid_input(
                    "expr_name is available only for unary, binary, and ternary nodes",
                ))
            }
        };
        let list = expression_inputs(inputs)?;
        let flat = flatten(self);
        Ok(ffi::expr_node_name(node_kind, &flat.nodes, &flat.values, &list.raw)?)
    }

    pub fn const_print_value(&self) -> Result<String, Error> {
        let flat = self.flatten_const()?;
        Ok(ffi::expr_const_print_value(&flat.nodes, &flat.values)?)
    }

    pub fn const_data_as_double(&self) -> Result<f64, Error> {
        let flat = self.flatten_const()?;
        Ok(ffi::expr_const_data_as_double(&flat.nodes, &flat.values)?)
    }

    pub fn const_data_for_unsigned_integral(&self) -> Result<u64, Error> {
        let flat = self.flatten_const()?;
        Ok(ffi::expr_const_data_unsigned(&flat.nodes, &flat.values)?)
    }

    pub fn const_data_bytes(&self) -> Result<Vec<u8>, Error> {
        let flat = self.flatten_const()?;
        Ok(ffi::expr_const_data_bytes(&flat.nodes, &flat.values)?)
    }

    pub fn const_type_name(&self) -> Result<String, Error> {
        let flat = self.flatten_const()?;
        Ok(ffi::expr_const_type_name(&flat.nodes, &flat.values)?)
    }

    /// JSON object with the fields of `poplar::TypeTraits`.
    pub fn const_type_traits_json(&self) -> Result<String, Error> {
        let flat = self.flatten_const()?;
        Ok(ffi::expr_const_type_traits(&flat.nodes, &flat.values)?)
    }

    fn flatten_const(&self) -> Result<Flat, Error> {
        if !matches!(self, Self::Const(_) | Self::ConstHalf(_) | Self::ConstScalar { .. }) {
            return Err(Error::invalid_input("constant accessor called on a non-constant Expr"));
        }
        Ok(flatten(self))
    }

    /// Equivalent to C++ `Expr::deepEquals`; Rust `PartialEq` compares the same tree structure.
    pub fn deep_equals(&self, other: &Expr) -> bool {
        self == other
    }

    /// Returns the concrete expression node kind (`Expr::isA/getAs` analogue).
    pub fn kind(&self) -> ExprKind {
        match self {
            Self::Const(_) => ExprKind::Const,
            Self::ConstHalf(_) => ExprKind::ConstHalf,
            Self::ConstScalar { .. } => ExprKind::ConstScalar,
            Self::Placeholder(_) => ExprKind::Placeholder,
            Self::Unary(..) => ExprKind::Unary,
            Self::Binary(..) => ExprKind::Binary,
            Self::Ternary(..) => ExprKind::Ternary,
            Self::Cast(..) => ExprKind::Cast,
        }
    }

    /// C++ `Expr::isA<T>` analogue.
    pub fn is_kind(&self, expected: ExprKind) -> bool {
        self.kind() == expected
    }

    /// C++ `Expr::getAs<T>() const` analogue.
    pub fn as_kind(&self, expected: ExprKind) -> Option<&Expr> {
        self.is_kind(expected).then_some(self)
    }

    /// C++ mutable `Expr::getAs<T>()` analogue.
    pub fn as_kind_mut(&mut self, expected: ExprKind) -> Option<&mut Expr> {
        if self.kind() == expected { Some(self) } else { None }
    }

    pub fn placeholder_index(&self) -> Option<u32> {
        match self {
            Self::Placeholder(index) => Some(*index),
            _ => None,
        }
    }

    pub fn unary_parts(&self) -> Option<(UnaryOp, &Expr)> {
        match self {
            Self::Unary(op, arg) => Some((*op, arg)),
            _ => None,
        }
    }

    pub fn binary_parts(&self) -> Option<(BinaryOp, &Expr, &Expr)> {
        match self {
            Self::Binary(op, lhs, rhs) => Some((*op, lhs, rhs)),
            _ => None,
        }
    }

    pub fn ternary_parts(&self) -> Option<(TernaryOp, &Expr, &Expr, &Expr)> {
        match self {
            Self::Ternary(op, a, b, c) => Some((*op, a, b, c)),
            _ => None,
        }
    }

    pub fn cast_parts(&self) -> Option<(&Expr, u8)> {
        match self {
            Self::Cast(expr, code) => Some((expr, *code)),
            _ => None,
        }
    }
}

fn expression_inputs(inputs: &[&Tensor]) -> Result<TensorList, Error> {
    let mut list = TensorList::new()?;
    for input in inputs {
        list.push(input)?;
    }
    Ok(list)
}

/// Flat post-order encoding: `nodes` holds 5 `u32` per node `[kind, op, a, b, c]`, `values` one
/// `f32` per node. The root is the last node.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Flat {
    pub nodes: Vec<u32>,
    pub values: Vec<f32>,
}

/// Flat encoding for several independent roots, used by `popops::map` vector-expression overloads.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FlatMany {
    pub nodes: Vec<u32>,
    pub values: Vec<f32>,
    pub roots: Vec<u32>,
}

pub(crate) fn flatten(expr: &Expr) -> Flat {
    let mut flat = Flat {
        nodes: Vec::new(),
        values: Vec::new(),
    };
    push(expr, &mut flat);
    flat
}

pub(crate) fn flatten_many(exprs: &[Expr]) -> FlatMany {
    let mut many = FlatMany {
        nodes: Vec::new(),
        values: Vec::new(),
        roots: Vec::with_capacity(exprs.len()),
    };
    for expr in exprs {
        let flat = flatten(expr);
        let base = many.values.len() as u32;
        for chunk in flat.nodes.as_chunks::<5>().0 {
            let mut node = [chunk[0], chunk[1], chunk[2], chunk[3], chunk[4]];
            match node[0] {
                KIND_UNARY | KIND_CAST => node[2] += base,
                KIND_BINARY => {
                    node[2] += base;
                    node[3] += base;
                }
                KIND_TERNARY => {
                    node[2] += base;
                    node[3] += base;
                    node[4] += base;
                }
                KIND_CONST | KIND_CONST_HALF | KIND_PLACEHOLDER | KIND_CONST_SCALAR => {}
                _ => unreachable!("flatten emits only known node kinds"),
            }
            many.nodes.extend_from_slice(&node);
        }
        many.values.extend_from_slice(&flat.values);
        many.roots.push(base + flat.values.len() as u32 - 1);
    }
    many
}

fn push(expr: &Expr, flat: &mut Flat) -> u32 {
    let (kind, op, a, b, c, value) = match expr {
        Expr::Const(v) => (KIND_CONST, 0, 0, 0, 0, *v),
        Expr::ConstHalf(v) => (KIND_CONST_HALF, 0, 0, 0, 0, *v),
        Expr::ConstScalar { words, type_code } => (
            KIND_CONST_SCALAR,
            u32::from(*type_code),
            words[0],
            words[1],
            0,
            0.0,
        ),
        Expr::Placeholder(index) => (KIND_PLACEHOLDER, 0, *index, 0, 0, 0.0),
        Expr::Unary(op, x) => {
            let a = push(x, flat);
            (KIND_UNARY, op.code(), a, 0, 0, 0.0)
        }
        Expr::Binary(op, x, y) => {
            let a = push(x, flat);
            let b = push(y, flat);
            (KIND_BINARY, op.code(), a, b, 0, 0.0)
        }
        Expr::Ternary(op, x, y, z) => {
            let a = push(x, flat);
            let b = push(y, flat);
            let c = push(z, flat);
            (KIND_TERNARY, op.code(), a, b, c, 0.0)
        }
        Expr::Cast(x, code) => {
            let a = push(x, flat);
            (KIND_CAST, u32::from(*code), a, 0, 0, 0.0)
        }
    };
    flat.nodes.extend_from_slice(&[kind, op, a, b, c]);
    flat.values.push(value);
    (flat.values.len() - 1) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flattens_post_order_with_root_last() {
        // (_1 + _2) * 2
        let expr = Expr::Binary(
            BinaryOp::Multiply,
            Box::new(Expr::Binary(
                BinaryOp::Add,
                Box::new(Expr::Placeholder(1)),
                Box::new(Expr::Placeholder(2)),
            )),
            Box::new(Expr::Const(2.0)),
        );
        let flat = flatten(&expr);
        assert_eq!(
            flat.nodes,
            vec![
                KIND_PLACEHOLDER, 0, 1, 0, 0, //
                KIND_PLACEHOLDER, 0, 2, 0, 0, //
                KIND_BINARY, BinaryOp::Add.code(), 0, 1, 0, //
                KIND_CONST, 0, 0, 0, 0, //
                KIND_BINARY, BinaryOp::Multiply.code(), 2, 3, 0, //
            ]
        );
        assert_eq!(flat.values, vec![0.0, 0.0, 0.0, 2.0, 0.0]);
    }

    #[test]
    fn cast_and_ternary_record_codes() {
        let expr = Expr::Ternary(
            TernaryOp::Select,
            Box::new(Expr::Placeholder(1)),
            Box::new(Expr::Const(1.0)),
            Box::new(Expr::Const(0.0)),
        )
        .cast::<f32>();
        let flat = flatten(&expr);
        let root = &flat.nodes[flat.nodes.len() - 5..];
        assert_eq!(root[0], KIND_CAST);
        assert_eq!(root[1], u32::from(f32::CODE));
        assert_eq!(root[2], 3);
        assert_eq!(flat.values.len(), 5);
    }

    #[test]
    fn flatten_many_offsets_each_independent_root() {
        let exprs = [
            Expr::Placeholder(1).cast::<f32>(),
            Expr::Placeholder(2) + Expr::Const(2.0),
        ];
        let flat = flatten_many(&exprs);
        assert_eq!(flat.roots, vec![1, 4]);
        assert_eq!(flat.nodes[10], KIND_PLACEHOLDER);
        assert_eq!(flat.nodes[15], KIND_CONST);
        assert_eq!(flat.nodes[20], KIND_BINARY);
        assert_eq!(flat.nodes[22], 2);
        assert_eq!(flat.nodes[23], 3);
    }
}

impl Expr {
    /// Renders this expression with the C++ `popops::expr::Expr::print`, after rebuilding it in the shim.
    pub fn to_cpp_string(&self, pretty: bool) -> Result<String, crate::error::Error> {
        let flat = flatten(self);
        Ok(poplar_sys::bridge::popops::ffi::expr_print(&flat.nodes, &flat.values, pretty)?)
    }
}

/// Round trip per node kind: Rust flatten -> C++ rebuild -> `popops::expr::Expr::print` -> String.
/// Expected text was captured from one host-side C++ `Expr::print` run on the reference host.
#[cfg(test)]
mod print_round_trip {
    use super::*;

    fn printed(expr: &Expr) -> String {
        expr.to_cpp_string(false).expect("C++ rebuild and print")
    }

    #[test]
    fn const_node_round_trips() {
        assert_eq!(printed(&Expr::Const(2.5)), "Const(2.5f)");
    }

    #[test]
    fn placeholder_node_round_trips() {
        assert_eq!(printed(&Expr::Placeholder(1)), "PlaceHolder(1)");
    }

    #[test]
    fn unary_node_round_trips() {
        let expr = Expr::Unary(UnaryOp::Neg, Box::new(Expr::Placeholder(1)));
        assert_eq!(printed(&expr), "Negate(PlaceHolder(1))");
    }

    #[test]
    fn binary_node_round_trips() {
        let expr = Expr::Binary(
            BinaryOp::Add,
            Box::new(Expr::Placeholder(1)),
            Box::new(Expr::Placeholder(2)),
        );
        assert_eq!(printed(&expr), "Add(PlaceHolder(1),PlaceHolder(2))");
    }

    #[test]
    fn ternary_node_round_trips() {
        let expr = Expr::Ternary(
            TernaryOp::Select,
            Box::new(Expr::Placeholder(1)),
            Box::new(Expr::Const(1.0)),
            Box::new(Expr::Const(0.0)),
        );
        assert_eq!(printed(&expr), "Select(PlaceHolder(1),Const(1.f),Const(0.f))");
    }

    #[test]
    fn cast_node_round_trips() {
        let expr = Expr::Placeholder(1).cast::<f32>();
        assert_eq!(printed(&expr), "Cast(float,PlaceHolder(1))");
    }

    #[test]
    fn const_half_node_round_trips() {
        assert_eq!(printed(&Expr::ConstHalf(2.5)), "Const(2.5)");
    }

    #[test]
    fn typed_integer_constant_round_trips_without_float_precision_loss() {
        assert_eq!(printed(&Expr::scalar(16_777_217u32)), "Const(16777217)");
    }
}

// Rust expression operators mirror the corresponding public C++ Expr operators; ownership
// keeps the flattened tree independent of temporary operands.
impl std::ops::Add for Expr {
    type Output = Expr;
    fn add(self, rhs: Self) -> Self::Output {
        Expr::Binary(BinaryOp::Add, Box::new(self), Box::new(rhs))
    }
}

impl std::ops::Sub for Expr {
    type Output = Expr;
    fn sub(self, rhs: Self) -> Self::Output {
        Expr::Binary(BinaryOp::Subtract, Box::new(self), Box::new(rhs))
    }
}

impl std::ops::Mul for Expr {
    type Output = Expr;
    fn mul(self, rhs: Self) -> Self::Output {
        Expr::Binary(BinaryOp::Multiply, Box::new(self), Box::new(rhs))
    }
}

impl std::ops::Div for Expr {
    type Output = Expr;
    fn div(self, rhs: Self) -> Self::Output {
        Expr::Binary(BinaryOp::Divide, Box::new(self), Box::new(rhs))
    }
}

impl std::ops::Rem for Expr {
    type Output = Expr;
    fn rem(self, rhs: Self) -> Self::Output {
        Expr::Binary(BinaryOp::Remainder, Box::new(self), Box::new(rhs))
    }
}

impl std::ops::Neg for Expr {
    type Output = Expr;
    fn neg(self) -> Self::Output {
        Expr::Unary(UnaryOp::Neg, Box::new(self))
    }
}

impl std::ops::Not for Expr {
    type Output = Expr;
    fn not(self) -> Self::Output {
        Expr::Unary(UnaryOp::LogicalNot, Box::new(self))
    }
}

impl std::ops::BitAnd for Expr {
    type Output = Expr;
    fn bitand(self, rhs: Self) -> Self::Output {
        Expr::Binary(BinaryOp::BitwiseAnd, Box::new(self), Box::new(rhs))
    }
}

impl std::ops::BitOr for Expr {
    type Output = Expr;
    fn bitor(self, rhs: Self) -> Self::Output {
        Expr::Binary(BinaryOp::BitwiseOr, Box::new(self), Box::new(rhs))
    }
}

impl std::ops::BitXor for Expr {
    type Output = Expr;
    fn bitxor(self, rhs: Self) -> Self::Output {
        Expr::Binary(BinaryOp::BitwiseXor, Box::new(self), Box::new(rhs))
    }
}

impl std::ops::Shl for Expr {
    type Output = Expr;
    fn shl(self, rhs: Self) -> Self::Output {
        Expr::Binary(BinaryOp::ShiftLeft, Box::new(self), Box::new(rhs))
    }
}

impl std::ops::Shr for Expr {
    type Output = Expr;
    fn shr(self, rhs: Self) -> Self::Output {
        Expr::Binary(BinaryOp::ShiftRight, Box::new(self), Box::new(rhs))
    }
}

/// Builds a unary expression node for an operation without a dedicated Rust operator.
pub fn unary(op: UnaryOp, expr: Expr) -> Expr {
    Expr::Unary(op, Box::new(expr))
}

macro_rules! unary_expr_operators {
    ($($name:ident => $op:ident),+ $(,)?) => {
        $(pub fn $name(expr: Expr) -> Expr { unary(UnaryOp::$op, expr) })+
    };
}

unary_expr_operators! {
    abs => Abs, asin => Asin, bitwise_not => BitwiseNot, cbrt => Cbrt,
    ceil => Ceil, cos => Cos, count_leading_zeros => CountLeadingZeros,
    erf => Erf, exp => Exp, expm1 => ExponentMinusOne, exp2 => Exponent2,
    floor => Floor, gelu_erf => GeluErf, inv => Inverse, is_finite => IsFinite,
    is_inf => IsInf, is_nan => IsNan, log => Log, log1p => LogarithmOnePlus,
    logical_not => LogicalNot, neg => Neg, nearbyint => NearbyInt,
    popcount => Popcount, relu => Relu, signum => Signum, sin => Sin,
    tan => Tan, tanh => Tanh, round => Round, sqrt => Sqrt, square => Square,
    sigmoid => Sigmoid, rsqrt => Rsqrt, trunc => Trunc,
}

macro_rules! placeholder_functions {
    ($($name:ident => $index:literal),+ $(,)?) => {
        $(pub fn $name() -> Expr { Expr::Placeholder($index) })+
    };
}

placeholder_functions! {
    placeholder_1 => 1, placeholder_2 => 2, placeholder_3 => 3, placeholder_4 => 4,
    placeholder_5 => 5, placeholder_6 => 6, placeholder_7 => 7, placeholder_8 => 8,
    placeholder_9 => 9, placeholder_10 => 10, placeholder_11 => 11, placeholder_12 => 12,
    placeholder_13 => 13, placeholder_14 => 14, placeholder_15 => 15, placeholder_16 => 16,
    placeholder_17 => 17, placeholder_18 => 18, placeholder_19 => 19, placeholder_20 => 20,
}

/// Builds a binary expression node for an operation without a dedicated Rust operator.
pub fn binary(op: BinaryOp, lhs: Expr, rhs: Expr) -> Expr {
    Expr::Binary(op, Box::new(lhs), Box::new(rhs))
}

macro_rules! binary_expr_operators {
    ($($name:ident => $op:ident),+ $(,)?) => {
        $(pub fn $name(lhs: Expr, rhs: Expr) -> Expr { binary(BinaryOp::$op, lhs, rhs) })+
    };
}

binary_expr_operators! {
    add => Add, atan2 => Atan2, bitwise_and => BitwiseAnd, bitwise_or => BitwiseOr,
    bitwise_xor => BitwiseXor, bitwise_xnor => BitwiseXnor, div => Divide,
    equal => Equal, greater_than_equal => GreaterThanEqual, gt => GreaterThan,
    inv_std_dev_to_variance => InvStdDevToVariance, less_than_equal => LessThanEqual,
    logical_and => LogicalAnd, logical_or => LogicalOr, lt => LessThan,
    max => Maximum, min => Minimum, mul => Multiply, not_equal => NotEqual,
    pow => Power, rem => Remainder, shift_left => ShiftLeft, shift_right => ShiftRight,
    shift_right_sign_extend => ShiftRightSignExtend, sub => Subtract,
    variance_to_inv_std_dev => VarianceToInvStdDev,
}

/// Builds a ternary expression node.
pub fn ternary(op: TernaryOp, first: Expr, second: Expr, third: Expr) -> Expr {
    Expr::Ternary(op, Box::new(first), Box::new(second), Box::new(third))
}

/// Builds a `SELECT` expression node.
pub fn select(condition: Expr, on_true: Expr, on_false: Expr) -> Expr {
    ternary(TernaryOp::Select, condition, on_true, on_false)
}

/// Builds a `CLAMP` expression node.
pub fn clamp(value: Expr, lower: Expr, upper: Expr) -> Expr {
    ternary(TernaryOp::Clamp, value, lower, upper)
}

/// Constructs `popops::expr::ConstHalf` (the Rust equivalent of the `_half` literal).
pub fn half_literal(value: f32) -> Expr {
    Expr::ConstHalf(value)
}

#[cfg(test)]
mod operator_tests {
    use super::*;

    #[test]
    fn arithmetic_operators_flatten_as_expected() {
        let expression = -(Expr::Placeholder(1) + Expr::Const(3.0)) * Expr::Placeholder(2);
        let flat = flatten(&expression);
        assert_eq!(flat.nodes[10], KIND_BINARY);
        assert_eq!(flat.nodes[11], BinaryOp::Add.code());
        assert_eq!(flat.nodes[15], KIND_UNARY);
        assert_eq!(flat.nodes[25], KIND_BINARY);
        assert_eq!(flat.nodes[26], BinaryOp::Multiply.code());
    }

    #[test]
    fn all_unary_op_codes_match_the_cpp_decoder_table() {
        let ops = [
            UnaryOp::Abs, UnaryOp::Neg, UnaryOp::Sqrt, UnaryOp::Exp, UnaryOp::Log,
            UnaryOp::Tanh, UnaryOp::Sigmoid, UnaryOp::Sin, UnaryOp::Cos, UnaryOp::Square,
            UnaryOp::Inverse, UnaryOp::Relu, UnaryOp::Floor, UnaryOp::Ceil,
            UnaryOp::LogicalNot, UnaryOp::Asin, UnaryOp::BitwiseNot, UnaryOp::Cbrt,
            UnaryOp::CountLeadingZeros, UnaryOp::Erf, UnaryOp::ExponentMinusOne,
            UnaryOp::Exponent2, UnaryOp::GeluErf, UnaryOp::IsFinite, UnaryOp::IsInf,
            UnaryOp::IsNan, UnaryOp::LogarithmOnePlus, UnaryOp::NearbyInt,
            UnaryOp::Popcount, UnaryOp::Signum, UnaryOp::Tan, UnaryOp::Round,
            UnaryOp::Trunc, UnaryOp::Rsqrt,
        ];
        for (expected, op) in ops.into_iter().enumerate() {
            assert_eq!(op.code(), expected as u32);
        }
    }

    #[test]
    fn all_binary_op_codes_match_the_cpp_decoder_table() {
        let ops = [
            BinaryOp::Add, BinaryOp::Subtract, BinaryOp::Multiply, BinaryOp::Divide,
            BinaryOp::Power, BinaryOp::Maximum, BinaryOp::Minimum, BinaryOp::Remainder,
            BinaryOp::Atan2, BinaryOp::GreaterThan, BinaryOp::LessThan,
            BinaryOp::BitwiseAnd, BinaryOp::BitwiseOr, BinaryOp::BitwiseXor,
            BinaryOp::ShiftLeft, BinaryOp::ShiftRight, BinaryOp::LogicalAnd,
            BinaryOp::LogicalOr, BinaryOp::Equal, BinaryOp::NotEqual,
            BinaryOp::GreaterThanEqual, BinaryOp::LessThanEqual, BinaryOp::BitwiseXnor,
            BinaryOp::ShiftRightSignExtend, BinaryOp::InvStdDevToVariance,
            BinaryOp::VarianceToInvStdDev,
        ];
        for (expected, op) in ops.into_iter().enumerate() {
            assert_eq!(op.code(), expected as u32);
        }
    }

    #[test]
    fn typed_scalar_constant_preserves_full_integer_precision() {
        let expr = Expr::scalar(16_777_217u32);
        assert_eq!(expr.kind(), ExprKind::ConstScalar);
        assert_eq!(
            expr.to_cpp_string(false).expect("rebuild typed scalar"),
            "Const(16777217)"
        );
    }

    #[test]
    fn type_predicate_and_downcast_helpers_match_expr_kind() {
        let mut expr = Expr::Placeholder(7);
        assert!(expr.is_kind(ExprKind::Placeholder));
        assert_eq!(expr.as_kind(ExprKind::Placeholder), Some(&expr));
        assert!(expr.as_kind(ExprKind::Const).is_none());
        assert!(expr.as_kind_mut(ExprKind::Placeholder).is_some());
    }

    #[test]
    fn cxx_stream_operator_round_trips() {
        let expr = Expr::Placeholder(1);
        assert_eq!(
            expr.to_cpp_stream_string().expect("C++ expression stream"),
            "PlaceHolder(1)"
        );
    }

    #[test]
    fn cxx_print_covers_each_unary_operation_mapping() {
        let ops = [
            UnaryOp::Abs, UnaryOp::Neg, UnaryOp::Sqrt, UnaryOp::Exp, UnaryOp::Log,
            UnaryOp::Tanh, UnaryOp::Sigmoid, UnaryOp::Sin, UnaryOp::Cos, UnaryOp::Square,
            UnaryOp::Inverse, UnaryOp::Relu, UnaryOp::Floor, UnaryOp::Ceil,
            UnaryOp::LogicalNot, UnaryOp::Asin, UnaryOp::BitwiseNot, UnaryOp::Cbrt,
            UnaryOp::CountLeadingZeros, UnaryOp::Erf, UnaryOp::ExponentMinusOne,
            UnaryOp::Exponent2, UnaryOp::GeluErf, UnaryOp::IsFinite, UnaryOp::IsInf,
            UnaryOp::IsNan, UnaryOp::LogarithmOnePlus, UnaryOp::NearbyInt,
            UnaryOp::Popcount, UnaryOp::Signum, UnaryOp::Tan, UnaryOp::Round,
            UnaryOp::Trunc, UnaryOp::Rsqrt,
        ];
        for op in ops {
            let expr = Expr::Unary(op, Box::new(Expr::Placeholder(1)));
            assert!(!expr.to_cpp_string(false).expect("C++ print").is_empty());
        }
    }

    #[test]
    fn cxx_print_covers_each_binary_operation_mapping() {
        let ops = [
            BinaryOp::Add, BinaryOp::Subtract, BinaryOp::Multiply, BinaryOp::Divide,
            BinaryOp::Power, BinaryOp::Maximum, BinaryOp::Minimum, BinaryOp::Remainder,
            BinaryOp::Atan2, BinaryOp::GreaterThan, BinaryOp::LessThan,
            BinaryOp::BitwiseAnd, BinaryOp::BitwiseOr, BinaryOp::BitwiseXor,
            BinaryOp::ShiftLeft, BinaryOp::ShiftRight, BinaryOp::LogicalAnd,
            BinaryOp::LogicalOr, BinaryOp::Equal, BinaryOp::NotEqual,
            BinaryOp::GreaterThanEqual, BinaryOp::LessThanEqual, BinaryOp::BitwiseXnor,
            BinaryOp::ShiftRightSignExtend, BinaryOp::InvStdDevToVariance,
            BinaryOp::VarianceToInvStdDev,
        ];
        for op in ops {
            let expr = Expr::Binary(
                op,
                Box::new(Expr::Placeholder(1)),
                Box::new(Expr::Placeholder(2)),
            );
            assert!(!expr.to_cpp_string(false).expect("C++ print").is_empty());
        }
    }
}
