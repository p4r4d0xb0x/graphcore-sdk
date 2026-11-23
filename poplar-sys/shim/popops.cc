#include "popops.h"

#include <stdexcept>
#include <sstream>
#include <limits>
#include <cstring>
#include <array>
#include <utility>

namespace poplar_shim {
namespace popops {

namespace {

// Flat expression encoding (written by rust/poplar/src/popops/expr.rs):
// node i occupies nodes[5*i .. 5*i+5] as [kind, op_or_type, a, b, c] and values[i] as a float.
// Children are referenced by node index and must precede their parent; the root is the last node.
constexpr std::size_t kFieldsPerNode = 5;

enum NodeKind : std::uint32_t {
  kConst = 0,       // values[i] is the constant (f32)
  kPlaceholder = 1, // a is the 1-based input index (_1, _2, ...)
  kUnary = 2,       // op_or_type: unary op code, a: child
  kBinary = 3,      // op_or_type: binary op code, a, b: children
  kTernary = 4,     // op_or_type: ternary op code, a, b, c: children
  kCast = 5,        // op_or_type: element type code, a: child
  kConstHalf = 6,   // values[i] is a half-typed constant represented by host f32
  kConstScalar = 7, // op_or_type: element type code, a/b: first/second u32 of scalar bits
};

using ::popops::expr::Expr;

template <typename T>
std::unique_ptr<Expr> const_scalar_from_words(std::uint32_t low, std::uint32_t high) {
  const std::array<std::uint32_t, 2> words{low, high};
  T value{};
  std::memcpy(&value, words.data(), sizeof(T));
  return std::make_unique<::popops::expr::Const>(value);
}

std::unique_ptr<Expr> const_scalar(std::uint32_t code, std::uint32_t low,
                                   std::uint32_t high) {
  switch (code) {
  case 0:
    return const_scalar_from_words<bool>(low, high);
  case 3:
    return const_scalar_from_words<std::int32_t>(low, high);
  case 4:
    static_assert(sizeof(long long) == sizeof(std::int64_t),
                  "i64 expression constants use long long");
    return const_scalar_from_words<long long>(low, high);
  case 5:
    return const_scalar_from_words<std::uint8_t>(low, high);
  case 7:
    return const_scalar_from_words<std::uint32_t>(low, high);
  case 8:
    return const_scalar_from_words<std::uint64_t>(low, high);
  case 10:
    return const_scalar_from_words<float>(low, high);
  default:
    throw std::invalid_argument("unsupported scalar element type for popops expression constant");
  }
}

::popops::expr::UnaryOpType unary_op(std::uint32_t code) {
  using T = ::popops::expr::UnaryOpType;
  switch (code) {
  case 0:
    return T::ABSOLUTE;
  case 1:
    return T::NEGATE;
  case 2:
    return T::SQRT;
  case 3:
    return T::EXPONENT;
  case 4:
    return T::LOGARITHM;
  case 5:
    return T::TANH;
  case 6:
    return T::SIGMOID;
  case 7:
    return T::SIN;
  case 8:
    return T::COS;
  case 9:
    return T::SQUARE;
  case 10:
    return T::INVERSE;
  case 11:
    return T::RELU;
  case 12:
    return T::FLOOR;
  case 13:
    return T::CEIL;
  case 14:
    return T::LOGICAL_NOT;
  case 15:
    return T::ASIN;
  case 16:
    return T::BITWISE_NOT;
  case 17:
    return T::CBRT;
  case 18:
    return T::COUNT_LEADING_ZEROS;
  case 19:
    return T::ERF;
  case 20:
    return T::EXPONENT_MINUS_ONE;
  case 21:
    return T::EXPONENT2;
  case 22:
    return T::GELU_ERF;
  case 23:
    return T::IS_FINITE;
  case 24:
    return T::IS_INF;
  case 25:
    return T::IS_NAN;
  case 26:
    return T::LOGARITHM_ONE_PLUS;
  case 27:
    return T::NEARBY_INT;
  case 28:
    return T::POPCOUNT;
  case 29:
    return T::SIGNUM;
  case 30:
    return T::TAN;
  case 31:
    return T::ROUND;
  case 32:
    return T::TRUNC;
  case 33:
    return T::RSQRT;
  default:
    throw std::invalid_argument("unknown popops expr unary op code");
  }
}

::popops::expr::BinaryOpType binary_op(std::uint32_t code) {
  using T = ::popops::expr::BinaryOpType;
  switch (code) {
  case 0:
    return T::ADD;
  case 1:
    return T::SUBTRACT;
  case 2:
    return T::MULTIPLY;
  case 3:
    return T::DIVIDE;
  case 4:
    return T::POWER;
  case 5:
    return T::MAXIMUM;
  case 6:
    return T::MINIMUM;
  case 7:
    return T::REMAINDER;
  case 8:
    return T::ATAN2;
  case 9:
    return T::GREATER_THAN;
  case 10:
    return T::LESS_THAN;
  case 11:
    return T::BITWISE_AND;
  case 12:
    return T::BITWISE_OR;
  case 13:
    return T::BITWISE_XOR;
  case 14:
    return T::SHIFT_LEFT;
  case 15:
    return T::SHIFT_RIGHT;
  case 16:
    return T::LOGICAL_AND;
  case 17:
    return T::LOGICAL_OR;
  case 18:
    return T::EQUAL;
  case 19:
    return T::NOT_EQUAL;
  case 20:
    return T::GREATER_THAN_EQUAL;
  case 21:
    return T::LESS_THAN_EQUAL;
  case 22:
    return T::BITWISE_XNOR;
  case 23:
    return T::SHIFT_RIGHT_SIGN_EXTEND;
  case 24:
    return T::INV_STD_DEV_TO_VARIANCE;
  case 25:
    return T::VARIANCE_TO_INV_STD_DEV;
  default:
    throw std::invalid_argument("unknown popops expr binary op code");
  }
}

::popops::expr::TernaryOpType ternary_op(std::uint32_t code) {
  using T = ::popops::expr::TernaryOpType;
  switch (code) {
  case 0:
    return T::CLAMP;
  case 1:
    return T::SELECT;
  default:
    throw std::invalid_argument("unknown popops expr ternary op code");
  }
}

::popops::Operation reduce_operation(std::uint8_t code) {
  switch (code) {
  case 0:
    return ::popops::Operation::ADD;
  case 1:
    return ::popops::Operation::MUL;
  case 2:
    return ::popops::Operation::MIN;
  case 3:
    return ::popops::Operation::MAX;
  default:
    throw std::invalid_argument("unknown popops reduce operation code");
  }
}

::popops::SortOrder sort_order(std::uint8_t code) {
  switch (code) {
  case 0:
    return ::popops::SortOrder::NONE;
  case 1:
    return ::popops::SortOrder::ASCENDING;
  case 2:
    return ::popops::SortOrder::DESCENDING;
  default:
    throw std::invalid_argument("unknown popops sort order code");
  }
}

struct Flat {
  rust::Slice<const std::uint32_t> nodes;
  rust::Slice<const float> values;
};

// Rebuilds the expression rooted at `index`. Each child must precede its parent, so the
// recursion terminates; a forward or out-of-range reference is rejected.
std::unique_ptr<Expr> build(const Flat &flat, std::uint32_t index, std::size_t input_count) {
  const std::size_t base = static_cast<std::size_t>(index) * kFieldsPerNode;
  const std::uint32_t kind = flat.nodes[base];
  const std::uint32_t op = flat.nodes[base + 1];
  const std::uint32_t a = flat.nodes[base + 2];
  const std::uint32_t b = flat.nodes[base + 3];
  const std::uint32_t c = flat.nodes[base + 4];
  const auto child = [&](std::uint32_t ref) {
    if (ref >= index) {
      throw std::invalid_argument("popops expression child must precede its parent");
    }
    return build(flat, ref, input_count);
  };

  switch (kind) {
  case kConst:
    return std::make_unique<::popops::expr::Const>(flat.values[index]);
  case kConstHalf:
    return std::make_unique<::popops::expr::ConstHalf>(flat.values[index]);
  case kConstScalar:
    return const_scalar(op, a, b);
  case kPlaceholder:
    if (a < 1 || a > input_count) {
      throw std::invalid_argument("popops expression placeholder index is out of range");
    }
    return std::make_unique<::popops::expr::PlaceHolder>(a);
  case kUnary: {
    const auto x = child(a);
    return std::make_unique<::popops::expr::UnaryOp>(unary_op(op), *x);
  }
  case kBinary: {
    const auto x = child(a);
    const auto y = child(b);
    return std::make_unique<::popops::expr::BinaryOp>(binary_op(op), *x, *y);
  }
  case kTernary: {
    const auto x = child(a);
    const auto y = child(b);
    const auto z = child(c);
    return std::make_unique<::popops::expr::TernaryOp>(ternary_op(op), *x, *y, *z);
  }
  case kCast: {
    const auto x = child(a);
    return std::make_unique<::popops::expr::Cast>(*x, element_type(static_cast<std::uint8_t>(op)));
  }
  default:
    throw std::invalid_argument("unknown popops expression node kind");
  }
}

std::unique_ptr<Expr> build_root(rust::Slice<const std::uint32_t> nodes,
                                 rust::Slice<const float> values, std::size_t input_count) {
  if (values.empty() || nodes.size() != values.size() * kFieldsPerNode) {
    throw std::invalid_argument("malformed popops expression encoding");
  }
  const Flat flat{nodes, values};
  return build(flat, static_cast<std::uint32_t>(values.size() - 1), input_count);
}

std::vector<::popops::expr::Any>
build_roots(rust::Slice<const std::uint32_t> nodes, rust::Slice<const float> values,
            rust::Slice<const std::uint32_t> roots, std::size_t input_count) {
  if (nodes.size() != values.size() * kFieldsPerNode) {
    throw std::invalid_argument("malformed popops multi-expression encoding");
  }
  const Flat flat{nodes, values};
  std::vector<::popops::expr::Any> expressions;
  expressions.reserve(roots.size());
  for (const auto root : roots) {
    if (root >= values.size()) {
      throw std::invalid_argument("popops multi-expression root is out of range");
    }
    auto expr = build(flat, root, input_count);
    expressions.emplace_back(*expr);
  }
  return expressions;
}

// Declaration-order tables mirroring the popops enums on the Rust side. The Rust discriminant
// is the position in the installed header and is passed to the shim as an ordinal.
constexpr ::popops::expr::UnaryOpType kUnaryOps[] = {
    ::popops::expr::UnaryOpType::ABSOLUTE,
    ::popops::expr::UnaryOpType::ASIN,
    ::popops::expr::UnaryOpType::BITWISE_NOT,
    ::popops::expr::UnaryOpType::CBRT,
    ::popops::expr::UnaryOpType::CEIL,
    ::popops::expr::UnaryOpType::COS,
    ::popops::expr::UnaryOpType::COUNT_LEADING_ZEROS,
    ::popops::expr::UnaryOpType::ERF,
    ::popops::expr::UnaryOpType::EXPONENT,
    ::popops::expr::UnaryOpType::EXPONENT_MINUS_ONE,
    ::popops::expr::UnaryOpType::EXPONENT2,
    ::popops::expr::UnaryOpType::FLOOR,
    ::popops::expr::UnaryOpType::GELU_ERF,
    ::popops::expr::UnaryOpType::INVERSE,
    ::popops::expr::UnaryOpType::IS_FINITE,
    ::popops::expr::UnaryOpType::IS_INF,
    ::popops::expr::UnaryOpType::IS_NAN,
    ::popops::expr::UnaryOpType::LOGARITHM,
    ::popops::expr::UnaryOpType::LOGARITHM_ONE_PLUS,
    ::popops::expr::UnaryOpType::LOGICAL_NOT,
    ::popops::expr::UnaryOpType::NEGATE,
    ::popops::expr::UnaryOpType::NEARBY_INT,
    ::popops::expr::UnaryOpType::POPCOUNT,
    ::popops::expr::UnaryOpType::RELU,
    ::popops::expr::UnaryOpType::SIGNUM,
    ::popops::expr::UnaryOpType::SIN,
    ::popops::expr::UnaryOpType::TAN,
    ::popops::expr::UnaryOpType::TANH,
    ::popops::expr::UnaryOpType::ROUND,
    ::popops::expr::UnaryOpType::SQRT,
    ::popops::expr::UnaryOpType::SQUARE,
    ::popops::expr::UnaryOpType::SIGMOID,
    ::popops::expr::UnaryOpType::RSQRT,
    ::popops::expr::UnaryOpType::TRUNC,
};
constexpr ::popops::expr::BinaryOpType kBinaryOps[] = {
    ::popops::expr::BinaryOpType::ADD,
    ::popops::expr::BinaryOpType::ATAN2,
    ::popops::expr::BinaryOpType::BITWISE_AND,
    ::popops::expr::BinaryOpType::BITWISE_OR,
    ::popops::expr::BinaryOpType::BITWISE_XOR,
    ::popops::expr::BinaryOpType::BITWISE_XNOR,
    ::popops::expr::BinaryOpType::DIVIDE,
    ::popops::expr::BinaryOpType::EQUAL,
    ::popops::expr::BinaryOpType::GREATER_THAN_EQUAL,
    ::popops::expr::BinaryOpType::GREATER_THAN,
    ::popops::expr::BinaryOpType::INV_STD_DEV_TO_VARIANCE,
    ::popops::expr::BinaryOpType::LESS_THAN_EQUAL,
    ::popops::expr::BinaryOpType::LOGICAL_AND,
    ::popops::expr::BinaryOpType::LOGICAL_OR,
    ::popops::expr::BinaryOpType::LESS_THAN,
    ::popops::expr::BinaryOpType::MAXIMUM,
    ::popops::expr::BinaryOpType::MINIMUM,
    ::popops::expr::BinaryOpType::MULTIPLY,
    ::popops::expr::BinaryOpType::NOT_EQUAL,
    ::popops::expr::BinaryOpType::POWER,
    ::popops::expr::BinaryOpType::REMAINDER,
    ::popops::expr::BinaryOpType::SHIFT_LEFT,
    ::popops::expr::BinaryOpType::SHIFT_RIGHT,
    ::popops::expr::BinaryOpType::SHIFT_RIGHT_SIGN_EXTEND,
    ::popops::expr::BinaryOpType::SUBTRACT,
    ::popops::expr::BinaryOpType::VARIANCE_TO_INV_STD_DEV,
};
constexpr ::popops::expr::TernaryOpType kTernaryOps[] = {
    ::popops::expr::TernaryOpType::CLAMP,
    ::popops::expr::TernaryOpType::SELECT,
};
constexpr ::popops::Operation kOperations[] = {
    ::popops::Operation::ADD,
    ::popops::Operation::MUL,
    ::popops::Operation::MIN,
    ::popops::Operation::MAX,
    ::popops::Operation::LOGICAL_AND,
    ::popops::Operation::LOGICAL_OR,
    ::popops::Operation::SQUARE_ADD,
    ::popops::Operation::LOG_ADD,
};

template <typename T, std::size_t N>
T by_ordinal(const T (&table)[N], std::uint32_t ordinal, const char *name) {
  if (ordinal >= N) {
    throw std::invalid_argument(std::string("unknown popops ") + name + " ordinal");
  }
  return table[ordinal];
}

} // namespace

void add_codelets(poplar::Graph &graph) { ::popops::addCodelets(graph); }

std::unique_ptr<poplar::Tensor> add(poplar::Graph &graph, const poplar::Tensor &a,
                                    const poplar::Tensor &b, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popops::add(graph, a, b, seq));
}

void add_in_place(poplar::Graph &graph, const poplar::Tensor &a, const poplar::Tensor &b,
                  poplar::program::Sequence &seq) {
  ::popops::addInPlace(graph, a, b, seq);
}

void add_with_output(poplar::Graph &graph, const poplar::Tensor &a, const poplar::Tensor &b,
                     const poplar::Tensor &out, poplar::program::Sequence &seq) {
  ::popops::addWithOutput(graph, a, b, out, seq);
}


std::unique_ptr<poplar::Tensor> cast(poplar::Graph &graph, const poplar::Tensor &src,
                                     std::uint8_t dst_code, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(
      ::popops::cast(graph, src, element_type(dst_code), seq));
}

std::unique_ptr<poplar::Tensor> reduce(poplar::Graph &graph, const poplar::Tensor &input,
                                       std::uint8_t out_code, rust::Slice<const std::size_t> dims,
                                       std::uint8_t op_code, poplar::program::Sequence &seq) {
  const std::vector<std::size_t> dim_vec(dims.begin(), dims.end());
  const ::popops::ReduceParams params(reduce_operation(op_code));
  return std::make_unique<poplar::Tensor>(
      ::popops::reduce(graph, input, element_type(out_code), dim_vec, params, seq));
}

void scaled_add_to(poplar::Graph &graph, const poplar::Tensor &a, float scale_a,
                   const poplar::Tensor &b, float scale_b, poplar::program::Sequence &seq) {
  ::popops::scaledAddTo(graph, a, scale_a, b, scale_b, seq);
}

std::unique_ptr<poplar::Tensor> map_expr(poplar::Graph &graph, rust::Slice<const std::uint32_t> nodes,
                                         rust::Slice<const float> values, const TensorList &inputs,
                                         poplar::program::Sequence &seq) {
  const auto expr = build_root(nodes, values, inputs.items.size());
  return std::make_unique<poplar::Tensor>(::popops::map(graph, *expr, inputs.items, seq));
}

void map_expr_in_place(poplar::Graph &graph, rust::Slice<const std::uint32_t> nodes,
                       rust::Slice<const float> values, const TensorList &inputs,
                       poplar::program::Sequence &seq) {
  const auto expr = build_root(nodes, values, inputs.items.size());
  ::popops::mapInPlace(graph, *expr, inputs.items, seq);
}

void map_expr_with_output(poplar::Graph &graph, rust::Slice<const std::uint32_t> nodes,
                          rust::Slice<const float> values, const TensorList &inputs,
                          const poplar::Tensor &out, poplar::program::Sequence &seq) {
  const auto expr = build_root(nodes, values, inputs.items.size());
  ::popops::mapWithOutput(graph, *expr, inputs.items, out, seq);
}

std::unique_ptr<TensorList> map_expr_many(poplar::Graph &graph,
                                          rust::Slice<const std::uint32_t> nodes,
                                          rust::Slice<const float> values,
                                          rust::Slice<const std::uint32_t> roots,
                                          const TensorList &inputs,
                                          poplar::program::Sequence &seq) {
  const auto expressions = build_roots(nodes, values, roots, inputs.items.size());
  auto results = ::popops::map(graph, expressions, inputs.items, seq);
  if (results.size() != roots.size()) {
    throw std::runtime_error("popops multi-expression map returned an unexpected result count");
  }
  auto out = std::make_unique<TensorList>();
  out->items = std::move(results);
  return out;
}

void map_expr_many_in_place(poplar::Graph &graph, rust::Slice<const std::uint32_t> nodes,
                            rust::Slice<const float> values,
                            rust::Slice<const std::uint32_t> roots,
                            const TensorList &inputs, poplar::program::Sequence &seq) {
  const auto expressions = build_roots(nodes, values, roots, inputs.items.size());
  ::popops::mapInPlace(graph, expressions, inputs.items, seq);
}

void map_expr_many_with_output(poplar::Graph &graph,
                               rust::Slice<const std::uint32_t> nodes,
                               rust::Slice<const float> values,
                               rust::Slice<const std::uint32_t> roots,
                               const TensorList &inputs, const TensorList &outputs,
                               poplar::program::Sequence &seq) {
  if (outputs.items.size() != roots.size()) {
    throw std::invalid_argument("popops multi-expression output count does not match expression count");
  }
  const auto expressions = build_roots(nodes, values, roots, inputs.items.size());
  ::popops::mapWithOutput(graph, expressions, inputs.items, outputs.items, seq);
}

std::size_t popops_tensor_list_len(const TensorList &list) { return list.items.size(); }

std::unique_ptr<poplar::Tensor> popops_tensor_list_get(const TensorList &list,
                                                       std::size_t index) {
  return std::make_unique<poplar::Tensor>(list.items.at(index));
}

namespace {
void require_op_arity(const TensorList &inputs, std::size_t expected) {
  if (inputs.items.size() != expected) {
    throw std::invalid_argument("popops Op-type map received the wrong number of tensors");
  }
}
} // namespace

std::unique_ptr<poplar::Tensor> map_op(poplar::Graph &graph, std::uint8_t op_kind,
                                       std::uint32_t ordinal, const TensorList &inputs,
                                       poplar::program::Sequence &seq) {
  switch (op_kind) {
  case 0:
    require_op_arity(inputs, 1);
    return std::make_unique<poplar::Tensor>(
        ::popops::map(graph, by_ordinal(kUnaryOps, ordinal, "UnaryOpType"), inputs.items[0], seq));
  case 1:
    require_op_arity(inputs, 2);
    return std::make_unique<poplar::Tensor>(::popops::map(
        graph, by_ordinal(kBinaryOps, ordinal, "BinaryOpType"), inputs.items[0], inputs.items[1], seq));
  case 2:
    require_op_arity(inputs, 3);
    return std::make_unique<poplar::Tensor>(::popops::map(
        graph, by_ordinal(kTernaryOps, ordinal, "TernaryOpType"), inputs.items[0], inputs.items[1],
        inputs.items[2], seq));
  default:
    throw std::invalid_argument("unknown popops Op-type map kind");
  }
}

void map_op_in_place(poplar::Graph &graph, std::uint8_t op_kind, std::uint32_t ordinal,
                     const TensorList &inputs, poplar::program::Sequence &seq) {
  switch (op_kind) {
  case 0:
    require_op_arity(inputs, 1);
    ::popops::mapInPlace(graph, by_ordinal(kUnaryOps, ordinal, "UnaryOpType"), inputs.items[0], seq);
    return;
  case 1:
    require_op_arity(inputs, 2);
    ::popops::mapInPlace(graph, by_ordinal(kBinaryOps, ordinal, "BinaryOpType"), inputs.items[0],
                         inputs.items[1], seq);
    return;
  case 2:
    require_op_arity(inputs, 3);
    ::popops::mapInPlace(graph, by_ordinal(kTernaryOps, ordinal, "TernaryOpType"), inputs.items[0],
                         inputs.items[1], inputs.items[2], seq);
    return;
  default:
    throw std::invalid_argument("unknown popops Op-type map kind");
  }
}

void map_op_with_output(poplar::Graph &graph, std::uint8_t op_kind, std::uint32_t ordinal,
                        const TensorList &inputs, const poplar::Tensor &out,
                        poplar::program::Sequence &seq) {
  switch (op_kind) {
  case 0:
    require_op_arity(inputs, 1);
    ::popops::mapWithOutput(graph, by_ordinal(kUnaryOps, ordinal, "UnaryOpType"), inputs.items[0], out, seq);
    return;
  case 1:
    require_op_arity(inputs, 2);
    ::popops::mapWithOutput(graph, by_ordinal(kBinaryOps, ordinal, "BinaryOpType"), inputs.items[0],
                            inputs.items[1], out, seq);
    return;
  case 2:
    require_op_arity(inputs, 3);
    ::popops::mapWithOutput(graph, by_ordinal(kTernaryOps, ordinal, "TernaryOpType"), inputs.items[0],
                            inputs.items[1], inputs.items[2], out, seq);
    return;
  default:
    throw std::invalid_argument("unknown popops Op-type map kind");
  }
}

#define POPOPS_DEFINE_EW_UNARY(NAME, CPP)                                                          \
  std::unique_ptr<poplar::Tensor> NAME(poplar::Graph &graph, const poplar::Tensor &a,              \
                                       poplar::program::Sequence &seq) {                           \
    return std::make_unique<poplar::Tensor>(::popops::CPP(graph, a, seq));                         \
  }                                                                                                \
  void NAME##_in_place(poplar::Graph &graph, const poplar::Tensor &a,                              \
                       poplar::program::Sequence &seq) {                                           \
    ::popops::CPP##InPlace(graph, a, seq);                                                         \
  }                                                                                                \
  void NAME##_with_output(poplar::Graph &graph, const poplar::Tensor &a,                          \
                          const poplar::Tensor &out, poplar::program::Sequence &seq) {            \
    ::popops::CPP##WithOutput(graph, a, out, seq);                                                 \
  }
#define POPOPS_DEFINE_EW_UNARY_VALUE_OUT(NAME, CPP)                                                \
  std::unique_ptr<poplar::Tensor> NAME(poplar::Graph &graph, const poplar::Tensor &a,              \
                                       poplar::program::Sequence &seq) {                           \
    return std::make_unique<poplar::Tensor>(::popops::CPP(graph, a, seq));                         \
  }                                                                                                \
  void NAME##_with_output(poplar::Graph &graph, const poplar::Tensor &a,                          \
                          const poplar::Tensor &out, poplar::program::Sequence &seq) {            \
    ::popops::CPP##WithOutput(graph, a, out, seq);                                                 \
  }
#define POPOPS_DEFINE_EW_BINARY(NAME, CPP)                                                         \
  std::unique_ptr<poplar::Tensor> NAME(poplar::Graph &graph, const poplar::Tensor &a,              \
                                       const poplar::Tensor &b, poplar::program::Sequence &seq) {  \
    return std::make_unique<poplar::Tensor>(::popops::CPP(graph, a, b, seq));                      \
  }                                                                                                \
  void NAME##_in_place(poplar::Graph &graph, const poplar::Tensor &a, const poplar::Tensor &b,    \
                       poplar::program::Sequence &seq) {                                           \
    ::popops::CPP##InPlace(graph, a, b, seq);                                                      \
  }                                                                                                \
  void NAME##_with_output(poplar::Graph &graph, const poplar::Tensor &a, const poplar::Tensor &b, \
                          const poplar::Tensor &out, poplar::program::Sequence &seq) {            \
    ::popops::CPP##WithOutput(graph, a, b, out, seq);                                              \
  }
POPOPS_EW_UNARY_LIST(POPOPS_DEFINE_EW_UNARY)
POPOPS_EW_UNARY_VALUE_OUT_LIST(POPOPS_DEFINE_EW_UNARY_VALUE_OUT)
POPOPS_EW_BINARY_LIST(POPOPS_DEFINE_EW_BINARY)

// Scalar dispatch: `value` holds one element of the type named by `code`; the matching popops template
// instantiation runs. Unsupported codes throw std::invalid_argument (surfaced as a std_exception).
template <typename T> T scalar_from_bytes(rust::Slice<const std::uint8_t> value) {
  if (value.size() != sizeof(T)) {
    throw std::invalid_argument("scalar byte length does not match its element type");
  }
  T out;
  std::memcpy(&out, value.data(), sizeof(T));
  return out;
}

template <typename F>
auto with_scalar(std::uint8_t code, rust::Slice<const std::uint8_t> value, F &&f)
    -> decltype(f(std::declval<float>())) {
  // i64 dispatches through C++ `long long` (exported poputil::toProfileValue<long long>, root ruling).
  static_assert(sizeof(long long) == sizeof(std::int64_t), "i64 is dispatched as long long");
  switch (code) {
  case 0:
    return f(scalar_from_bytes<bool>(value));
  case 4:
    return f(scalar_from_bytes<long long>(value));
  case 8:
    return f(scalar_from_bytes<std::uint64_t>(value));
  case 3:
    return f(scalar_from_bytes<std::int32_t>(value));
  case 5:
    return f(scalar_from_bytes<std::uint8_t>(value));
  case 7:
    return f(scalar_from_bytes<std::uint32_t>(value));
  case 10:
    return f(scalar_from_bytes<float>(value));
  default:
    throw std::invalid_argument("unsupported scalar element type for a popops scalar overload");
  }
}

#define POPOPS_DEFINE_EW_SCALAR(NAME, CPP)                                                         \
  std::unique_ptr<poplar::Tensor> NAME##_scalar(poplar::Graph &graph, const poplar::Tensor &a,     \
                                                rust::Slice<const std::uint8_t> value,             \
                                                std::uint8_t code, poplar::program::Sequence &seq) { \
    return with_scalar(code, value, [&](auto b) {                                                  \
      return std::make_unique<poplar::Tensor>(::popops::CPP(graph, a, b, seq));                    \
    });                                                                                            \
  }                                                                                                \
  std::unique_ptr<poplar::Tensor> NAME##_scalar_l(poplar::Graph &graph,                            \
                                                  rust::Slice<const std::uint8_t> value,           \
                                                  std::uint8_t code, const poplar::Tensor &b,      \
                                                  poplar::program::Sequence &seq) {                \
    return with_scalar(code, value, [&](auto a) {                                                  \
      return std::make_unique<poplar::Tensor>(::popops::CPP(graph, a, b, seq));                    \
    });                                                                                            \
  }                                                                                                \
  void NAME##_scalar_in_place(poplar::Graph &graph, const poplar::Tensor &a,                       \
                              rust::Slice<const std::uint8_t> value, std::uint8_t code,            \
                              poplar::program::Sequence &seq) {                                    \
    with_scalar(code, value, [&](auto b) { ::popops::CPP##InPlace(graph, a, b, seq); });           \
  }                                                                                                \
  void NAME##_scalar_with_output(poplar::Graph &graph, const poplar::Tensor &a,                    \
                                 rust::Slice<const std::uint8_t> value, std::uint8_t code,         \
                                 const poplar::Tensor &out, poplar::program::Sequence &seq) {      \
    with_scalar(code, value, [&](auto b) { ::popops::CPP##WithOutput(graph, a, b, out, seq); });   \
  }                                                                                                \
  void NAME##_scalar_l_with_output(poplar::Graph &graph, rust::Slice<const std::uint8_t> value,    \
                                   std::uint8_t code, const poplar::Tensor &b,                     \
                                   const poplar::Tensor &out, poplar::program::Sequence &seq) {    \
    with_scalar(code, value, [&](auto a) { ::popops::CPP##WithOutput(graph, a, b, out, seq); });   \
  }
POPOPS_EW_BINARY_LIST(POPOPS_DEFINE_EW_SCALAR)

// `add` is intentionally hand-written above so its existing public Rust API stays stable.
std::unique_ptr<poplar::Tensor> add_scalar(poplar::Graph &graph, const poplar::Tensor &a,
                                           rust::Slice<const std::uint8_t> value,
                                           std::uint8_t code, poplar::program::Sequence &seq) {
  return with_scalar(code, value, [&](auto v) {
    return std::make_unique<poplar::Tensor>(::popops::add(graph, a, v, seq));
  });
}

std::unique_ptr<poplar::Tensor> add_scalar_l(poplar::Graph &graph,
                                             rust::Slice<const std::uint8_t> value,
                                             std::uint8_t code, const poplar::Tensor &b,
                                             poplar::program::Sequence &seq) {
  return with_scalar(code, value, [&](auto v) {
    return std::make_unique<poplar::Tensor>(::popops::add(graph, v, b, seq));
  });
}

void add_scalar_in_place(poplar::Graph &graph, const poplar::Tensor &a,
                         rust::Slice<const std::uint8_t> value, std::uint8_t code,
                         poplar::program::Sequence &seq) {
  with_scalar(code, value, [&](auto v) { ::popops::addInPlace(graph, a, v, seq); });
}

void add_scalar_with_output(poplar::Graph &graph, const poplar::Tensor &a,
                            rust::Slice<const std::uint8_t> value, std::uint8_t code,
                            const poplar::Tensor &out, poplar::program::Sequence &seq) {
  with_scalar(code, value, [&](auto v) { ::popops::addWithOutput(graph, a, v, out, seq); });
}

void add_scalar_l_with_output(poplar::Graph &graph, rust::Slice<const std::uint8_t> value,
                              std::uint8_t code, const poplar::Tensor &b,
                              const poplar::Tensor &out, poplar::program::Sequence &seq) {
  with_scalar(code, value, [&](auto v) { ::popops::addWithOutput(graph, v, b, out, seq); });
}

void fill_scalar(poplar::Graph &graph, const poplar::Tensor &t,
                 rust::Slice<const std::uint8_t> value, std::uint8_t code,
                 poplar::program::Sequence &seq) {
  with_scalar(code, value, [&](auto v) { ::popops::fill(graph, t, seq, v); });
}

// Rebuilds the flat expression (see build_root) and renders it through popops::expr::Expr::print.
// Host-only: no graph is involved, so the output is the same on any machine with the Poplar headers.
rust::String expr_print(rust::Slice<const std::uint32_t> nodes, rust::Slice<const float> values,
                        bool pretty) {
  const auto expr = build_root(nodes, values, std::numeric_limits<std::size_t>::max());
  std::ostringstream os;
  expr->print(os, 0, pretty);
  return rust::String(os.str());
}

rust::String expr_stream_print(rust::Slice<const std::uint32_t> nodes,
                               rust::Slice<const float> values) {
  const auto expr = build_root(nodes, values, std::numeric_limits<std::size_t>::max());
  std::ostringstream os;
  os << *expr;
  return rust::String(os.str());
}

rust::String expr_name(rust::Slice<const std::uint32_t> nodes,
                       rust::Slice<const float> values, const TensorList &inputs) {
  const auto expr = build_root(nodes, values, inputs.items.size());
  return rust::String(expr->name(inputs.items));
}

rust::String expr_node_name(std::uint8_t node_kind,
                            rust::Slice<const std::uint32_t> nodes,
                            rust::Slice<const float> values, const TensorList &inputs) {
  const auto expr = build_root(nodes, values, inputs.items.size());
  switch (node_kind) {
  case 0:
    if (auto *node = dynamic_cast<::popops::expr::UnaryOp *>(expr.get())) {
      return rust::String(node->exprName(inputs.items));
    }
    break;
  case 1:
    if (auto *node = dynamic_cast<::popops::expr::BinaryOp *>(expr.get())) {
      return rust::String(node->exprName(inputs.items));
    }
    break;
  case 2:
    if (auto *node = dynamic_cast<::popops::expr::TernaryOp *>(expr.get())) {
      return rust::String(node->exprName(inputs.items));
    }
    break;
  default:
    throw std::invalid_argument("unknown popops expression name node kind");
  }
  throw std::invalid_argument("popops expression node does not expose exprName");
}

namespace {
::popops::expr::Const &const_root(rust::Slice<const std::uint32_t> nodes,
                                  rust::Slice<const float> values,
                                  std::unique_ptr<Expr> &expr) {
  expr = build_root(nodes, values, std::numeric_limits<std::size_t>::max());
  auto *constant = dynamic_cast<::popops::expr::Const *>(expr.get());
  if (constant == nullptr) {
    throw std::invalid_argument("popops expression is not a constant");
  }
  return *constant;
}
} // namespace

rust::String expr_const_print_value(rust::Slice<const std::uint32_t> nodes,
                                    rust::Slice<const float> values) {
  std::unique_ptr<Expr> expr;
  return rust::String(const_root(nodes, values, expr).printValue());
}

double expr_const_data_as_double(rust::Slice<const std::uint32_t> nodes,
                                rust::Slice<const float> values) {
  std::unique_ptr<Expr> expr;
  return const_root(nodes, values, expr).getDataAsDouble();
}

std::uint64_t expr_const_data_unsigned(rust::Slice<const std::uint32_t> nodes,
                                       rust::Slice<const float> values) {
  std::unique_ptr<Expr> expr;
  return const_root(nodes, values, expr).getDataForUnsignedIntegral();
}

rust::Vec<std::uint8_t> expr_const_data_bytes(rust::Slice<const std::uint32_t> nodes,
                                              rust::Slice<const float> values) {
  std::unique_ptr<Expr> expr;
  auto &constant = const_root(nodes, values, expr);
  const auto &traits = constant.getTypeTraits();
  const auto *data = reinterpret_cast<const std::uint8_t *>(constant.getData());
  rust::Vec<std::uint8_t> result;
  result.reserve(traits.size);
  for (std::size_t i = 0; i < traits.size; ++i) {
    result.push_back(data[i]);
  }
  return result;
}

rust::String expr_const_type_name(rust::Slice<const std::uint32_t> nodes,
                                  rust::Slice<const float> values) {
  std::unique_ptr<Expr> expr;
  return rust::String(std::string(const_root(nodes, values, expr).getType().toString()));
}

rust::String expr_const_type_traits(rust::Slice<const std::uint32_t> nodes,
                                    rust::Slice<const float> values) {
  std::unique_ptr<Expr> expr;
  const auto &traits = const_root(nodes, values, expr).getTypeTraits();
  std::ostringstream out;
  out << "{\"size\":" << traits.size << ",\"align\":" << traits.align
      << ",\"isIntegral\":" << (traits.isIntegral ? "true" : "false")
      << ",\"isFloat\":" << (traits.isFloat ? "true" : "false")
      << ",\"isSigned\":" << (traits.isSigned ? "true" : "false") << "}";
  return rust::String(out.str());
}

void zero(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  ::popops::zero(graph, t, seq);
}

void fill_f32(poplar::Graph &graph, const poplar::Tensor &t, float value,
              poplar::program::Sequence &seq) {
  ::popops::fill(graph, t, seq, value);
}

std::unique_ptr<poplar::Tensor> top_k(poplar::Graph &graph, const poplar::Tensor &t, std::uint32_t k,
                                      bool largest, std::uint8_t order_code, bool stable,
                                      poplar::program::Sequence &seq) {
  const ::popops::TopKParams params(k, largest, sort_order(order_code), stable);
  return std::make_unique<poplar::Tensor>(::popops::topK(graph, seq, t, params));
}

std::unique_ptr<poplar::Tensor> create_top_k_input(poplar::Graph &graph, std::uint8_t type_code,
                                                   rust::Slice<const std::size_t> shape,
                                                   std::uint32_t k, bool largest,
                                                   std::uint8_t order_code, bool stable) {
  const std::vector<std::size_t> shape_vec(shape.begin(), shape.end());
  const ::popops::TopKParams params(k, largest, sort_order(order_code), stable);
  return std::make_unique<poplar::Tensor>(
      ::popops::createTopKInput(graph, element_type(type_code), shape_vec, params));
}

std::unique_ptr<poplar::Tensor> dynamic_slice(poplar::Graph &graph, const poplar::Tensor &t,
                                              const poplar::Tensor &offset,
                                              rust::Slice<const std::size_t> dims,
                                              rust::Slice<const std::size_t> sizes,
                                              poplar::program::Sequence &seq) {
  const std::vector<std::size_t> dim_vec(dims.begin(), dims.end());
  const std::vector<std::size_t> size_vec(sizes.begin(), sizes.end());
  return std::make_unique<poplar::Tensor>(
      ::popops::dynamicSlice(graph, t, offset, dim_vec, size_vec, seq));
}

void dynamic_update(poplar::Graph &graph, const poplar::Tensor &t, const poplar::Tensor &s,
                    const poplar::Tensor &offset, rust::Slice<const std::size_t> dims,
                    rust::Slice<const std::size_t> sizes, poplar::program::Sequence &seq) {
  const std::vector<std::size_t> dim_vec(dims.begin(), dims.end());
  const std::vector<std::size_t> size_vec(sizes.begin(), sizes.end());
  ::popops::dynamicUpdate(graph, t, s, offset, dim_vec, size_vec, seq);
}

std::unique_ptr<poplar::Tensor> create_sliceable_tensor(poplar::Graph &graph, std::uint8_t type_code,
                                                        rust::Slice<const std::size_t> shape,
                                                        rust::Slice<const std::size_t> dims,
                                                        rust::Slice<const std::size_t> sizes,
                                                        std::size_t min_grain_size) {
  const std::vector<std::size_t> shape_vec(shape.begin(), shape.end());
  const std::vector<std::size_t> dim_vec(dims.begin(), dims.end());
  const std::vector<std::size_t> size_vec(sizes.begin(), sizes.end());
  return std::make_unique<poplar::Tensor>(::popops::createSliceableTensor(
      graph, element_type(type_code), shape_vec, dim_vec, size_vec, min_grain_size));
}

rust::String expr_unary_op_name(std::uint32_t ordinal) {
  std::ostringstream out;
  ::popops::expr::ostream_ext::operator<<(out, by_ordinal(kUnaryOps, ordinal, "UnaryOpType"));
  return rust::String(out.str());
}

rust::String expr_binary_op_name(std::uint32_t ordinal) {
  std::ostringstream out;
  ::popops::expr::ostream_ext::operator<<(out, by_ordinal(kBinaryOps, ordinal, "BinaryOpType"));
  return rust::String(out.str());
}

rust::String expr_ternary_op_name(std::uint32_t ordinal) {
  std::ostringstream out;
  ::popops::expr::ostream_ext::operator<<(out, by_ordinal(kTernaryOps, ordinal, "TernaryOpType"));
  return rust::String(out.str());
}

rust::String operation_name(std::uint32_t ordinal) {
  std::ostringstream out;
  ::popops::operator<<(out, by_ordinal(kOperations, ordinal, "Operation"));
  return rust::String(out.str());
}

// poputil::asString (OperationDefUtil.hpp).
rust::String operation_as_string(std::uint32_t ordinal) {
  return rust::String(std::string(poputil::asString(by_ordinal(kOperations, ordinal, "Operation"))));
}

// poputil::VertexTemplateToString<popops::Operation>::to_string (OperationDefUtil.hpp). The C++
// template type is not reified; only this exact static specialization method is called.
rust::String operation_vertex_template(std::uint32_t ordinal) {
  return rust::String(poputil::VertexTemplateToString<::popops::Operation>::to_string(
      by_ordinal(kOperations, ordinal, "Operation")));
}

rust::String profile_value_expr_unary(std::uint32_t ordinal) {
  std::ostringstream out;
  ::poplar::serializeToJSON(out, poputil::toProfileValue(by_ordinal(kUnaryOps, ordinal, "UnaryOpType")));
  return rust::String(out.str());
}

rust::String profile_value_expr_binary(std::uint32_t ordinal) {
  std::ostringstream out;
  ::poplar::serializeToJSON(out, poputil::toProfileValue(by_ordinal(kBinaryOps, ordinal, "BinaryOpType")));
  return rust::String(out.str());
}

rust::String profile_value_expr_ternary(std::uint32_t ordinal) {
  std::ostringstream out;
  ::poplar::serializeToJSON(out, poputil::toProfileValue(by_ordinal(kTernaryOps, ordinal, "TernaryOpType")));
  return rust::String(out.str());
}

void check_types(std::uint8_t element_type_code, rust::Slice<const std::uint8_t> value,
                 std::uint8_t value_type_code) {
  with_scalar(value_type_code, value, [&](auto scalar) {
    ::popops::checkTypes(element_type(element_type_code), scalar);
  });
}

std::unique_ptr<poplar::Tensor> convert_variance(
    poplar::Graph &graph, std::uint8_t direction, const poplar::Tensor &src,
    const poplar::Tensor &epsilon, std::uint8_t dst_type_code,
    poplar::program::Sequence &seq) {
  switch (direction) {
  case 0:
    return std::make_unique<poplar::Tensor>(::popops::varianceToInvStdDev(
        graph, src, epsilon, seq, element_type(dst_type_code)));
  case 1:
    return std::make_unique<poplar::Tensor>(::popops::invStdDevToVariance(
        graph, src, epsilon, seq, element_type(dst_type_code)));
  default:
    throw std::invalid_argument("unknown variance conversion direction");
  }
}

std::unique_ptr<poplar::Tensor> convert_variance_default(
    poplar::Graph &graph, std::uint8_t direction, const poplar::Tensor &src,
    const poplar::Tensor &epsilon, poplar::program::Sequence &seq) {
  switch (direction) {
  case 0:
    return std::make_unique<poplar::Tensor>(
        ::popops::varianceToInvStdDev(graph, src, epsilon, seq, poplar::DebugContext{},
                                     poplar::OptionFlags{}));
  case 1:
    return std::make_unique<poplar::Tensor>(
        ::popops::invStdDevToVariance(graph, src, epsilon, seq, poplar::DebugContext{},
                                      poplar::OptionFlags{}));
  default:
    throw std::invalid_argument("unknown variance conversion direction");
  }
}

std::unique_ptr<poplar::Tensor> convert_variance_f32_with_type(
    poplar::Graph &graph, std::uint8_t direction, const poplar::Tensor &src,
    float epsilon, std::uint8_t dst_type_code, poplar::program::Sequence &seq) {
  switch (direction) {
  case 0:
    return std::make_unique<poplar::Tensor>(::popops::varianceToInvStdDev(
        graph, src, epsilon, seq, element_type(dst_type_code)));
  case 1:
    return std::make_unique<poplar::Tensor>(::popops::invStdDevToVariance(
        graph, src, epsilon, seq, element_type(dst_type_code)));
  default:
    throw std::invalid_argument("unknown variance conversion direction");
  }
}

std::unique_ptr<poplar::Tensor> convert_variance_scalar(
    poplar::Graph &graph, std::uint8_t direction, const poplar::Tensor &src,
    rust::Slice<const std::uint8_t> epsilon, std::uint8_t scalar_type_code,
    poplar::program::Sequence &seq) {
  return with_scalar(scalar_type_code, epsilon, [&](auto value) {
    switch (direction) {
    case 0:
      return std::make_unique<poplar::Tensor>(
          ::popops::varianceToInvStdDev(graph, src, value, seq));
    case 1:
      return std::make_unique<poplar::Tensor>(
          ::popops::invStdDevToVariance(graph, src, value, seq));
    default:
      throw std::invalid_argument("unknown variance conversion direction");
    }
  });
}

std::unique_ptr<poplar::Tensor> convert_variance_scalar_left(
    poplar::Graph &graph, std::uint8_t direction, rust::Slice<const std::uint8_t> src,
    std::uint8_t scalar_type_code, const poplar::Tensor &epsilon,
    poplar::program::Sequence &seq) {
  return with_scalar(scalar_type_code, src, [&](auto value) {
    switch (direction) {
    case 0:
      return std::make_unique<poplar::Tensor>(
          ::popops::varianceToInvStdDev(graph, value, epsilon, seq));
    case 1:
      return std::make_unique<poplar::Tensor>(
          ::popops::invStdDevToVariance(graph, value, epsilon, seq));
    default:
      throw std::invalid_argument("unknown variance conversion direction");
    }
  });
}

void convert_variance_in_place(poplar::Graph &graph, std::uint8_t direction,
                               const poplar::Tensor &src, const poplar::Tensor &epsilon,
                               poplar::program::Sequence &seq) {
  switch (direction) {
  case 0: ::popops::varianceToInvStdDevInPlace(graph, src, epsilon, seq); return;
  case 1: ::popops::invStdDevToVarianceInPlace(graph, src, epsilon, seq); return;
  default: throw std::invalid_argument("unknown variance conversion direction");
  }
}

void convert_variance_in_place_scalar(poplar::Graph &graph, std::uint8_t direction,
                                      const poplar::Tensor &src,
                                      rust::Slice<const std::uint8_t> epsilon,
                                      std::uint8_t scalar_type_code,
                                      poplar::program::Sequence &seq) {
  with_scalar(scalar_type_code, epsilon, [&](auto value) {
    switch (direction) {
    case 0: ::popops::varianceToInvStdDevInPlace(graph, src, value, seq); return;
    case 1: ::popops::invStdDevToVarianceInPlace(graph, src, value, seq); return;
    default: throw std::invalid_argument("unknown variance conversion direction");
    }
  });
}

void convert_variance_with_output(poplar::Graph &graph, std::uint8_t direction,
                                  const poplar::Tensor &src, const poplar::Tensor &epsilon,
                                  const poplar::Tensor &out,
                                  poplar::program::Sequence &seq) {
  switch (direction) {
  case 0: ::popops::varianceToInvStdDevWithOutput(graph, src, epsilon, out, seq); return;
  case 1: ::popops::invStdDevToVarianceWithOutput(graph, src, epsilon, out, seq); return;
  default: throw std::invalid_argument("unknown variance conversion direction");
  }
}

void convert_variance_with_output_scalar(poplar::Graph &graph, std::uint8_t direction,
                                         const poplar::Tensor &src,
                                         rust::Slice<const std::uint8_t> epsilon,
                                         std::uint8_t scalar_type_code,
                                         const poplar::Tensor &out,
                                         poplar::program::Sequence &seq) {
  with_scalar(scalar_type_code, epsilon, [&](auto value) {
    switch (direction) {
    case 0: ::popops::varianceToInvStdDevWithOutput(graph, src, value, out, seq); return;
    case 1: ::popops::invStdDevToVarianceWithOutput(graph, src, value, out, seq); return;
    default: throw std::invalid_argument("unknown variance conversion direction");
    }
  });
}

void convert_variance_with_output_scalar_left(
    poplar::Graph &graph, std::uint8_t direction, rust::Slice<const std::uint8_t> src,
    std::uint8_t scalar_type_code, const poplar::Tensor &epsilon,
    const poplar::Tensor &out, poplar::program::Sequence &seq) {
  with_scalar(scalar_type_code, src, [&](auto value) {
    switch (direction) {
    case 0: ::popops::varianceToInvStdDevWithOutput(graph, value, epsilon, out, seq); return;
    case 1: ::popops::invStdDevToVarianceWithOutput(graph, value, epsilon, out, seq); return;
    default: throw std::invalid_argument("unknown variance conversion direction");
    }
  });
}

rust::String output_generated_codelet(const poplar::Graph &graph,
                                      rust::Slice<const std::uint32_t> nodes,
                                      rust::Slice<const float> values,
                                      const TensorList &inputs) {
  const auto expr = build_root(nodes, values, inputs.items.size());
  std::ostringstream out;
  ::popops::outputGeneratedCodelet(graph.getTarget(), *expr, inputs.items, {}, out);
  return rust::String(out.str());
}

// createOutputForElementWiseOp (ElementWiseUtil.hpp).
std::unique_ptr<poplar::Tensor> create_output_for_elementwise_op(poplar::Graph &graph,
                                                                 const TensorList &inputs,
                                                                 std::uint8_t type_code,
                                                                 rust::Str debug_name) {
  const poplar::DebugContext debug(std::string(debug_name.data(), debug_name.size()));
  return std::make_unique<poplar::Tensor>(::popops::createOutputForElementWiseOp(
      graph, inputs.items, element_type(type_code), debug));
}

} // namespace popops
} // namespace poplar_shim
