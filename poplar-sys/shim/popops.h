#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "rust/cxx.h"
#include <popops/Cast.hpp>
#include <popops/ElementWise.hpp>
#include <popops/Expr.hpp>
#include <popops/ElementWiseUtil.hpp>
#include <popops/ExprOp.hpp>
#include <popops/ExprOpUtils.hpp>
#include <popops/Operation.hpp>
#include <popops/OperationDef.hpp>
#include <popops/OperationDefUtil.hpp>
#include <popops/Reduce.hpp>
#include <popops/DynamicSlice.hpp>
#include <popops/Fill.hpp>
#include <popops/ScaledAdd.hpp>
#include <popops/SortOrder.hpp>
#include <popops/TopK.hpp>
#include <popops/Zero.hpp>
#include <popops/codelets.hpp>
#include <poplar/Graph.hpp>
#include <poplar/Program.hpp>
#include <poplar/Tensor.hpp>

#include "graph.h"

namespace poplar_shim {
namespace popops {

void add_codelets(poplar::Graph &graph);
std::unique_ptr<poplar::Tensor> add(poplar::Graph &graph, const poplar::Tensor &a,
                                    const poplar::Tensor &b, poplar::program::Sequence &seq);
void add_in_place(poplar::Graph &graph, const poplar::Tensor &a,
                  const poplar::Tensor &b, poplar::program::Sequence &seq);
void add_with_output(poplar::Graph &graph, const poplar::Tensor &a,
                     const poplar::Tensor &b, const poplar::Tensor &out,
                     poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> add_scalar(poplar::Graph &graph, const poplar::Tensor &a,
                                           rust::Slice<const std::uint8_t> value,
                                           std::uint8_t code, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> add_scalar_l(poplar::Graph &graph,
                                             rust::Slice<const std::uint8_t> value,
                                             std::uint8_t code, const poplar::Tensor &b,
                                             poplar::program::Sequence &seq);
void add_scalar_in_place(poplar::Graph &graph, const poplar::Tensor &a,
                         rust::Slice<const std::uint8_t> value, std::uint8_t code,
                         poplar::program::Sequence &seq);
void add_scalar_with_output(poplar::Graph &graph, const poplar::Tensor &a,
                            rust::Slice<const std::uint8_t> value, std::uint8_t code,
                            const poplar::Tensor &out, poplar::program::Sequence &seq);
void add_scalar_l_with_output(poplar::Graph &graph, rust::Slice<const std::uint8_t> value,
                              std::uint8_t code, const poplar::Tensor &b,
                              const poplar::Tensor &out, poplar::program::Sequence &seq);
// dst_code: element type code (see element_type in graph.h).
std::unique_ptr<poplar::Tensor> cast(poplar::Graph &graph, const poplar::Tensor &src,
                                     std::uint8_t dst_code, poplar::program::Sequence &seq);
// op_code: 0 ADD, 1 MUL, 2 MIN, 3 MAX (mapped to popops::Operation in popops.cc).
std::unique_ptr<poplar::Tensor> reduce(poplar::Graph &graph, const poplar::Tensor &input,
                                       std::uint8_t out_code, rust::Slice<const std::size_t> dims,
                                       std::uint8_t op_code, poplar::program::Sequence &seq);
void scaled_add_to(poplar::Graph &graph, const poplar::Tensor &a, float scale_a,
                   const poplar::Tensor &b, float scale_b, poplar::program::Sequence &seq);

void zero(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq);
void fill_f32(poplar::Graph &graph, const poplar::Tensor &t, float value,
              poplar::program::Sequence &seq);
// order_code: 0 NONE, 1 ASCENDING, 2 DESCENDING (mapped in popops.cc).
std::unique_ptr<poplar::Tensor> top_k(poplar::Graph &graph, const poplar::Tensor &t, std::uint32_t k,
                                      bool largest, std::uint8_t order_code, bool stable,
                                      poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> create_top_k_input(poplar::Graph &graph, std::uint8_t type_code,
                                                   rust::Slice<const std::size_t> shape,
                                                   std::uint32_t k, bool largest,
                                                   std::uint8_t order_code, bool stable);
std::unique_ptr<poplar::Tensor> dynamic_slice(poplar::Graph &graph, const poplar::Tensor &t,
                                              const poplar::Tensor &offset,
                                              rust::Slice<const std::size_t> dims,
                                              rust::Slice<const std::size_t> sizes,
                                              poplar::program::Sequence &seq);
void dynamic_update(poplar::Graph &graph, const poplar::Tensor &t, const poplar::Tensor &s,
                    const poplar::Tensor &offset, rust::Slice<const std::size_t> dims,
                    rust::Slice<const std::size_t> sizes, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> create_sliceable_tensor(poplar::Graph &graph, std::uint8_t type_code,
                                                        rust::Slice<const std::size_t> shape,
                                                        rust::Slice<const std::size_t> dims,
                                                        rust::Slice<const std::size_t> sizes,
                                                        std::size_t min_grain_size);
void check_types(std::uint8_t element_type_code, rust::Slice<const std::uint8_t> value,
                 std::uint8_t value_type_code);
std::unique_ptr<poplar::Tensor> convert_variance(poplar::Graph &graph, std::uint8_t direction,
                                                 const poplar::Tensor &src,
                                                 const poplar::Tensor &epsilon,
                                                 std::uint8_t dst_type_code,
                                                 poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> convert_variance_default(
    poplar::Graph &graph, std::uint8_t direction, const poplar::Tensor &src,
    const poplar::Tensor &epsilon, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> convert_variance_f32_with_type(
    poplar::Graph &graph, std::uint8_t direction, const poplar::Tensor &src,
    float epsilon, std::uint8_t dst_type_code, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> convert_variance_scalar(
    poplar::Graph &graph, std::uint8_t direction, const poplar::Tensor &src,
    rust::Slice<const std::uint8_t> epsilon, std::uint8_t scalar_type_code,
    poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> convert_variance_scalar_left(
    poplar::Graph &graph, std::uint8_t direction, rust::Slice<const std::uint8_t> src,
    std::uint8_t scalar_type_code, const poplar::Tensor &epsilon,
    poplar::program::Sequence &seq);
void convert_variance_in_place(poplar::Graph &graph, std::uint8_t direction,
                               const poplar::Tensor &src, const poplar::Tensor &epsilon,
                               poplar::program::Sequence &seq);
void convert_variance_in_place_scalar(poplar::Graph &graph, std::uint8_t direction,
                                      const poplar::Tensor &src,
                                      rust::Slice<const std::uint8_t> epsilon,
                                      std::uint8_t scalar_type_code,
                                      poplar::program::Sequence &seq);
void convert_variance_with_output(poplar::Graph &graph, std::uint8_t direction,
                                  const poplar::Tensor &src, const poplar::Tensor &epsilon,
                                  const poplar::Tensor &out,
                                  poplar::program::Sequence &seq);
void convert_variance_with_output_scalar(poplar::Graph &graph, std::uint8_t direction,
                                         const poplar::Tensor &src,
                                         rust::Slice<const std::uint8_t> epsilon,
                                         std::uint8_t scalar_type_code,
                                         const poplar::Tensor &out,
                                         poplar::program::Sequence &seq);
void convert_variance_with_output_scalar_left(
    poplar::Graph &graph, std::uint8_t direction, rust::Slice<const std::uint8_t> src,
    std::uint8_t scalar_type_code, const poplar::Tensor &epsilon,
    const poplar::Tensor &out, poplar::program::Sequence &seq);
rust::String profile_value_expr_unary(std::uint32_t ordinal);
rust::String profile_value_expr_binary(std::uint32_t ordinal);
rust::String profile_value_expr_ternary(std::uint32_t ordinal);
rust::String output_generated_codelet(const poplar::Graph &graph,
                                      rust::Slice<const std::uint32_t> nodes,
                                      rust::Slice<const float> values,
                                      const TensorList &inputs);

// Element-wise direct functions (generated by gen_ew.sh from ew_ops.tsv). X(shim_name, popops_name).
#define POPOPS_EW_UNARY_LIST(X) \
  X(ew_abs, abs) \
  X(ew_neg, neg) \
  X(ew_exp, exp) \
  X(ew_log, log) \
  X(ew_sqrt, sqrt) \
  X(ew_sigmoid, sigmoid) \
  X(ew_tanh, tanh) \
  X(ew_asin, asin) \
  X(ew_cbrt, cbrt) \
  X(ew_ceil, ceil) \
  X(ew_cos, cos) \
  X(ew_erf, erf) \
  X(ew_exp2, exp2) \
  X(ew_expm1, expm1) \
  X(ew_floor, floor) \
  X(ew_gelu_erf, geluErf) \
  X(ew_inv, inv) \
  X(ew_log1p, log1p) \
  X(ew_logical_not, logicalNot) \
  X(ew_nearbyint, nearbyint) \
  X(ew_popcount, popcount) \
  X(ew_round, round) \
  X(ew_rsqrt, rsqrt) \
  X(ew_signum, signum) \
  X(ew_sin, sin) \
  X(ew_square, square) \
  X(ew_tan, tan) \
  X(ew_bitwise_not, bitwiseNot) \
  X(ew_count_leading_zeros, countLeadingZeros) \

#define POPOPS_EW_UNARY_VALUE_OUT_LIST(X) \
  X(ew_is_finite, isFinite) \

#define POPOPS_EW_BINARY_LIST(X) \
  X(ew_sub, sub) \
  X(ew_mul, mul) \
  X(ew_div, div) \
  X(ew_pow, pow) \
  X(ew_max, max) \
  X(ew_min, min) \
  X(ew_atan2, atan2) \
  X(ew_bitwise_and, bitwiseAnd) \
  X(ew_bitwise_or, bitwiseOr) \
  X(ew_bitwise_xnor, bitwiseXnor) \
  X(ew_bitwise_xor, bitwiseXor) \
  X(ew_eq, eq) \
  X(ew_gt, gt) \
  X(ew_gteq, gteq) \
  X(ew_logical_and, logicalAnd) \
  X(ew_logical_or, logicalOr) \
  X(ew_lt, lt) \
  X(ew_lteq, lteq) \
  X(ew_neq, neq) \
  X(ew_rem, rem) \
  X(ew_shift_left, shiftLeft) \
  X(ew_shift_right, shiftRight) \
  X(ew_shift_right_sign_extend, shiftRightSignExtend) \

#define POPOPS_DECLARE_EW_UNARY(NAME, CPP)                                                         \
  std::unique_ptr<poplar::Tensor> NAME(poplar::Graph &graph, const poplar::Tensor &a,              \
                                       poplar::program::Sequence &seq);                            \
  void NAME##_in_place(poplar::Graph &graph, const poplar::Tensor &a,                              \
                       poplar::program::Sequence &seq);                                           \
  void NAME##_with_output(poplar::Graph &graph, const poplar::Tensor &a,                          \
                          const poplar::Tensor &out, poplar::program::Sequence &seq);
#define POPOPS_DECLARE_EW_UNARY_VALUE_OUT(NAME, CPP)                                               \
  std::unique_ptr<poplar::Tensor> NAME(poplar::Graph &graph, const poplar::Tensor &a,              \
                                       poplar::program::Sequence &seq);                            \
  void NAME##_with_output(poplar::Graph &graph, const poplar::Tensor &a,                          \
                          const poplar::Tensor &out, poplar::program::Sequence &seq);
#define POPOPS_DECLARE_EW_BINARY(NAME, CPP)                                                        \
  std::unique_ptr<poplar::Tensor> NAME(poplar::Graph &graph, const poplar::Tensor &a,              \
                                       const poplar::Tensor &b, poplar::program::Sequence &seq);   \
  void NAME##_in_place(poplar::Graph &graph, const poplar::Tensor &a, const poplar::Tensor &b,    \
                       poplar::program::Sequence &seq);                                           \
  void NAME##_with_output(poplar::Graph &graph, const poplar::Tensor &a, const poplar::Tensor &b, \
                          const poplar::Tensor &out, poplar::program::Sequence &seq);
POPOPS_EW_UNARY_LIST(POPOPS_DECLARE_EW_UNARY)
POPOPS_EW_UNARY_VALUE_OUT_LIST(POPOPS_DECLARE_EW_UNARY_VALUE_OUT)
POPOPS_EW_BINARY_LIST(POPOPS_DECLARE_EW_BINARY)

// Scalar (constType) overloads of the binary element-wise families (generated by gen_scalar2.sh).
#define POPOPS_DECLARE_EW_SCALAR(NAME, CPP)                                                        \
  std::unique_ptr<poplar::Tensor> NAME##_scalar(poplar::Graph &graph, const poplar::Tensor &a,     \
                                                rust::Slice<const std::uint8_t> value,             \
                                                std::uint8_t code, poplar::program::Sequence &seq); \
  std::unique_ptr<poplar::Tensor> NAME##_scalar_l(poplar::Graph &graph,                            \
                                                  rust::Slice<const std::uint8_t> value,           \
                                                  std::uint8_t code, const poplar::Tensor &b,      \
                                                  poplar::program::Sequence &seq);                 \
  void NAME##_scalar_in_place(poplar::Graph &graph, const poplar::Tensor &a,                       \
                              rust::Slice<const std::uint8_t> value, std::uint8_t code,            \
                              poplar::program::Sequence &seq);                                     \
  void NAME##_scalar_with_output(poplar::Graph &graph, const poplar::Tensor &a,                    \
                                 rust::Slice<const std::uint8_t> value, std::uint8_t code,         \
                                 const poplar::Tensor &out, poplar::program::Sequence &seq);       \
  void NAME##_scalar_l_with_output(poplar::Graph &graph, rust::Slice<const std::uint8_t> value,    \
                                   std::uint8_t code, const poplar::Tensor &b,                     \
                                   const poplar::Tensor &out, poplar::program::Sequence &seq);
POPOPS_EW_BINARY_LIST(POPOPS_DECLARE_EW_SCALAR)
void fill_scalar(poplar::Graph &graph, const poplar::Tensor &t, rust::Slice<const std::uint8_t> value,
                 std::uint8_t code, poplar::program::Sequence &seq);

// Renders the flat expression through popops::expr::Expr::print (host-only; rebuilt in popops.cc).
rust::String expr_print(rust::Slice<const std::uint32_t> nodes, rust::Slice<const float> values,
                        bool pretty);
rust::String expr_stream_print(rust::Slice<const std::uint32_t> nodes,
                               rust::Slice<const float> values);
rust::String expr_name(rust::Slice<const std::uint32_t> nodes,
                       rust::Slice<const float> values, const TensorList &inputs);
rust::String expr_node_name(std::uint8_t node_kind,
                            rust::Slice<const std::uint32_t> nodes,
                            rust::Slice<const float> values, const TensorList &inputs);
rust::String expr_const_print_value(rust::Slice<const std::uint32_t> nodes,
                                    rust::Slice<const float> values);
double expr_const_data_as_double(rust::Slice<const std::uint32_t> nodes,
                                rust::Slice<const float> values);
std::uint64_t expr_const_data_unsigned(rust::Slice<const std::uint32_t> nodes,
                                       rust::Slice<const float> values);
rust::Vec<std::uint8_t> expr_const_data_bytes(rust::Slice<const std::uint32_t> nodes,
                                              rust::Slice<const float> values);
rust::String expr_const_type_name(rust::Slice<const std::uint32_t> nodes,
                                  rust::Slice<const float> values);
rust::String expr_const_type_traits(rust::Slice<const std::uint32_t> nodes,
                                    rust::Slice<const float> values);

// Rendering by declaration ordinal (ordinal tables in popops.cc).
rust::String expr_unary_op_name(std::uint32_t ordinal);
rust::String expr_binary_op_name(std::uint32_t ordinal);
rust::String expr_ternary_op_name(std::uint32_t ordinal);
rust::String operation_name(std::uint32_t ordinal);
rust::String operation_as_string(std::uint32_t ordinal);
rust::String operation_vertex_template(std::uint32_t ordinal);
std::unique_ptr<poplar::Tensor> create_output_for_elementwise_op(poplar::Graph &graph,
                                                                 const TensorList &inputs,
                                                                 std::uint8_t type_code,
                                                                 rust::Str debug_name);

// Flat expression entry points; node encoding is documented in popops.cc.
std::unique_ptr<poplar::Tensor> map_expr(poplar::Graph &graph, rust::Slice<const std::uint32_t> nodes,
                                         rust::Slice<const float> values, const TensorList &inputs,
                                         poplar::program::Sequence &seq);
void map_expr_in_place(poplar::Graph &graph, rust::Slice<const std::uint32_t> nodes,
                       rust::Slice<const float> values, const TensorList &inputs,
                       poplar::program::Sequence &seq);
void map_expr_with_output(poplar::Graph &graph, rust::Slice<const std::uint32_t> nodes,
                          rust::Slice<const float> values, const TensorList &inputs,
                          const poplar::Tensor &out, poplar::program::Sequence &seq);
std::unique_ptr<TensorList> map_expr_many(poplar::Graph &graph,
                                          rust::Slice<const std::uint32_t> nodes,
                                          rust::Slice<const float> values,
                                          rust::Slice<const std::uint32_t> roots,
                                          const TensorList &inputs,
                                          poplar::program::Sequence &seq);
void map_expr_many_in_place(poplar::Graph &graph, rust::Slice<const std::uint32_t> nodes,
                            rust::Slice<const float> values,
                            rust::Slice<const std::uint32_t> roots,
                            const TensorList &inputs, poplar::program::Sequence &seq);
void map_expr_many_with_output(poplar::Graph &graph,
                               rust::Slice<const std::uint32_t> nodes,
                               rust::Slice<const float> values,
                               rust::Slice<const std::uint32_t> roots,
                               const TensorList &inputs, const TensorList &outputs,
                               poplar::program::Sequence &seq);
std::size_t popops_tensor_list_len(const TensorList &list);
std::unique_ptr<poplar::Tensor> popops_tensor_list_get(const TensorList &list,
                                                       std::size_t index);
std::unique_ptr<poplar::Tensor> map_op(poplar::Graph &graph, std::uint8_t op_kind,
                                       std::uint32_t ordinal, const TensorList &inputs,
                                       poplar::program::Sequence &seq);
void map_op_in_place(poplar::Graph &graph, std::uint8_t op_kind, std::uint32_t ordinal,
                     const TensorList &inputs, poplar::program::Sequence &seq);
void map_op_with_output(poplar::Graph &graph, std::uint8_t op_kind, std::uint32_t ordinal,
                        const TensorList &inputs, const poplar::Tensor &out,
                        poplar::program::Sequence &seq);

} // namespace popops
} // namespace poplar_shim
