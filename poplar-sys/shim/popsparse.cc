#include "popsparse.h"

#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace poplar_shim {
namespace popsparse {

namespace {

// Element code table (same codes as `element_type` in graph.cc). Kept local so this shim does not
// depend on graph.cc internals.
poplar::Type popsparse_element_type(std::uint8_t code) {
  switch (code) {
  case 0:
    return poplar::BOOL;
  case 1:
    return poplar::SIGNED_CHAR;
  case 2:
    return poplar::SHORT;
  case 3:
    return poplar::INT;
  case 4:
    return poplar::LONGLONG;
  case 5:
    return poplar::UNSIGNED_CHAR;
  case 6:
    return poplar::UNSIGNED_SHORT;
  case 7:
    return poplar::UNSIGNED_INT;
  case 8:
    return poplar::UNSIGNED_LONGLONG;
  case 9:
    return poplar::HALF;
  case 10:
    return poplar::FLOAT;
  default:
    throw std::invalid_argument("unknown element type code");
  }
}

std::string to_std(rust::Str s) { return std::string(s.data(), s.size()); }

poplar::DebugContext debug_context(rust::Str name) {
  return poplar::DebugContext(to_std(name));
}

::popsparse::dynamic::PlanningCache *mutable_cache(const ::popsparse::dynamic::PlanningCache *c) {
  // Poplar takes a non-const cache pointer and only memoises plans in it.
  return const_cast<::popsparse::dynamic::PlanningCache *>(c);
}

::popsparse::static_::PlanningCache *
mutable_static_cache(const ::popsparse::static_::PlanningCache *c) {
  return const_cast<::popsparse::static_::PlanningCache *>(c);
}

::popsparse::dynamic::SparsityParams dynamic_sparsity(std::size_t block_rows,
                                                      std::size_t block_cols) {
  return ::popsparse::dynamic::SparsityParams(::popsparse::dynamic::SparsityType::Element,
                                              ::popsparse::dynamic::SparsityStructure::Unstructured,
                                              std::array<std::size_t, 2>{block_rows, block_cols});
}

std::array<int, 2> to_array2(rust::Slice<const std::int32_t> v) {
  if (v.size() != 2) {
    throw std::invalid_argument("expected 2 dimensions");
  }
  return {v[0], v[1]};
}

std::array<int, 3> to_array3(rust::Slice<const std::int32_t> v) {
  if (v.size() != 3) {
    throw std::invalid_argument("expected 3 dimensions");
  }
  return {v[0], v[1], v[2]};
}

std::vector<unsigned char> to_bytes(rust::Slice<const std::uint8_t> v) {
  return std::vector<unsigned char>(v.begin(), v.end());
}

::popsparse::experimental::SubBlockMask sub_block_mask(std::uint8_t code) {
  switch (code) {
  case 0:
    return ::popsparse::experimental::SubBlockMask::None;
  case 1:
    return ::popsparse::experimental::SubBlockMask::ZeroUpperTriangle;
  case 2:
    return ::popsparse::experimental::SubBlockMask::ZeroLowerTriangle;
  default:
    throw std::invalid_argument("unknown sub-block mask code");
  }
}

std::vector<std::size_t> to_sizes(rust::Slice<const std::size_t> v) {
  return std::vector<std::size_t>(v.begin(), v.end());
}

} // namespace

void add_codelets(poplar::Graph &graph) { ::popsparse::addCodelets(graph); }

std::unique_ptr<::popsparse::dynamic::PlanningCache> planning_cache_new() {
  return std::make_unique<::popsparse::dynamic::PlanningCache>();
}

std::unique_ptr<::popsparse::static_::PlanningCache> static_planning_cache_new() {
  return std::make_unique<::popsparse::static_::PlanningCache>();
}

// dynamic::FullyConnectedParams

std::unique_ptr<::popsparse::dynamic::FullyConnectedParams> fc_params_with_nz_ratio(
    std::size_t block_rows, std::size_t block_cols, double nz_ratio, std::size_t batch_size,
    std::size_t num_groups, std::size_t input_channels, std::size_t output_channels) {
  return std::make_unique<::popsparse::dynamic::FullyConnectedParams>(
      ::popsparse::dynamic::FullyConnectedParams::createWithNzRatio(
          dynamic_sparsity(block_rows, block_cols), nz_ratio, batch_size, num_groups,
          input_channels, output_channels));
}

std::unique_ptr<::popsparse::dynamic::FullyConnectedParams> fc_params_with_num_nonzero(
    std::size_t block_rows, std::size_t block_cols, std::size_t num_nonzero,
    std::size_t batch_size, std::size_t num_groups, std::size_t input_channels,
    std::size_t output_channels) {
  return std::make_unique<::popsparse::dynamic::FullyConnectedParams>(
      ::popsparse::dynamic::FullyConnectedParams::createWithNumNonZeroValues(
          dynamic_sparsity(block_rows, block_cols), num_nonzero, batch_size, num_groups,
          input_channels, output_channels));
}

std::size_t fc_params_batch_size(const ::popsparse::dynamic::FullyConnectedParams &p) {
  return p.getBatchSize();
}
std::size_t fc_params_num_groups(const ::popsparse::dynamic::FullyConnectedParams &p) {
  return p.getNumGroups();
}
std::size_t fc_params_input_channels(const ::popsparse::dynamic::FullyConnectedParams &p) {
  return p.getInputChannels();
}
std::size_t fc_params_output_channels(const ::popsparse::dynamic::FullyConnectedParams &p) {
  return p.getOutputChannels();
}
std::size_t
fc_params_input_channels_per_group(const ::popsparse::dynamic::FullyConnectedParams &p) {
  return p.getInputChannelsPerGroup();
}
std::size_t
fc_params_output_channels_per_group(const ::popsparse::dynamic::FullyConnectedParams &p) {
  return p.getOutputChannelsPerGroup();
}
double fc_params_nz_ratio(const ::popsparse::dynamic::FullyConnectedParams &p) {
  return p.getNzRatio();
}
std::size_t fc_params_num_nonzero_values(const ::popsparse::dynamic::FullyConnectedParams &p) {
  return p.getNumNonZeroValues();
}
bool fc_params_eq(const ::popsparse::dynamic::FullyConnectedParams &a,
                  const ::popsparse::dynamic::FullyConnectedParams &b) {
  return a == b;
}
bool fc_params_lt(const ::popsparse::dynamic::FullyConnectedParams &a,
                  const ::popsparse::dynamic::FullyConnectedParams &b) {
  return a < b;
}

// dynamic::MatMulParams

std::unique_ptr<::popsparse::dynamic::MatMulParams> mm_params_with_nz_ratio(
    std::size_t block_rows, std::size_t block_cols, double nz_ratio, std::size_t num_groups,
    std::size_t m, std::size_t k, std::size_t n) {
  return std::make_unique<::popsparse::dynamic::MatMulParams>(
      ::popsparse::dynamic::MatMulParams::createWithNzRatio(
          dynamic_sparsity(block_rows, block_cols), nz_ratio, num_groups, m, k, n));
}

std::unique_ptr<::popsparse::dynamic::MatMulParams> mm_params_with_num_nonzero(
    std::size_t block_rows, std::size_t block_cols, std::size_t num_nonzero,
    std::size_t num_groups, std::size_t m, std::size_t k, std::size_t n) {
  return std::make_unique<::popsparse::dynamic::MatMulParams>(
      ::popsparse::dynamic::MatMulParams::createWithNumNonZeroValues(
          dynamic_sparsity(block_rows, block_cols), num_nonzero, num_groups, m, k, n));
}

std::size_t mm_params_num_groups(const ::popsparse::dynamic::MatMulParams &p) {
  return p.getNumGroups();
}
std::size_t mm_params_m(const ::popsparse::dynamic::MatMulParams &p) { return p.getM(); }
std::size_t mm_params_k(const ::popsparse::dynamic::MatMulParams &p) { return p.getK(); }
std::size_t mm_params_n(const ::popsparse::dynamic::MatMulParams &p) { return p.getN(); }
double mm_params_nz_ratio(const ::popsparse::dynamic::MatMulParams &p) {
  return p.getNzRatio();
}
std::size_t mm_params_num_nonzero_values(const ::popsparse::dynamic::MatMulParams &p) {
  return p.getNumNonZeroValues();
}
bool mm_params_eq(const ::popsparse::dynamic::MatMulParams &a,
                  const ::popsparse::dynamic::MatMulParams &b) {
  return a == b;
}
bool mm_params_lt(const ::popsparse::dynamic::MatMulParams &a,
                  const ::popsparse::dynamic::MatMulParams &b) {
  return a < b;
}

// static_::MatMulParams

std::unique_ptr<::popsparse::static_::MatMulParams> static_mm_params_for_sparse_dense(
    std::size_t num_groups, std::size_t m, std::size_t k, std::size_t n) {
  return std::make_unique<::popsparse::static_::MatMulParams>(
      ::popsparse::static_::MatMulParams::createForSparseDense(num_groups, m, k, n));
}

std::unique_ptr<::popsparse::static_::MatMulParams> static_mm_params_for_dense_sparse(
    std::size_t num_groups, std::size_t n, std::size_t k, std::size_t m) {
  return std::make_unique<::popsparse::static_::MatMulParams>(
      ::popsparse::static_::MatMulParams::createForDenseSparse(num_groups, n, k, m));
}

std::size_t static_mm_params_num_groups(const ::popsparse::static_::MatMulParams &p) {
  return p.getNumGroups();
}
std::size_t static_mm_params_m(const ::popsparse::static_::MatMulParams &p) { return p.getM(); }
std::size_t static_mm_params_k(const ::popsparse::static_::MatMulParams &p) { return p.getK(); }
std::size_t static_mm_params_n(const ::popsparse::static_::MatMulParams &p) { return p.getN(); }
bool static_mm_params_is_transposed(const ::popsparse::static_::MatMulParams &p) {
  return p.isTransposed();
}
bool static_mm_params_eq(const ::popsparse::static_::MatMulParams &a,
                         const ::popsparse::static_::MatMulParams &b) {
  return a == b;
}
bool static_mm_params_lt(const ::popsparse::static_::MatMulParams &a,
                         const ::popsparse::static_::MatMulParams &b) {
  return a < b;
}

// SparseTensor

std::unique_ptr<::popsparse::dynamic::SparseTensor>
sparse_tensor_new(const poplar::Tensor &meta_info, const poplar::Tensor &nz_values) {
  return std::make_unique<::popsparse::dynamic::SparseTensor>(meta_info, nz_values);
}

std::unique_ptr<::popsparse::dynamic::SparseTensor>
sparse_tensor_copy(const ::popsparse::dynamic::SparseTensor &t) {
  return std::make_unique<::popsparse::dynamic::SparseTensor>(t);
}

std::unique_ptr<poplar::Tensor>
sparse_tensor_meta_info(const ::popsparse::dynamic::SparseTensor &t) {
  return std::make_unique<poplar::Tensor>(t.getMetaInfoTensor());
}

std::unique_ptr<poplar::Tensor>
sparse_tensor_nz_values(const ::popsparse::dynamic::SparseTensor &t) {
  return std::make_unique<poplar::Tensor>(t.getNzValuesTensor());
}

std::unique_ptr<::popsparse::static_::SparseTensor>
static_sparse_tensor_new(const poplar::Tensor &nz_values) {
  return std::make_unique<::popsparse::static_::SparseTensor>(nz_values);
}

std::unique_ptr<::popsparse::static_::SparseTensor>
static_sparse_tensor_copy(const ::popsparse::static_::SparseTensor &t) {
  return std::make_unique<::popsparse::static_::SparseTensor>(t);
}

std::unique_ptr<poplar::Tensor>
static_sparse_tensor_nz_values(const ::popsparse::static_::SparseTensor &t) {
  return std::make_unique<poplar::Tensor>(t.getNzValuesTensor());
}

// dynamic matmul

std::unique_ptr<::popsparse::dynamic::SparseTensor> create_sparse_dense_matmul_lhs(
    poplar::Graph &graph, std::uint8_t element_code,
    const ::popsparse::dynamic::MatMulParams &params, rust::Str debug_name,
    const poplar::OptionFlags &options, const ::popsparse::dynamic::PlanningCache *cache) {
  return std::make_unique<::popsparse::dynamic::SparseTensor>(
      ::popsparse::dynamic::createSparseDenseMatMulLHS(graph, popsparse_element_type(element_code),
                                                       params, debug_context(debug_name), options,
                                                       mutable_cache(cache)));
}

std::unique_ptr<poplar::Tensor> create_sparse_dense_matmul_rhs(
    poplar::Graph &graph, std::uint8_t element_code,
    const ::popsparse::dynamic::MatMulParams &params, rust::Str debug_name,
    const poplar::OptionFlags &options, const ::popsparse::dynamic::PlanningCache *cache) {
  return std::make_unique<poplar::Tensor>(
      ::popsparse::dynamic::createSparseDenseMatMulRHS(graph, popsparse_element_type(element_code),
                                                       params, debug_context(debug_name), options,
                                                       mutable_cache(cache)));
}

std::unique_ptr<poplar::Tensor> sparse_dense_matmul(
    poplar::Graph &graph, const ::popsparse::dynamic::SparseTensor &lhs,
    const poplar::Tensor &rhs, poplar::program::Sequence &prog, bool transpose_lhs,
    bool transpose_rhs, rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::dynamic::PlanningCache *cache) {
  return std::make_unique<poplar::Tensor>(::popsparse::dynamic::sparseDenseMatMul(
      graph, lhs, rhs, prog, transpose_lhs, transpose_rhs, debug_context(debug_name), options,
      mutable_cache(cache)));
}

// dynamic fully connected

std::unique_ptr<::popsparse::dynamic::SparseTensor> create_fc_weights(
    poplar::Graph &graph, std::uint8_t element_code,
    const ::popsparse::dynamic::FullyConnectedParams &params, rust::Str debug_name,
    const poplar::OptionFlags &options, const ::popsparse::dynamic::PlanningCache *cache) {
  return std::make_unique<::popsparse::dynamic::SparseTensor>(
      ::popsparse::dynamic::createFullyConnectedWeights(
          graph, popsparse_element_type(element_code), params, debug_context(debug_name), options,
          mutable_cache(cache)));
}

std::unique_ptr<poplar::Tensor> create_fc_input(
    poplar::Graph &graph, std::uint8_t element_code,
    const ::popsparse::dynamic::FullyConnectedParams &params, rust::Str debug_name,
    const poplar::OptionFlags &options, const ::popsparse::dynamic::PlanningCache *cache) {
  return std::make_unique<poplar::Tensor>(::popsparse::dynamic::createFullyConnectedInput(
      graph, popsparse_element_type(element_code), params, debug_context(debug_name), options,
      mutable_cache(cache)));
}

std::unique_ptr<poplar::Tensor> fc_fwd(
    poplar::Graph &graph, const ::popsparse::dynamic::SparseTensor &weights,
    const poplar::Tensor &activations, const ::popsparse::dynamic::FullyConnectedParams &params,
    poplar::program::Sequence &prog, rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::dynamic::PlanningCache *cache) {
  return std::make_unique<poplar::Tensor>(::popsparse::dynamic::fullyConnectedFwd(
      graph, weights, activations, params, prog, debug_context(debug_name), options,
      mutable_cache(cache)));
}

std::unique_ptr<poplar::Tensor> fc_grad_a(
    poplar::Graph &graph, const ::popsparse::dynamic::SparseTensor &weights,
    const poplar::Tensor &gradients, const ::popsparse::dynamic::FullyConnectedParams &params,
    poplar::program::Sequence &prog, rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::dynamic::PlanningCache *cache) {
  return std::make_unique<poplar::Tensor>(::popsparse::dynamic::fullyConnectedGradA(
      graph, weights, gradients, params, prog, debug_context(debug_name), options,
      mutable_cache(cache)));
}

std::unique_ptr<poplar::Tensor> fc_sparse_grad_w(
    poplar::Graph &graph, const poplar::Tensor &sparsity_meta_info, const poplar::Tensor &grad_a,
    const poplar::Tensor &activations, const ::popsparse::dynamic::FullyConnectedParams &params,
    poplar::program::Sequence &prog, rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::dynamic::PlanningCache *cache) {
  return std::make_unique<poplar::Tensor>(::popsparse::dynamic::fullyConnectedSparseGradW(
      graph, poplar::Tensor(sparsity_meta_info), grad_a, activations, params, prog,
      debug_context(debug_name), options, mutable_cache(cache)));
}

void fc_dense_grad_w_serial_splits(const poplar::Graph &graph, std::uint8_t element_code,
                                   const ::popsparse::dynamic::FullyConnectedParams &params,
                                   const poplar::OptionFlags &options,
                                   const ::popsparse::dynamic::PlanningCache *cache,
                                   rust::Slice<std::uint32_t> out) {
  if (out.size() != 3) {
    throw std::invalid_argument("serial splits output must have 3 elements");
  }
  const auto splits = ::popsparse::dynamic::fullyConnectedDenseGradWSerialSplits(
      graph, popsparse_element_type(element_code), params, options, mutable_cache(cache));
  out[0] = std::get<0>(splits);
  out[1] = std::get<1>(splits);
  out[2] = std::get<2>(splits);
}

// dynamic embedding

std::unique_ptr<poplar::Tensor> create_indices_tensor(
    poplar::Graph &graph, const ::popsparse::dynamic::FullyConnectedParams &params,
    std::size_t num_indices, rust::Str debug_name, const poplar::OptionFlags &options) {
  return std::make_unique<poplar::Tensor>(::popsparse::dynamic::createIndicesTensor(
      graph, params, num_indices, options, debug_context(debug_name)));
}

std::unique_ptr<poplar::Tensor> create_slice_tensor(
    poplar::Graph &graph, std::uint8_t element_code,
    const ::popsparse::dynamic::FullyConnectedParams &params, std::size_t num_indices,
    rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::dynamic::PlanningCache *cache) {
  return std::make_unique<poplar::Tensor>(::popsparse::dynamic::createSliceTensor(
      graph, popsparse_element_type(element_code), params, num_indices,
      debug_context(debug_name), options, mutable_cache(cache)));
}

std::unique_ptr<poplar::Tensor> embedding_slice(
    poplar::Graph &graph, const ::popsparse::dynamic::SparseTensor &table,
    const poplar::Tensor &indices, poplar::program::Sequence &prog,
    const ::popsparse::dynamic::FullyConnectedParams &params, rust::Str debug_name,
    const poplar::OptionFlags &options, const ::popsparse::dynamic::PlanningCache *cache) {
  return std::make_unique<poplar::Tensor>(::popsparse::dynamic::embeddingSlice(
      graph, table, indices, prog, params, debug_context(debug_name), options,
      mutable_cache(cache)));
}

void embedding_update_add(poplar::Graph &graph, const ::popsparse::dynamic::SparseTensor &table,
                          const poplar::Tensor &slices, const poplar::Tensor &indices,
                          const poplar::Tensor &scale, poplar::program::Sequence &prog,
                          const ::popsparse::dynamic::FullyConnectedParams &params,
                          rust::Str debug_name, const poplar::OptionFlags &options,
                          const ::popsparse::dynamic::PlanningCache *cache) {
  ::popsparse::dynamic::embeddingUpdateAdd(graph, table, slices, indices, scale, prog, params,
                                           debug_context(debug_name), options,
                                           mutable_cache(cache));
}

// static_ CSR-based matmul

std::unique_ptr<CsrMatrixF32> static_csr_f32_new(std::size_t num_rows, std::size_t num_columns,
                                                 rust::Slice<const float> nz_values,
                                                 rust::Slice<const std::size_t> column_indices,
                                                 rust::Slice<const std::size_t> row_indices,
                                                 std::size_t block_rows, std::size_t block_cols) {
  return std::make_unique<CsrMatrixF32>(CsrMatrixF32{::popsparse::CSRMatrix<float>(
      num_rows, num_columns, std::vector<float>(nz_values.begin(), nz_values.end()),
      to_sizes(column_indices), to_sizes(row_indices),
      std::array<std::size_t, 2>{block_rows, block_cols})});
}

std::unique_ptr<::popsparse::static_::SparseTensor> static_create_sparse_dense_matmul_lhs(
    poplar::Graph &graph, std::uint8_t element_code,
    const ::popsparse::static_::MatMulParams &params, const CsrMatrixF32 &csr,
    rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::static_::PlanningCache *cache) {
  return std::make_unique<::popsparse::static_::SparseTensor>(
      ::popsparse::static_::createSparseDenseMatMulLHS<float>(
          graph, popsparse_element_type(element_code), params, csr.value,
          debug_context(debug_name), options, mutable_static_cache(cache)));
}

std::unique_ptr<poplar::Tensor> static_create_sparse_dense_matmul_rhs(
    poplar::Graph &graph, std::uint8_t element_code,
    const ::popsparse::static_::MatMulParams &params, const CsrMatrixF32 &csr,
    rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::static_::PlanningCache *cache) {
  return std::make_unique<poplar::Tensor>(
      ::popsparse::static_::createSparseDenseMatMulRHS<float>(
          graph, popsparse_element_type(element_code), params, csr.value,
          debug_context(debug_name), poplar::OptionFlags(options), mutable_static_cache(cache)));
}

std::unique_ptr<::popsparse::static_::SparseTensor> static_create_dense_sparse_matmul_rhs(
    poplar::Graph &graph, std::uint8_t element_code,
    const ::popsparse::static_::MatMulParams &params, const CsrMatrixF32 &csr,
    rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::static_::PlanningCache *cache) {
  return std::make_unique<::popsparse::static_::SparseTensor>(
      ::popsparse::static_::createDenseSparseMatMulRHS<float>(
          graph, popsparse_element_type(element_code), params, csr.value,
          debug_context(debug_name), options, mutable_static_cache(cache)));
}

std::unique_ptr<poplar::Tensor> static_create_dense_sparse_matmul_lhs(
    poplar::Graph &graph, std::uint8_t element_code,
    const ::popsparse::static_::MatMulParams &params, const CsrMatrixF32 &csr,
    rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::static_::PlanningCache *cache) {
  return std::make_unique<poplar::Tensor>(
      ::popsparse::static_::createDenseSparseMatMulLHS<float>(
          graph, popsparse_element_type(element_code), params, csr.value,
          debug_context(debug_name), poplar::OptionFlags(options), mutable_static_cache(cache)));
}

std::unique_ptr<poplar::Tensor> static_sparse_dense_matmul(
    poplar::Graph &graph, const ::popsparse::static_::SparseTensor &lhs,
    const poplar::Tensor &rhs, poplar::program::Sequence &prog, bool transpose_lhs,
    bool transpose_rhs, rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::static_::PlanningCache *cache) {
  return std::make_unique<poplar::Tensor>(::popsparse::static_::sparseDenseMatMul(
      graph, lhs, rhs, prog, transpose_lhs, transpose_rhs, debug_context(debug_name), options,
      mutable_static_cache(cache)));
}

std::unique_ptr<poplar::Tensor> static_dense_sparse_matmul(
    poplar::Graph &graph, const poplar::Tensor &lhs,
    const ::popsparse::static_::SparseTensor &rhs, poplar::program::Sequence &prog,
    bool transpose_lhs, bool transpose_rhs, rust::Str debug_name,
    const poplar::OptionFlags &options, const ::popsparse::static_::PlanningCache *cache) {
  return std::make_unique<poplar::Tensor>(::popsparse::static_::denseSparseMatMul(
      graph, lhs, rhs, prog, transpose_lhs, transpose_rhs, debug_context(debug_name), options,
      mutable_static_cache(cache)));
}

// experimental block-sparse

std::unique_ptr<::popsparse::experimental::BSMatMulParams> bs_matmul_params_rhs_sparse(
    rust::Slice<const std::int32_t> dim, rust::Slice<const std::int32_t> block_size,
    rust::Slice<const std::uint8_t> rhs_sparsity, bool rhs_need_transpose,
    std::uint8_t in_code, std::uint8_t out_code, std::uint8_t partial_code,
    std::uint32_t num_groups) {
  return std::make_unique<::popsparse::experimental::BSMatMulParams>(
      to_array3(dim), to_array3(block_size), to_bytes(rhs_sparsity), rhs_need_transpose,
      popsparse_element_type(in_code), popsparse_element_type(out_code),
      popsparse_element_type(partial_code), num_groups);
}

std::unique_ptr<::popsparse::experimental::BSMatMulParams> bs_matmul_params_res_sparse(
    rust::Slice<const std::int32_t> dim, rust::Slice<const std::int32_t> block_size,
    rust::Slice<const std::uint8_t> res_sparsity, std::uint8_t in_code, std::uint8_t out_code,
    std::uint8_t partial_code, std::uint8_t mask_code, std::uint32_t num_groups) {
  return std::make_unique<::popsparse::experimental::BSMatMulParams>(
      to_array3(dim), to_array3(block_size), to_bytes(res_sparsity),
      popsparse_element_type(in_code), popsparse_element_type(out_code),
      popsparse_element_type(partial_code), sub_block_mask(mask_code), num_groups);
}

std::unique_ptr<poplar::Tensor> bs_matmul_input_lhs(
    poplar::Graph &graph, const ::popsparse::experimental::BSMatMulParams &params,
    rust::Str debug_name, const poplar::OptionFlags &options) {
  return std::make_unique<poplar::Tensor>(::popsparse::experimental::createBSMatMulInputLHS(
      graph, params, debug_context(debug_name), options));
}

std::unique_ptr<poplar::Tensor> bs_matmul_input_rhs(
    poplar::Graph &graph, const ::popsparse::experimental::BSMatMulParams &params,
    rust::Str debug_name, const poplar::OptionFlags &options) {
  return std::make_unique<poplar::Tensor>(::popsparse::experimental::createBSMatMulInputRHS(
      graph, params, debug_context(debug_name), options));
}

std::unique_ptr<poplar::Tensor> bs_matmul(
    poplar::Graph &graph, const ::popsparse::experimental::BSMatMulParams &params,
    poplar::program::Sequence &prog, const poplar::Tensor &lhs, const poplar::Tensor &rhs,
    const poplar::OptionFlags &options, rust::Str debug_name) {
  return std::make_unique<poplar::Tensor>(::popsparse::experimental::bsMatMul(
      graph, params, prog, lhs, rhs, options, debug_context(debug_name)));
}

std::unique_ptr<poplar::Tensor> bs_softmax(
    poplar::Graph &graph, const poplar::Tensor &sparse, rust::Slice<const std::int32_t> dim,
    rust::Slice<const std::int32_t> block_size, rust::Slice<const std::uint8_t> sparsity,
    std::uint8_t sub_block_mask_code, std::uint32_t num_groups, poplar::program::Sequence &prog,
    rust::Str debug_name) {
  return std::make_unique<poplar::Tensor>(::popsparse::experimental::bsSoftmax(
      graph, poplar::Tensor(sparse), to_array2(dim), to_array2(block_size),
      to_bytes(sparsity), sub_block_mask(sub_block_mask_code), num_groups, prog,
      debug_context(debug_name)));
}

void bs_softmax_in_place(poplar::Graph &graph, const poplar::Tensor &sparse,
                         rust::Slice<const std::int32_t> dim,
                         rust::Slice<const std::int32_t> block_size,
                         rust::Slice<const std::uint8_t> sparsity, std::uint8_t sub_block_mask_code,
                         std::uint32_t num_groups, poplar::program::Sequence &prog,
                         rust::Str debug_name) {
  ::popsparse::experimental::bsSoftmaxInPlace(
      graph, poplar::Tensor(sparse), to_array2(dim), to_array2(block_size), to_bytes(sparsity),
      sub_block_mask(sub_block_mask_code), num_groups, prog, debug_context(debug_name));
}

std::unique_ptr<poplar::Tensor> bs_softmax_grad(
    poplar::Graph &graph, const poplar::Tensor &sparse_out, const poplar::Tensor &sparse_out_grad,
    rust::Slice<const std::int32_t> dim, rust::Slice<const std::int32_t> block_size,
    rust::Slice<const std::uint8_t> sparsity, poplar::program::Sequence &prog,
    rust::Str debug_name) {
  return std::make_unique<poplar::Tensor>(::popsparse::experimental::bsSoftmaxGrad(
      graph, poplar::Tensor(sparse_out), poplar::Tensor(sparse_out_grad), to_array2(dim),
      to_array2(block_size), to_bytes(sparsity), prog, debug_context(debug_name)));
}


// ---- Round 2 ----

namespace {

template <typename T> rust::Vec<T> to_rust_vec(const std::vector<T> &v) {
  rust::Vec<T> out;
  out.reserve(v.size());
  for (const T &value : v) {
    out.push_back(value);
  }
  return out;
}

template <typename T> rust::String stream_text(const T &value) {
  std::ostringstream os;
  os << value;
  return rust::String(os.str());
}

::popsparse::dynamic::SparsityType sparsity_type_from_code(std::uint8_t code) {
  switch (code) {
  case 0:
    return ::popsparse::dynamic::SparsityType::Element;
  case 1:
    return ::popsparse::dynamic::SparsityType::Block;
  default:
    throw std::invalid_argument("unknown sparsity type code");
  }
}

::popsparse::dynamic::SparsityStructure sparsity_structure_from_code(std::uint8_t code) {
  if (code != 0) {
    throw std::invalid_argument("unknown sparsity structure code");
  }
  return ::popsparse::dynamic::SparsityStructure::Unstructured;
}

} // namespace

std::unique_ptr<::popsparse::dynamic::PlanningCache>
planning_cache_from_poplin(const ::poplin::PlanningCache *cache) {
  // Poplar's constructor takes a non-const pointer. The poplin cache must outlive the popsparse cache;
  // the Rust side enforces this with a lifetime parameter.
  return std::make_unique<::popsparse::dynamic::PlanningCache>(
      const_cast<::poplin::PlanningCache *>(cache));
}

bool sparsity_params_eq(std::size_t a_block_rows, std::size_t a_block_cols,
                        std::size_t b_block_rows, std::size_t b_block_cols) {
  return dynamic_sparsity(a_block_rows, a_block_cols) ==
         dynamic_sparsity(b_block_rows, b_block_cols);
}

bool sparsity_params_lt(std::size_t a_block_rows, std::size_t a_block_cols,
                        std::size_t b_block_rows, std::size_t b_block_cols) {
  return dynamic_sparsity(a_block_rows, a_block_cols) <
         dynamic_sparsity(b_block_rows, b_block_cols);
}

rust::String sparsity_params_to_string(std::size_t block_rows, std::size_t block_cols) {
  return stream_text(dynamic_sparsity(block_rows, block_cols));
}

rust::String sparsity_type_to_string(std::uint8_t code) {
  return stream_text(sparsity_type_from_code(code));
}

rust::String sparsity_structure_to_string(std::uint8_t code) {
  return stream_text(sparsity_structure_from_code(code));
}

rust::String fc_params_to_string(const ::popsparse::dynamic::FullyConnectedParams &p) {
  return stream_text(p);
}

rust::String mm_params_to_string(const ::popsparse::dynamic::MatMulParams &p) {
  return stream_text(p);
}

rust::String static_mm_params_to_string(const ::popsparse::static_::MatMulParams &p) {
  return stream_text(p);
}

std::unique_ptr<CooMatrixF32> coo_f32_new(std::size_t num_rows, std::size_t num_columns,
                                          rust::Slice<const float> nz_values,
                                          rust::Slice<const std::size_t> column_indices,
                                          rust::Slice<const std::size_t> row_indices,
                                          std::size_t block_rows, std::size_t block_cols) {
  return std::make_unique<CooMatrixF32>(CooMatrixF32{::popsparse::COOMatrix<float>(
      num_rows, num_columns, std::vector<float>(nz_values.begin(), nz_values.end()),
      to_sizes(column_indices), to_sizes(row_indices),
      std::array<std::size_t, 2>{block_rows, block_cols})});
}

std::unique_ptr<CscMatrixF32> csc_f32_new(std::size_t num_rows, std::size_t num_columns,
                                          rust::Slice<const float> nz_values,
                                          rust::Slice<const std::size_t> column_indices,
                                          rust::Slice<const std::size_t> row_indices,
                                          std::size_t block_rows, std::size_t block_cols) {
  return std::make_unique<CscMatrixF32>(CscMatrixF32{::popsparse::CSCMatrix<float>(
      num_rows, num_columns, std::vector<float>(nz_values.begin(), nz_values.end()),
      to_sizes(column_indices), to_sizes(row_indices),
      std::array<std::size_t, 2>{block_rows, block_cols})});
}

std::size_t csr_f32_num_rows(const CsrMatrixF32 &m) { return m.value.numRows; }
std::size_t csr_f32_num_columns(const CsrMatrixF32 &m) { return m.value.numColumns; }
std::size_t csr_f32_block_rows(const CsrMatrixF32 &m) { return m.value.getNumRowsInBlock(); }
std::size_t csr_f32_block_cols(const CsrMatrixF32 &m) { return m.value.getNumColumnsInBlock(); }
rust::Vec<float> csr_f32_nz_values(const CsrMatrixF32 &m) { return to_rust_vec(m.value.nzValues); }
rust::Vec<std::size_t> csr_f32_column_indices(const CsrMatrixF32 &m) {
  return to_rust_vec(m.value.columnIndices);
}
rust::Vec<std::size_t> csr_f32_row_indices(const CsrMatrixF32 &m) {
  return to_rust_vec(m.value.rowIndices);
}

std::size_t csc_f32_num_rows(const CscMatrixF32 &m) { return m.value.numRows; }
std::size_t csc_f32_num_columns(const CscMatrixF32 &m) { return m.value.numColumns; }
std::size_t csc_f32_block_rows(const CscMatrixF32 &m) { return m.value.getNumRowsInBlock(); }
std::size_t csc_f32_block_cols(const CscMatrixF32 &m) { return m.value.getNumColumnsInBlock(); }
rust::Vec<float> csc_f32_nz_values(const CscMatrixF32 &m) { return to_rust_vec(m.value.nzValues); }
rust::Vec<std::size_t> csc_f32_column_indices(const CscMatrixF32 &m) {
  return to_rust_vec(m.value.columnIndices);
}
rust::Vec<std::size_t> csc_f32_row_indices(const CscMatrixF32 &m) {
  return to_rust_vec(m.value.rowIndices);
}

std::size_t coo_f32_num_rows(const CooMatrixF32 &m) { return m.value.numRows; }
std::size_t coo_f32_num_columns(const CooMatrixF32 &m) { return m.value.numColumns; }
std::size_t coo_f32_block_rows(const CooMatrixF32 &m) { return m.value.getNumRowsInBlock(); }
std::size_t coo_f32_block_cols(const CooMatrixF32 &m) { return m.value.getNumColumnsInBlock(); }
rust::Vec<float> coo_f32_nz_values(const CooMatrixF32 &m) { return to_rust_vec(m.value.nzValues); }
rust::Vec<std::size_t> coo_f32_column_indices(const CooMatrixF32 &m) {
  return to_rust_vec(m.value.columnIndices);
}
rust::Vec<std::size_t> coo_f32_row_indices(const CooMatrixF32 &m) {
  return to_rust_vec(m.value.rowIndices);
}

std::unique_ptr<DynamicSparsityDataF32>
dynamic_sparsity_data_f32_new(rust::Slice<const std::size_t> meta_info,
                              rust::Slice<const float> nz_values) {
  return std::make_unique<DynamicSparsityDataF32>(DynamicSparsityDataF32{
      ::popsparse::dynamic::SparsityDataImpl<float>{
          to_sizes(meta_info), std::vector<float>(nz_values.begin(), nz_values.end())}});
}

rust::Vec<std::size_t> dynamic_sparsity_data_f32_meta_info(const DynamicSparsityDataF32 &d) {
  return to_rust_vec(d.value.metaInfo);
}

rust::Vec<float> dynamic_sparsity_data_f32_nz_values(const DynamicSparsityDataF32 &d) {
  return to_rust_vec(d.value.nzValues);
}

std::unique_ptr<StaticSparsityDataF32>
static_sparsity_data_f32_new(rust::Slice<const float> nz_values) {
  return std::make_unique<StaticSparsityDataF32>(StaticSparsityDataF32{
      ::popsparse::static_::SparsityDataImpl<float>(
          std::vector<float>(nz_values.begin(), nz_values.end()))});
}

rust::Vec<float> static_sparsity_data_f32_nz_values(const StaticSparsityDataF32 &d) {
  return to_rust_vec(d.value.nzValues);
}

std::unique_ptr<DynamicPartitionerF32> dynamic_partitioner_fc_f32_new(
    const poplar::Device &device, std::uint8_t element_code,
    const ::popsparse::dynamic::FullyConnectedParams &params, const poplar::OptionFlags &options,
    const ::popsparse::dynamic::PlanningCache *cache, rust::Str name) {
  return std::make_unique<DynamicPartitionerF32>(DynamicPartitionerF32{
      std::make_unique<::popsparse::dynamic::Partitioner<float>>(
          params, popsparse_element_type(element_code), device.getTarget(), options,
          mutable_cache(cache), to_std(name))});
}

std::unique_ptr<DynamicPartitionerF32> dynamic_partitioner_mm_f32_new(
    const poplar::Device &device, std::uint8_t element_code,
    const ::popsparse::dynamic::MatMulParams &params, const poplar::OptionFlags &options,
    const ::popsparse::dynamic::PlanningCache *cache, rust::Str name) {
  return std::make_unique<DynamicPartitionerF32>(DynamicPartitionerF32{
      std::make_unique<::popsparse::dynamic::Partitioner<float>>(
          params, popsparse_element_type(element_code), device.getTarget(), options,
          mutable_cache(cache), to_std(name))});
}

std::unique_ptr<StaticPartitionerF32> static_partitioner_mm_f32_new(
    const poplar::Device &device, std::uint8_t element_code,
    const ::popsparse::static_::MatMulParams &params, const poplar::OptionFlags &options,
    const ::popsparse::static_::PlanningCache *cache, rust::Str name) {
  return std::make_unique<StaticPartitionerF32>(StaticPartitionerF32{
      std::make_unique<::popsparse::static_::Partitioner<float>>(
          params, popsparse_element_type(element_code), device.getTarget(), options,
          mutable_static_cache(cache), to_std(name))});
}

std::unique_ptr<DynamicSparsityDataF32>
dynamic_partitioner_csc_data(const DynamicPartitionerF32 &p, const CscMatrixF32 &m) {
  return std::make_unique<DynamicSparsityDataF32>(
      DynamicSparsityDataF32{p.value->createSparsityDataImpl(m.value)});
}

std::unique_ptr<DynamicSparsityDataF32>
dynamic_partitioner_csr_data(const DynamicPartitionerF32 &p, const CsrMatrixF32 &m) {
  return std::make_unique<DynamicSparsityDataF32>(
      DynamicSparsityDataF32{p.value->createSparsityDataImpl(m.value)});
}

std::unique_ptr<DynamicSparsityDataF32>
dynamic_partitioner_coo_data(const DynamicPartitionerF32 &p, const CooMatrixF32 &m) {
  return std::make_unique<DynamicSparsityDataF32>(
      DynamicSparsityDataF32{p.value->createSparsityDataImpl(m.value)});
}

std::unique_ptr<CooMatrixF32> dynamic_partitioner_to_coo(const DynamicPartitionerF32 &p,
                                                         const DynamicSparsityDataF32 &d) {
  return std::make_unique<CooMatrixF32>(
      CooMatrixF32{p.value->sparsityDataImplToCOOMatrix(d.value)});
}

std::unique_ptr<CsrMatrixF32> dynamic_partitioner_to_csr(const DynamicPartitionerF32 &p,
                                                         const DynamicSparsityDataF32 &d) {
  return std::make_unique<CsrMatrixF32>(
      CsrMatrixF32{p.value->sparsityDataImplToCSRMatrix(d.value)});
}

std::unique_ptr<CscMatrixF32> dynamic_partitioner_to_csc(const DynamicPartitionerF32 &p,
                                                         const DynamicSparsityDataF32 &d) {
  return std::make_unique<CscMatrixF32>(
      CscMatrixF32{p.value->sparsityDataImplToCSCMatrix(d.value)});
}

std::unique_ptr<StaticSparsityDataF32>
static_partitioner_csc_data(const StaticPartitionerF32 &p, const CscMatrixF32 &m) {
  return std::make_unique<StaticSparsityDataF32>(
      StaticSparsityDataF32{p.value->createSparsityDataImpl(m.value)});
}

std::unique_ptr<StaticSparsityDataF32>
static_partitioner_csr_data(const StaticPartitionerF32 &p, const CsrMatrixF32 &m) {
  return std::make_unique<StaticSparsityDataF32>(
      StaticSparsityDataF32{p.value->createSparsityDataImpl(m.value)});
}

std::unique_ptr<StaticSparsityDataF32>
static_partitioner_coo_data(const StaticPartitionerF32 &p, const CooMatrixF32 &m) {
  return std::make_unique<StaticSparsityDataF32>(
      StaticSparsityDataF32{p.value->createSparsityDataImpl(m.value)});
}

std::unique_ptr<CooMatrixF32> static_partitioner_to_coo(const StaticPartitionerF32 &p,
                                                        const StaticSparsityDataF32 &d) {
  return std::make_unique<CooMatrixF32>(
      CooMatrixF32{p.value->sparsityDataImplToCOOMatrix(d.value)});
}

std::unique_ptr<CsrMatrixF32> static_partitioner_to_csr(const StaticPartitionerF32 &p,
                                                        const StaticSparsityDataF32 &d) {
  return std::make_unique<CsrMatrixF32>(
      CsrMatrixF32{p.value->sparsityDataImplToCSRMatrix(d.value)});
}

std::unique_ptr<CscMatrixF32> static_partitioner_to_csc(const StaticPartitionerF32 &p,
                                                        const StaticSparsityDataF32 &d) {
  return std::make_unique<CscMatrixF32>(
      CscMatrixF32{p.value->sparsityDataImplToCSCMatrix(d.value)});
}

std::unique_ptr<::popsparse::dynamic::SparseTensor>
sparse_tensor_new_with_meta(const poplar::Tensor &meta_info, const poplar::Tensor &nz_values,
                            const ::poputil::TensorMetaData &op_meta_data) {
  return std::make_unique<::popsparse::dynamic::SparseTensor>(meta_info, nz_values,
                                                              op_meta_data);
}

std::unique_ptr<::poputil::TensorMetaData>
sparse_tensor_op_meta_data(const ::popsparse::dynamic::SparseTensor &t) {
  return std::make_unique<::poputil::TensorMetaData>(t.getOpMetaData());
}

std::unique_ptr<::popsparse::static_::SparseTensor>
static_sparse_tensor_new_with_meta(const poplar::Tensor &nz_values,
                                   const ::poputil::TensorMetaData &op_meta_data) {
  return std::make_unique<::popsparse::static_::SparseTensor>(nz_values, op_meta_data);
}

std::unique_ptr<::poputil::TensorMetaData>
static_sparse_tensor_op_meta_data(const ::popsparse::static_::SparseTensor &t) {
  return std::make_unique<::poputil::TensorMetaData>(t.getOpMetaData());
}

std::unique_ptr<DynamicPartitionerF32> dynamic_partitioner_fc_target_f32_new(
    const poplar::Target &target, std::uint8_t element_code,
    const ::popsparse::dynamic::FullyConnectedParams &params, const poplar::OptionFlags &options,
    const ::popsparse::dynamic::PlanningCache *cache, rust::Str name) {
  return std::make_unique<DynamicPartitionerF32>(DynamicPartitionerF32{
      std::make_unique<::popsparse::dynamic::Partitioner<float>>(
          params, popsparse_element_type(element_code), target, options, mutable_cache(cache),
          to_std(name))});
}

std::unique_ptr<DynamicPartitionerF32> dynamic_partitioner_mm_target_f32_new(
    const poplar::Target &target, std::uint8_t element_code,
    const ::popsparse::dynamic::MatMulParams &params, const poplar::OptionFlags &options,
    const ::popsparse::dynamic::PlanningCache *cache, rust::Str name) {
  return std::make_unique<DynamicPartitionerF32>(DynamicPartitionerF32{
      std::make_unique<::popsparse::dynamic::Partitioner<float>>(
          params, popsparse_element_type(element_code), target, options, mutable_cache(cache),
          to_std(name))});
}

std::unique_ptr<StaticPartitionerF32> static_partitioner_mm_target_f32_new(
    const poplar::Target &target, std::uint8_t element_code,
    const ::popsparse::static_::MatMulParams &params, const poplar::OptionFlags &options,
    const ::popsparse::static_::PlanningCache *cache, rust::Str name) {
  return std::make_unique<StaticPartitionerF32>(StaticPartitionerF32{
      std::make_unique<::popsparse::static_::Partitioner<float>>(
          params, popsparse_element_type(element_code), target, options,
          mutable_static_cache(cache), to_std(name))});
}

} // namespace popsparse
} // namespace poplar_shim
