#pragma once

// popsparse shim. Every function mirrors one public popsparse declaration
// in /opt/poplar/include/popsparse (incl. experimental/). Exceptions are encoded by error.h.
// Element types cross the boundary as `element_code` (see popsparse.cc), never as templates.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "rust/cxx.h"
#include <poplar/Device.hpp>
#include <poputil/TensorMetaData.hpp>
#include <poplar/Graph.hpp>
#include <poplar/OptionFlags.hpp>
#include <poplar/Program.hpp>
#include <poplar/Tensor.hpp>
#include <popsparse/Embedding.hpp>
#include <popsparse/FullyConnected.hpp>
#include <popsparse/FullyConnectedParams.hpp>
#include <popsparse/MatMul.hpp>
#include <popsparse/MatMulParams.hpp>
#include <popsparse/PlanningCache.hpp>
#include <popsparse/SparsePartitioner.hpp>
#include <popsparse/SparseStorageFormats.hpp>
#include <popsparse/SparseTensor.hpp>
#include <popsparse/SparsityParams.hpp>
#include <popsparse/codelets.hpp>
#include <popsparse/experimental/BlockSparse.hpp>
#include <popsparse/experimental/BlockSparseMatMul.hpp>

namespace poplar_shim {
namespace popsparse {

// Host CSR matrix with f32 values, assembled from Rust slices. libpopsparse.so exports the
// CSRMatrix<T> based entry points only for float and double; f64 is excluded on the Rust side.
struct CsrMatrixF32 {
  ::popsparse::CSRMatrix<float> value;
};

void add_codelets(poplar::Graph &graph);

std::unique_ptr<::popsparse::dynamic::PlanningCache> planning_cache_new();
std::unique_ptr<::popsparse::static_::PlanningCache> static_planning_cache_new();

// dynamic::FullyConnectedParams. SparsityParams is Unstructured with the given block dimensions.
std::unique_ptr<::popsparse::dynamic::FullyConnectedParams> fc_params_with_nz_ratio(
    std::size_t block_rows, std::size_t block_cols, double nz_ratio, std::size_t batch_size,
    std::size_t num_groups, std::size_t input_channels, std::size_t output_channels);
std::unique_ptr<::popsparse::dynamic::FullyConnectedParams> fc_params_with_num_nonzero(
    std::size_t block_rows, std::size_t block_cols, std::size_t num_nonzero,
    std::size_t batch_size, std::size_t num_groups, std::size_t input_channels,
    std::size_t output_channels);
std::size_t fc_params_batch_size(const ::popsparse::dynamic::FullyConnectedParams &p);
std::size_t fc_params_num_groups(const ::popsparse::dynamic::FullyConnectedParams &p);
std::size_t fc_params_input_channels(const ::popsparse::dynamic::FullyConnectedParams &p);
std::size_t fc_params_output_channels(const ::popsparse::dynamic::FullyConnectedParams &p);
std::size_t
fc_params_input_channels_per_group(const ::popsparse::dynamic::FullyConnectedParams &p);
std::size_t
fc_params_output_channels_per_group(const ::popsparse::dynamic::FullyConnectedParams &p);
double fc_params_nz_ratio(const ::popsparse::dynamic::FullyConnectedParams &p);
std::size_t fc_params_num_nonzero_values(const ::popsparse::dynamic::FullyConnectedParams &p);
bool fc_params_eq(const ::popsparse::dynamic::FullyConnectedParams &a,
                  const ::popsparse::dynamic::FullyConnectedParams &b);
bool fc_params_lt(const ::popsparse::dynamic::FullyConnectedParams &a,
                  const ::popsparse::dynamic::FullyConnectedParams &b);

// dynamic::MatMulParams.
std::unique_ptr<::popsparse::dynamic::MatMulParams> mm_params_with_nz_ratio(
    std::size_t block_rows, std::size_t block_cols, double nz_ratio, std::size_t num_groups,
    std::size_t m, std::size_t k, std::size_t n);
std::unique_ptr<::popsparse::dynamic::MatMulParams> mm_params_with_num_nonzero(
    std::size_t block_rows, std::size_t block_cols, std::size_t num_nonzero,
    std::size_t num_groups, std::size_t m, std::size_t k, std::size_t n);
std::size_t mm_params_num_groups(const ::popsparse::dynamic::MatMulParams &p);
std::size_t mm_params_m(const ::popsparse::dynamic::MatMulParams &p);
std::size_t mm_params_k(const ::popsparse::dynamic::MatMulParams &p);
std::size_t mm_params_n(const ::popsparse::dynamic::MatMulParams &p);
double mm_params_nz_ratio(const ::popsparse::dynamic::MatMulParams &p);
std::size_t mm_params_num_nonzero_values(const ::popsparse::dynamic::MatMulParams &p);
bool mm_params_eq(const ::popsparse::dynamic::MatMulParams &a,
                  const ::popsparse::dynamic::MatMulParams &b);
bool mm_params_lt(const ::popsparse::dynamic::MatMulParams &a,
                  const ::popsparse::dynamic::MatMulParams &b);

// static_::MatMulParams.
std::unique_ptr<::popsparse::static_::MatMulParams> static_mm_params_for_sparse_dense(
    std::size_t num_groups, std::size_t m, std::size_t k, std::size_t n);
std::unique_ptr<::popsparse::static_::MatMulParams> static_mm_params_for_dense_sparse(
    std::size_t num_groups, std::size_t n, std::size_t k, std::size_t m);
std::size_t static_mm_params_num_groups(const ::popsparse::static_::MatMulParams &p);
std::size_t static_mm_params_m(const ::popsparse::static_::MatMulParams &p);
std::size_t static_mm_params_k(const ::popsparse::static_::MatMulParams &p);
std::size_t static_mm_params_n(const ::popsparse::static_::MatMulParams &p);
bool static_mm_params_is_transposed(const ::popsparse::static_::MatMulParams &p);
bool static_mm_params_eq(const ::popsparse::static_::MatMulParams &a,
                         const ::popsparse::static_::MatMulParams &b);
bool static_mm_params_lt(const ::popsparse::static_::MatMulParams &a,
                         const ::popsparse::static_::MatMulParams &b);

// SparseTensor (dynamic and static_). The default opMetaData is used.
std::unique_ptr<::popsparse::dynamic::SparseTensor>
sparse_tensor_new(const poplar::Tensor &meta_info, const poplar::Tensor &nz_values);
std::unique_ptr<::popsparse::dynamic::SparseTensor>
sparse_tensor_copy(const ::popsparse::dynamic::SparseTensor &t);
std::unique_ptr<poplar::Tensor> sparse_tensor_meta_info(const ::popsparse::dynamic::SparseTensor &t);
std::unique_ptr<poplar::Tensor> sparse_tensor_nz_values(const ::popsparse::dynamic::SparseTensor &t);
std::unique_ptr<::popsparse::static_::SparseTensor>
static_sparse_tensor_new(const poplar::Tensor &nz_values);
std::unique_ptr<::popsparse::static_::SparseTensor>
static_sparse_tensor_copy(const ::popsparse::static_::SparseTensor &t);
std::unique_ptr<poplar::Tensor>
static_sparse_tensor_nz_values(const ::popsparse::static_::SparseTensor &t);

// dynamic matmul, fully connected and embedding entry points.
std::unique_ptr<::popsparse::dynamic::SparseTensor> create_sparse_dense_matmul_lhs(
    poplar::Graph &graph, std::uint8_t element_code,
    const ::popsparse::dynamic::MatMulParams &params, rust::Str debug_name,
    const poplar::OptionFlags &options, const ::popsparse::dynamic::PlanningCache *cache);
std::unique_ptr<poplar::Tensor> create_sparse_dense_matmul_rhs(
    poplar::Graph &graph, std::uint8_t element_code,
    const ::popsparse::dynamic::MatMulParams &params, rust::Str debug_name,
    const poplar::OptionFlags &options, const ::popsparse::dynamic::PlanningCache *cache);
std::unique_ptr<poplar::Tensor> sparse_dense_matmul(
    poplar::Graph &graph, const ::popsparse::dynamic::SparseTensor &lhs,
    const poplar::Tensor &rhs, poplar::program::Sequence &prog, bool transpose_lhs,
    bool transpose_rhs, rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::dynamic::PlanningCache *cache);

std::unique_ptr<::popsparse::dynamic::SparseTensor> create_fc_weights(
    poplar::Graph &graph, std::uint8_t element_code,
    const ::popsparse::dynamic::FullyConnectedParams &params, rust::Str debug_name,
    const poplar::OptionFlags &options, const ::popsparse::dynamic::PlanningCache *cache);
std::unique_ptr<poplar::Tensor> create_fc_input(
    poplar::Graph &graph, std::uint8_t element_code,
    const ::popsparse::dynamic::FullyConnectedParams &params, rust::Str debug_name,
    const poplar::OptionFlags &options, const ::popsparse::dynamic::PlanningCache *cache);
std::unique_ptr<poplar::Tensor> fc_fwd(
    poplar::Graph &graph, const ::popsparse::dynamic::SparseTensor &weights,
    const poplar::Tensor &activations, const ::popsparse::dynamic::FullyConnectedParams &params,
    poplar::program::Sequence &prog, rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::dynamic::PlanningCache *cache);
std::unique_ptr<poplar::Tensor> fc_grad_a(
    poplar::Graph &graph, const ::popsparse::dynamic::SparseTensor &weights,
    const poplar::Tensor &gradients, const ::popsparse::dynamic::FullyConnectedParams &params,
    poplar::program::Sequence &prog, rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::dynamic::PlanningCache *cache);
std::unique_ptr<poplar::Tensor> fc_sparse_grad_w(
    poplar::Graph &graph, const poplar::Tensor &sparsity_meta_info, const poplar::Tensor &grad_a,
    const poplar::Tensor &activations, const ::popsparse::dynamic::FullyConnectedParams &params,
    poplar::program::Sequence &prog, rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::dynamic::PlanningCache *cache);
void fc_dense_grad_w_serial_splits(const poplar::Graph &graph, std::uint8_t element_code,
                                   const ::popsparse::dynamic::FullyConnectedParams &params,
                                   const poplar::OptionFlags &options,
                                   const ::popsparse::dynamic::PlanningCache *cache,
                                   rust::Slice<std::uint32_t> out);

std::unique_ptr<poplar::Tensor> create_indices_tensor(
    poplar::Graph &graph, const ::popsparse::dynamic::FullyConnectedParams &params,
    std::size_t num_indices, rust::Str debug_name, const poplar::OptionFlags &options);
std::unique_ptr<poplar::Tensor> create_slice_tensor(
    poplar::Graph &graph, std::uint8_t element_code,
    const ::popsparse::dynamic::FullyConnectedParams &params, std::size_t num_indices,
    rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::dynamic::PlanningCache *cache);
std::unique_ptr<poplar::Tensor> embedding_slice(
    poplar::Graph &graph, const ::popsparse::dynamic::SparseTensor &table,
    const poplar::Tensor &indices, poplar::program::Sequence &prog,
    const ::popsparse::dynamic::FullyConnectedParams &params, rust::Str debug_name,
    const poplar::OptionFlags &options, const ::popsparse::dynamic::PlanningCache *cache);
void embedding_update_add(poplar::Graph &graph, const ::popsparse::dynamic::SparseTensor &table,
                          const poplar::Tensor &slices, const poplar::Tensor &indices,
                          const poplar::Tensor &scale, poplar::program::Sequence &prog,
                          const ::popsparse::dynamic::FullyConnectedParams &params,
                          rust::Str debug_name, const poplar::OptionFlags &options,
                          const ::popsparse::dynamic::PlanningCache *cache);

// static_ CSR-based matmul entry points (float matrix values only).
std::unique_ptr<CsrMatrixF32> static_csr_f32_new(std::size_t num_rows, std::size_t num_columns,
                                                 rust::Slice<const float> nz_values,
                                                 rust::Slice<const std::size_t> column_indices,
                                                 rust::Slice<const std::size_t> row_indices,
                                                 std::size_t block_rows, std::size_t block_cols);
std::unique_ptr<::popsparse::static_::SparseTensor> static_create_sparse_dense_matmul_lhs(
    poplar::Graph &graph, std::uint8_t element_code,
    const ::popsparse::static_::MatMulParams &params, const CsrMatrixF32 &csr,
    rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::static_::PlanningCache *cache);
std::unique_ptr<poplar::Tensor> static_create_sparse_dense_matmul_rhs(
    poplar::Graph &graph, std::uint8_t element_code,
    const ::popsparse::static_::MatMulParams &params, const CsrMatrixF32 &csr,
    rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::static_::PlanningCache *cache);
std::unique_ptr<::popsparse::static_::SparseTensor> static_create_dense_sparse_matmul_rhs(
    poplar::Graph &graph, std::uint8_t element_code,
    const ::popsparse::static_::MatMulParams &params, const CsrMatrixF32 &csr,
    rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::static_::PlanningCache *cache);
std::unique_ptr<poplar::Tensor> static_create_dense_sparse_matmul_lhs(
    poplar::Graph &graph, std::uint8_t element_code,
    const ::popsparse::static_::MatMulParams &params, const CsrMatrixF32 &csr,
    rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::static_::PlanningCache *cache);
std::unique_ptr<poplar::Tensor> static_sparse_dense_matmul(
    poplar::Graph &graph, const ::popsparse::static_::SparseTensor &lhs,
    const poplar::Tensor &rhs, poplar::program::Sequence &prog, bool transpose_lhs,
    bool transpose_rhs, rust::Str debug_name, const poplar::OptionFlags &options,
    const ::popsparse::static_::PlanningCache *cache);
std::unique_ptr<poplar::Tensor> static_dense_sparse_matmul(
    poplar::Graph &graph, const poplar::Tensor &lhs,
    const ::popsparse::static_::SparseTensor &rhs, poplar::program::Sequence &prog,
    bool transpose_lhs, bool transpose_rhs, rust::Str debug_name,
    const poplar::OptionFlags &options, const ::popsparse::static_::PlanningCache *cache);

// experimental block-sparse matmul and softmax.
std::unique_ptr<::popsparse::experimental::BSMatMulParams> bs_matmul_params_rhs_sparse(
    rust::Slice<const std::int32_t> dim, rust::Slice<const std::int32_t> block_size,
    rust::Slice<const std::uint8_t> rhs_sparsity, bool rhs_need_transpose,
    std::uint8_t in_code, std::uint8_t out_code, std::uint8_t partial_code,
    std::uint32_t num_groups);
std::unique_ptr<::popsparse::experimental::BSMatMulParams> bs_matmul_params_res_sparse(
    rust::Slice<const std::int32_t> dim, rust::Slice<const std::int32_t> block_size,
    rust::Slice<const std::uint8_t> res_sparsity, std::uint8_t in_code, std::uint8_t out_code,
    std::uint8_t partial_code, std::uint8_t sub_block_mask, std::uint32_t num_groups);
std::unique_ptr<poplar::Tensor> bs_matmul_input_lhs(
    poplar::Graph &graph, const ::popsparse::experimental::BSMatMulParams &params,
    rust::Str debug_name, const poplar::OptionFlags &options);
std::unique_ptr<poplar::Tensor> bs_matmul_input_rhs(
    poplar::Graph &graph, const ::popsparse::experimental::BSMatMulParams &params,
    rust::Str debug_name, const poplar::OptionFlags &options);
std::unique_ptr<poplar::Tensor> bs_matmul(
    poplar::Graph &graph, const ::popsparse::experimental::BSMatMulParams &params,
    poplar::program::Sequence &prog, const poplar::Tensor &lhs, const poplar::Tensor &rhs,
    const poplar::OptionFlags &options, rust::Str debug_name);
std::unique_ptr<poplar::Tensor> bs_softmax(
    poplar::Graph &graph, const poplar::Tensor &sparse, rust::Slice<const std::int32_t> dim,
    rust::Slice<const std::int32_t> block_size, rust::Slice<const std::uint8_t> sparsity,
    std::uint8_t sub_block_mask, std::uint32_t num_groups, poplar::program::Sequence &prog,
    rust::Str debug_name);
void bs_softmax_in_place(poplar::Graph &graph, const poplar::Tensor &sparse,
                         rust::Slice<const std::int32_t> dim,
                         rust::Slice<const std::int32_t> block_size,
                         rust::Slice<const std::uint8_t> sparsity, std::uint8_t sub_block_mask,
                         std::uint32_t num_groups, poplar::program::Sequence &prog,
                         rust::Str debug_name);
std::unique_ptr<poplar::Tensor> bs_softmax_grad(
    poplar::Graph &graph, const poplar::Tensor &sparse_out, const poplar::Tensor &sparse_out_grad,
    rust::Slice<const std::int32_t> dim, rust::Slice<const std::int32_t> block_size,
    rust::Slice<const std::uint8_t> sparsity, poplar::program::Sequence &prog,
    rust::Str debug_name);


// ---- Round 2: Partitioner<float>, f32 COO/CSC matrices, poplin cache, operator<<, comparisons ----

// Host f32 COO and CSC matrices. CSR is `CsrMatrixF32` above. Built from Rust slices.
struct CooMatrixF32 {
  ::popsparse::COOMatrix<float> value;
};
struct CscMatrixF32 {
  ::popsparse::CSCMatrix<float> value;
};

// SparsityDataImpl<float> and Partitioner<float>. The Partitioner class has no public copy or move,
// so the wrapper owns it through unique_ptr.
struct DynamicSparsityDataF32 {
  ::popsparse::dynamic::SparsityDataImpl<float> value;
};
struct StaticSparsityDataF32 {
  ::popsparse::static_::SparsityDataImpl<float> value;
};
struct DynamicPartitionerF32 {
  std::unique_ptr<::popsparse::dynamic::Partitioner<float>> value;
};
struct StaticPartitionerF32 {
  std::unique_ptr<::popsparse::static_::Partitioner<float>> value;
};

// dynamic::PlanningCache(poplin::PlanningCache*). The static_ overload is not exported by libpopsparse.so.
std::unique_ptr<::popsparse::dynamic::PlanningCache>
planning_cache_from_poplin(const ::poplin::PlanningCache *cache);

// SparsityParams comparisons and operator<< (through std::ostringstream).
bool sparsity_params_eq(std::size_t a_block_rows, std::size_t a_block_cols,
                        std::size_t b_block_rows, std::size_t b_block_cols);
bool sparsity_params_lt(std::size_t a_block_rows, std::size_t a_block_cols,
                        std::size_t b_block_rows, std::size_t b_block_cols);
rust::String sparsity_params_to_string(std::size_t block_rows, std::size_t block_cols);
rust::String sparsity_type_to_string(std::uint8_t code);
rust::String sparsity_structure_to_string(std::uint8_t code);
rust::String fc_params_to_string(const ::popsparse::dynamic::FullyConnectedParams &p);
rust::String mm_params_to_string(const ::popsparse::dynamic::MatMulParams &p);
rust::String static_mm_params_to_string(const ::popsparse::static_::MatMulParams &p);

// f32 COO and CSC construction (the CSR builder is `static_csr_f32_new`).
std::unique_ptr<CooMatrixF32> coo_f32_new(std::size_t num_rows, std::size_t num_columns,
                                          rust::Slice<const float> nz_values,
                                          rust::Slice<const std::size_t> column_indices,
                                          rust::Slice<const std::size_t> row_indices,
                                          std::size_t block_rows, std::size_t block_cols);
std::unique_ptr<CscMatrixF32> csc_f32_new(std::size_t num_rows, std::size_t num_columns,
                                          rust::Slice<const float> nz_values,
                                          rust::Slice<const std::size_t> column_indices,
                                          rust::Slice<const std::size_t> row_indices,
                                          std::size_t block_rows, std::size_t block_cols);

// f32 matrix readers (shape scalars, then the three member arrays).
std::size_t csr_f32_num_rows(const CsrMatrixF32 &m);
std::size_t csr_f32_num_columns(const CsrMatrixF32 &m);
std::size_t csr_f32_block_rows(const CsrMatrixF32 &m);
std::size_t csr_f32_block_cols(const CsrMatrixF32 &m);
rust::Vec<float> csr_f32_nz_values(const CsrMatrixF32 &m);
rust::Vec<std::size_t> csr_f32_column_indices(const CsrMatrixF32 &m);
rust::Vec<std::size_t> csr_f32_row_indices(const CsrMatrixF32 &m);
std::size_t csc_f32_num_rows(const CscMatrixF32 &m);
std::size_t csc_f32_num_columns(const CscMatrixF32 &m);
std::size_t csc_f32_block_rows(const CscMatrixF32 &m);
std::size_t csc_f32_block_cols(const CscMatrixF32 &m);
rust::Vec<float> csc_f32_nz_values(const CscMatrixF32 &m);
rust::Vec<std::size_t> csc_f32_column_indices(const CscMatrixF32 &m);
rust::Vec<std::size_t> csc_f32_row_indices(const CscMatrixF32 &m);
std::size_t coo_f32_num_rows(const CooMatrixF32 &m);
std::size_t coo_f32_num_columns(const CooMatrixF32 &m);
std::size_t coo_f32_block_rows(const CooMatrixF32 &m);
std::size_t coo_f32_block_cols(const CooMatrixF32 &m);
rust::Vec<float> coo_f32_nz_values(const CooMatrixF32 &m);
rust::Vec<std::size_t> coo_f32_column_indices(const CooMatrixF32 &m);
rust::Vec<std::size_t> coo_f32_row_indices(const CooMatrixF32 &m);

// SparsityDataImpl builders and readers.
std::unique_ptr<DynamicSparsityDataF32>
dynamic_sparsity_data_f32_new(rust::Slice<const std::size_t> meta_info,
                              rust::Slice<const float> nz_values);
rust::Vec<std::size_t> dynamic_sparsity_data_f32_meta_info(const DynamicSparsityDataF32 &d);
rust::Vec<float> dynamic_sparsity_data_f32_nz_values(const DynamicSparsityDataF32 &d);
std::unique_ptr<StaticSparsityDataF32>
static_sparsity_data_f32_new(rust::Slice<const float> nz_values);
rust::Vec<float> static_sparsity_data_f32_nz_values(const StaticSparsityDataF32 &d);

// Partitioner<float> constructors take the target from the device (`Device::getTarget`).
std::unique_ptr<DynamicPartitionerF32> dynamic_partitioner_fc_f32_new(
    const poplar::Device &device, std::uint8_t element_code,
    const ::popsparse::dynamic::FullyConnectedParams &params, const poplar::OptionFlags &options,
    const ::popsparse::dynamic::PlanningCache *cache, rust::Str name);
std::unique_ptr<DynamicPartitionerF32> dynamic_partitioner_mm_f32_new(
    const poplar::Device &device, std::uint8_t element_code,
    const ::popsparse::dynamic::MatMulParams &params, const poplar::OptionFlags &options,
    const ::popsparse::dynamic::PlanningCache *cache, rust::Str name);
std::unique_ptr<StaticPartitionerF32> static_partitioner_mm_f32_new(
    const poplar::Device &device, std::uint8_t element_code,
    const ::popsparse::static_::MatMulParams &params, const poplar::OptionFlags &options,
    const ::popsparse::static_::PlanningCache *cache, rust::Str name);

// createSparsityDataImpl(matrix) and sparsityDataImplTo*Matrix(data) for both Partitioner<float> kinds.
std::unique_ptr<DynamicSparsityDataF32>
dynamic_partitioner_csc_data(const DynamicPartitionerF32 &p, const CscMatrixF32 &m);
std::unique_ptr<DynamicSparsityDataF32>
dynamic_partitioner_csr_data(const DynamicPartitionerF32 &p, const CsrMatrixF32 &m);
std::unique_ptr<DynamicSparsityDataF32>
dynamic_partitioner_coo_data(const DynamicPartitionerF32 &p, const CooMatrixF32 &m);
std::unique_ptr<CooMatrixF32> dynamic_partitioner_to_coo(const DynamicPartitionerF32 &p,
                                                         const DynamicSparsityDataF32 &d);
std::unique_ptr<CsrMatrixF32> dynamic_partitioner_to_csr(const DynamicPartitionerF32 &p,
                                                         const DynamicSparsityDataF32 &d);
std::unique_ptr<CscMatrixF32> dynamic_partitioner_to_csc(const DynamicPartitionerF32 &p,
                                                         const DynamicSparsityDataF32 &d);
std::unique_ptr<StaticSparsityDataF32>
static_partitioner_csc_data(const StaticPartitionerF32 &p, const CscMatrixF32 &m);
std::unique_ptr<StaticSparsityDataF32>
static_partitioner_csr_data(const StaticPartitionerF32 &p, const CsrMatrixF32 &m);
std::unique_ptr<StaticSparsityDataF32>
static_partitioner_coo_data(const StaticPartitionerF32 &p, const CooMatrixF32 &m);
std::unique_ptr<CooMatrixF32> static_partitioner_to_coo(const StaticPartitionerF32 &p,
                                                        const StaticSparsityDataF32 &d);
std::unique_ptr<CsrMatrixF32> static_partitioner_to_csr(const StaticPartitionerF32 &p,
                                                        const StaticSparsityDataF32 &d);
std::unique_ptr<CscMatrixF32> static_partitioner_to_csc(const StaticPartitionerF32 &p,
                                                        const StaticSparsityDataF32 &d);

// poputil::TensorMetaData (poputil bridge type): SparseTensor opMetaData constructor and getter.
std::unique_ptr<::popsparse::dynamic::SparseTensor>
sparse_tensor_new_with_meta(const poplar::Tensor &meta_info, const poplar::Tensor &nz_values,
                            const ::poputil::TensorMetaData &op_meta_data);
std::unique_ptr<::poputil::TensorMetaData>
sparse_tensor_op_meta_data(const ::popsparse::dynamic::SparseTensor &t);
std::unique_ptr<::popsparse::static_::SparseTensor>
static_sparse_tensor_new_with_meta(const poplar::Tensor &nz_values,
                                   const ::poputil::TensorMetaData &op_meta_data);
std::unique_ptr<::poputil::TensorMetaData>
static_sparse_tensor_op_meta_data(const ::popsparse::static_::SparseTensor &t);

// Partitioner<float> constructors taking the core Target (C++ signature); the Device forms above remain.
std::unique_ptr<DynamicPartitionerF32> dynamic_partitioner_fc_target_f32_new(
    const poplar::Target &target, std::uint8_t element_code,
    const ::popsparse::dynamic::FullyConnectedParams &params, const poplar::OptionFlags &options,
    const ::popsparse::dynamic::PlanningCache *cache, rust::Str name);
std::unique_ptr<DynamicPartitionerF32> dynamic_partitioner_mm_target_f32_new(
    const poplar::Target &target, std::uint8_t element_code,
    const ::popsparse::dynamic::MatMulParams &params, const poplar::OptionFlags &options,
    const ::popsparse::dynamic::PlanningCache *cache, rust::Str name);
std::unique_ptr<StaticPartitionerF32> static_partitioner_mm_target_f32_new(
    const poplar::Target &target, std::uint8_t element_code,
    const ::popsparse::static_::MatMulParams &params, const poplar::OptionFlags &options,
    const ::popsparse::static_::PlanningCache *cache, rust::Str name);

} // namespace popsparse
} // namespace poplar_shim
