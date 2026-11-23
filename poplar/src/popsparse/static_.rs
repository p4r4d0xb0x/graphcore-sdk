//! `popsparse::static_` safe API: matmul whose sparse operand is a host CSR matrix at graph build time, plus
//! the static `Partitioner<float>` and host `SparsityData`. Only `f32` matrix values are exported
//! (`<double>` is excluded). `static_::PlanningCache(poplin::PlanningCache*)` is not exported by
//! libpopsparse.so, so only the default constructor is wrapped.
//!
//! Every `unsafe` call passes a planning-cache pointer from `static_cache_ptr`: null or borrowed from an
//! `Option<&PlanningCache>` alive for the whole call.

use std::cmp::Ordering;
use std::fmt;

use poplar_sys::bridge::popsparse::ffi;
use poplar_sys::UniquePtr;

use super::convert::{coo_from_ffi, coo_to_ffi, csc_from_ffi, csc_to_ffi, csr_from_ffi, csr_to_ffi};
use super::storage::{CooMatrix, CscMatrix, CsrMatrix};
use super::{check_graph, cpp_ordering, write_cpp_text};
use crate::device::{Device, Target};
use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, GraphCell, Tensor};
use crate::options::OptionFlags;
use crate::poputil;
use crate::program::Sequence;

/// `popsparse::static_::MatMulParams`. `==` and `<` call the C++ operators; `!=` is `!(==)`.
pub struct MatMulParams {
    pub(crate) raw: UniquePtr<ffi::StaticMatMulParams>,
}

impl MatMulParams {
    /// `createForSparseDense(groups, m, k, n)`.
    pub fn for_sparse_dense(num_groups: usize, m: usize, k: usize, n: usize) -> Result<Self, Error> {
        Ok(Self {
            raw: ffi::static_mm_params_for_sparse_dense(num_groups, m, k, n)?,
        })
    }

    /// `createForDenseSparse(groups, n, k, m)`.
    pub fn for_dense_sparse(num_groups: usize, n: usize, k: usize, m: usize) -> Result<Self, Error> {
        Ok(Self {
            raw: ffi::static_mm_params_for_dense_sparse(num_groups, n, k, m)?,
        })
    }

    pub fn num_groups(&self) -> usize {
        ffi::static_mm_params_num_groups(&self.raw)
    }

    pub fn m(&self) -> usize {
        ffi::static_mm_params_m(&self.raw)
    }

    pub fn k(&self) -> usize {
        ffi::static_mm_params_k(&self.raw)
    }

    pub fn n(&self) -> usize {
        ffi::static_mm_params_n(&self.raw)
    }

    pub fn is_transposed(&self) -> bool {
        ffi::static_mm_params_is_transposed(&self.raw)
    }

    /// C++ `operator<<(std::ostream&, const MatMulParams&)` in `popsparse::static_`.
    pub fn to_cpp_string(&self) -> Result<String, Error> {
        Ok(ffi::static_mm_params_to_string(&self.raw)?)
    }
}

impl PartialEq for MatMulParams {
    fn eq(&self, other: &Self) -> bool {
        ffi::static_mm_params_eq(&self.raw, &other.raw)
    }
}

impl PartialOrd for MatMulParams {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        cpp_ordering(self == other, ffi::static_mm_params_lt(&self.raw, &other.raw))
    }
}

impl fmt::Display for MatMulParams {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_cpp_text(f, self.to_cpp_string())
    }
}

/// `popsparse::static_::PlanningCache`. Only the default constructor is wrapped.
pub struct PlanningCache {
    raw: UniquePtr<ffi::StaticPlanningCache>,
}

impl PlanningCache {
    pub fn new() -> Result<Self, Error> {
        Ok(Self {
            raw: ffi::static_planning_cache_new()?,
        })
    }
}

/// `popsparse::static_::SparseTensor`: the nonzero-value tensor of one sparse operand.
pub struct SparseTensor {
    graph: GraphCell,
    raw: UniquePtr<ffi::StaticSparseTensor>,
}

impl SparseTensor {
    /// C++ `SparseTensor(nzValues, opMetaData = {})`.
    pub fn new(nz_values: &Tensor) -> Result<Self, Error> {
        Ok(Self {
            graph: nz_values.graph.clone(),
            raw: ffi::static_sparse_tensor_new(&nz_values.raw)?,
        })
    }

    /// C++ `SparseTensor(nzValues, opMetaData)`: the opMetaData is copied into the tensor.
    pub fn with_op_meta_data(nz_values: &Tensor, op_meta_data: &poputil::TensorMetaData) -> Result<Self, Error> {
        Ok(Self {
            graph: nz_values.graph.clone(),
            raw: ffi::static_sparse_tensor_new_with_meta(&nz_values.raw, &op_meta_data.raw)?,
        })
    }

    /// C++ `getOpMetaData()`, returned as a copy.
    pub fn op_meta_data(&self) -> Result<poputil::TensorMetaData, Error> {
        Ok(poputil::TensorMetaData {
            raw: ffi::static_sparse_tensor_op_meta_data(&self.raw)?,
        })
    }

    /// C++ copy constructor: a new handle to the same tensor.
    pub fn duplicate(&self) -> Result<Self, Error> {
        Ok(Self {
            graph: self.graph.clone(),
            raw: ffi::static_sparse_tensor_copy(&self.raw)?,
        })
    }

    pub fn nz_values(&self) -> Result<Tensor, Error> {
        Ok(Tensor {
            graph: self.graph.clone(),
            raw: ffi::static_sparse_tensor_nz_values(&self.raw)?,
        })
    }
}

/// `popsparse::static_::SparsityDataImpl<T>`: nonzero values of a partitioned matrix (host data).
#[derive(Debug, Clone, PartialEq)]
pub struct SparsityData<T: Element> {
    pub nz_values: Vec<T>,
}

fn static_cache_ptr(cache: Option<&PlanningCache>) -> *const ffi::StaticPlanningCache {
    cache
        .and_then(|c| c.raw.as_ref())
        .map_or(std::ptr::null(), |raw| raw as *const ffi::StaticPlanningCache)
}

/// `popsparse::static_::Partitioner<float>`. Constructed from a device (target via `Device::getTarget`).
pub struct Partitioner {
    raw: UniquePtr<ffi::StaticPartitionerF32>,
}

impl Partitioner {
    /// C++ `Partitioner(const MatMulParams&, Type, const Target&, OptionFlags, PlanningCache*, std::string)`.
    /// The static_ fully connected overload does not exist in Poplar 3.3.0.
    pub fn new_matmul_target<In: Element>(
        target: &Target<'_>,
        params: &MatMulParams,
        debug_name: &str,
        options: &OptionFlags,
        cache: Option<&PlanningCache>,
    ) -> Result<Self, Error> {
        // SAFETY: `static_cache_ptr(cache)` is null or borrowed from `cache` for this call only.
        let raw = unsafe {
            ffi::static_partitioner_mm_target_f32_new(
                target.raw(),
                In::CODE,
                &params.raw,
                options.raw(),
                static_cache_ptr(cache),
                debug_name,
            )
        }?;
        Ok(Self { raw })
    }

    /// C++ `Partitioner(const MatMulParams&, Type, Target, OptionFlags, PlanningCache*, std::string)`.
    /// The static_ fully connected overload does not exist in Poplar 3.3.0.
    pub fn new_matmul<In: Element>(
        device: &Device,
        params: &MatMulParams,
        debug_name: &str,
        options: &OptionFlags,
        cache: Option<&PlanningCache>,
    ) -> Result<Self, Error> {
        // SAFETY: `static_cache_ptr(cache)` is null or borrowed from `cache` for this call only.
        let raw = unsafe {
            ffi::static_partitioner_mm_f32_new(
                &device.inner.raw,
                In::CODE,
                &params.raw,
                options.raw(),
                static_cache_ptr(cache),
                debug_name,
            )
        }?;
        Ok(Self { raw })
    }

    /// C++ `createSparsityDataImpl(const CSCMatrix<float>&)`.
    pub fn sparsity_data_from_csc(&self, matrix: &CscMatrix<f32>) -> Result<SparsityData<f32>, Error> {
        let csc = csc_to_ffi(matrix)?;
        let data = ffi::static_partitioner_csc_data(&self.raw, &csc)?;
        Ok(SparsityData {
            nz_values: ffi::static_sparsity_data_f32_nz_values(&data),
        })
    }

    /// C++ `createSparsityDataImpl(const CSRMatrix<float>&)`.
    pub fn sparsity_data_from_csr(&self, matrix: &CsrMatrix<f32>) -> Result<SparsityData<f32>, Error> {
        let csr = csr_to_ffi(matrix)?;
        let data = ffi::static_partitioner_csr_data(&self.raw, &csr)?;
        Ok(SparsityData {
            nz_values: ffi::static_sparsity_data_f32_nz_values(&data),
        })
    }

    /// C++ `createSparsityDataImpl(const COOMatrix<float>&)`.
    pub fn sparsity_data_from_coo(&self, matrix: &CooMatrix<f32>) -> Result<SparsityData<f32>, Error> {
        let coo = coo_to_ffi(matrix)?;
        let data = ffi::static_partitioner_coo_data(&self.raw, &coo)?;
        Ok(SparsityData {
            nz_values: ffi::static_sparsity_data_f32_nz_values(&data),
        })
    }

    /// C++ `sparsityDataImplToCOOMatrix`.
    pub fn sparsity_data_to_coo(&self, data: &SparsityData<f32>) -> Result<CooMatrix<f32>, Error> {
        let raw_data = ffi::static_sparsity_data_f32_new(&data.nz_values)?;
        let coo = ffi::static_partitioner_to_coo(&self.raw, &raw_data)?;
        Ok(coo_from_ffi(&coo))
    }

    /// C++ `sparsityDataImplToCSRMatrix`.
    pub fn sparsity_data_to_csr(&self, data: &SparsityData<f32>) -> Result<CsrMatrix<f32>, Error> {
        let raw_data = ffi::static_sparsity_data_f32_new(&data.nz_values)?;
        let csr = ffi::static_partitioner_to_csr(&self.raw, &raw_data)?;
        Ok(csr_from_ffi(&csr))
    }

    /// C++ `sparsityDataImplToCSCMatrix`.
    pub fn sparsity_data_to_csc(&self, data: &SparsityData<f32>) -> Result<CscMatrix<f32>, Error> {
        let raw_data = ffi::static_sparsity_data_f32_new(&data.nz_values)?;
        let csc = ffi::static_partitioner_to_csc(&self.raw, &raw_data)?;
        Ok(csc_from_ffi(&csc))
    }
}

/// `popsparse::static_::createSparseDenseMatMulLHS<float>` with input element type `In`.
pub fn create_sparse_dense_matmul_lhs<In: Element>(
    graph: &Graph,
    params: &MatMulParams,
    csr: &CsrMatrix<f32>,
    debug_name: &str,
    options: &OptionFlags,
    cache: Option<&PlanningCache>,
) -> Result<SparseTensor, Error> {
    let csr = csr_to_ffi(csr)?;
    let mut raw_graph = graph.cell.borrow_mut();
    // SAFETY: `static_cache_ptr(cache)` is null or borrowed from `cache` for this call only.
    let raw = unsafe {
        ffi::static_create_sparse_dense_matmul_lhs(
            raw_graph.pin_mut(),
            In::CODE,
            &params.raw,
            &csr,
            debug_name,
            options.raw(),
            static_cache_ptr(cache),
        )
    }?;
    Ok(SparseTensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::static_::createSparseDenseMatMulRHS<float>`: dense right operand.
pub fn create_sparse_dense_matmul_rhs<In: Element>(
    graph: &Graph,
    params: &MatMulParams,
    csr: &CsrMatrix<f32>,
    debug_name: &str,
    options: &OptionFlags,
    cache: Option<&PlanningCache>,
) -> Result<Tensor, Error> {
    let csr = csr_to_ffi(csr)?;
    let mut raw_graph = graph.cell.borrow_mut();
    // SAFETY: `static_cache_ptr(cache)` is null or borrowed from `cache` for this call only.
    let raw = unsafe {
        ffi::static_create_sparse_dense_matmul_rhs(
            raw_graph.pin_mut(),
            In::CODE,
            &params.raw,
            &csr,
            debug_name,
            options.raw(),
            static_cache_ptr(cache),
        )
    }?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::static_::createDenseSparseMatMulRHS<float>`: sparse right operand.
pub fn create_dense_sparse_matmul_rhs<In: Element>(
    graph: &Graph,
    params: &MatMulParams,
    csr: &CsrMatrix<f32>,
    debug_name: &str,
    options: &OptionFlags,
    cache: Option<&PlanningCache>,
) -> Result<SparseTensor, Error> {
    let csr = csr_to_ffi(csr)?;
    let mut raw_graph = graph.cell.borrow_mut();
    // SAFETY: `static_cache_ptr(cache)` is null or borrowed from `cache` for this call only.
    let raw = unsafe {
        ffi::static_create_dense_sparse_matmul_rhs(
            raw_graph.pin_mut(),
            In::CODE,
            &params.raw,
            &csr,
            debug_name,
            options.raw(),
            static_cache_ptr(cache),
        )
    }?;
    Ok(SparseTensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::static_::createDenseSparseMatMulLHS<float>`: dense left operand.
pub fn create_dense_sparse_matmul_lhs<In: Element>(
    graph: &Graph,
    params: &MatMulParams,
    csr: &CsrMatrix<f32>,
    debug_name: &str,
    options: &OptionFlags,
    cache: Option<&PlanningCache>,
) -> Result<Tensor, Error> {
    let csr = csr_to_ffi(csr)?;
    let mut raw_graph = graph.cell.borrow_mut();
    // SAFETY: `static_cache_ptr(cache)` is null or borrowed from `cache` for this call only.
    let raw = unsafe {
        ffi::static_create_dense_sparse_matmul_lhs(
            raw_graph.pin_mut(),
            In::CODE,
            &params.raw,
            &csr,
            debug_name,
            options.raw(),
            static_cache_ptr(cache),
        )
    }?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::static_::sparseDenseMatMul`, appended to `seq`.
#[allow(clippy::too_many_arguments)]
pub fn sparse_dense_matmul(
    graph: &Graph,
    lhs: &SparseTensor,
    rhs: &Tensor,
    seq: &mut Sequence,
    transpose_lhs: bool,
    transpose_rhs: bool,
    debug_name: &str,
    options: &OptionFlags,
    cache: Option<&PlanningCache>,
) -> Result<Tensor, Error> {
    check_graph(&graph.cell, &[&lhs.graph, &rhs.graph, &seq.graph])?;
    let mut raw_graph = graph.cell.borrow_mut();
    // SAFETY: `static_cache_ptr(cache)` is null or borrowed from `cache` for this call only.
    let raw = unsafe {
        ffi::static_sparse_dense_matmul(
            raw_graph.pin_mut(),
            &lhs.raw,
            &rhs.raw,
            seq.raw.pin_mut(),
            transpose_lhs,
            transpose_rhs,
            debug_name,
            options.raw(),
            static_cache_ptr(cache),
        )
    }?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::static_::denseSparseMatMul`, appended to `seq`.
#[allow(clippy::too_many_arguments)]
pub fn dense_sparse_matmul(
    graph: &Graph,
    lhs: &Tensor,
    rhs: &SparseTensor,
    seq: &mut Sequence,
    transpose_lhs: bool,
    transpose_rhs: bool,
    debug_name: &str,
    options: &OptionFlags,
    cache: Option<&PlanningCache>,
) -> Result<Tensor, Error> {
    check_graph(&graph.cell, &[&lhs.graph, &rhs.graph, &seq.graph])?;
    let mut raw_graph = graph.cell.borrow_mut();
    // SAFETY: `static_cache_ptr(cache)` is null or borrowed from `cache` for this call only.
    let raw = unsafe {
        ffi::static_dense_sparse_matmul(
            raw_graph.pin_mut(),
            &lhs.raw,
            &rhs.raw,
            seq.raw.pin_mut(),
            transpose_lhs,
            transpose_rhs,
            debug_name,
            options.raw(),
            static_cache_ptr(cache),
        )
    }?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}
