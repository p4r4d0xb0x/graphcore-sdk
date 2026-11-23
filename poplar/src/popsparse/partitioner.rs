//! `popsparse::dynamic::Partitioner<float>` safe API. Matrix values are `f32`; `Partitioner<double>` is
//! excluded (CORE_INTERFACES §5). The constructor takes the device and the shim passes
//! `Device::getTarget()`, so no `Target` handle crosses the API. `getImpl` is excluded (PIMPL).

use poplar_sys::bridge::popsparse::ffi;
use poplar_sys::UniquePtr;

use super::convert::{coo_from_ffi, coo_to_ffi, csc_from_ffi, csc_to_ffi, csr_from_ffi, csr_to_ffi};
use super::storage::{CooMatrix, CscMatrix, CsrMatrix};
use super::{cache_ptr, FullyConnectedParams, MatMulParams, PlanningCache, SparsityData};
use crate::device::{Device, Target};
use crate::element::Element;
use crate::error::Error;
use crate::options::OptionFlags;

/// `popsparse::dynamic::Partitioner<float>`.
pub struct Partitioner {
    raw: UniquePtr<ffi::DynamicPartitionerF32>,
}

impl Partitioner {
    /// C++ `Partitioner(const FullyConnectedParams&, Type, const Target&, OptionFlags, PlanningCache*, std::string)`.
    pub fn new_fully_connected_target<In: Element>(
        target: &Target<'_>,
        params: &FullyConnectedParams,
        debug_name: &str,
        options: &OptionFlags,
        cache: Option<&PlanningCache>,
    ) -> Result<Self, Error> {
        // SAFETY: `cache_ptr` is null or borrowed from `cache` for this call only.
        let raw = unsafe {
            ffi::dynamic_partitioner_fc_target_f32_new(
                target.raw(),
                In::CODE,
                &params.raw,
                options.raw(),
                cache_ptr(cache),
                debug_name,
            )
        }?;
        Ok(Self { raw })
    }

    /// C++ `Partitioner(const MatMulParams&, Type, const Target&, OptionFlags, PlanningCache*, std::string)`.
    pub fn new_matmul_target<In: Element>(
        target: &Target<'_>,
        params: &MatMulParams,
        debug_name: &str,
        options: &OptionFlags,
        cache: Option<&PlanningCache>,
    ) -> Result<Self, Error> {
        // SAFETY: `cache_ptr` is null or borrowed from `cache` for this call only.
        let raw = unsafe {
            ffi::dynamic_partitioner_mm_target_f32_new(
                target.raw(),
                In::CODE,
                &params.raw,
                options.raw(),
                cache_ptr(cache),
                debug_name,
            )
        }?;
        Ok(Self { raw })
    }

    /// Partitioner for a fully connected layer; `In` is the input `poplar::Type`.
    pub fn new_fully_connected<In: Element>(
        device: &Device,
        params: &FullyConnectedParams,
        debug_name: &str,
        options: &OptionFlags,
        cache: Option<&PlanningCache>,
    ) -> Result<Self, Error> {
        // SAFETY: `cache_ptr` is null or borrowed from `cache` for this call only (see `super::cache_ptr`).
        let raw = unsafe {
            ffi::dynamic_partitioner_fc_f32_new(
                &device.inner.raw,
                In::CODE,
                &params.raw,
                options.raw(),
                cache_ptr(cache),
                debug_name,
            )
        }?;
        Ok(Self { raw })
    }

    /// Partitioner for a matmul (`MatMulParams`).
    pub fn new_matmul<In: Element>(
        device: &Device,
        params: &MatMulParams,
        debug_name: &str,
        options: &OptionFlags,
        cache: Option<&PlanningCache>,
    ) -> Result<Self, Error> {
        // SAFETY: as in `new_fully_connected`.
        let raw = unsafe {
            ffi::dynamic_partitioner_mm_f32_new(
                &device.inner.raw,
                In::CODE,
                &params.raw,
                options.raw(),
                cache_ptr(cache),
                debug_name,
            )
        }?;
        Ok(Self { raw })
    }

    /// C++ `createSparsityDataImpl(const CSCMatrix<float>&)`.
    pub fn sparsity_data_from_csc(&self, matrix: &CscMatrix<f32>) -> Result<SparsityData<f32>, Error> {
        let csc = csc_to_ffi(matrix)?;
        let data = ffi::dynamic_partitioner_csc_data(&self.raw, &csc)?;
        Ok(read_sparsity_data(&data))
    }

    /// C++ `createSparsityDataImpl(const CSRMatrix<float>&)`.
    pub fn sparsity_data_from_csr(&self, matrix: &CsrMatrix<f32>) -> Result<SparsityData<f32>, Error> {
        let csr = csr_to_ffi(matrix)?;
        let data = ffi::dynamic_partitioner_csr_data(&self.raw, &csr)?;
        Ok(read_sparsity_data(&data))
    }

    /// C++ `createSparsityDataImpl(const COOMatrix<float>&)`.
    pub fn sparsity_data_from_coo(&self, matrix: &CooMatrix<f32>) -> Result<SparsityData<f32>, Error> {
        let coo = coo_to_ffi(matrix)?;
        let data = ffi::dynamic_partitioner_coo_data(&self.raw, &coo)?;
        Ok(read_sparsity_data(&data))
    }

    /// C++ `sparsityDataImplToCOOMatrix`.
    pub fn sparsity_data_to_coo(&self, data: &SparsityData<f32>) -> Result<CooMatrix<f32>, Error> {
        let raw_data = write_sparsity_data(data)?;
        let coo = ffi::dynamic_partitioner_to_coo(&self.raw, &raw_data)?;
        Ok(coo_from_ffi(&coo))
    }

    /// C++ `sparsityDataImplToCSRMatrix`.
    pub fn sparsity_data_to_csr(&self, data: &SparsityData<f32>) -> Result<CsrMatrix<f32>, Error> {
        let raw_data = write_sparsity_data(data)?;
        let csr = ffi::dynamic_partitioner_to_csr(&self.raw, &raw_data)?;
        Ok(csr_from_ffi(&csr))
    }

    /// C++ `sparsityDataImplToCSCMatrix`.
    pub fn sparsity_data_to_csc(&self, data: &SparsityData<f32>) -> Result<CscMatrix<f32>, Error> {
        let raw_data = write_sparsity_data(data)?;
        let csc = ffi::dynamic_partitioner_to_csc(&self.raw, &raw_data)?;
        Ok(csc_from_ffi(&csc))
    }
}

fn read_sparsity_data(data: &ffi::DynamicSparsityDataF32) -> SparsityData<f32> {
    SparsityData {
        meta_info: ffi::dynamic_sparsity_data_f32_meta_info(data),
        nz_values: ffi::dynamic_sparsity_data_f32_nz_values(data),
    }
}

fn write_sparsity_data(
    data: &SparsityData<f32>,
) -> Result<UniquePtr<ffi::DynamicSparsityDataF32>, Error> {
    Ok(ffi::dynamic_sparsity_data_f32_new(&data.meta_info, &data.nz_values)?)
}
