//! Host <-> FFI conversions for `f32` CSR, CSC and COO matrices. C++ objects exist only inside these calls.

use poplar_sys::bridge::popsparse::ffi;
use poplar_sys::UniquePtr;

use super::storage::{Block, CooMatrix, CscMatrix, CsrMatrix};
use crate::error::Error;

pub(crate) fn csr_to_ffi(csr: &CsrMatrix<f32>) -> Result<UniquePtr<ffi::CsrMatrixF32>, Error> {
    let [block_rows, block_cols] = csr.block.block_dimensions();
    Ok(ffi::static_csr_f32_new(
        csr.num_rows,
        csr.num_columns,
        &csr.nz_values,
        &csr.column_indices,
        &csr.row_indices,
        block_rows,
        block_cols,
    )?)
}

pub(crate) fn csc_to_ffi(csc: &CscMatrix<f32>) -> Result<UniquePtr<ffi::CscMatrixF32>, Error> {
    let [block_rows, block_cols] = csc.block.block_dimensions();
    Ok(ffi::csc_f32_new(
        csc.num_rows,
        csc.num_columns,
        &csc.nz_values,
        &csc.column_indices,
        &csc.row_indices,
        block_rows,
        block_cols,
    )?)
}

pub(crate) fn coo_to_ffi(coo: &CooMatrix<f32>) -> Result<UniquePtr<ffi::CooMatrixF32>, Error> {
    let [block_rows, block_cols] = coo.block.block_dimensions();
    Ok(ffi::coo_f32_new(
        coo.num_rows,
        coo.num_columns,
        &coo.nz_values,
        &coo.column_indices,
        &coo.row_indices,
        block_rows,
        block_cols,
    )?)
}

pub(crate) fn csr_from_ffi(raw: &ffi::CsrMatrixF32) -> CsrMatrix<f32> {
    CsrMatrix::with_shape(
        ffi::csr_f32_num_rows(raw),
        ffi::csr_f32_num_columns(raw),
        ffi::csr_f32_nz_values(raw),
        ffi::csr_f32_column_indices(raw),
        ffi::csr_f32_row_indices(raw),
        Block::new([ffi::csr_f32_block_rows(raw), ffi::csr_f32_block_cols(raw)]),
    )
}

pub(crate) fn csc_from_ffi(raw: &ffi::CscMatrixF32) -> CscMatrix<f32> {
    CscMatrix::with_shape(
        ffi::csc_f32_num_rows(raw),
        ffi::csc_f32_num_columns(raw),
        ffi::csc_f32_nz_values(raw),
        ffi::csc_f32_column_indices(raw),
        ffi::csc_f32_row_indices(raw),
        Block::new([ffi::csc_f32_block_rows(raw), ffi::csc_f32_block_cols(raw)]),
    )
}

pub(crate) fn coo_from_ffi(raw: &ffi::CooMatrixF32) -> CooMatrix<f32> {
    CooMatrix::with_shape(
        ffi::coo_f32_num_rows(raw),
        ffi::coo_f32_num_columns(raw),
        ffi::coo_f32_nz_values(raw),
        ffi::coo_f32_column_indices(raw),
        ffi::coo_f32_row_indices(raw),
        Block::new([ffi::coo_f32_block_rows(raw), ffi::coo_f32_block_cols(raw)]),
    )
}
