//! Host-side sparse storage formats (`popsparse/SparseStorageFormats.hpp`). Pure Rust data. C++ objects
//! are built only inside the shim when a static matmul needs one (`static_::create_*`).
//!
//! Field names mirror the C++ members. For CSR, `row_indices` holds row offsets (numRows + 1 entries);
//! for CSC, `column_indices` holds column offsets (numColumns + 1 entries).

use crate::element::Element;

/// `popsparse::Block`: block dimensions shared by every storage format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Block {
    block_dimensions: [usize; 2],
}

impl Block {
    pub fn new(block_dimensions: [usize; 2]) -> Self {
        Self { block_dimensions }
    }

    pub fn block_dimensions(&self) -> [usize; 2] {
        self.block_dimensions
    }

    pub fn num_rows_in_block(&self) -> usize {
        self.block_dimensions[0]
    }

    pub fn num_columns_in_block(&self) -> usize {
        self.block_dimensions[1]
    }

    pub fn block_size(&self) -> usize {
        self.block_dimensions[0] * self.block_dimensions[1]
    }
}

impl Default for Block {
    fn default() -> Self {
        Self::new([1, 1])
    }
}

/// `popsparse::COOMatrix<T>`.
#[derive(Debug, Clone, PartialEq)]
pub struct CooMatrix<T: Element> {
    pub block: Block,
    pub num_rows: usize,
    pub num_columns: usize,
    pub nz_values: Vec<T>,
    pub column_indices: Vec<usize>,
    pub row_indices: Vec<usize>,
}

impl<T: Element> CooMatrix<T> {
    /// C++ `COOMatrix(nzValues, columnIndices, rowIndices, blockDimensions)`; the shape stays 0 x 0.
    pub fn new(
        nz_values: Vec<T>,
        column_indices: Vec<usize>,
        row_indices: Vec<usize>,
        block: Block,
    ) -> Self {
        Self {
            block,
            num_rows: 0,
            num_columns: 0,
            nz_values,
            column_indices,
            row_indices,
        }
    }

    /// C++ `COOMatrix(numRows, numColumns, nzValues, columnIndices, rowIndices, blockDimensions)`.
    pub fn with_shape(
        num_rows: usize,
        num_columns: usize,
        nz_values: Vec<T>,
        column_indices: Vec<usize>,
        row_indices: Vec<usize>,
        block: Block,
    ) -> Self {
        Self {
            block,
            num_rows,
            num_columns,
            nz_values,
            column_indices,
            row_indices,
        }
    }

    /// C++ `COOMatrix(blockDimensions)`: no nonzeros.
    pub fn empty(block: Block) -> Self {
        Self::new(Vec::new(), Vec::new(), Vec::new(), block)
    }
}

/// `popsparse::CSCMatrix<T>`.
#[derive(Debug, Clone, PartialEq)]
pub struct CscMatrix<T: Element> {
    pub block: Block,
    pub num_rows: usize,
    pub num_columns: usize,
    pub nz_values: Vec<T>,
    pub column_indices: Vec<usize>,
    pub row_indices: Vec<usize>,
}

impl<T: Element> CscMatrix<T> {
    /// C++ `CSCMatrix(nzValues, columnIndices, rowIndices, blockDimensions)`; the shape stays 0 x 0.
    pub fn new(
        nz_values: Vec<T>,
        column_indices: Vec<usize>,
        row_indices: Vec<usize>,
        block: Block,
    ) -> Self {
        Self {
            block,
            num_rows: 0,
            num_columns: 0,
            nz_values,
            column_indices,
            row_indices,
        }
    }

    /// C++ `CSCMatrix(numRows, numColumns, nzValues, columnIndices, rowIndices, blockDimensions)`.
    pub fn with_shape(
        num_rows: usize,
        num_columns: usize,
        nz_values: Vec<T>,
        column_indices: Vec<usize>,
        row_indices: Vec<usize>,
        block: Block,
    ) -> Self {
        Self {
            block,
            num_rows,
            num_columns,
            nz_values,
            column_indices,
            row_indices,
        }
    }

    /// C++ `CSCMatrix(blockDimensions)`: no nonzeros.
    pub fn empty(block: Block) -> Self {
        Self::new(Vec::new(), Vec::new(), Vec::new(), block)
    }
}

/// `popsparse::CSRMatrix<T>`. The static matmul shim converts it to `f32` only (see `static_`).
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix<T: Element> {
    pub block: Block,
    pub num_rows: usize,
    pub num_columns: usize,
    pub nz_values: Vec<T>,
    pub column_indices: Vec<usize>,
    pub row_indices: Vec<usize>,
}

impl<T: Element> CsrMatrix<T> {
    /// C++ `CSRMatrix(nzValues, columnIndices, rowIndices, blockDimensions)`; the shape stays 0 x 0.
    pub fn new(
        nz_values: Vec<T>,
        column_indices: Vec<usize>,
        row_indices: Vec<usize>,
        block: Block,
    ) -> Self {
        Self {
            block,
            num_rows: 0,
            num_columns: 0,
            nz_values,
            column_indices,
            row_indices,
        }
    }

    /// C++ `CSRMatrix(numRows, numColumns, nzValues, columnIndices, rowIndices, blockDimensions)`.
    pub fn with_shape(
        num_rows: usize,
        num_columns: usize,
        nz_values: Vec<T>,
        column_indices: Vec<usize>,
        row_indices: Vec<usize>,
        block: Block,
    ) -> Self {
        Self {
            block,
            num_rows,
            num_columns,
            nz_values,
            column_indices,
            row_indices,
        }
    }

    /// C++ `CSRMatrix(blockDimensions)`: no nonzeros.
    pub fn empty(block: Block) -> Self {
        Self::new(Vec::new(), Vec::new(), Vec::new(), block)
    }
}

/// `popsparse::dynamic::SparsityDataImpl<T>`: metaInfo and nonzero values of a partitioned matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct SparsityData<T: Element> {
    pub meta_info: Vec<usize>,
    pub nz_values: Vec<T>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_block_is_unit() {
        assert_eq!(Block::default().block_dimensions(), [1, 1]);
        assert_eq!(Block::default().block_size(), 1);
    }

    #[test]
    fn csr_with_shape_keeps_members() {
        let csr = CsrMatrix::with_shape(2, 3, vec![1.5_f32, -2.0], vec![0, 2], vec![0, 1, 2], Block::new([1, 1]));
        assert_eq!((csr.num_rows, csr.num_columns), (2, 3));
        assert_eq!(csr.row_indices, vec![0, 1, 2]);
        assert_eq!(csr.nz_values, vec![1.5, -2.0]);
    }

    #[test]
    fn empty_matrices_have_no_nonzeros() {
        let block = Block::new([2, 2]);
        assert!(CsrMatrix::<f32>::empty(block).nz_values.is_empty());
        assert!(CscMatrix::<f32>::empty(block).nz_values.is_empty());
        assert!(CooMatrix::<f32>::empty(block).nz_values.is_empty());
        assert_eq!(CsrMatrix::<f32>::empty(block).block.block_size(), 4);
    }
}

// Zero-filled constructors for the C++ `(numNZValues, ...)` overloads. Zero is `T::default()`, which is
// `0.0f32` for the f32 matrices Poplar exports. Shape fields stay 0 x 0, as in C++.
impl<T: Element + Default> CooMatrix<T> {
    /// C++ `COOMatrix(numNZValues, blockDimensions)`: value, row and column arrays of `num_nonzero`.
    pub fn zeroed(num_nonzero: usize, block: Block) -> Self {
        Self::new(
            vec![T::default(); num_nonzero],
            vec![0; num_nonzero],
            vec![0; num_nonzero],
            block,
        )
    }
}

impl<T: Element + Default> CscMatrix<T> {
    /// C++ `CSCMatrix(numNZValues, numColumns, blockDimensions)`: `num_nonzero` values and row indices,
    /// `num_columns + 1` column offsets.
    pub fn zeroed(num_nonzero: usize, num_columns: usize, block: Block) -> Self {
        Self::new(
            vec![T::default(); num_nonzero],
            vec![0; num_columns + 1],
            vec![0; num_nonzero],
            block,
        )
    }
}

impl<T: Element + Default> CsrMatrix<T> {
    /// C++ `CSRMatrix(numNZValues, numRows, blockDimensions)`: `num_nonzero` values and column indices,
    /// `num_rows + 1` row offsets.
    pub fn zeroed(num_nonzero: usize, num_rows: usize, block: Block) -> Self {
        Self::new(
            vec![T::default(); num_nonzero],
            vec![0; num_nonzero],
            vec![0; num_rows + 1],
            block,
        )
    }
}

#[cfg(test)]
mod zeroed_tests {
    use super::*;

    #[test]
    fn zeroed_coo_has_matching_array_lengths() {
        let m = CooMatrix::<f32>::zeroed(3, Block::default());
        assert_eq!(m.nz_values, vec![0.0_f32; 3]);
        assert_eq!(m.column_indices, vec![0; 3]);
        assert_eq!(m.row_indices, vec![0; 3]);
        assert_eq!((m.num_rows, m.num_columns), (0, 0));
    }

    #[test]
    fn zeroed_csc_column_offsets_are_num_columns_plus_one() {
        let m = CscMatrix::<f32>::zeroed(2, 4, Block::new([2, 2]));
        assert_eq!(m.column_indices.len(), 5);
        assert_eq!(m.row_indices.len(), 2);
        assert_eq!(m.nz_values, vec![0.0_f32; 2]);
    }

    #[test]
    fn zeroed_csr_row_offsets_are_num_rows_plus_one() {
        let m = CsrMatrix::<f32>::zeroed(2, 4, Block::default());
        assert_eq!(m.row_indices.len(), 5);
        assert_eq!(m.column_indices.len(), 2);
        assert_eq!(m.block.block_size(), 1);
    }
}
