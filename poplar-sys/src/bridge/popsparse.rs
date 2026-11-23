//! PopSparse bridge. Core types are re-imported from the core `ffi` module
//! (`poplar/CORE_INTERFACES.md` §1). Each declaration mirrors one function in `shim/popsparse.h`.

#[cxx::bridge(namespace = "poplar_shim::popsparse")]
pub mod ffi {
    unsafe extern "C++" {
        include!("error.h");
        include!("popsparse.h");

        #[namespace = "poplar"]
        type Graph = crate::ffi::Graph;
        #[namespace = "poplar"]
        type Tensor = crate::ffi::Tensor;
        #[namespace = "poplar"]
        type OptionFlags = crate::ffi::OptionFlags;
        #[namespace = "poplar::program"]
        type Sequence = crate::ffi::Sequence;

        #[namespace = "popsparse::dynamic"]
        type PlanningCache;
        #[namespace = "popsparse::dynamic"]
        type FullyConnectedParams;
        #[namespace = "popsparse::dynamic"]
        type MatMulParams;
        #[namespace = "popsparse::dynamic"]
        type SparseTensor;

        #[namespace = "popsparse::static_"]
        #[cxx_name = "PlanningCache"]
        type StaticPlanningCache;
        #[namespace = "popsparse::static_"]
        #[cxx_name = "MatMulParams"]
        type StaticMatMulParams;
        #[namespace = "popsparse::static_"]
        #[cxx_name = "SparseTensor"]
        type StaticSparseTensor;

        type CsrMatrixF32;

        #[namespace = "popsparse::experimental"]
        type BSMatMulParams;

        fn add_codelets(graph: Pin<&mut Graph>) -> Result<()>;

        fn planning_cache_new() -> Result<UniquePtr<PlanningCache>>;
        fn static_planning_cache_new() -> Result<UniquePtr<StaticPlanningCache>>;

        fn fc_params_with_nz_ratio(
            block_rows: usize,
            block_cols: usize,
            nz_ratio: f64,
            batch_size: usize,
            num_groups: usize,
            input_channels: usize,
            output_channels: usize,
        ) -> Result<UniquePtr<FullyConnectedParams>>;
        fn fc_params_with_num_nonzero(
            block_rows: usize,
            block_cols: usize,
            num_nonzero: usize,
            batch_size: usize,
            num_groups: usize,
            input_channels: usize,
            output_channels: usize,
        ) -> Result<UniquePtr<FullyConnectedParams>>;
        fn fc_params_batch_size(p: &FullyConnectedParams) -> usize;
        fn fc_params_num_groups(p: &FullyConnectedParams) -> usize;
        fn fc_params_input_channels(p: &FullyConnectedParams) -> usize;
        fn fc_params_output_channels(p: &FullyConnectedParams) -> usize;
        fn fc_params_input_channels_per_group(p: &FullyConnectedParams) -> usize;
        fn fc_params_output_channels_per_group(p: &FullyConnectedParams) -> usize;
        fn fc_params_nz_ratio(p: &FullyConnectedParams) -> Result<f64>;
        fn fc_params_num_nonzero_values(p: &FullyConnectedParams) -> Result<usize>;
        fn fc_params_eq(a: &FullyConnectedParams, b: &FullyConnectedParams) -> bool;
        fn fc_params_lt(a: &FullyConnectedParams, b: &FullyConnectedParams) -> bool;

        fn mm_params_with_nz_ratio(
            block_rows: usize,
            block_cols: usize,
            nz_ratio: f64,
            num_groups: usize,
            m: usize,
            k: usize,
            n: usize,
        ) -> Result<UniquePtr<MatMulParams>>;
        fn mm_params_with_num_nonzero(
            block_rows: usize,
            block_cols: usize,
            num_nonzero: usize,
            num_groups: usize,
            m: usize,
            k: usize,
            n: usize,
        ) -> Result<UniquePtr<MatMulParams>>;
        fn mm_params_num_groups(p: &MatMulParams) -> usize;
        fn mm_params_m(p: &MatMulParams) -> usize;
        fn mm_params_k(p: &MatMulParams) -> usize;
        fn mm_params_n(p: &MatMulParams) -> usize;
        fn mm_params_nz_ratio(p: &MatMulParams) -> Result<f64>;
        fn mm_params_num_nonzero_values(p: &MatMulParams) -> Result<usize>;
        fn mm_params_eq(a: &MatMulParams, b: &MatMulParams) -> bool;
        fn mm_params_lt(a: &MatMulParams, b: &MatMulParams) -> bool;

        fn static_mm_params_for_sparse_dense(
            num_groups: usize,
            m: usize,
            k: usize,
            n: usize,
        ) -> Result<UniquePtr<StaticMatMulParams>>;
        fn static_mm_params_for_dense_sparse(
            num_groups: usize,
            n: usize,
            k: usize,
            m: usize,
        ) -> Result<UniquePtr<StaticMatMulParams>>;
        fn static_mm_params_num_groups(p: &StaticMatMulParams) -> usize;
        fn static_mm_params_m(p: &StaticMatMulParams) -> usize;
        fn static_mm_params_k(p: &StaticMatMulParams) -> usize;
        fn static_mm_params_n(p: &StaticMatMulParams) -> usize;
        fn static_mm_params_is_transposed(p: &StaticMatMulParams) -> bool;
        fn static_mm_params_eq(a: &StaticMatMulParams, b: &StaticMatMulParams) -> bool;
        fn static_mm_params_lt(a: &StaticMatMulParams, b: &StaticMatMulParams) -> bool;

        fn sparse_tensor_new(meta_info: &Tensor, nz_values: &Tensor) -> Result<UniquePtr<SparseTensor>>;
        fn sparse_tensor_copy(t: &SparseTensor) -> Result<UniquePtr<SparseTensor>>;
        fn sparse_tensor_meta_info(t: &SparseTensor) -> Result<UniquePtr<Tensor>>;
        fn sparse_tensor_nz_values(t: &SparseTensor) -> Result<UniquePtr<Tensor>>;
        fn static_sparse_tensor_new(nz_values: &Tensor) -> Result<UniquePtr<StaticSparseTensor>>;
        fn static_sparse_tensor_copy(t: &StaticSparseTensor) -> Result<UniquePtr<StaticSparseTensor>>;
        fn static_sparse_tensor_nz_values(t: &StaticSparseTensor) -> Result<UniquePtr<Tensor>>;

        unsafe fn create_sparse_dense_matmul_lhs(
            graph: Pin<&mut Graph>,
            element_code: u8,
            params: &MatMulParams,
            debug_name: &str,
            options: &OptionFlags,
            cache: *const PlanningCache,
        ) -> Result<UniquePtr<SparseTensor>>;
        unsafe fn create_sparse_dense_matmul_rhs(
            graph: Pin<&mut Graph>,
            element_code: u8,
            params: &MatMulParams,
            debug_name: &str,
            options: &OptionFlags,
            cache: *const PlanningCache,
        ) -> Result<UniquePtr<Tensor>>;
        unsafe fn sparse_dense_matmul(
            graph: Pin<&mut Graph>,
            lhs: &SparseTensor,
            rhs: &Tensor,
            prog: Pin<&mut Sequence>,
            transpose_lhs: bool,
            transpose_rhs: bool,
            debug_name: &str,
            options: &OptionFlags,
            cache: *const PlanningCache,
        ) -> Result<UniquePtr<Tensor>>;

        unsafe fn create_fc_weights(
            graph: Pin<&mut Graph>,
            element_code: u8,
            params: &FullyConnectedParams,
            debug_name: &str,
            options: &OptionFlags,
            cache: *const PlanningCache,
        ) -> Result<UniquePtr<SparseTensor>>;
        unsafe fn create_fc_input(
            graph: Pin<&mut Graph>,
            element_code: u8,
            params: &FullyConnectedParams,
            debug_name: &str,
            options: &OptionFlags,
            cache: *const PlanningCache,
        ) -> Result<UniquePtr<Tensor>>;
        unsafe fn fc_fwd(
            graph: Pin<&mut Graph>,
            weights: &SparseTensor,
            activations: &Tensor,
            params: &FullyConnectedParams,
            prog: Pin<&mut Sequence>,
            debug_name: &str,
            options: &OptionFlags,
            cache: *const PlanningCache,
        ) -> Result<UniquePtr<Tensor>>;
        unsafe fn fc_grad_a(
            graph: Pin<&mut Graph>,
            weights: &SparseTensor,
            gradients: &Tensor,
            params: &FullyConnectedParams,
            prog: Pin<&mut Sequence>,
            debug_name: &str,
            options: &OptionFlags,
            cache: *const PlanningCache,
        ) -> Result<UniquePtr<Tensor>>;
        unsafe fn fc_sparse_grad_w(
            graph: Pin<&mut Graph>,
            sparsity_meta_info: &Tensor,
            grad_a: &Tensor,
            activations: &Tensor,
            params: &FullyConnectedParams,
            prog: Pin<&mut Sequence>,
            debug_name: &str,
            options: &OptionFlags,
            cache: *const PlanningCache,
        ) -> Result<UniquePtr<Tensor>>;
        unsafe fn fc_dense_grad_w_serial_splits(
            graph: &Graph,
            element_code: u8,
            params: &FullyConnectedParams,
            options: &OptionFlags,
            cache: *const PlanningCache,
            out: &mut [u32],
        ) -> Result<()>;

        fn create_indices_tensor(
            graph: Pin<&mut Graph>,
            params: &FullyConnectedParams,
            num_indices: usize,
            debug_name: &str,
            options: &OptionFlags,
        ) -> Result<UniquePtr<Tensor>>;
        unsafe fn create_slice_tensor(
            graph: Pin<&mut Graph>,
            element_code: u8,
            params: &FullyConnectedParams,
            num_indices: usize,
            debug_name: &str,
            options: &OptionFlags,
            cache: *const PlanningCache,
        ) -> Result<UniquePtr<Tensor>>;
        unsafe fn embedding_slice(
            graph: Pin<&mut Graph>,
            table: &SparseTensor,
            indices: &Tensor,
            prog: Pin<&mut Sequence>,
            params: &FullyConnectedParams,
            debug_name: &str,
            options: &OptionFlags,
            cache: *const PlanningCache,
        ) -> Result<UniquePtr<Tensor>>;
        unsafe fn embedding_update_add(
            graph: Pin<&mut Graph>,
            table: &SparseTensor,
            slices: &Tensor,
            indices: &Tensor,
            scale: &Tensor,
            prog: Pin<&mut Sequence>,
            params: &FullyConnectedParams,
            debug_name: &str,
            options: &OptionFlags,
            cache: *const PlanningCache,
        ) -> Result<()>;

        fn static_csr_f32_new(
            num_rows: usize,
            num_columns: usize,
            nz_values: &[f32],
            column_indices: &[usize],
            row_indices: &[usize],
            block_rows: usize,
            block_cols: usize,
        ) -> Result<UniquePtr<CsrMatrixF32>>;
        unsafe fn static_create_sparse_dense_matmul_lhs(
            graph: Pin<&mut Graph>,
            element_code: u8,
            params: &StaticMatMulParams,
            csr: &CsrMatrixF32,
            debug_name: &str,
            options: &OptionFlags,
            cache: *const StaticPlanningCache,
        ) -> Result<UniquePtr<StaticSparseTensor>>;
        unsafe fn static_create_sparse_dense_matmul_rhs(
            graph: Pin<&mut Graph>,
            element_code: u8,
            params: &StaticMatMulParams,
            csr: &CsrMatrixF32,
            debug_name: &str,
            options: &OptionFlags,
            cache: *const StaticPlanningCache,
        ) -> Result<UniquePtr<Tensor>>;
        unsafe fn static_create_dense_sparse_matmul_rhs(
            graph: Pin<&mut Graph>,
            element_code: u8,
            params: &StaticMatMulParams,
            csr: &CsrMatrixF32,
            debug_name: &str,
            options: &OptionFlags,
            cache: *const StaticPlanningCache,
        ) -> Result<UniquePtr<StaticSparseTensor>>;
        unsafe fn static_create_dense_sparse_matmul_lhs(
            graph: Pin<&mut Graph>,
            element_code: u8,
            params: &StaticMatMulParams,
            csr: &CsrMatrixF32,
            debug_name: &str,
            options: &OptionFlags,
            cache: *const StaticPlanningCache,
        ) -> Result<UniquePtr<Tensor>>;
        unsafe fn static_sparse_dense_matmul(
            graph: Pin<&mut Graph>,
            lhs: &StaticSparseTensor,
            rhs: &Tensor,
            prog: Pin<&mut Sequence>,
            transpose_lhs: bool,
            transpose_rhs: bool,
            debug_name: &str,
            options: &OptionFlags,
            cache: *const StaticPlanningCache,
        ) -> Result<UniquePtr<Tensor>>;
        unsafe fn static_dense_sparse_matmul(
            graph: Pin<&mut Graph>,
            lhs: &Tensor,
            rhs: &StaticSparseTensor,
            prog: Pin<&mut Sequence>,
            transpose_lhs: bool,
            transpose_rhs: bool,
            debug_name: &str,
            options: &OptionFlags,
            cache: *const StaticPlanningCache,
        ) -> Result<UniquePtr<Tensor>>;

        fn bs_matmul_params_rhs_sparse(
            dim: &[i32],
            block_size: &[i32],
            rhs_sparsity: &[u8],
            rhs_need_transpose: bool,
            in_code: u8,
            out_code: u8,
            partial_code: u8,
            num_groups: u32,
        ) -> Result<UniquePtr<BSMatMulParams>>;
        fn bs_matmul_params_res_sparse(
            dim: &[i32],
            block_size: &[i32],
            res_sparsity: &[u8],
            in_code: u8,
            out_code: u8,
            partial_code: u8,
            sub_block_mask: u8,
            num_groups: u32,
        ) -> Result<UniquePtr<BSMatMulParams>>;
        fn bs_matmul_input_lhs(
            graph: Pin<&mut Graph>,
            params: &BSMatMulParams,
            debug_name: &str,
            options: &OptionFlags,
        ) -> Result<UniquePtr<Tensor>>;
        fn bs_matmul_input_rhs(
            graph: Pin<&mut Graph>,
            params: &BSMatMulParams,
            debug_name: &str,
            options: &OptionFlags,
        ) -> Result<UniquePtr<Tensor>>;
        fn bs_matmul(
            graph: Pin<&mut Graph>,
            params: &BSMatMulParams,
            prog: Pin<&mut Sequence>,
            lhs: &Tensor,
            rhs: &Tensor,
            options: &OptionFlags,
            debug_name: &str,
        ) -> Result<UniquePtr<Tensor>>;
        fn bs_softmax(
            graph: Pin<&mut Graph>,
            sparse: &Tensor,
            dim: &[i32],
            block_size: &[i32],
            sparsity: &[u8],
            sub_block_mask: u8,
            num_groups: u32,
            prog: Pin<&mut Sequence>,
            debug_name: &str,
        ) -> Result<UniquePtr<Tensor>>;
        fn bs_softmax_in_place(
            graph: Pin<&mut Graph>,
            sparse: &Tensor,
            dim: &[i32],
            block_size: &[i32],
            sparsity: &[u8],
            sub_block_mask: u8,
            num_groups: u32,
            prog: Pin<&mut Sequence>,
            debug_name: &str,
        ) -> Result<()>;
        fn bs_softmax_grad(
            graph: Pin<&mut Graph>,
            sparse_out: &Tensor,
            sparse_out_grad: &Tensor,
            dim: &[i32],
            block_size: &[i32],
            sparsity: &[u8],
            prog: Pin<&mut Sequence>,
            debug_name: &str,
        ) -> Result<UniquePtr<Tensor>>;

        // ---- Round 2 ----

        #[namespace = "poplar"]
        type Device = crate::ffi::Device;
        // Cross-bridge alias of the poplin opaque type (poplin bridge, `poplin::PlanningCache`).
        #[namespace = "poplin"]
        #[cxx_name = "PlanningCache"]
        type PoplinPlanningCache = crate::bridge::poplin::ffi::PlanningCache;

        type CooMatrixF32;
        type CscMatrixF32;
        type DynamicSparsityDataF32;
        type StaticSparsityDataF32;
        type DynamicPartitionerF32;
        type StaticPartitionerF32;

        unsafe fn planning_cache_from_poplin(cache: *const PoplinPlanningCache) -> Result<UniquePtr<PlanningCache>>;

        fn sparsity_params_eq(a_block_rows: usize, a_block_cols: usize, b_block_rows: usize, b_block_cols: usize) -> bool;
        fn sparsity_params_lt(a_block_rows: usize, a_block_cols: usize, b_block_rows: usize, b_block_cols: usize) -> bool;
        fn sparsity_params_to_string(block_rows: usize, block_cols: usize) -> Result<String>;
        fn sparsity_type_to_string(code: u8) -> Result<String>;
        fn sparsity_structure_to_string(code: u8) -> Result<String>;
        fn fc_params_to_string(p: &FullyConnectedParams) -> Result<String>;
        fn mm_params_to_string(p: &MatMulParams) -> Result<String>;
        fn static_mm_params_to_string(p: &StaticMatMulParams) -> Result<String>;

        fn coo_f32_new(
            num_rows: usize,
            num_columns: usize,
            nz_values: &[f32],
            column_indices: &[usize],
            row_indices: &[usize],
            block_rows: usize,
            block_cols: usize,
        ) -> Result<UniquePtr<CooMatrixF32>>;
        fn csc_f32_new(
            num_rows: usize,
            num_columns: usize,
            nz_values: &[f32],
            column_indices: &[usize],
            row_indices: &[usize],
            block_rows: usize,
            block_cols: usize,
        ) -> Result<UniquePtr<CscMatrixF32>>;

        fn csr_f32_num_rows(m: &CsrMatrixF32) -> usize;
        fn csr_f32_num_columns(m: &CsrMatrixF32) -> usize;
        fn csr_f32_block_rows(m: &CsrMatrixF32) -> usize;
        fn csr_f32_block_cols(m: &CsrMatrixF32) -> usize;
        fn csr_f32_nz_values(m: &CsrMatrixF32) -> Vec<f32>;
        fn csr_f32_column_indices(m: &CsrMatrixF32) -> Vec<usize>;
        fn csr_f32_row_indices(m: &CsrMatrixF32) -> Vec<usize>;
        fn csc_f32_num_rows(m: &CscMatrixF32) -> usize;
        fn csc_f32_num_columns(m: &CscMatrixF32) -> usize;
        fn csc_f32_block_rows(m: &CscMatrixF32) -> usize;
        fn csc_f32_block_cols(m: &CscMatrixF32) -> usize;
        fn csc_f32_nz_values(m: &CscMatrixF32) -> Vec<f32>;
        fn csc_f32_column_indices(m: &CscMatrixF32) -> Vec<usize>;
        fn csc_f32_row_indices(m: &CscMatrixF32) -> Vec<usize>;
        fn coo_f32_num_rows(m: &CooMatrixF32) -> usize;
        fn coo_f32_num_columns(m: &CooMatrixF32) -> usize;
        fn coo_f32_block_rows(m: &CooMatrixF32) -> usize;
        fn coo_f32_block_cols(m: &CooMatrixF32) -> usize;
        fn coo_f32_nz_values(m: &CooMatrixF32) -> Vec<f32>;
        fn coo_f32_column_indices(m: &CooMatrixF32) -> Vec<usize>;
        fn coo_f32_row_indices(m: &CooMatrixF32) -> Vec<usize>;

        fn dynamic_sparsity_data_f32_new(meta_info: &[usize], nz_values: &[f32]) -> Result<UniquePtr<DynamicSparsityDataF32>>;
        fn dynamic_sparsity_data_f32_meta_info(d: &DynamicSparsityDataF32) -> Vec<usize>;
        fn dynamic_sparsity_data_f32_nz_values(d: &DynamicSparsityDataF32) -> Vec<f32>;
        fn static_sparsity_data_f32_new(nz_values: &[f32]) -> Result<UniquePtr<StaticSparsityDataF32>>;
        fn static_sparsity_data_f32_nz_values(d: &StaticSparsityDataF32) -> Vec<f32>;

        unsafe fn dynamic_partitioner_fc_f32_new(
            device: &Device,
            element_code: u8,
            params: &FullyConnectedParams,
            options: &OptionFlags,
            cache: *const PlanningCache,
            name: &str,
        ) -> Result<UniquePtr<DynamicPartitionerF32>>;
        unsafe fn dynamic_partitioner_mm_f32_new(
            device: &Device,
            element_code: u8,
            params: &MatMulParams,
            options: &OptionFlags,
            cache: *const PlanningCache,
            name: &str,
        ) -> Result<UniquePtr<DynamicPartitionerF32>>;
        unsafe fn static_partitioner_mm_f32_new(
            device: &Device,
            element_code: u8,
            params: &StaticMatMulParams,
            options: &OptionFlags,
            cache: *const StaticPlanningCache,
            name: &str,
        ) -> Result<UniquePtr<StaticPartitionerF32>>;

        fn dynamic_partitioner_csc_data(p: &DynamicPartitionerF32, m: &CscMatrixF32) -> Result<UniquePtr<DynamicSparsityDataF32>>;
        fn dynamic_partitioner_csr_data(p: &DynamicPartitionerF32, m: &CsrMatrixF32) -> Result<UniquePtr<DynamicSparsityDataF32>>;
        fn dynamic_partitioner_coo_data(p: &DynamicPartitionerF32, m: &CooMatrixF32) -> Result<UniquePtr<DynamicSparsityDataF32>>;
        fn dynamic_partitioner_to_coo(p: &DynamicPartitionerF32, d: &DynamicSparsityDataF32) -> Result<UniquePtr<CooMatrixF32>>;
        fn dynamic_partitioner_to_csr(p: &DynamicPartitionerF32, d: &DynamicSparsityDataF32) -> Result<UniquePtr<CsrMatrixF32>>;
        fn dynamic_partitioner_to_csc(p: &DynamicPartitionerF32, d: &DynamicSparsityDataF32) -> Result<UniquePtr<CscMatrixF32>>;
        fn static_partitioner_csc_data(p: &StaticPartitionerF32, m: &CscMatrixF32) -> Result<UniquePtr<StaticSparsityDataF32>>;
        fn static_partitioner_csr_data(p: &StaticPartitionerF32, m: &CsrMatrixF32) -> Result<UniquePtr<StaticSparsityDataF32>>;
        fn static_partitioner_coo_data(p: &StaticPartitionerF32, m: &CooMatrixF32) -> Result<UniquePtr<StaticSparsityDataF32>>;
        fn static_partitioner_to_coo(p: &StaticPartitionerF32, d: &StaticSparsityDataF32) -> Result<UniquePtr<CooMatrixF32>>;
        fn static_partitioner_to_csr(p: &StaticPartitionerF32, d: &StaticSparsityDataF32) -> Result<UniquePtr<CsrMatrixF32>>;
        fn static_partitioner_to_csc(p: &StaticPartitionerF32, d: &StaticSparsityDataF32) -> Result<UniquePtr<CscMatrixF32>>;

        // poputil::TensorMetaData (poputil bridge opaque type; C++ name equals the alias name).
        #[namespace = "poputil"]
        type TensorMetaData = crate::bridge::poputil::ffi::TensorMetaData;
        fn sparse_tensor_new_with_meta(meta_info: &Tensor, nz_values: &Tensor, op_meta_data: &TensorMetaData) -> Result<UniquePtr<SparseTensor>>;
        fn sparse_tensor_op_meta_data(t: &SparseTensor) -> Result<UniquePtr<TensorMetaData>>;

        // Core Target (`Target::raw()`), re-imported as in CORE_INTERFACES.md §1.
        #[namespace = "poplar"]
        type Target = crate::ffi::Target;
        unsafe fn dynamic_partitioner_fc_target_f32_new(target: &Target, element_code: u8, params: &FullyConnectedParams, options: &OptionFlags, cache: *const PlanningCache, name: &str) -> Result<UniquePtr<DynamicPartitionerF32>>;
        unsafe fn dynamic_partitioner_mm_target_f32_new(target: &Target, element_code: u8, params: &MatMulParams, options: &OptionFlags, cache: *const PlanningCache, name: &str) -> Result<UniquePtr<DynamicPartitionerF32>>;
        unsafe fn static_partitioner_mm_target_f32_new(target: &Target, element_code: u8, params: &StaticMatMulParams, options: &OptionFlags, cache: *const StaticPlanningCache, name: &str) -> Result<UniquePtr<StaticPartitionerF32>>;
        fn static_sparse_tensor_new_with_meta(nz_values: &Tensor, op_meta_data: &TensorMetaData) -> Result<UniquePtr<StaticSparseTensor>>;
        fn static_sparse_tensor_op_meta_data(t: &StaticSparseTensor) -> Result<UniquePtr<TensorMetaData>>;
    }
}
