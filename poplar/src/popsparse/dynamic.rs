//! `popsparse::dynamic` safe API: planning cache, sparse tensors, fully connected and matmul parameters,
//! and the matmul, fully connected and embedding builders. Scalars are read from the C++ object.
//!
//! Every `unsafe` call passes a planning-cache pointer from `cache_ptr` / `poplin_cache_ptr` (mod.rs): it is
//! null or borrowed from an `Option<&PlanningCache>` that is alive for the whole call.

use std::cmp::Ordering;
use std::fmt;
use std::marker::PhantomData;

use poplar_sys::bridge::popsparse::ffi;
use poplar_sys::UniquePtr;

use super::{cache_ptr, check_graph, cpp_ordering, poplin_cache_ptr, write_cpp_text, SparsityParams};
use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, GraphCell, Tensor};
use crate::options::OptionFlags;
use crate::poplin;
use crate::poputil;
use crate::program::Sequence;

/// `popsparse::dynamic::PlanningCache`. Poplar's `PlanningCache(poplin::PlanningCache*)` may keep the
/// poplin pointer, so the lifetime `'a` ties this cache to the poplin cache it was built from.
pub struct PlanningCache<'a> {
    pub(crate) raw: UniquePtr<ffi::PlanningCache>,
    _poplin: PhantomData<&'a poplin::PlanningCache>,
}

impl PlanningCache<'static> {
    pub fn new() -> Result<Self, Error> {
        Ok(Self {
            raw: ffi::planning_cache_new()?,
            _poplin: PhantomData,
        })
    }
}

impl<'a> PlanningCache<'a> {
    /// `PlanningCache(poplin::PlanningCache*)`. `None` passes a null pointer, as C++ allows.
    pub fn from_poplin(cache: Option<&'a poplin::PlanningCache>) -> Result<Self, Error> {
        // SAFETY: `poplin_cache_ptr` is null or borrowed from `cache` (lifetime 'a), which outlives `Self`.
        let raw = unsafe { ffi::planning_cache_from_poplin(poplin_cache_ptr(cache)) }?;
        Ok(Self {
            raw,
            _poplin: PhantomData,
        })
    }
}

/// `popsparse::dynamic::SparseTensor`: the metaInfo and nonzero-value tensors of one sparse operand.
pub struct SparseTensor {
    pub(crate) graph: GraphCell,
    pub(crate) raw: UniquePtr<ffi::SparseTensor>,
}

impl SparseTensor {
    /// Binds existing metaInfo and nonzero tensors; opMetaData takes the C++ default.
    pub fn new(meta_info: &Tensor, nz_values: &Tensor) -> Result<Self, Error> {
        check_graph(&meta_info.graph, &[&nz_values.graph])?;
        Ok(Self {
            graph: meta_info.graph.clone(),
            raw: ffi::sparse_tensor_new(&meta_info.raw, &nz_values.raw)?,
        })
    }

    /// C++ `SparseTensor(metaInfo, nzValues, opMetaData)`: the opMetaData is copied into the tensor.
    pub fn with_op_meta_data(
        meta_info: &Tensor,
        nz_values: &Tensor,
        op_meta_data: &poputil::TensorMetaData,
    ) -> Result<Self, Error> {
        check_graph(&meta_info.graph, &[&nz_values.graph])?;
        Ok(Self {
            graph: meta_info.graph.clone(),
            raw: ffi::sparse_tensor_new_with_meta(&meta_info.raw, &nz_values.raw, &op_meta_data.raw)?,
        })
    }

    /// C++ `getOpMetaData()`, returned as a copy.
    pub fn op_meta_data(&self) -> Result<poputil::TensorMetaData, Error> {
        Ok(poputil::TensorMetaData {
            raw: ffi::sparse_tensor_op_meta_data(&self.raw)?,
        })
    }

    /// C++ copy constructor: a new handle to the same tensors.
    pub fn duplicate(&self) -> Result<Self, Error> {
        Ok(Self {
            graph: self.graph.clone(),
            raw: ffi::sparse_tensor_copy(&self.raw)?,
        })
    }

    pub fn meta_info(&self) -> Result<Tensor, Error> {
        Ok(Tensor {
            graph: self.graph.clone(),
            raw: ffi::sparse_tensor_meta_info(&self.raw)?,
        })
    }

    pub fn nz_values(&self) -> Result<Tensor, Error> {
        Ok(Tensor {
            graph: self.graph.clone(),
            raw: ffi::sparse_tensor_nz_values(&self.raw)?,
        })
    }
}

/// `popsparse::dynamic::FullyConnectedParams`. `==` and `<` call the C++ operators; `!=` is `!(==)`.
pub struct FullyConnectedParams {
    sparsity: SparsityParams,
    pub(crate) raw: UniquePtr<ffi::FullyConnectedParams>,
}

impl FullyConnectedParams {
    pub fn with_nz_ratio(
        sparsity: SparsityParams,
        nz_ratio: f64,
        batch_size: usize,
        num_groups: usize,
        input_channels: usize,
        output_channels: usize,
    ) -> Result<Self, Error> {
        let [rows, cols] = sparsity.block_dimensions();
        let raw = ffi::fc_params_with_nz_ratio(
            rows,
            cols,
            nz_ratio,
            batch_size,
            num_groups,
            input_channels,
            output_channels,
        )?;
        Ok(Self { sparsity, raw })
    }

    pub fn with_num_nonzero_values(
        sparsity: SparsityParams,
        num_nonzero: usize,
        batch_size: usize,
        num_groups: usize,
        input_channels: usize,
        output_channels: usize,
    ) -> Result<Self, Error> {
        let [rows, cols] = sparsity.block_dimensions();
        let raw = ffi::fc_params_with_num_nonzero(
            rows,
            cols,
            num_nonzero,
            batch_size,
            num_groups,
            input_channels,
            output_channels,
        )?;
        Ok(Self { sparsity, raw })
    }

    pub fn sparsity(&self) -> SparsityParams {
        self.sparsity
    }

    pub fn batch_size(&self) -> usize {
        ffi::fc_params_batch_size(&self.raw)
    }

    pub fn num_groups(&self) -> usize {
        ffi::fc_params_num_groups(&self.raw)
    }

    /// `getInputChannels()`: groups times input channels per group.
    pub fn input_channels(&self) -> usize {
        ffi::fc_params_input_channels(&self.raw)
    }

    /// `getOutputChannels()`: groups times output channels per group.
    pub fn output_channels(&self) -> usize {
        ffi::fc_params_output_channels(&self.raw)
    }

    pub fn input_channels_per_group(&self) -> usize {
        ffi::fc_params_input_channels_per_group(&self.raw)
    }

    pub fn output_channels_per_group(&self) -> usize {
        ffi::fc_params_output_channels_per_group(&self.raw)
    }

    pub fn nz_ratio(&self) -> Result<f64, Error> {
        Ok(ffi::fc_params_nz_ratio(&self.raw)?)
    }

    pub fn num_nonzero_values(&self) -> Result<usize, Error> {
        Ok(ffi::fc_params_num_nonzero_values(&self.raw)?)
    }

    /// C++ `operator<<(std::ostream&, const FullyConnectedParams&)`.
    pub fn to_cpp_string(&self) -> Result<String, Error> {
        Ok(ffi::fc_params_to_string(&self.raw)?)
    }
}

impl PartialEq for FullyConnectedParams {
    fn eq(&self, other: &Self) -> bool {
        ffi::fc_params_eq(&self.raw, &other.raw)
    }
}

impl PartialOrd for FullyConnectedParams {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        cpp_ordering(self == other, ffi::fc_params_lt(&self.raw, &other.raw))
    }
}

impl fmt::Display for FullyConnectedParams {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_cpp_text(f, self.to_cpp_string())
    }
}

/// `popsparse::dynamic::MatMulParams`. `==` and `<` call the C++ operators; `!=` is `!(==)`.
pub struct MatMulParams {
    sparsity: SparsityParams,
    pub(crate) raw: UniquePtr<ffi::MatMulParams>,
}

impl MatMulParams {
    pub fn with_nz_ratio(
        sparsity: SparsityParams,
        nz_ratio: f64,
        num_groups: usize,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Self, Error> {
        let [rows, cols] = sparsity.block_dimensions();
        let raw = ffi::mm_params_with_nz_ratio(rows, cols, nz_ratio, num_groups, m, k, n)?;
        Ok(Self { sparsity, raw })
    }

    pub fn with_num_nonzero_values(
        sparsity: SparsityParams,
        num_nonzero: usize,
        num_groups: usize,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Self, Error> {
        let [rows, cols] = sparsity.block_dimensions();
        let raw = ffi::mm_params_with_num_nonzero(rows, cols, num_nonzero, num_groups, m, k, n)?;
        Ok(Self { sparsity, raw })
    }

    pub fn sparsity(&self) -> SparsityParams {
        self.sparsity
    }

    pub fn num_groups(&self) -> usize {
        ffi::mm_params_num_groups(&self.raw)
    }

    pub fn m(&self) -> usize {
        ffi::mm_params_m(&self.raw)
    }

    pub fn k(&self) -> usize {
        ffi::mm_params_k(&self.raw)
    }

    pub fn n(&self) -> usize {
        ffi::mm_params_n(&self.raw)
    }

    pub fn nz_ratio(&self) -> Result<f64, Error> {
        Ok(ffi::mm_params_nz_ratio(&self.raw)?)
    }

    pub fn num_nonzero_values(&self) -> Result<usize, Error> {
        Ok(ffi::mm_params_num_nonzero_values(&self.raw)?)
    }

    /// C++ `operator<<(std::ostream&, const MatMulParams&)`.
    pub fn to_cpp_string(&self) -> Result<String, Error> {
        Ok(ffi::mm_params_to_string(&self.raw)?)
    }
}

impl PartialEq for MatMulParams {
    fn eq(&self, other: &Self) -> bool {
        ffi::mm_params_eq(&self.raw, &other.raw)
    }
}

impl PartialOrd for MatMulParams {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        cpp_ordering(self == other, ffi::mm_params_lt(&self.raw, &other.raw))
    }
}

impl fmt::Display for MatMulParams {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_cpp_text(f, self.to_cpp_string())
    }
}

/// `popsparse::dynamic::createSparseDenseMatMulLHS`: sparse left operand for `sparse x dense`.
pub fn create_sparse_dense_matmul_lhs<T: Element>(
    graph: &Graph,
    params: &MatMulParams,
    debug_name: &str,
    options: &OptionFlags,
    cache: Option<&PlanningCache>,
) -> Result<SparseTensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    // SAFETY: `cache_ptr(cache)` is null or borrowed from `cache` for this call only.
    let raw = unsafe {
        ffi::create_sparse_dense_matmul_lhs(
            raw_graph.pin_mut(),
            T::CODE,
            &params.raw,
            debug_name,
            options.raw(),
            cache_ptr(cache),
        )
    }?;
    Ok(SparseTensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::dynamic::createSparseDenseMatMulRHS`: dense right operand for `sparse x dense`.
pub fn create_sparse_dense_matmul_rhs<T: Element>(
    graph: &Graph,
    params: &MatMulParams,
    debug_name: &str,
    options: &OptionFlags,
    cache: Option<&PlanningCache>,
) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    // SAFETY: `cache_ptr(cache)` is null or borrowed from `cache` for this call only.
    let raw = unsafe {
        ffi::create_sparse_dense_matmul_rhs(
            raw_graph.pin_mut(),
            T::CODE,
            &params.raw,
            debug_name,
            options.raw(),
            cache_ptr(cache),
        )
    }?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::dynamic::sparseDenseMatMul`, appended to `seq`.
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
    // SAFETY: `cache_ptr(cache)` is null or borrowed from `cache` for this call only.
    let raw = unsafe {
        ffi::sparse_dense_matmul(
            raw_graph.pin_mut(),
            &lhs.raw,
            &rhs.raw,
            seq.raw.pin_mut(),
            transpose_lhs,
            transpose_rhs,
            debug_name,
            options.raw(),
            cache_ptr(cache),
        )
    }?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::dynamic::createFullyConnectedWeights`.
pub fn create_fc_weights<T: Element>(
    graph: &Graph,
    params: &FullyConnectedParams,
    debug_name: &str,
    options: &OptionFlags,
    cache: Option<&PlanningCache>,
) -> Result<SparseTensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    // SAFETY: `cache_ptr(cache)` is null or borrowed from `cache` for this call only.
    let raw = unsafe {
        ffi::create_fc_weights(
            raw_graph.pin_mut(),
            T::CODE,
            &params.raw,
            debug_name,
            options.raw(),
            cache_ptr(cache),
        )
    }?;
    Ok(SparseTensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::dynamic::createFullyConnectedInput`.
pub fn create_fc_input<T: Element>(
    graph: &Graph,
    params: &FullyConnectedParams,
    debug_name: &str,
    options: &OptionFlags,
    cache: Option<&PlanningCache>,
) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    // SAFETY: `cache_ptr(cache)` is null or borrowed from `cache` for this call only.
    let raw = unsafe {
        ffi::create_fc_input(
            raw_graph.pin_mut(),
            T::CODE,
            &params.raw,
            debug_name,
            options.raw(),
            cache_ptr(cache),
        )
    }?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::dynamic::fullyConnectedFwd`, appended to `seq`.
pub fn fc_fwd(
    graph: &Graph,
    weights: &SparseTensor,
    activations: &Tensor,
    params: &FullyConnectedParams,
    seq: &mut Sequence,
    debug_name: &str,
    options: &OptionFlags,
    cache: Option<&PlanningCache>,
) -> Result<Tensor, Error> {
    check_graph(&graph.cell, &[&weights.graph, &activations.graph, &seq.graph])?;
    let mut raw_graph = graph.cell.borrow_mut();
    // SAFETY: `cache_ptr(cache)` is null or borrowed from `cache` for this call only.
    let raw = unsafe {
        ffi::fc_fwd(
            raw_graph.pin_mut(),
            &weights.raw,
            &activations.raw,
            &params.raw,
            seq.raw.pin_mut(),
            debug_name,
            options.raw(),
            cache_ptr(cache),
        )
    }?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::dynamic::fullyConnectedGradA`, appended to `seq`.
pub fn fc_grad_a(
    graph: &Graph,
    weights: &SparseTensor,
    gradients: &Tensor,
    params: &FullyConnectedParams,
    seq: &mut Sequence,
    debug_name: &str,
    options: &OptionFlags,
    cache: Option<&PlanningCache>,
) -> Result<Tensor, Error> {
    check_graph(&graph.cell, &[&weights.graph, &gradients.graph, &seq.graph])?;
    let mut raw_graph = graph.cell.borrow_mut();
    // SAFETY: `cache_ptr(cache)` is null or borrowed from `cache` for this call only.
    let raw = unsafe {
        ffi::fc_grad_a(
            raw_graph.pin_mut(),
            &weights.raw,
            &gradients.raw,
            &params.raw,
            seq.raw.pin_mut(),
            debug_name,
            options.raw(),
            cache_ptr(cache),
        )
    }?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::dynamic::fullyConnectedSparseGradW`, appended to `seq`.
#[allow(clippy::too_many_arguments)]
pub fn fc_sparse_grad_w(
    graph: &Graph,
    sparsity_meta_info: &Tensor,
    grad_a: &Tensor,
    activations: &Tensor,
    params: &FullyConnectedParams,
    seq: &mut Sequence,
    debug_name: &str,
    options: &OptionFlags,
    cache: Option<&PlanningCache>,
) -> Result<Tensor, Error> {
    check_graph(
        &graph.cell,
        &[&sparsity_meta_info.graph, &grad_a.graph, &activations.graph, &seq.graph],
    )?;
    let mut raw_graph = graph.cell.borrow_mut();
    // SAFETY: `cache_ptr(cache)` is null or borrowed from `cache` for this call only.
    let raw = unsafe {
        ffi::fc_sparse_grad_w(
            raw_graph.pin_mut(),
            &sparsity_meta_info.raw,
            &grad_a.raw,
            &activations.raw,
            &params.raw,
            seq.raw.pin_mut(),
            debug_name,
            options.raw(),
            cache_ptr(cache),
        )
    }?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::dynamic::fullyConnectedDenseGradWSerialSplits`: the three serial split counts.
pub fn fc_dense_grad_w_serial_splits<T: Element>(
    graph: &Graph,
    params: &FullyConnectedParams,
    options: &OptionFlags,
    cache: Option<&PlanningCache>,
) -> Result<[u32; 3], Error> {
    let raw_graph = graph.cell.borrow();
    let mut splits = [0_u32; 3];
    // SAFETY: `cache_ptr(cache)` is null or borrowed from `cache` for this call only.
    unsafe {
        ffi::fc_dense_grad_w_serial_splits(
            &raw_graph,
            T::CODE,
            &params.raw,
            options.raw(),
            cache_ptr(cache),
            &mut splits,
        )
    }?;
    Ok(splits)
}

/// `popsparse::dynamic::createIndicesTensor`.
pub fn create_indices_tensor(
    graph: &Graph,
    params: &FullyConnectedParams,
    num_indices: usize,
    debug_name: &str,
    options: &OptionFlags,
) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::create_indices_tensor(
        raw_graph.pin_mut(),
        &params.raw,
        num_indices,
        debug_name,
        options.raw(),
    )?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::dynamic::createSliceTensor` with element type `T`.
pub fn create_slice_tensor<T: Element>(
    graph: &Graph,
    params: &FullyConnectedParams,
    num_indices: usize,
    debug_name: &str,
    options: &OptionFlags,
    cache: Option<&PlanningCache>,
) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    // SAFETY: `cache_ptr(cache)` is null or borrowed from `cache` for this call only.
    let raw = unsafe {
        ffi::create_slice_tensor(
            raw_graph.pin_mut(),
            T::CODE,
            &params.raw,
            num_indices,
            debug_name,
            options.raw(),
            cache_ptr(cache),
        )
    }?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::dynamic::embeddingSlice`, appended to `seq`.
pub fn embedding_slice(
    graph: &Graph,
    table: &SparseTensor,
    indices: &Tensor,
    seq: &mut Sequence,
    params: &FullyConnectedParams,
    debug_name: &str,
    options: &OptionFlags,
    cache: Option<&PlanningCache>,
) -> Result<Tensor, Error> {
    check_graph(&graph.cell, &[&table.graph, &indices.graph, &seq.graph])?;
    let mut raw_graph = graph.cell.borrow_mut();
    // SAFETY: `cache_ptr(cache)` is null or borrowed from `cache` for this call only.
    let raw = unsafe {
        ffi::embedding_slice(
            raw_graph.pin_mut(),
            &table.raw,
            &indices.raw,
            seq.raw.pin_mut(),
            &params.raw,
            debug_name,
            options.raw(),
            cache_ptr(cache),
        )
    }?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::dynamic::embeddingUpdateAdd`, appended to `seq`.
#[allow(clippy::too_many_arguments)]
pub fn embedding_update_add(
    graph: &Graph,
    table: &SparseTensor,
    slices: &Tensor,
    indices: &Tensor,
    scale: &Tensor,
    seq: &mut Sequence,
    params: &FullyConnectedParams,
    debug_name: &str,
    options: &OptionFlags,
    cache: Option<&PlanningCache>,
) -> Result<(), Error> {
    check_graph(
        &graph.cell,
        &[&table.graph, &slices.graph, &indices.graph, &scale.graph, &seq.graph],
    )?;
    let mut raw_graph = graph.cell.borrow_mut();
    // SAFETY: `cache_ptr(cache)` is null or borrowed from `cache` for this call only.
    Ok(unsafe {
        ffi::embedding_update_add(
            raw_graph.pin_mut(),
            &table.raw,
            &slices.raw,
            &indices.raw,
            &scale.raw,
            seq.raw.pin_mut(),
            &params.raw,
            debug_name,
            options.raw(),
            cache_ptr(cache),
        )
    }?)
}
