//! PopUtil: graph utilities (`poputil/*.hpp`): tile mapping helpers, tensor use tracking, graph
//! functions, vertex templates, debug info and profile values, broadcasting and other utilities.
//!
//! Each `pub fn` names the C++ declaration it wraps in its doc comment.

pub mod debug_info;
pub mod graph_function;
pub mod iterate;
pub mod mapping;
pub mod profile_value;
pub mod quarter;
pub mod template;
pub mod tracker;

use std::rc::Rc;

use poplar_sys::bridge::poputil::ffi;

use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, GraphCell, Tensor};
use crate::program::Sequence;

pub use debug_info::{ArgTypeList, DebugArgType, OpDebugInfo, PoplibsOpDebugInfo};
pub use mapping::RegionGroups;
pub use profile_value::ProfileValue;
pub use quarter::QuarterFormat;
pub use tracker::{MappingMethod, TensorUseTracker};
pub use graph_function::{ArgType, ProgramFunction, Signature, TensorFunction, VoidFunction};
pub use iterate::iterate_tensor_partitions;
pub use template::{template_vertex, template_vertex_params, template_vertex_params_closing, TemplateArg};

/// `poplar::TensorCloneMethod` for the clone and copy wrappers. The default matches the C++ default
/// argument. Codes are mapped in `shim/poputil.cc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CloneMethod {
    PreserveOrderAndAliases,
    CreateNewOrder,
    #[default]
    PreserveOrderUnlessAliases,
    GatherAndPreserveTileOrderAndAliases,
}

impl CloneMethod {
    fn code(self) -> u8 {
        match self {
            Self::PreserveOrderAndAliases => 0,
            Self::CreateNewOrder => 1,
            Self::PreserveOrderUnlessAliases => 2,
            Self::GatherAndPreserveTileOrderAndAliases => 3,
        }
    }
}

/// Every tensor must belong to `graph`; checked before any FFI call.
fn ensure_on(graph: &Graph, tensors: &[&Tensor]) -> Result<(), Error> {
    if tensors.iter().all(|t| Rc::ptr_eq(&graph.cell, &t.graph)) {
        Ok(())
    } else {
        Err(Error::foreign_graph())
    }
}

fn ensure_seq(graph: &Graph, seq: &Sequence) -> Result<(), Error> {
    if Rc::ptr_eq(&graph.cell, &seq.graph) {
        Ok(())
    } else {
        Err(Error::foreign_graph())
    }
}

/// All tensors must share one root graph (for functions without a `Graph` argument).
fn ensure_one_graph(tensors: &[&Tensor]) -> Result<(), Error> {
    match tensors.split_first() {
        Some((first, rest)) if rest.iter().all(|t| Rc::ptr_eq(&first.graph, &t.graph)) => Ok(()),
        Some(_) => Err(Error::foreign_graph()),
        None => Ok(()),
    }
}

fn tensor_on(graph: &GraphCell, raw: poplar_sys::UniquePtr<ffi::Tensor>) -> Tensor {
    Tensor {
        graph: graph.clone(),
        raw,
    }
}

// ---- Broadcast.hpp ----

/// `poputil::expandToMatchRanks(Tensor &, Tensor &)`.
pub fn expand_to_match_ranks(a: &mut Tensor, b: &mut Tensor) -> Result<(), Error> {
    ensure_one_graph(&[&*a, &*b])?;
    Ok(ffi::expand_to_match_ranks(a.raw.pin_mut(), b.raw.pin_mut())?)
}

/// `poputil::broadcastToMatch(Tensor &, const std::vector<std::size_t> &)`.
pub fn broadcast_to_match_shape(a: &mut Tensor, shape: &[usize]) -> Result<(), Error> {
    Ok(ffi::broadcast_to_match_shape(a.raw.pin_mut(), shape)?)
}

/// `poputil::broadcastToMatch(Tensor &, Tensor &)`.
pub fn broadcast_to_match_pair(a: &mut Tensor, b: &mut Tensor) -> Result<(), Error> {
    ensure_one_graph(&[&*a, &*b])?;
    Ok(ffi::broadcast_to_match_pair(a.raw.pin_mut(), b.raw.pin_mut())?)
}

/// `poputil::broadcastToMatch(Tensor &, Tensor &, Tensor &)`.
pub fn broadcast_to_match_triple(a: &mut Tensor, b: &mut Tensor, c: &mut Tensor) -> Result<(), Error> {
    ensure_one_graph(&[&*a, &*b, &*c])?;
    Ok(ffi::broadcast_to_match_triple(
        a.raw.pin_mut(),
        b.raw.pin_mut(),
        c.raw.pin_mut(),
    )?)
}

/// `poputil::canBroadcastToMatch(const Tensor &, const Tensor &)`.
pub fn can_broadcast_to_match(a: &Tensor, b: &Tensor) -> Result<bool, Error> {
    Ok(ffi::can_broadcast_to_match(&a.raw, &b.raw)?)
}

// ---- TileMapping.hpp ----

/// `poputil::mapTensorLinearly(Graph &, const Tensor &, unsigned, unsigned)`.
pub fn map_tensor_linearly_grained(
    graph: &Graph,
    t: &Tensor,
    min_elements_per_tile: u32,
    grain_size: u32,
) -> Result<(), Error> {
    ensure_on(graph, &[t])?;
    let mut raw = graph.cell.borrow_mut();
    Ok(ffi::map_tensor_linearly_grained(
        raw.pin_mut(),
        &t.raw,
        min_elements_per_tile,
        grain_size,
    )?)
}

/// `poputil::mapTensorLinearlyWithOffset(Graph &, const Tensor &, unsigned, unsigned, unsigned, bool)`.
pub fn map_tensor_linearly_with_offset_grained(
    graph: &Graph,
    t: &Tensor,
    min_elements_per_tile: u32,
    grain_size: u32,
    offset: u32,
    ascending: bool,
) -> Result<(), Error> {
    ensure_on(graph, &[t])?;
    let mut raw = graph.cell.borrow_mut();
    Ok(ffi::map_tensor_linearly_with_offset_grained(
        raw.pin_mut(),
        &t.raw,
        min_elements_per_tile,
        grain_size,
        offset,
        ascending,
    )?)
}

/// `poputil::mapTensorLinearly(Graph &, const Tensor &)`.
pub fn map_tensor_linearly(graph: &Graph, t: &Tensor) -> Result<(), Error> {
    ensure_on(graph, &[t])?;
    let mut raw = graph.cell.borrow_mut();
    Ok(ffi::map_tensor_linearly(raw.pin_mut(), &t.raw)?)
}

/// `poputil::mapTensorLinearlyWithOffset(Graph &, const Tensor &, unsigned, bool)`.
pub fn map_tensor_linearly_with_offset(
    graph: &Graph,
    t: &Tensor,
    offset: u32,
    ascending: bool,
) -> Result<(), Error> {
    ensure_on(graph, &[t])?;
    let mut raw = graph.cell.borrow_mut();
    Ok(ffi::map_tensor_linearly_with_offset(raw.pin_mut(), &t.raw, offset, ascending)?)
}

/// `poputil::chooseMappingOffset(std::size_t, const std::vector<std::size_t> &)`.
pub fn choose_mapping_offset(num_tiles: usize, shape: &[usize]) -> Result<usize, Error> {
    Ok(ffi::choose_mapping_offset(num_tiles, shape)?)
}

/// `poputil::chooseMappingOffset(std::size_t, const std::vector<std::size_t> &, std::size_t)`.
pub fn choose_mapping_offset_seeded(num_tiles: usize, shape: &[usize], seed: usize) -> Result<usize, Error> {
    Ok(ffi::choose_mapping_offset_seeded(num_tiles, shape, seed)?)
}

/// `poputil::getTileImbalance(const Graph &, const Tensor &, unsigned, unsigned)`.
pub fn get_tile_imbalance(
    graph: &Graph,
    t: &Tensor,
    min_elements_per_tile: u32,
    grain_size: u32,
) -> Result<u32, Error> {
    ensure_on(graph, &[t])?;
    let raw = graph.cell.borrow();
    Ok(ffi::get_tile_imbalance(&raw, &t.raw, min_elements_per_tile, grain_size)?)
}

/// `poputil::cloneToIpu(Graph &, const Tensor &, unsigned, const DebugContext &, TensorCloneMethod)`.
pub fn clone_to_ipu(
    graph: &Graph,
    t: &Tensor,
    dst_ipu: u32,
    name: &str,
    method: CloneMethod,
) -> Result<Tensor, Error> {
    ensure_on(graph, &[t])?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::clone_to_ipu(raw_graph.pin_mut(), &t.raw, dst_ipu, name, method.code())?;
    Ok(tensor_on(&graph.cell, raw))
}

/// `poputil::cloneToGraph(Graph &, Graph &, const Tensor &, const DebugContext &, TensorCloneMethod)`.
/// The source and destination graphs must differ (the C++ call borrows both).
pub fn clone_to_graph(
    src: &Graph,
    dst: &Graph,
    t: &Tensor,
    name: &str,
    method: CloneMethod,
) -> Result<Tensor, Error> {
    ensure_on(src, &[t])?;
    if Rc::ptr_eq(&src.cell, &dst.cell) {
        return Err(Error::from_encoded("clone_to_graph: source and destination graphs must differ"));
    }
    let mut raw_src = src.cell.borrow_mut();
    let mut raw_dst = dst.cell.borrow_mut();
    let raw = ffi::clone_to_graph(raw_src.pin_mut(), raw_dst.pin_mut(), &t.raw, name, method.code())?;
    Ok(tensor_on(&dst.cell, raw))
}

/// `poputil::cloneAndExpandAliasing`. Returns the clone and the new offset (the `unsigned` of the pair).
pub fn clone_and_expand_aliasing(
    graph: &Graph,
    t: &Tensor,
    offset: u32,
    name: &str,
) -> Result<(Tensor, u32), Error> {
    ensure_on(graph, &[t])?;
    let mut raw_graph = graph.cell.borrow_mut();
    let mut out_offset = 0_u32;
    let raw = ffi::clone_and_expand_aliasing(raw_graph.pin_mut(), &t.raw, offset, name, &mut out_offset)?;
    Ok((tensor_on(&graph.cell, raw), out_offset))
}

/// `poputil::copyToIpu(Graph &, const Tensor &, Sequence &, unsigned, const DebugContext &, TensorCloneMethod)`.
pub fn copy_to_ipu(
    graph: &Graph,
    t: &Tensor,
    seq: &mut Sequence,
    dst_ipu: u32,
    name: &str,
    method: CloneMethod,
) -> Result<Tensor, Error> {
    ensure_on(graph, &[t])?;
    ensure_seq(graph, seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::copy_to_ipu(
        raw_graph.pin_mut(),
        &t.raw,
        seq.raw.pin_mut(),
        dst_ipu,
        name,
        method.code(),
    )?;
    Ok(tensor_on(&graph.cell, raw))
}

/// `poputil::createIpuCopy`. `copy_src` and `copy_dst` are the in/out tensors of the C++ signature.
pub fn create_ipu_copy(
    graph: &Graph,
    t: &Tensor,
    dst_ipu: u32,
    copy_src: &mut Tensor,
    copy_dst: &mut Tensor,
    name: &str,
    method: CloneMethod,
) -> Result<Tensor, Error> {
    ensure_on(graph, &[t, &*copy_src, &*copy_dst])?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::create_ipu_copy(
        raw_graph.pin_mut(),
        &t.raw,
        dst_ipu,
        copy_src.raw.pin_mut(),
        copy_dst.raw.pin_mut(),
        name,
        method.code(),
    )?;
    Ok(tensor_on(&graph.cell, raw))
}

/// `poputil::dimIsSplitOverTiles(const Graph &, const Tensor &, unsigned)`.
pub fn dim_is_split_over_tiles(graph: &Graph, t: &Tensor, dim: u32) -> Result<bool, Error> {
    ensure_on(graph, &[t])?;
    let raw = graph.cell.borrow();
    Ok(ffi::dim_is_split_over_tiles(&raw, &t.raw, dim)?)
}

/// `poputil::dimIsSplitOverIPUs(const Graph &, const Tensor &, unsigned)`.
pub fn dim_is_split_over_ipus(graph: &Graph, t: &Tensor, dim: u32) -> Result<bool, Error> {
    ensure_on(graph, &[t])?;
    let raw = graph.cell.borrow();
    Ok(ffi::dim_is_split_over_ipus(&raw, &t.raw, dim)?)
}

/// `poputil::createBroadcastOperand(Graph &, const Tensor &, const Type &, unsigned, bool, DebugContext)`.
/// The element type comes from `T`.
pub fn create_broadcast_operand<T: Element>(
    graph: &Graph,
    full: &Tensor,
    dim: u32,
    dither: bool,
    name: &str,
) -> Result<Tensor, Error> {
    ensure_on(graph, &[full])?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::create_broadcast_operand(raw_graph.pin_mut(), &full.raw, T::CODE, dim, dither, name)?;
    Ok(tensor_on(&graph.cell, raw))
}

/// `poputil::transformTileIndex(unsigned, unsigned, unsigned, bool)`.
pub fn transform_tile_index(tile: u32, num_tiles: u32, offset: u32, ascending: bool) -> Result<u32, Error> {
    Ok(ffi::transform_tile_index(tile, num_tiles, offset, ascending)?)
}

/// `poputil::invTransformTileIndex(unsigned, unsigned, unsigned, bool)`.
pub fn inv_transform_tile_index(tile: u32, num_tiles: u32, offset: u32, ascending: bool) -> Result<u32, Error> {
    Ok(ffi::inv_transform_tile_index(tile, num_tiles, offset, ascending)?)
}

// ---- Util.hpp ----

/// `poputil::duplicate(Graph &, const Tensor &, Sequence &, const DebugContext &, TensorCloneMethod)`.
pub fn duplicate(
    graph: &Graph,
    t: &Tensor,
    seq: &mut Sequence,
    name: &str,
    method: CloneMethod,
) -> Result<Tensor, Error> {
    ensure_on(graph, &[t])?;
    ensure_seq(graph, seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::duplicate(raw_graph.pin_mut(), &t.raw, seq.raw.pin_mut(), name, method.code())?;
    Ok(tensor_on(&graph.cell, raw))
}

/// `poputil::cloneN(Graph &, const Tensor &, unsigned, const DebugContext &, TensorCloneMethod)`.
pub fn clone_n(graph: &Graph, t: &Tensor, n: u32, name: &str, method: CloneMethod) -> Result<Tensor, Error> {
    ensure_on(graph, &[t])?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::clone_n(raw_graph.pin_mut(), &t.raw, n, name, method.code())?;
    Ok(tensor_on(&graph.cell, raw))
}

/// `poputil::balancedPartition(int, int)`. Rejects a negative range and a non-positive split count
/// before the FFI call (the C++ divides by `splitCount`).
pub fn balanced_partition(range_upper_bound: i32, split_count: i32) -> Result<Vec<i32>, Error> {
    if range_upper_bound < 0 || split_count <= 0 {
        return Err(Error::from_encoded(
            "balanced_partition: range_upper_bound must be >= 0 and split_count must be > 0",
        ));
    }
    Ok(ffi::balanced_partition(range_upper_bound, split_count)?.into_iter().collect())
}

/// `poputil::factorDims(const Tensor &, const std::vector<std::size_t> &, unsigned)`.
pub fn factor_dims(t: &Tensor, factors: &[usize], start_dim: u32) -> Result<Tensor, Error> {
    let raw = ffi::factor_dims(&t.raw, factors, start_dim)?;
    Ok(tensor_on(&t.graph, raw))
}

/// `poputil::unfactorDims(const Tensor &, unsigned, unsigned)`.
pub fn unfactor_dims(t: &Tensor, num_dims: u32, start_dim: u32) -> Result<Tensor, Error> {
    let raw = ffi::unfactor_dims(&t.raw, num_dims, start_dim)?;
    Ok(tensor_on(&t.graph, raw))
}

// ---- VarStructure.hpp ----

/// `poputil::detectInnermostGrouping(const Graph &, const Tensor &)`.
pub fn detect_innermost_grouping(graph: &Graph, t: &Tensor) -> Result<u32, Error> {
    ensure_on(graph, &[t])?;
    let raw = graph.cell.borrow();
    Ok(ffi::detect_innermost_grouping(&raw, &t.raw)?)
}

/// `poputil::detectDimGroupings(const Graph &, const Tensor &)`, as `(first, second)` pairs.
pub fn detect_dim_groupings(graph: &Graph, t: &Tensor) -> Result<Vec<(u32, u32)>, Error> {
    ensure_on(graph, &[t])?;
    let raw = graph.cell.borrow();
    let flat = ffi::detect_dim_groupings_flat(&raw, &t.raw)?;
    if flat.len() % 2 != 0 {
        return Err(Error::from_encoded("detect_dim_groupings: odd number of grouping values"));
    }
    Ok(flat.as_chunks::<2>().0.iter().map(|pair| (pair[0], pair[1])).collect())
}

/// `poputil::createPartitionableTensor(Graph &, const Type &, shape, nPartitions, DebugContext)`.
pub fn create_partitionable_tensor<T: Element>(
    graph: &Graph,
    shape: &[usize],
    n_partitions: &[usize],
    name: &str,
) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::create_partitionable_tensor(raw_graph.pin_mut(), T::CODE, shape, n_partitions, name)?;
    Ok(tensor_on(&graph.cell, raw))
}

// ---- OptionParsing.hpp ----

/// `poplibs::parse::asBool(const poplar::StringRef &)`.
pub fn option_as_bool(value: &str) -> Result<bool, Error> {
    Ok(ffi::option_as_bool(value)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_partition_rejects_invalid_inputs_before_ffi() {
        assert!(balanced_partition(10, 0).is_err());
        assert!(balanced_partition(-1, 2).is_err());
    }
}

// ---- TensorMetaData.hpp ----

/// `poputil::TensorMetaData` (opaque). The popsparse bridge re-imports the bridge type as
/// `poplar_sys::bridge::poputil::ffi::TensorMetaData`.
pub struct TensorMetaData {
    pub(crate) raw: poplar_sys::UniquePtr<ffi::TensorMetaData>,
}

impl TensorMetaData {
    /// `TensorMetaData()`: no data attached.
    pub fn new() -> Result<Self, Error> {
        Ok(Self {
            raw: ffi::tensor_meta_data_new()?,
        })
    }

    /// `TensorMetaData(const TensorMetaData &)`.
    pub fn try_clone(&self) -> Result<Self, Error> {
        Ok(Self {
            raw: ffi::tensor_meta_data_clone(&self.raw)?,
        })
    }

    /// `getData() != nullptr`.
    pub fn has_data(&self) -> Result<bool, Error> {
        Ok(ffi::tensor_meta_data_has_data(&self.raw)?)
    }
}

#[cfg(test)]
mod tensor_meta_data_tests {
    use super::TensorMetaData;

    #[test]
    fn default_has_no_data_and_clone_matches() {
        let meta = TensorMetaData::new().expect("new");
        assert!(!meta.has_data().expect("has_data"));
        let copy = meta.try_clone().expect("clone");
        assert!(!copy.has_data().expect("has_data copy"));
    }
}

// ---- Util.hpp: device-half helpers (Target::raw from core) ----

/// `poputil::castToDeviceHalfValue(const Target &, double)`.
pub fn cast_to_device_half_value(target: &crate::device::Target<'_>, input: f64) -> Result<f64, Error> {
    Ok(ffi::cast_to_device_half_value(target.raw(), input)?)
}

/// `poputil::checkAccuracyWhenCast(const Target &, double, Type, Type, double)`. The types come from `T` and `U`.
pub fn check_accuracy_when_cast<T: Element, U: Element>(
    target: &crate::device::Target<'_>,
    input: f64,
    tolerance: f64,
) -> Result<bool, Error> {
    Ok(ffi::check_accuracy_when_cast(
        target.raw(),
        input,
        T::CODE,
        U::CODE,
        tolerance,
    )?)
}
