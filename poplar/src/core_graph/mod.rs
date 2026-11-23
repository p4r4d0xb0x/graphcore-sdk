//! Extended `poplar/Graph.hpp` surface: variable references and intervals, sorted regions, vertex
//! performance estimates, late-initialisation metadata, tensor rearrangement, error locations, and the
//! SDK version string and package hash.
//!
//! The basic graph types ([`Graph`], [`Tensor`],
//! [`ComputeSet`](crate::ComputeSet), [`Vertex`]) live in [`crate::graph`].
use std::{cell::RefCell, rc::Rc};
use crate::{device::Target, element::{Element, Half}, error::Error, graph::{Graph, GraphCell, Tensor, Vertex}, interval::IntervalList, tensor_list::TensorList};
use poplar_sys::{bridge::core_graph::ffi, UniquePtr};

/// Selects Poplar's initial variable mapping policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VariableMappingMethod { None = 0, Linear = 1 }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum TensorCloneMethod { PreserveOrderAndAliases = 0, CreateNewOrder = 1, PreserveOrderUnlessAliases = 2, GatherAndPreserveTileOrderAndAliases = 3 }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum TensorCloneDuplicationMethod { OuterDimension = 0, TileContiguousRegion = 1 }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum CodeletFileType { PreprocessedAsmSource = 0, AsmSource = 1, CSource = 2, CppSource = 3, IrSource = 4, Object = 5, Auto = 6 }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum FunctionBufferMappingType { Remote = 0 }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum SerializationFormat { Binary = 0, Json = 1 }

pub fn version_string() -> String { ffi::core_graph_version_string() }
pub fn package_hash() -> String { ffi::core_graph_package_hash() }

#[repr(u32)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PoplarErrorCode {
    None = 0, Unknown = 1, Trap = 2, FloatingPointInvalidOperation = 3,
    FloatingPointDivideByZero = 4, FloatingPointOverflow = 5, TileMemoryBankConflict = 6,
    InvalidExchangeConfiguration = 7, InvalidAddress = 8, InvalidOperand = 9,
    InvalidProgramCounter = 10, InvalidInstruction = 11, ExchangeError = 12,
    MemoryError = 13, IpuSoftError = 14, LinkDown = 15, HostLinkDown = 16,
    HostSyncTimeout = 17, IpuMemoryFailure = 18,
}

pub struct ErrorLocation { raw: UniquePtr<ffi::ErrorLocation> }
#[derive(Clone, Copy, Debug, Default)]
pub struct ErrorLocationHash;
pub struct VariableRef { graph: GraphCell, raw: UniquePtr<ffi::VariableRef> }
#[derive(Clone, Copy, Debug, Default)]
pub struct VariableRefHash;
pub struct VariableInterval { graph: GraphCell, raw: UniquePtr<ffi::VariableInterval> }
pub struct SortedRegions { raw: UniquePtr<ffi::SortedRegions> }
pub struct VertexPerfEstimate { raw: UniquePtr<ffi::VertexPerfEstimate> }
pub struct ConnectionDesc {
    graph: Option<GraphCell>,
    raw: UniquePtr<ffi::ConnectionDesc>,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LateInitStorageInfo {
    pub start_offset: u64,
    pub length_bytes: u32,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LateInitFieldInfo {
    pub name: String,
    pub storage: Vec<LateInitStorageInfo>,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LateInitVertexInfo {
    pub fields: Vec<LateInitFieldInfo>,
}
pub struct GraphTensorRearranger {
    raw: UniquePtr<poplar_sys::bridge::core_misc::ffi::TensorRearranger>,
}

impl VertexPerfEstimate {
    pub fn cycles(&self) -> u64 { ffi::core_graph_perf_estimate_cycles(&self.raw) }
    pub fn flops(&self) -> u64 { ffi::core_graph_perf_estimate_flops(&self.raw) }
}

impl ConnectionDesc {
    pub fn from_tensor(field: &str, tensor: &Tensor) -> Result<Self, Error> {
        Ok(Self {
            graph: Some(tensor.graph.clone()),
            raw: ffi::core_graph_connection_desc_tensor(field, &tensor.raw)?,
        })
    }

    pub fn from_tensors(field: &str, tensors: &[&Tensor]) -> Result<Self, Error> {
        let graph = tensors.first().map(|tensor| tensor.graph.clone());
        if let Some(graph) = &graph {
            if tensors.iter().any(|tensor| !Rc::ptr_eq(graph, &tensor.graph)) {
                return Err(Error::foreign_graph());
            }
        }
        let mut list = TensorList::new()?;
        for tensor in tensors { list.push(tensor)?; }
        Ok(Self {
            graph,
            raw: ffi::core_graph_connection_desc_tensors(field, &list.raw)?,
        })
    }

    pub fn from_scalar<T: Element>(graph: &Graph, field: &str, value: T) -> Result<Self, Error> {
        if !matches!(T::CODE, 0 | 3 | 4 | 5 | 7 | 8 | 10) {
            return Err(Error::invalid_input("ConnectionDesc scalar supports bool, i32, i64, u8, u32, u64, and f32"));
        }
        let value = T::encode(std::slice::from_ref(&value));
        Ok(Self {
            graph: Some(graph.cell.clone()),
            raw: ffi::core_graph_connection_desc_scalar(field, T::CODE, &value)?,
        })
    }
}

impl SortedRegions {
    pub fn len(&self) -> usize { ffi::core_graph_sorted_region_count(&self.raw) }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    pub fn intervals_on_region(&self, region: usize) -> Result<usize, Error> {
        Ok(ffi::core_graph_sorted_region_interval_count(&self.raw, region)?)
    }
    pub fn interval(&self, region: usize, interval: usize) -> Result<(usize, usize), Error> {
        Ok((ffi::core_graph_sorted_region_interval_begin(&self.raw, region, interval)?,
            ffi::core_graph_sorted_region_interval_end(&self.raw, region, interval)?))
    }
    pub fn aliases(&self) -> Result<Vec<usize>, Error> {
        let count = ffi::core_graph_sorted_region_alias_count(&self.raw);
        (0..count).map(|index| ffi::core_graph_sorted_region_alias(&self.raw, index).map_err(Error::from)).collect()
    }
}

impl GraphTensorRearranger {
    pub fn is_valid(&self) -> Result<bool, Error> {
        Ok(poplar_sys::bridge::core_misc::ffi::rearranger_valid(&self.raw)?)
    }

    pub fn rearrange(&self, tensor: &Tensor) -> Result<Tensor, Error> {
        Ok(Tensor {
            graph: tensor.graph.clone(),
            raw: poplar_sys::bridge::core_misc::ffi::rearrange_tensor(&self.raw, &tensor.raw)?,
        })
    }

    pub fn undo_rearrangement(&self, tensor: &Tensor) -> Result<Tensor, Error> {
        Ok(Tensor {
            graph: tensor.graph.clone(),
            raw: poplar_sys::bridge::core_misc::ffi::undo_rearrange_tensor(&self.raw, &tensor.raw)?,
        })
    }

    pub fn rearrange_intervals(&self, intervals: &IntervalList) -> Result<IntervalList, Error> {
        Ok(IntervalList {
            raw: poplar_sys::bridge::core_misc::ffi::rearrange_intervals(&self.raw, &intervals.raw)?,
        })
    }

    pub fn undo_rearrange_intervals(&self, intervals: &IntervalList) -> Result<IntervalList, Error> {
        Ok(IntervalList {
            raw: poplar_sys::bridge::core_misc::ffi::undo_rearrange_intervals(&self.raw, &intervals.raw)?,
        })
    }
}

impl PoplarErrorCode {
    pub fn to_string(self) -> Result<String, Error> {
        Ok(ffi::core_graph_error_code_to_string(self as u32)?)
    }
    pub fn from_string(name: &str) -> Result<Self, Error> {
        Self::from_raw(ffi::core_graph_error_code_from_string(name)?)
    }
    pub fn to_stream(self) -> Result<String, Error> {
        Ok(ffi::core_graph_error_code_to_stream(self as u32))
    }
    pub fn from_stream(text: &str) -> Result<Self, Error> {
        Self::from_raw(ffi::core_graph_error_code_from_stream(text)?)
    }
    fn from_raw(raw: u32) -> Result<Self, Error> {
        match raw {
            0 => Ok(Self::None), 1 => Ok(Self::Unknown), 2 => Ok(Self::Trap),
            3 => Ok(Self::FloatingPointInvalidOperation), 4 => Ok(Self::FloatingPointDivideByZero),
            5 => Ok(Self::FloatingPointOverflow), 6 => Ok(Self::TileMemoryBankConflict),
            7 => Ok(Self::InvalidExchangeConfiguration), 8 => Ok(Self::InvalidAddress),
            9 => Ok(Self::InvalidOperand), 10 => Ok(Self::InvalidProgramCounter),
            11 => Ok(Self::InvalidInstruction), 12 => Ok(Self::ExchangeError),
            13 => Ok(Self::MemoryError), 14 => Ok(Self::IpuSoftError), 15 => Ok(Self::LinkDown),
            16 => Ok(Self::HostLinkDown), 17 => Ok(Self::HostSyncTimeout),
            18 => Ok(Self::IpuMemoryFailure), _ => Err(Error::invalid_input("unknown Poplar ErrorCode value")),
        }
    }
}

impl ErrorLocation {
    pub fn new() -> Result<Self, Error> { Ok(Self { raw: ffi::core_graph_error_location_new()? }) }
    pub fn clone_location(&self) -> Result<Self, Error> { Ok(Self { raw: ffi::core_graph_error_location_clone(&self.raw)? }) }
    pub fn assign_from(&mut self, other: &Self) -> Result<(), Error> { Ok(ffi::core_graph_error_location_assign(self.raw.pin_mut(), &other.raw)?) }
    pub fn is_set(&self) -> bool { ffi::core_graph_error_location_is_set(&self.raw) }
    pub fn tile(&self) -> u32 { ffi::core_graph_error_location_tile(&self.raw) }
    pub fn to_string(&self) -> String { ffi::core_graph_error_location_to_string(&self.raw) }
    pub fn same_location(&self, other: &Self) -> bool { ffi::core_graph_error_location_eq(&self.raw, &other.raw) }
    pub fn differs_from(&self, other: &Self) -> bool { ffi::core_graph_error_location_ne(&self.raw, &other.raw) }
    pub fn hash(&self) -> usize { ffi::core_graph_error_location_hash(&self.raw) }
}

impl ErrorLocationHash {
    pub fn hash(&self, location: &ErrorLocation) -> usize { location.hash() }
}

impl Graph {
    pub fn add_codelets_stream_quiet(
        &self, source: &str, flags: &str, kind: CodeletFileType, target: &str,
    ) -> Result<(), Error> {
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_add_codelets_stream_quiet(
            graph.pin_mut(), source, flags, kind as u32, target,
        )?)
    }

    pub fn default_graph() -> Result<Self, Error> {
        Ok(Self { cell: Rc::new(RefCell::new(ffi::core_graph_new_default_graph()?)), _parent: None })
    }

    pub fn for_target(target: &Target<'_>, replication_factor: u32) -> Result<Self, Error> {
        Ok(Self {
            cell: Rc::new(RefCell::new(ffi::core_graph_new_target_graph(target.raw, replication_factor)?)),
            _parent: None,
        })
    }

    pub fn set_field_size(&self, vertex: &Vertex, field: &str, size: usize) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.cell, &vertex.graph) { return Err(Error::foreign_graph()); }
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_set_field_size(graph.pin_mut(), &vertex.raw, field, size)?)
    }

    pub fn create_host_write_rearranged(&self, handle: &str, tensor: &Tensor, rearrange: bool) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.cell, &tensor.graph) { return Err(Error::foreign_graph()); }
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_create_host_write_rearranged(graph.pin_mut(), handle, &tensor.raw, rearrange)?)
    }

    pub fn create_host_read_rearranged(&self, handle: &str, tensor: &Tensor, rearrange: bool) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.cell, &tensor.graph) { return Err(Error::foreign_graph()); }
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_create_host_read_rearranged(graph.pin_mut(), handle, &tensor.raw, rearrange)?)
    }

    pub fn add_vertex_with_connections(&self, set: &crate::graph::ComputeSet, name: &str, fields: &[String], tensors: &[&Tensor]) -> Result<Vertex, Error> {
        if !Rc::ptr_eq(&self.cell, &set.graph) || tensors.iter().any(|tensor| !Rc::ptr_eq(&self.cell, &tensor.graph)) {
            return Err(Error::foreign_graph());
        }
        if fields.len() != tensors.len() { return Err(Error::invalid_input("vertex connection field/tensor lengths differ")); }
        let mut list = TensorList::new()?;
        for tensor in tensors { list.push(tensor)?; }
        let fields = fields.to_vec();
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_add_vertex_with_connections(graph.pin_mut(), &set.raw, name, &fields, &list.raw)?;
        Ok(Vertex { graph: self.cell.clone(), raw })
    }

    pub fn add_vertex_with_descriptions(
        &self, set: &crate::graph::ComputeSet, name: &str, descriptions: &[&ConnectionDesc],
    ) -> Result<Vertex, Error> {
        if !Rc::ptr_eq(&self.cell, &set.graph)
            || descriptions.iter().any(|desc| match &desc.graph {
                Some(graph) => !Rc::ptr_eq(&self.cell, graph),
                None => false,
            })
        {
            return Err(Error::foreign_graph());
        }
        let addresses: Vec<usize> = descriptions.iter()
            .map(|desc| desc.raw.as_ref()
                .map(|raw| raw as *const ffi::ConnectionDesc as usize)
                .ok_or_else(|| Error::invalid_input("null ConnectionDesc handle")))
            .collect::<Result<_, _>>()?;
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_add_vertex_descriptions(graph.pin_mut(), &set.raw, name, &addresses)?;
        Ok(Vertex { graph: self.cell.clone(), raw })
    }

    pub fn add_external_exchange_vertex(&self, set: &crate::graph::ComputeSet, name: &str, incoming_down_count: u32, uses_east_edge: bool, sends_xreq: bool) -> Result<Vertex, Error> {
        if !Rc::ptr_eq(&self.cell, &set.graph) { return Err(Error::foreign_graph()); }
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_add_external_exchange_vertex(graph.pin_mut(), &set.raw, name, incoming_down_count, uses_east_edge, sends_xreq)?;
        Ok(Vertex { graph: self.cell.clone(), raw })
    }

    pub fn add_host_to_device_fifo_with_options<T: Element>(
        &self, handle: &str, count: usize, mode: crate::core_runtime::ReplicatedStreamMode,
        options: &crate::options::OptionFlags,
    ) -> Result<crate::graph::DataStream, Error> {
        let mode = match mode {
            crate::core_runtime::ReplicatedStreamMode::Replicate => 0,
            crate::core_runtime::ReplicatedStreamMode::Broadcast => 1,
        };
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_add_host_to_device_fifo(
            graph.pin_mut(), handle, T::CODE, count, mode, &options.raw,
        )?;
        Ok(crate::graph::DataStream { graph: self.cell.clone(), raw })
    }

    pub fn add_device_to_host_fifo_with_options<T: Element>(
        &self, handle: &str, count: usize, options: &crate::options::OptionFlags,
    ) -> Result<crate::graph::DataStream, Error> {
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_add_device_to_host_fifo(
            graph.pin_mut(), handle, T::CODE, count, &options.raw,
        )?;
        Ok(crate::graph::DataStream { graph: self.cell.clone(), raw })
    }

    pub fn add_remote_buffer<T: Element>(
        &self, handle: &str, count: usize, repeats: usize,
        rearrange_on_host: bool, optimise_for_memory: bool,
    ) -> Result<crate::core_runtime::RemoteBuffer, Error> {
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_add_remote_buffer(
            graph.pin_mut(), handle, T::CODE, count, repeats,
            rearrange_on_host, optimise_for_memory,
        )?;
        let mut buffer = crate::core_runtime::RemoteBuffer::new(self);
        buffer.raw = raw;
        Ok(buffer)
    }

    pub fn field_size(&self, vertex: &Vertex, field: &str) -> Result<usize, Error> {
        if !Rc::ptr_eq(&self.cell, &vertex.graph) { return Err(Error::foreign_graph()); }
        let graph = self.cell.borrow();
        Ok(ffi::core_graph_get_field_size(&graph, &vertex.raw, field)?)
    }

    pub fn max_vertex_field_value_f64(&self, vertex: &str, field: &str) -> Result<f64, Error> {
        let graph = self.cell.borrow();
        Ok(ffi::core_graph_get_max_vertex_field_value(&graph, vertex, field)?)
    }

    pub fn max_vertex_field_value_u64(&self, vertex: &str, field: &str) -> Result<u64, Error> {
        let graph = self.cell.borrow();
        Ok(ffi::core_graph_get_max_vertex_field_value_u64(&graph, vertex, field)?)
    }

    pub fn max_vertex_field_value_i64(&self, vertex: &str, field: &str) -> Result<i64, Error> {
        let graph = self.cell.borrow();
        Ok(ffi::core_graph_get_max_vertex_field_value_i64(&graph, vertex, field)?)
    }

    pub fn convert_tile_to_top_level(&self, tile: u32) -> Result<u32, Error> {
        let graph = self.cell.borrow();
        Ok(ffi::core_graph_convert_tile_to_top(&graph, tile)?)
    }
    pub fn convert_top_level_to_tile(&self, tile: u32) -> Result<u32, Error> {
        let graph = self.cell.borrow();
        Ok(ffi::core_graph_convert_top_to_tile(&graph, tile)?)
    }
    pub fn convert_virtual_to_physical_tile(&self, tile: u32) -> Result<u32, Error> {
        let graph = self.cell.borrow();
        Ok(ffi::core_graph_convert_virtual_to_physical(&graph, tile)?)
    }
    pub fn convert_physical_to_virtual_tile(&self, tile: u32) -> Result<u32, Error> {
        let graph = self.cell.borrow();
        Ok(ffi::core_graph_convert_physical_to_virtual(&graph, tile)?)
    }
    pub fn convert_physical_to_virtual_tile_on_ipu(&self, ipu: u32, tile: u32) -> Result<u32, Error> {
        let graph = self.cell.borrow();
        Ok(ffi::core_graph_convert_physical_to_virtual_ipu(&graph, ipu, tile)?)
    }

    pub fn variable_tile_mapping(&self, tensor: &Tensor) -> Result<crate::tile_mapping::TileMapping, Error> {
        if !Rc::ptr_eq(&self.cell, &tensor.graph) { return Err(Error::foreign_graph()); }
        let graph = self.cell.borrow();
        Ok(crate::tile_mapping::TileMapping { raw: ffi::core_graph_get_variable_tile_mapping(&graph, &tensor.raw)? })
    }

    pub fn tile_mapping_with_options(&self, tensor: &Tensor, require_complete: bool, allow_external: bool) -> Result<crate::tile_mapping::TileMapping, Error> {
        if !Rc::ptr_eq(&self.cell, &tensor.graph) { return Err(Error::foreign_graph()); }
        let graph = self.cell.borrow();
        Ok(crate::tile_mapping::TileMapping { raw: ffi::core_graph_get_tile_mapping_full(&graph, &tensor.raw, require_complete, allow_external)? })
    }

    pub fn tile_mapping_with_completeness(&self, tensor: &Tensor, allow_external: bool) -> Result<(crate::tile_mapping::TileMapping, bool), Error> {
        if !Rc::ptr_eq(&self.cell, &tensor.graph) { return Err(Error::foreign_graph()); }
        let graph = self.cell.borrow();
        let mut complete = false;
        let mapping = ffi::core_graph_get_tile_mapping_with_status(&graph, &tensor.raw, &mut complete, allow_external)?;
        Ok((crate::tile_mapping::TileMapping { raw: mapping }, complete))
    }

    pub fn tile_mapping_is_complete(&self, tensor: &Tensor, allow_external: bool) -> Result<bool, Error> {
        if !Rc::ptr_eq(&self.cell, &tensor.graph) { return Err(Error::foreign_graph()); }
        let graph = self.cell.borrow();
        Ok(ffi::core_graph_get_tile_mapping_complete(&graph, &tensor.raw, allow_external)?)
    }

    pub fn sorted_contiguous_regions(&self, tensor: &Tensor, regions: &IntervalList, remove_aliases: bool) -> Result<SortedRegions, Error> {
        if !Rc::ptr_eq(&self.cell, &tensor.graph) { return Err(Error::foreign_graph()); }
        let graph = self.cell.borrow();
        Ok(SortedRegions { raw: ffi::core_graph_get_sorted_regions(&graph, &tensor.raw, &regions.raw, remove_aliases)? })
    }

    pub fn sorted_contiguous_regions_with_aliases(&self, tensor: &Tensor, regions: &IntervalList, remove_aliases: bool) -> Result<SortedRegions, Error> {
        if !Rc::ptr_eq(&self.cell, &tensor.graph) { return Err(Error::foreign_graph()); }
        let graph = self.cell.borrow();
        Ok(SortedRegions { raw: ffi::core_graph_get_sorted_regions_with_aliases(&graph, &tensor.raw, &regions.raw, remove_aliases)? })
    }

    pub fn get_simplifying_rearranger(&self, tensor: &Tensor) -> Result<GraphTensorRearranger, Error> {
        if !Rc::ptr_eq(&self.cell, &tensor.graph) { return Err(Error::foreign_graph()); }
        let graph = self.cell.borrow();
        Ok(GraphTensorRearranger {
            raw: ffi::core_graph_get_simplifying_rearranger(&graph, &tensor.raw)?,
        })
    }

    pub fn reorder_to_simplify(
        &self, tensor: &mut Tensor, others: &mut [&mut Tensor], require_simplest_order: bool,
    ) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.cell, &tensor.graph)
            || others.iter().any(|other| !Rc::ptr_eq(&self.cell, &other.graph))
        {
            return Err(Error::foreign_graph());
        }
        let mut addresses = Vec::with_capacity(others.len());
        for other in others.iter_mut() {
            let pin = other.raw.pin_mut();
            // SAFETY: each `other` is exclusively borrowed for this call and its UniquePtr pointee
            // remains pinned until the C++ operation returns.
            addresses.push(unsafe { pin.get_unchecked_mut() as *mut ffi::Tensor as usize });
        }
        let graph = self.cell.borrow();
        Ok(ffi::core_graph_reorder_to_simplify(
            &graph, tensor.raw.pin_mut(), &addresses, require_simplest_order,
        )?)
    }

    pub fn serialize(&self, format: SerializationFormat) -> Result<Vec<u8>, Error> {
        let graph = self.cell.borrow();
        Ok(ffi::core_graph_serialize(&graph, format as u32)?)
    }

    pub fn serialize_with_programs(
        &self, programs: &[&crate::core_types::Program], format: SerializationFormat,
    ) -> Result<Vec<u8>, Error> {
        let addresses = programs.iter().map(|program| {
            program.as_ref()
                .map(|raw| raw as *const _ as usize)
                .ok_or_else(|| Error::invalid_input("null Program handle"))
        }).collect::<Result<Vec<_>, _>>()?;
        let graph = self.cell.borrow();
        Ok(ffi::core_graph_serialize_with_programs(
            &graph, &addresses, format as u32,
        )?)
    }

    pub fn serialize_tensors(&self, tensors: &[&Tensor], format: SerializationFormat) -> Result<Vec<u8>, Error> {
        let mut list = TensorList::new()?;
        for tensor in tensors {
            if !Rc::ptr_eq(&self.cell, &tensor.graph) { return Err(Error::foreign_graph()); }
            list.push(tensor)?;
        }
        let graph = self.cell.borrow();
        Ok(ffi::core_graph_serialize_tensors(&graph, &list.raw, format as u32)?)
    }

    pub fn deserialize_tensors(&self, data: &[u8], format: SerializationFormat) -> Result<TensorList, Error> {
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_deserialize_tensors(graph.pin_mut(), data, format as u32)?;
        Ok(TensorList::from_raw(raw, Some(self.cell.clone())))
    }

    pub fn perf_estimate(&self, vertex: &Vertex) -> Result<VertexPerfEstimate, Error> {
        if !Rc::ptr_eq(&self.cell, &vertex.graph) { return Err(Error::foreign_graph()); }
        let graph = self.cell.borrow();
        Ok(VertexPerfEstimate { raw: ffi::core_graph_get_perf_estimate(&graph, &vertex.raw)? })
    }

    pub fn set_perf_estimate_value(&self, vertex: &Vertex, estimate: &VertexPerfEstimate) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.cell, &vertex.graph) { return Err(Error::foreign_graph()); }
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_set_perf_estimate_value(graph.pin_mut(), &vertex.raw, &estimate.raw)?)
    }

    pub fn register_perf_estimator<F>(&self, vertex_type_name: &str, callback: F) -> Result<(), Error>
    where
        F: for<'a> Fn(
                &crate::core_misc::VertexIntrospectorView<'a>,
                &crate::core_misc::TargetView<'a>,
            ) -> Result<crate::core_misc::VertexPerfEstimate, Error>
            + 'static,
    {
        let adapter = crate::core_misc::PerfEstimatorAdapter::new(self, callback);
        let mut graph = self.cell.borrow_mut();
        Ok(poplar_sys::bridge::core_misc::ffi::graph_register_perf_estimator(
            graph.pin_mut(), vertex_type_name, adapter.state(),
        )?)
    }
    /// Returns a borrowed target view; Poplar's `Graph::getTarget()` returns `const Target&`.
    pub fn target(&self) -> Result<Target<'_>, Error> {
        let target = {
            let graph = self.cell.borrow();
            ffi::core_graph_target(&graph)? as *const poplar_sys::ffi::Target
        };
        // SAFETY: Poplar Graph owns its immutable Target for the Graph's full lifetime.
        // `&self` keeps this GraphCell alive; Graph is !Send/!Sync and its UniquePtr is
        // never replaced, so the returned Target reference remains valid for this borrow.
        Ok(Target::from_raw(unsafe { &*target }))
    }

    pub fn add_function(&self, program: &crate::core_types::Program) -> Result<crate::core_types::Function, Error> {
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_add_function(graph.pin_mut(), program)?)
    }

    pub fn add_function_buffer(&self, function: &crate::core_types::Function, mapping: FunctionBufferMappingType) -> Result<crate::core_types::FunctionBuffer, Error> {
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_add_function_buffer(graph.pin_mut(), function, mapping as u32)?)
    }

    pub fn add_host_function(&self, handle: &str, inputs: &[(u8, usize)], outputs: &[(u8, usize)]) -> Result<crate::core_types::HostFunction, Error> {
        let mut input_codes = Vec::with_capacity(inputs.len());
        let mut input_sizes = Vec::with_capacity(inputs.len());
        let mut output_codes = Vec::with_capacity(outputs.len());
        let mut output_sizes = Vec::with_capacity(outputs.len());
        for &(code, size) in inputs { input_codes.push(code); input_sizes.push(size); }
        for &(code, size) in outputs { output_codes.push(code); output_sizes.push(size); }
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_add_host_function(graph.pin_mut(), handle, &input_codes, &input_sizes, &output_codes, &output_sizes)?)
    }
    pub fn variable_ref(&self, id: u32) -> Result<VariableRef, Error> {
        Ok(VariableRef { graph: self.cell.clone(), raw: ffi::core_graph_variable_ref_new(id)? })
    }

    pub fn get_variable(&self, variable: &VariableRef) -> Result<Tensor, Error> {
        if !Rc::ptr_eq(&self.cell, &variable.graph) { return Err(Error::foreign_graph()); }
        let graph = self.cell.borrow();
        let raw = ffi::core_graph_get_variable(&graph, &variable.raw)?;
        Ok(Tensor { graph: self.cell.clone(), raw })
    }

    pub fn is_constant(&self, variable: &VariableRef) -> Result<bool, Error> {
        if !Rc::ptr_eq(&self.cell, &variable.graph) { return Err(Error::foreign_graph()); }
        let graph = self.cell.borrow();
        Ok(ffi::core_graph_is_constant(&graph, &variable.raw)?)
    }
}

impl VariableRef {
    pub fn hash(&self) -> usize { ffi::core_graph_variable_ref_hash(&self.raw) }
    pub fn standard_hash(&self) -> usize { ffi::core_graph_variable_ref_std_hash(&self.raw) }
    pub fn clone_ref(&self) -> Result<Self, Error> { Ok(Self { graph: self.graph.clone(), raw: ffi::core_graph_variable_ref_clone(&self.raw)? }) }
    pub fn assign_from(&mut self, other: &Self) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.graph, &other.graph) { return Err(Error::foreign_graph()); }
        Ok(ffi::core_graph_variable_ref_assign(self.raw.pin_mut(), &other.raw)?)
    }
    pub fn same_variable(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.graph, &other.graph) && ffi::core_graph_variable_ref_eq(&self.raw, &other.raw)
    }
    pub fn sorts_before(&self, other: &Self) -> bool { ffi::core_graph_variable_ref_lt(&self.raw, &other.raw) }
}

impl VariableRefHash {
    pub fn hash(&self, variable: &VariableRef) -> usize { variable.standard_hash() }
}

impl VariableInterval {
    pub fn empty(graph: &Graph) -> Result<Self, Error> { Ok(Self { graph: graph.cell.clone(), raw: ffi::core_graph_variable_interval_default()? }) }
    pub fn new(variable: &VariableRef, begin: usize, end: usize) -> Result<Self, Error> {
        if begin > end { return Err(Error::invalid_input("VariableInterval begin exceeds end")); }
        Ok(Self { graph: variable.graph.clone(), raw: ffi::core_graph_variable_interval_new(&variable.raw, begin, end)? })
    }
    pub fn same_interval(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.graph, &other.graph) && ffi::core_graph_variable_interval_eq(&self.raw, &other.raw)
    }
    pub fn clone_interval(&self) -> Result<Self, Error> { Ok(Self { graph: self.graph.clone(), raw: ffi::core_graph_variable_interval_clone(&self.raw)? }) }
    pub fn assign_from(&mut self, other: &Self) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.graph, &other.graph) { return Err(Error::foreign_graph()); }
        Ok(ffi::core_graph_variable_interval_assign(self.raw.pin_mut(), &other.raw)?)
    }
    pub fn sorts_before(&self, other: &Self) -> bool { ffi::core_graph_variable_interval_lt(&self.raw, &other.raw) }
}

impl Graph {
    fn from_child_graph(&self, raw: poplar_sys::UniquePtr<poplar_sys::ffi::Graph>) -> Graph {
        Graph { cell: Rc::new(RefCell::new(raw)), _parent: Some(self.cell.clone()) }
    }

    pub fn create_virtual_graph_tiles_per_ipu(&self, count: u32) -> Result<Graph, Error> {
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_create_virtual_graph_tiles(graph.pin_mut(), count)?;
        Ok(self.from_child_graph(raw))
    }

    pub fn create_virtual_graph_range(&self, lower: u32, upper: u32) -> Result<Graph, Error> {
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_create_virtual_graph_range(graph.pin_mut(), lower, upper)?;
        Ok(self.from_child_graph(raw))
    }

    pub fn create_virtual_graph(&self, tiles_per_ipu: &[u32]) -> Result<Graph, Error> {
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_create_virtual_graph_tiles_list(graph.pin_mut(), tiles_per_ipu)?;
        Ok(self.from_child_graph(raw))
    }

    pub fn top_level_graph(&self) -> Result<Graph, Error> {
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_get_top_level_graph(graph.pin_mut())?;
        Ok(self.from_child_graph(raw))
    }

    pub fn connect_scalar<T: Element>(&self, vertex: &Vertex, field: &str, value: T) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.cell, &vertex.graph) { return Err(Error::foreign_graph()); }
        let bytes = T::encode(std::slice::from_ref(&value));
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_connect_scalar(graph.pin_mut(), &vertex.raw, field, T::CODE, &bytes)?)
    }

    pub fn add_codelets_source(&self, source: &str, kind: CodeletFileType, flags: &str, target: &str) -> Result<String, Error> {
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_add_codelets_source(graph.pin_mut(), source, kind as u32, flags, target)?)
    }

    pub fn add_codelets_array(&self, sources: &Vec<String>, flags: &str, target: &str) -> Result<String, Error> {
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_add_codelets_array(graph.pin_mut(), sources, flags, target)?)
    }

    pub fn add_codelets_stream(&self, source: &str, flags: &str, kind: CodeletFileType, target: &str) -> Result<String, Error> {
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_add_codelets_stream(graph.pin_mut(), source, flags, kind as u32, target)?)
    }

    pub fn add_codelet_placeholder(&self, source: &str, target: &str) -> Result<(), Error> {
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_add_codelet_placeholder(graph.pin_mut(), source, target)?)
    }

    pub fn set_initial_tensor_values<T: Element>(&self, tensor: &Tensor, values: &[T]) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.cell, &tensor.graph) { return Err(Error::foreign_graph()); }
        let bytes = T::encode(values);
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_set_initial_tensor(graph.pin_mut(), &tensor.raw, T::CODE, &bytes, false)?)
    }

    pub fn set_initial_tensor_scalar<T: Element>(&self, tensor: &Tensor, value: T) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.cell, &tensor.graph) { return Err(Error::foreign_graph()); }
        let bytes = T::encode(std::slice::from_ref(&value));
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_set_initial_tensor(graph.pin_mut(), &tensor.raw, T::CODE, &bytes, true)?)
    }

    pub fn set_initial_tensor_per_replica(&self, tensor: &Tensor, values: &[(u32, u32)]) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.cell, &tensor.graph) { return Err(Error::foreign_graph()); }
        let mut replicas = Vec::with_capacity(values.len());
        let mut initial = Vec::with_capacity(values.len());
        for &(replica, value) in values {
            replicas.push(replica);
            initial.push(value);
        }
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_set_initial_tensor_replicas(
            graph.pin_mut(), &tensor.raw, &replicas, &initial,
        )?)
    }

    pub fn set_initial_vertex_values<T: Element>(&self, vertex: &Vertex, field: &str, values: &[T]) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.cell, &vertex.graph) { return Err(Error::foreign_graph()); }
        let bytes = T::encode(values);
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_set_initial_vertex(graph.pin_mut(), &vertex.raw, field, T::CODE, &bytes, false)?)
    }

    pub fn set_init_callback<T, F>(&self, vertex: &Vertex, field: &str, callback: F) -> Result<(), Error>
    where
        T: Element,
        F: Fn(&LateInitVertexInfo) -> Result<T, Error> + 'static,
    {
        if !Rc::ptr_eq(&self.cell, &vertex.graph) { return Err(Error::foreign_graph()); }
        if !matches!(T::CODE, 3 | 4 | 5 | 7 | 8 | 10) {
            return Err(Error::invalid_input("setInitCallback supports i32, i64, u8, u32, u64, and f32; Poplar does not link the bool specialization"));
        }
        let adapter: poplar_sys::bridge::core_graph::LateInitCallback =
            Box::new(move |names, counts, starts, lengths| {
                if names.len() != counts.len() || starts.len() != lengths.len() {
                    return Err("late-init callback received inconsistent edge storage metadata".to_owned());
                }
                let mut offset = 0usize;
                let mut fields = Vec::with_capacity(names.len());
                for (name, count) in names.into_iter().zip(counts) {
                    let end = offset.checked_add(count)
                        .ok_or_else(|| "late-init storage count overflow".to_owned())?;
                    if end > starts.len() {
                        return Err("late-init storage counts exceed returned storage entries".to_owned());
                    }
                    let storage = (offset..end).map(|index| LateInitStorageInfo {
                        start_offset: starts[index],
                        length_bytes: lengths[index],
                    }).collect();
                    fields.push(LateInitFieldInfo { name, storage });
                    offset = end;
                }
                if offset != starts.len() {
                    return Err("late-init storage entries are not fully grouped".to_owned());
                }
                let value = callback(&LateInitVertexInfo { fields })
                    .map_err(|error| error.to_string())?;
                Ok(T::encode(std::slice::from_ref(&value)))
            });
        let state = poplar_sys::bridge::core_graph::leak_late_init_callback(adapter);
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_set_init_callback(
            graph.pin_mut(), &vertex.raw, field, T::CODE, state,
        )?)
    }

    pub fn set_initial_vertex_scalar<T: Element>(&self, vertex: &Vertex, field: &str, value: T) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.cell, &vertex.graph) { return Err(Error::foreign_graph()); }
        let bytes = T::encode(std::slice::from_ref(&value));
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_set_initial_vertex(graph.pin_mut(), &vertex.raw, field, T::CODE, &bytes, true)?)
    }

    pub fn num_vertices(&self) -> u32 {
        let graph = self.cell.borrow();
        ffi::core_graph_get_num_vertices(&graph)
    }

    pub fn has_codelet(&self, name: &str) -> bool {
        let graph = self.cell.borrow();
        ffi::core_graph_has_codelet(&graph, name)
    }

    pub fn set_perf_estimate(&self, vertex: &Vertex, cycles: u64, flops: u64) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.cell, &vertex.graph) { return Err(Error::foreign_graph()); }
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::core_graph_set_perf_estimate(graph.pin_mut(), &vertex.raw, cycles, flops)?)
    }

    pub fn max_field_dim(&self, vertex_name: &str, field_name: &str, dim: u32) -> Result<usize, Error> {
        let graph = self.cell.borrow();
        Ok(ffi::core_graph_get_max_field_dim(&graph, vertex_name, field_name, dim)?)
    }

    pub fn output_vertex_graph(&self) -> String {
        let graph = self.cell.borrow();
        ffi::core_graph_output_vertex_graph(&graph)
    }

    pub fn output_compute_graph(&self) -> String {
        let graph = self.cell.borrow();
        ffi::core_graph_output_compute_graph(&graph)
    }

    pub fn replication_factor(&self) -> u32 {
        let graph = self.cell.borrow();
        ffi::core_graph_replication_factor(&graph)
    }

    pub fn add_replication_index_constant(&self) -> Result<Tensor, Error> {
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_add_replication_index_constant(graph.pin_mut())?;
        Ok(Tensor { graph: self.cell.clone(), raw })
    }

    pub fn find_unbroadcast_tensor(&self, tensor: &Tensor) -> Result<Tensor, Error> {
        if !Rc::ptr_eq(&self.cell, &tensor.graph) { return Err(Error::foreign_graph()); }
        let graph = self.cell.borrow();
        let raw = ffi::core_graph_find_unbroadcast_tensor(&graph, &tensor.raw)?;
        Ok(Tensor { graph: self.cell.clone(), raw })
    }

    /// Add a variable using the selected Poplar mapping method.
    pub fn add_variable_with_mapping<T: Element>(&self, shape: &[usize], mapping: VariableMappingMethod) -> Result<Tensor, Error> {
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_add_variable(graph.pin_mut(), T::CODE, shape, mapping as u32)?;
        Ok(Tensor { graph: self.cell.clone(), raw })
    }

    pub fn add_variable_with_metadata<T: Element>(&self, metadata: &Tensor, shape: &[usize], mapping: VariableMappingMethod) -> Result<Tensor, Error> {
        if !Rc::ptr_eq(&self.cell, &metadata.graph) { return Err(Error::foreign_graph()); }
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_add_variable_metadata(graph.pin_mut(), T::CODE, &metadata.raw, shape, mapping as u32)?;
        Ok(Tensor { graph: self.cell.clone(), raw })
    }

    /// Add an external variable associated with the named external symbol.
    pub fn add_external_variable<T: Element>(&self, shape: &[usize], symbol: &str) -> Result<Tensor, Error> {
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_add_external_variable(graph.pin_mut(), T::CODE, shape, symbol)?;
        Ok(Tensor { graph: self.cell.clone(), raw })
    }

    /// Add a constant tensor from typed host values.
    pub fn add_constant<T: Element>(&self, shape: &[usize], values: &[T]) -> Result<Tensor, Error> {
        let elements = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(|| Error::invalid_input("constant shape overflows usize"))?;
        if elements != values.len() {
            return Err(Error::invalid_input("constant value count does not match shape"));
        }
        let bytes = T::encode(values);
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_add_constant(graph.pin_mut(), T::CODE, shape, &bytes)?;
        Ok(Tensor { graph: self.cell.clone(), raw })
    }

    pub fn add_constant_scalar<T: Element>(&self, shape: &[usize], value: T) -> Result<Tensor, Error> {
        let bytes = T::encode(std::slice::from_ref(&value));
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_add_constant_scalar(graph.pin_mut(), T::CODE, shape, &bytes)?;
        Ok(Tensor { graph: self.cell.clone(), raw })
    }

    pub fn add_constant_scalar_with_metadata<T: Element>(&self, metadata: &Tensor, shape: &[usize], value: T) -> Result<Tensor, Error> {
        if !Rc::ptr_eq(&self.cell, &metadata.graph) { return Err(Error::foreign_graph()); }
        let bytes = T::encode(std::slice::from_ref(&value));
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_add_constant_scalar_metadata(graph.pin_mut(), T::CODE, &metadata.raw, shape, &bytes)?;
        Ok(Tensor { graph: self.cell.clone(), raw })
    }

    pub fn add_constant_with_metadata<T: Element>(&self, metadata: &Tensor, shape: &[usize], values: &[T]) -> Result<Tensor, Error> {
        if !Rc::ptr_eq(&self.cell, &metadata.graph) { return Err(Error::foreign_graph()); }
        let n = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)).ok_or_else(|| Error::invalid_input("constant shape overflows usize"))?;
        if n != values.len() { return Err(Error::invalid_input("constant value count does not match shape")); }
        let bytes = T::encode(values);
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_add_constant_metadata(graph.pin_mut(), T::CODE, &metadata.raw, shape, &bytes)?;
        Ok(Tensor { graph: self.cell.clone(), raw })
    }

    pub fn add_constant_half(&self, shape: &[usize], values: &[Half]) -> Result<Tensor, Error> {
        let elements = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(|| Error::invalid_input("constant shape overflows usize"))?;
        if elements != values.len() {
            return Err(Error::invalid_input("constant value count does not match shape"));
        }
        let bytes = Half::encode(values);
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_add_constant_half(graph.pin_mut(), shape, &bytes)?;
        Ok(Tensor { graph: self.cell.clone(), raw })
    }

    /// Clone a tensor, or create `count` clones with Poplar's cloneN operation.
    pub fn clone_tensor(&self, tensor: &Tensor, count: usize) -> Result<Tensor, Error> {
        if !Rc::ptr_eq(&self.cell, &tensor.graph) { return Err(Error::foreign_graph()); }
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_clone(graph.pin_mut(), &tensor.raw, 0, count)?;
        Ok(Tensor { graph: self.cell.clone(), raw })
    }

    pub fn clone_typed<T: Element>(&self, tensor: &Tensor, method: TensorCloneMethod) -> Result<Tensor, Error> {
        if !Rc::ptr_eq(&self.cell, &tensor.graph) { return Err(Error::foreign_graph()); }
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_clone_typed(graph.pin_mut(), T::CODE, &tensor.raw, method as u32)?;
        Ok(Tensor { graph: self.cell.clone(), raw })
    }

    pub fn clone_typed_with_metadata<T: Element>(&self, metadata: &Tensor, tensor: &Tensor, method: TensorCloneMethod) -> Result<Tensor, Error> {
        if !Rc::ptr_eq(&self.cell, &metadata.graph) || !Rc::ptr_eq(&self.cell, &tensor.graph) { return Err(Error::foreign_graph()); }
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_clone_typed_metadata(graph.pin_mut(), T::CODE, &metadata.raw, &tensor.raw, method as u32)?;
        Ok(Tensor { graph: self.cell.clone(), raw })
    }

    pub fn clone_n_typed<T: Element>(&self, tensor: &Tensor, count: usize, method: TensorCloneMethod, duplication: TensorCloneDuplicationMethod) -> Result<Tensor, Error> {
        if !Rc::ptr_eq(&self.cell, &tensor.graph) { return Err(Error::foreign_graph()); }
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_clone_n_typed(graph.pin_mut(), T::CODE, &tensor.raw, count, method as u32, duplication as u32)?;
        Ok(Tensor { graph: self.cell.clone(), raw })
    }

    pub fn clone_n_typed_with_metadata<T: Element>(&self, metadata: &Tensor, tensor: &Tensor, count: usize, method: TensorCloneMethod, duplication: TensorCloneDuplicationMethod) -> Result<Tensor, Error> {
        if !Rc::ptr_eq(&self.cell, &metadata.graph) || !Rc::ptr_eq(&self.cell, &tensor.graph) { return Err(Error::foreign_graph()); }
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::core_graph_clone_n_typed_metadata(graph.pin_mut(), T::CODE, &metadata.raw, &tensor.raw, count, method as u32, duplication as u32)?;
        Ok(Tensor { graph: self.cell.clone(), raw })
    }
}
