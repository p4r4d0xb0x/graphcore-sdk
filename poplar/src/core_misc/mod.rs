//! Remaining `poplar/` core declarations: extended `Tensor` methods (partial reshapes, rolls,
//! upsampling, region and alias queries, string dumps), interval comparisons, variable region lists,
//! quarter (FP8) metadata and target serialisation.
//!
//! The IPUModel / CPU / simulator constructors in this module are only available with the
//! `non-ipu-targets` feature.
#![allow(unexpected_cfgs)]

use std::rc::Rc;
use poplar_sys::UniquePtr;
use crate::error::Error;
use poplar_sys::bridge::core_misc::ffi;

impl crate::interval::Interval {
    pub fn lower(&self) -> Result<usize, Error> { Ok(ffi::interval_lower(&self.raw)?) }
    pub fn upper(&self) -> Result<usize, Error> { Ok(ffi::interval_upper(&self.raw)?) }
    pub fn size(&self) -> Result<usize, Error> { Ok(ffi::interval_size(&self.raw)?) }
    pub fn try_eq(&self, other: &Self) -> Result<bool, Error> { Ok(ffi::interval_equal(&self.raw, &other.raw)?) }
    pub fn try_lt(&self, other: &Self) -> Result<bool, Error> { Ok(ffi::interval_less(&self.raw, &other.raw)?) }
    pub fn try_ne(&self, other: &Self) -> Result<bool, Error> { Ok(!self.try_eq(other)?) }
    pub fn try_le(&self, other: &Self) -> Result<bool, Error> { Ok(!other.try_lt(self)?) }
    pub fn try_gt(&self, other: &Self) -> Result<bool, Error> { other.try_lt(self) }
    pub fn try_ge(&self, other: &Self) -> Result<bool, Error> { Ok(!self.try_lt(other)?) }
    pub fn to_display_string(&self) -> Result<String, Error> { Ok(ffi::interval_display(&self.raw)?.to_string()) }
}

/// Tensor upsampling strategy exposed by Poplar 3.3.0.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UpsampleMethod { Repeat }

/// Variable-backed regions exposed by a tensor, without exposing the core VariableRef handle.
pub struct VarRegionList { raw: UniquePtr<ffi::VarRegionList> }
impl VarRegionList {
    pub fn len(&self) -> Result<usize, Error> { Ok(ffi::var_region_count(&self.raw)?) }
    pub fn is_empty(&self) -> Result<bool, Error> { Ok(self.len()? == 0) }
    pub fn interval(&self, index: usize) -> Result<crate::interval::Interval, Error> {
        crate::interval::Interval::new(ffi::var_region_begin(&self.raw, index)?, ffi::var_region_end(&self.raw, index)?)
    }
}

impl crate::graph::Tensor {
    pub fn reinterpret<T: crate::element::Element>(&self) -> Result<Self, Error> {
        if !matches!(T::CODE, 0 | 3 | 4 | 5 | 7 | 8 | 10) {
            return Err(Error::invalid_input("reinterpret supports bool, i32, i64, u8, u32, u64, and f32"));
        }
        Ok(Self { graph: self.graph.clone(), raw: ffi::tensor_reinterpret(&self.raw, T::CODE)? })
    }
    pub fn get_var_regions(&self) -> Result<VarRegionList, Error> {
        Ok(VarRegionList { raw: ffi::tensor_get_var_regions(&self.raw)? })
    }
    pub fn constant_value<T: crate::element::Element>(&self) -> Result<Option<T>, Error> {
        if !matches!(T::CODE, 0 | 3 | 4 | 5 | 7 | 8 | 10) {
            return Err(Error::invalid_input("constant_value supports bool, i32, i64, u8, u32, u64, and f32"));
        }
        let raw = ffi::tensor_constant_value(&self.raw, T::CODE)?;
        if !ffi::constant_value_present(&raw)? { return Ok(None); }
        let bytes = ffi::constant_value_bytes(&raw)?;
        if bytes.len() != T::SIZE { return Err(Error::invalid_input("Poplar constant value byte size mismatch")); }
        let mut value = std::mem::MaybeUninit::<T>::uninit();
        // SAFETY: Element is sealed to primitive/POD representations; the exact encoded byte size was checked,
        // and Element::decode initializes its output for this valid one-element buffer.
        let output = unsafe { std::slice::from_raw_parts_mut(value.as_mut_ptr(), 1) };
        T::decode(&bytes, output);
        // SAFETY: the preceding decode wrote one T after the size check.
        Ok(Some(unsafe { value.assume_init() }))
    }
    /// Repeats each element `scale` times along `dimension` (Poplar REPEAT mode).
    pub fn upsample(&self, scale: u32, dimension: u32) -> Result<Self, Error> {
        self.upsample_with_method(scale, dimension, UpsampleMethod::Repeat)
    }
    pub fn upsample_with_method(&self, scale: u32, dimension: u32, method: UpsampleMethod) -> Result<Self, Error> {
        match method {
            UpsampleMethod::Repeat => Ok(Self { graph: self.graph.clone(), raw: ffi::tensor_upsample(&self.raw, scale, dimension)? }),
        }
    }
    /// Makes a distinct Rust-owned handle using Poplar's copy constructor.
    pub fn try_clone(&self) -> Result<Self, Error> {
        Ok(Self { graph: self.graph.clone(), raw: ffi::tensor_clone(&self.raw)? })
    }
    pub fn flatten_partial(&self, begin: u32, end: u32) -> Result<Self, Error> {
        Ok(Self { graph: self.graph.clone(), raw: ffi::tensor_flatten_partial(&self.raw, begin, end)? })
    }
    pub fn dim_shuffle_partial(&self, source: &[u32], destination: &[u32]) -> Result<Self, Error> {
        if source.len() != destination.len() { return Err(Error::invalid_input("dim_shuffle_partial source/destination lengths differ")); }
        Ok(Self { graph: self.graph.clone(), raw: ffi::tensor_dim_shuffle_partial(&self.raw, source, destination)? })
    }
    pub fn dim_roll(&self, source: u32, destination: u32) -> Result<Self, Error> {
        Ok(Self { graph: self.graph.clone(), raw: ffi::tensor_dim_roll(&self.raw, source, destination)? })
    }
    pub fn reshape_partial(&self, begin: u32, end: u32, shape: &[usize]) -> Result<Self, Error> {
        Ok(Self { graph: self.graph.clone(), raw: ffi::tensor_reshape_partial(&self.raw, begin, end, shape)? })
    }
    pub fn slice_first(&self, begin: usize, end: usize) -> Result<Self, Error> {
        Ok(Self { graph: self.graph.clone(), raw: poplar_sys::ffi::tensor_slice(&self.raw, begin, end, 0)? })
    }
    pub fn dim(&self, dimension: u32) -> Result<usize, Error> { Ok(ffi::tensor_dim(&self.raw, dimension)?) }
    pub fn contains_aliases(&self) -> Result<bool, Error> { Ok(ffi::tensor_contains_aliases(&self.raw)?) }
    pub fn contains_constant(&self) -> Result<bool, Error> { Ok(ffi::tensor_contains_constant(&self.raw)?) }
    pub fn is_parallel_writeable(&self) -> Result<bool, Error> { Ok(ffi::tensor_is_parallel_writeable(&self.raw)?) }
    pub fn shape_to_string(&self) -> Result<String, Error> { Ok(ffi::tensor_shape_string(&self.raw)?.to_string()) }
    pub fn var_string(&self) -> Result<String, Error> { Ok(ffi::tensor_var_string(&self.raw)?.to_string()) }
    pub fn debug_string(&self) -> Result<String, Error> { Ok(ffi::tensor_debug_string(&self.raw)?.to_string()) }
    pub fn output(&self) -> Result<String, Error> { Ok(ffi::tensor_output(&self.raw, false)?.to_string()) }
    pub fn output_regions(&self) -> Result<String, Error> { Ok(ffi::tensor_output(&self.raw, true)?.to_string()) }
    pub fn dump(&self) -> Result<(), Error> { Ok(ffi::tensor_dump(&self.raw, false)?) }
    pub fn dump_regions(&self) -> Result<(), Error> { Ok(ffi::tensor_dump(&self.raw, true)?) }
    pub fn is_valid(&self) -> Result<bool, Error> { Ok(ffi::tensor_valid(&self.raw)?) }
    pub fn has_metadata(&self) -> Result<bool, Error> { Ok(ffi::tensor_has_metadata(&self.raw)?) }
    pub fn metadata(&self) -> Result<Self, Error> {
        Ok(Self { graph: self.graph.clone(), raw: ffi::tensor_metadata(&self.raw)? })
    }
    pub fn intersects(&self, other: &Self) -> Result<bool, Error> {
        if !Rc::ptr_eq(&self.graph, &other.graph) { return Err(Error::foreign_graph()); }
        Ok(ffi::tensor_intersects(&self.raw, &other.raw)?)
    }
    pub fn try_eq(&self, other: &Self) -> Result<bool, Error> {
        if !Rc::ptr_eq(&self.graph, &other.graph) { return Err(Error::foreign_graph()); }
        Ok(ffi::tensor_equal(&self.raw, &other.raw)?)
    }
    pub fn concat(&self, other: &Self, dimension: u32) -> Result<Self, Error> {
        if !Rc::ptr_eq(&self.graph, &other.graph) { return Err(Error::foreign_graph()); }
        Ok(Self { graph: self.graph.clone(), raw: ffi::tensor_concat(&self.raw, &other.raw, dimension)? })
    }
    pub fn append_first(&self, other: &Self) -> Result<Self, Error> { self.append(other, 0) }
    pub fn append(&self, other: &Self, dimension: u32) -> Result<Self, Error> {
        if !Rc::ptr_eq(&self.graph, &other.graph) { return Err(Error::foreign_graph()); }
        Ok(Self { graph: self.graph.clone(), raw: ffi::tensor_append(&self.raw, &other.raw, dimension)? })
    }
}

/// Poplar's runtime-selected 8-bit floating-point format.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuarterFormat { F143, F152 }

impl crate::quarter::QuarterMetadata {
    pub fn with_format(format: QuarterFormat, scale: i8) -> Result<Self, Error> {
        let code = match format { QuarterFormat::F143 => 0, QuarterFormat::F152 => 1 };
        Ok(Self { raw: ffi::quarter_new_format(code, scale)? })
    }
    pub fn from_binary(value: u8) -> Result<Self, Error> { Ok(Self { raw: ffi::quarter_from_binary(value)? }) }
    pub fn try_clone(&self) -> Result<Self, Error> { Ok(Self { raw: ffi::quarter_clone(&self.raw)? }) }
    pub fn assign(&mut self, other: &Self) -> Result<(), Error> { Ok(ffi::quarter_assign(self.raw.pin_mut(), &other.raw)?) }
    pub fn try_eq(&self, other: &Self) -> Result<bool, Error> { Ok(ffi::quarter_equal(&self.raw, &other.raw)?) }
    pub fn try_ne(&self, other: &Self) -> Result<bool, Error> { Ok(ffi::quarter_not_equal(&self.raw, &other.raw)?) }
    pub fn get_binary(&self) -> Result<u8, Error> { Ok(ffi::quarter_binary(&self.raw)?) }
    pub fn set_data(&mut self, data: u8) -> Result<(), Error> { Ok(ffi::quarter_set_data(self.raw.pin_mut(), data)?) }
    pub fn format(&self) -> Result<QuarterFormat, Error> { Ok(match ffi::quarter_format(&self.raw)? { 0 => QuarterFormat::F143, _ => QuarterFormat::F152 }) }
    pub fn scale(&self) -> Result<i8, Error> { Ok(ffi::quarter_scale(&self.raw)?) }
    pub fn to_string(&self) -> Result<String, Error> { Ok(ffi::quarter_string(&self.raw)?.to_string()) }
}

impl crate::device::Target<'_> {
    pub fn hash(&self) -> Result<usize, Error> { Ok(ffi::target_hash(self.raw)?) }
    pub fn serialize(&self) -> Result<String, Error> { Ok(ffi::target_serialize(self.raw)?.to_string()) }
    pub fn target_type(&self) -> Result<TargetType, Error> { Ok(match ffi::target_type_code(self.raw)? { 0 => TargetType::Ipu, 1 => TargetType::IpuModel, 2 => TargetType::Cpu, _ => return Err(Error::invalid_input("unknown Poplar TargetType")) }) }
    pub fn ipu_link_configuration(&self) -> Result<IpuLinkConfiguration, Error> { Ok(match ffi::target_ipu_link_configuration(self.raw)? { 0 => IpuLinkConfiguration::Default, 1 => IpuLinkConfiguration::SlidingWindow, 2 => IpuLinkConfiguration::BarleyTwist, _ => return Err(Error::invalid_input("unknown IpuLinkConfiguration")) }) }
    pub fn ipu_link_topology(&self) -> Result<IpuLinkTopology, Error> { Ok(match ffi::target_ipu_link_topology(self.raw)? { 0 => IpuLinkTopology::Mesh, 1 => IpuLinkTopology::Torus, 2 => IpuLinkTopology::Line, _ => return Err(Error::invalid_input("unknown IpuLinkTopology")) }) }
    pub fn global_exchange_constraints(&self) -> Result<GlobalExchangeConstraints, Error> { Ok(GlobalExchangeConstraints { raw: ffi::target_exchange_constraints(self.raw)? }) }
    pub fn target_system_string(&self) -> Result<String, Error> { Ok(ffi::target_system_string(self.raw)?.to_string()) }
    pub fn memory_element_offsets(&self) -> Result<Vec<u32>, Error> { Ok(ffi::target_memory_offsets(self.raw)?) }
    pub fn supports_exchange_bus_sharing(&self) -> Result<bool, Error> { Ok(ffi::target_exchange_bus_sharing(self.raw)?) }
    pub fn memory_bytes(&self) -> Result<u64, Error> { Ok(ffi::target_memory_bytes(self.raw)?) }
    pub fn tile_host_exchange_xb(&self, tile: u32) -> Result<u32, Error> { Ok(ffi::target_tile_host_exchange_xb(self.raw, tile)?) }
    pub fn tile_host_exchange_context(&self, tile: u32) -> Result<u32, Error> { Ok(ffi::target_tile_host_exchange_context(self.raw, tile)?) }
    pub fn tile_host_exchange_context_position(&self, tile: u32) -> Result<u32, Error> { Ok(ffi::target_tile_host_exchange_context_position(self.raw, tile)?) }
    pub fn get_type_size<T: crate::element::Element>(&self) -> Result<usize, Error> { Ok(ffi::target_type_size(self.raw, T::CODE)?) }
    pub fn vector_width<T: crate::element::Element>(&self) -> Result<u32, Error> { Ok(ffi::target_vector_width(self.raw, T::CODE)?) }
    pub fn weights_per_conv_unit<T: crate::element::Element>(&self) -> Result<u32, Error> { Ok(ffi::target_weights_per_conv_unit(self.raw, T::CODE)?) }
    pub fn conv_unit_input_load_elems_per_cycle<T: crate::element::Element>(&self) -> Result<u32, Error> { Ok(ffi::target_conv_unit_input_load(self.raw, T::CODE)?) }
    pub fn conv_unit_max_pipeline_depth<T: crate::element::Element>(&self) -> Result<u32, Error> { Ok(ffi::target_conv_unit_max_pipeline(self.raw, T::CODE)?) }
    pub fn num_conv_units<A: crate::element::Element, P: crate::element::Element>(&self) -> Result<u32, Error> { Ok(ffi::target_num_conv_units(self.raw, A::CODE, P::CODE)?) }
    pub fn make_fp_ictl_value(&self, inv: bool, div0: bool, oflo: bool, esr: bool, nanoo: bool) -> Result<u32, Error> {
        Ok(ffi::target_make_fp_ictl_value(self.raw, inv, div0, oflo, esr, nanoo)?)
    }
    pub fn type_limits_max_u64<T: crate::element::Element>(&self) -> Result<u64, Error> { Ok(ffi::target_max_u64(self.raw, T::CODE)?) }
    pub fn type_limits_max_i64<T: crate::element::Element>(&self) -> Result<i64, Error> { Ok(ffi::target_max_i64(self.raw, T::CODE)?) }
    pub fn type_limits_lowest_u64<T: crate::element::Element>(&self) -> Result<u64, Error> { Ok(ffi::target_lowest_u64(self.raw, T::CODE)?) }
    pub fn type_limits_lowest_i64<T: crate::element::Element>(&self) -> Result<i64, Error> { Ok(ffi::target_lowest_i64(self.raw, T::CODE)?) }
    pub fn try_eq(&self, other: &crate::device::Target<'_>) -> Result<bool, Error> { Ok(ffi::target_equal(self.raw, other.raw)?) }
    pub fn try_ne(&self, other: &crate::device::Target<'_>) -> Result<bool, Error> { Ok(ffi::target_not_equal(self.raw, other.raw)?) }
    pub fn try_lt(&self, other: &crate::device::Target<'_>) -> Result<bool, Error> { Ok(ffi::target_less(self.raw, other.raw)?) }
    pub fn copy_device_half_to_float(&self, input: &[u16], output: &mut [f32]) -> Result<(), Error> {
        if input.len() != output.len() { return Err(Error::invalid_input("half/float buffer lengths differ")); }
        Ok(ffi::copy_half_to_float(self.raw, input, output)?)
    }
    pub fn copy_float_to_device_half(&self, input: &[f32], output: &mut [u16]) -> Result<(), Error> {
        if input.len() != output.len() { return Err(Error::invalid_input("float/half buffer lengths differ")); }
        Ok(ffi::copy_float_to_half(self.raw, input, output)?)
    }
    pub fn copy_device_half_to_double(&self, input: &[u16], output: &mut [f64]) -> Result<(), Error> {
        if input.len() != output.len() { return Err(Error::invalid_input("half/double buffer lengths differ")); }
        Ok(ffi::copy_half_to_double(self.raw, input, output)?)
    }
    pub fn copy_double_to_device_half(&self, input: &[f64], output: &mut [u16]) -> Result<(), Error> {
        if input.len() != output.len() { return Err(Error::invalid_input("double/half buffer lengths differ")); }
        Ok(ffi::copy_double_to_half(self.raw, input, output)?)
    }
}

/// Poplar's tensor view rearrangement adapter.
pub struct TensorRearranger { raw: UniquePtr<ffi::TensorRearranger> }
impl TensorRearranger {
    pub fn new() -> Result<Self, Error> { Ok(Self { raw: ffi::rearranger_new()? }) }
    pub fn try_clone(&self) -> Result<Self, Error> { Ok(Self { raw: ffi::rearranger_clone(&self.raw)? }) }
    pub fn assign(&mut self, other: &Self) -> Result<(), Error> { Ok(ffi::rearranger_assign(self.raw.pin_mut(), &other.raw)?) }
    pub fn is_valid(&self) -> Result<bool, Error> { Ok(ffi::rearranger_valid(&self.raw)?) }
    pub fn rearrange(&self, tensor: &crate::graph::Tensor) -> Result<crate::graph::Tensor, Error> {
        Ok(crate::graph::Tensor { graph: tensor.graph.clone(), raw: ffi::rearrange_tensor(&self.raw, &tensor.raw)? })
    }
    pub fn undo_rearrangement(&self, tensor: &crate::graph::Tensor) -> Result<crate::graph::Tensor, Error> {
        Ok(crate::graph::Tensor { graph: tensor.graph.clone(), raw: ffi::undo_rearrange_tensor(&self.raw, &tensor.raw)? })
    }
    pub fn rearrange_intervals(&self, intervals: &crate::interval::IntervalList) -> Result<crate::interval::IntervalList, Error> {
        Ok(crate::interval::IntervalList { raw: ffi::rearrange_intervals(&self.raw, &intervals.raw)? })
    }
    pub fn undo_rearrangement_intervals(&self, intervals: &crate::interval::IntervalList) -> Result<crate::interval::IntervalList, Error> {
        Ok(crate::interval::IntervalList { raw: ffi::undo_rearrange_intervals(&self.raw, &intervals.raw)? })
    }
}

/// Performance-estimator result returned to Poplar.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VertexPerfEstimate { pub cycles: u64, pub flops: u64 }

/// Borrowed introspection view, valid only during a performance-estimator callback.
pub struct VertexIntrospectorView<'a> { address: usize, graph: crate::graph::GraphCell, _scope: std::marker::PhantomData<&'a ()> }
impl VertexIntrospectorView<'_> {
    pub fn field_info(&self, name: &str) -> Result<FieldData, Error> {
        Ok(FieldData { raw: ffi::vertex_field_info(self.address, name)? })
    }
    pub fn get_compute_set(&self) -> Result<crate::graph::ComputeSet, Error> {
        Ok(crate::graph::ComputeSet { graph: self.graph.clone(), raw: ffi::vertex_compute_set(self.address)? })
    }
}

/// Borrowed target view, valid only during a performance-estimator callback.
pub struct TargetView<'a> { address: usize, _scope: std::marker::PhantomData<&'a ()> }
impl TargetView<'_> {
    pub fn as_target(&self) -> crate::device::Target<'_> {
        // SAFETY: constructed only by the trampoline from a live C++ Target reference; the view lifetime
        // is constrained to the callback invocation, so the borrowed opaque reference cannot escape it.
        let raw = unsafe { &*(self.address as *const poplar_sys::ffi::Target) };
        crate::device::Target { raw }
    }
}

/// SizeT replacement returned by Poplar FieldData::operator[].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FieldSize { value: usize }
impl FieldSize { pub fn size(&self) -> usize { self.value } }

/// Introspected metadata for one vertex field.
pub struct FieldData { raw: UniquePtr<ffi::FieldData> }
impl FieldData {
    pub fn initial_value<T: crate::element::Element>(&self, target: &TargetView<'_>) -> Result<T, Error> {
        check_field_element::<T>()?;
        let target = target.as_target();
        let raw = ffi::field_initial_value(&self.raw, target.raw, T::CODE)?;
        let bytes = ffi::field_initial_value_bytes(&raw)?;
        let mut values = decode_elements::<T>(&bytes)?;
        if values.len() != 1 { return Err(Error::invalid_input("Poplar scalar initial value had an unexpected size")); }
        Ok(values.remove(0))
    }
    pub fn initial_values<T: crate::element::Element>(&self, target: &TargetView<'_>) -> Result<Vec<Vec<T>>, Error> {
        check_field_element::<T>()?;
        if T::CODE == 0 { return Err(Error::invalid_input("Poplar bool vector initial-values use std::vector<bool>, which has no writable bool* storage")); }
        let target = target.as_target();
        let raw = ffi::field_initial_values(&self.raw, target.raw, T::CODE)?;
        let sizes: Result<Vec<_>, Error> = (0..ffi::field_values_rows(&raw)?).map(|i| Ok(ffi::field_values_row_size(&raw, i)?)).collect();
        let sizes = sizes?;
        let bytes = ffi::field_values_bytes(&raw)?;
        let flat = decode_elements::<T>(&bytes)?;
        let expected: usize = sizes.iter().sum();
        if expected != flat.len() { return Err(Error::invalid_input("Poplar vector initial-value size mismatch")); }
        let mut values = flat.into_iter();
        Ok(sizes.into_iter().map(|n| values.by_ref().take(n).collect()).collect())
    }
    pub fn rank(&self) -> Result<u32, Error> { Ok(ffi::field_rank(&self.raw)?) }
    pub fn size(&self) -> Result<usize, Error> { Ok(ffi::field_size(&self.raw)?) }
    pub fn size_at_index(&self, index: usize) -> Result<usize, Error> { Ok(ffi::field_size_at_index(&self.raw, index)?) }
    pub fn size_info_at_index(&self, index: usize) -> Result<FieldSize, Error> { Ok(FieldSize { value: self.size_at_index(index)? }) }
    pub fn name(&self) -> Result<String, Error> { Ok(ffi::field_name(&self.raw)?.to_string()) }
    pub fn profiler_vector_layout(&self, level: usize) -> Result<String, Error> { Ok(ffi::field_vector_layout(&self.raw, level)?.to_string()) }
    pub fn profiler_vector_list_layout(&self) -> Result<String, Error> { Ok(ffi::field_vector_list_layout(&self.raw)?.to_string()) }
}

/// Callback registration adapter for core-graph2 integration.
///
/// `core-graph2`'s `Graph::registerPerfEstimator` wrapper (Poplar Graph.hpp:932 / setPerfEstimate)
/// must construct this with the registering graph and pass `state()` to the C++ shim. That graph cell
/// is used to bind callback `VertexIntrospectorView::get_compute_set()` results to the owning graph.
pub(crate) struct PerfEstimatorAdapter { state: usize }
impl PerfEstimatorAdapter {
    pub(crate) fn new<F>(graph: &crate::graph::Graph, callback: F) -> Self
    where F: for<'a> Fn(&VertexIntrospectorView<'a>, &TargetView<'a>) -> Result<VertexPerfEstimate, Error> + 'static {
        let graph_cell = graph.cell.clone();
        let state = poplar_sys::bridge::core_misc::leak_perf_state(Box::new(move |vertex_address, target_address| {
            let vertex = VertexIntrospectorView { address: vertex_address, graph: graph_cell.clone(), _scope: std::marker::PhantomData };
            let target = TargetView { address: target_address, _scope: std::marker::PhantomData };
            callback(&vertex, &target).map(|v| (v.cycles, v.flops)).map_err(|e| e.to_string())
        }));
        Self { state }
    }
    pub(crate) fn state(&self) -> usize { self.state }
}


#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TargetType { Ipu, IpuModel, Cpu }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IpuLinkConfiguration { Default, SlidingWindow, BarleyTwist }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IpuLinkTopology { Mesh, Torus, Line }

/// Copy of target global-exchange constraints with indexed flow access.
pub struct GlobalExchangeConstraints { raw: UniquePtr<ffi::GlobalExchangeConstraints> }
impl GlobalExchangeConstraints {
    pub fn len(&self) -> Result<usize, Error> { Ok(ffi::exchange_constraint_count(&self.raw)?) }
    pub fn is_empty(&self) -> Result<bool, Error> { Ok(self.len()? == 0) }
    pub fn bandwidth(&self, index: usize) -> Result<f64, Error> { Ok(ffi::exchange_constraint_bandwidth(&self.raw, index)?) }
    pub fn flow_count(&self, index: usize) -> Result<usize, Error> { Ok(ffi::exchange_constraint_flow_count(&self.raw, index)?) }
    pub fn flow(&self, index: usize, flow: usize) -> Result<(u32, u32), Error> {
        Ok((ffi::exchange_constraint_flow_src(&self.raw, index, flow)?, ffi::exchange_constraint_flow_dst(&self.raw, index, flow)?))
    }
}

fn check_field_element<T: crate::element::Element>() -> Result<(), Error> {
    if matches!(T::CODE, 0 | 3 | 4 | 5 | 7 | 8 | 10) { Ok(()) }
    else { Err(Error::invalid_input("field initial values support bool, i32, i64, u8, u32, u64, and f32")) }
}

fn decode_elements<T: crate::element::Element>(bytes: &[u8]) -> Result<Vec<T>, Error> {
    if T::SIZE == 0 || !bytes.len().is_multiple_of(T::SIZE) { return Err(Error::invalid_input("Poplar element byte size mismatch")); }
    let count = bytes.len() / T::SIZE;
    let mut slots = Vec::<std::mem::MaybeUninit<T>>::with_capacity(count);
    // SAFETY: MaybeUninit<T> may be left uninitialized; it is not observed as T until decode completes.
    unsafe { slots.set_len(count); }
    // SAFETY: Element is sealed to the supported POD scalar types. The checked byte size is exact and decode
    // initializes every output slot for a complete input buffer.
    let out = unsafe { std::slice::from_raw_parts_mut(slots.as_mut_ptr().cast::<T>(), count) };
    T::decode(bytes, out);
    let ptr = slots.as_mut_ptr().cast::<T>();
    let len = slots.len();
    let cap = slots.capacity();
    std::mem::forget(slots);
    // SAFETY: every slot is initialized by Element::decode; the Vec allocation layout is identical for T and MaybeUninit<T>.
    Ok(unsafe { Vec::from_raw_parts(ptr, len, cap) })
}

/// Owned value wrapper for Poplar Target constructors and stream serialization.
pub struct OwnedTarget { raw: UniquePtr<ffi::OwnedTarget> }
impl OwnedTarget {
    pub fn new() -> Result<Self, Error> { Ok(Self { raw: ffi::owned_target_new()? }) }
    pub fn try_clone(&self) -> Result<Self, Error> { Ok(Self { raw: ffi::owned_target_clone(&self.raw)? }) }
    pub fn try_move(mut self) -> Result<Self, Error> { Ok(Self { raw: ffi::owned_target_move(self.raw.pin_mut())? }) }
    pub fn copy_assign(&mut self, other: &Self) -> Result<(), Error> { Ok(ffi::owned_target_copy_assign(self.raw.pin_mut(), &other.raw)?) }
    pub fn move_assign(&mut self, other: &mut Self) -> Result<(), Error> { Ok(ffi::owned_target_move_assign(self.raw.pin_mut(), other.raw.pin_mut())?) }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> { Ok(Self { raw: ffi::owned_target_deserialize(bytes)? }) }
    pub fn to_bytes(&self) -> Result<Vec<u8>, Error> { Ok(ffi::owned_target_serialize(&self.raw)?) }
    pub fn as_target(&self) -> crate::device::Target<'_> {
        crate::device::Target::from_raw(ffi::owned_target_get(&self.raw))
    }
    #[cfg(feature = "non-ipu-targets")]
    pub fn create_virtual_target(&self, num_ipus: u32, tiles_per_ipu: u32) -> Result<Self, Error> {
        Ok(Self { raw: ffi::owned_target_create_virtual(&self.raw, num_ipus, tiles_per_ipu)? })
    }
    #[cfg(feature = "non-ipu-targets")]
    pub fn create_cpu_target(accurate_half: bool, num_ipus: u32) -> Result<Self, Error> {
        Ok(Self { raw: ffi::owned_target_create_cpu(accurate_half, num_ipus)? })
    }
    #[cfg(feature = "non-ipu-targets")]
    pub fn create_ipu_target(system: &str, options: &crate::options::OptionFlags) -> Result<Self, Error> {
        Ok(Self { raw: ffi::owned_target_create_ipu(system, options.raw())? })
    }
    #[cfg(feature = "non-ipu-targets")]
    pub fn create_ipu_target_num(num_ipus: u32, system: &str, options: &crate::options::OptionFlags) -> Result<Self, Error> {
        Ok(Self { raw: ffi::owned_target_create_ipu_num(num_ipus, system, options.raw())? })
    }
    #[cfg(feature = "non-ipu-targets")]
    pub fn create_ipu_target_virtual(num_ipus: u32, tiles_per_ipu: u32, system: &str, options: &crate::options::OptionFlags) -> Result<Self, Error> {
        Ok(Self { raw: ffi::owned_target_create_ipu_virtual(num_ipus, tiles_per_ipu, system, options.raw())? })
    }
    #[cfg(feature = "non-ipu-targets")]
    #[deprecated(note = "use create_ipu_target_num; this wrapper sources legacy TargetOptions from an existing target")]
    pub fn create_ipu_target_deprecated_num(num_ipus: u32, system: &str, options_source: &Self) -> Result<Self, Error> {
        Ok(Self { raw: ffi::owned_target_create_ipu_deprecated_num(num_ipus, system, &options_source.raw)? })
    }
    #[cfg(feature = "non-ipu-targets")]
    #[deprecated(note = "use create_ipu_target_virtual; this wrapper sources legacy TargetOptions from an existing target")]
    pub fn create_ipu_target_deprecated_virtual(num_ipus: u32, tiles_per_ipu: u32, system: &str, options_source: &Self) -> Result<Self, Error> {
        Ok(Self { raw: ffi::owned_target_create_ipu_deprecated_virtual(num_ipus, tiles_per_ipu, system, &options_source.raw)? })
    }
}

#[cfg(all(test, feature = "ipu-tests"))]
mod perf_estimator_tests {
    use super::*;

    #[test]
    #[ignore = "physical IPU graph registration; run through scripts/run_ipu_tests.sh"]
    fn perf_estimator_registers_with_graph_bound_state() {
        let device = crate::get_device(0).expect("device");
        let graph = crate::Graph::new(&device).expect("graph");
        let adapter = PerfEstimatorAdapter::new(&graph, |_vertex, _target| {
            Ok(VertexPerfEstimate { cycles: 1, flops: 0 })
        });
        let mut raw = graph.cell.borrow_mut();
        ffi::graph_register_perf_estimator(raw.pin_mut(), "CoreMiscPerfProbe", adapter.state())
            .expect("register estimator");
    }
}
