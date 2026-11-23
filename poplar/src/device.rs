//! IPU devices and targets.
//!
//! [`get_device`] returns a [`Device`] by Poplar device id (as listed by `gc-info -l`); attaching it
//! reserves the hardware for this process until [`Device::detach`] or drop. [`Target`] exposes the
//! hardware description (`arch`, tile count, bytes per tile, and the full getter family of
//! `poplar::Target`). Non-IPU device types are only available with the `non-ipu-targets` feature.

use std::sync::Arc;

use poplar_sys::bridge::core_runtime::ffi as rt;
use poplar_sys::{ffi, UniquePtr};

use crate::error::Error;

/// Owned Poplar device handle. Metadata queries never attach the device.
/// Engines hold a clone while loaded, so the device outlives them.
#[derive(Clone)]
pub struct Device {
    pub(crate) inner: Arc<DeviceInner>,
}

pub(crate) struct DeviceInner {
    pub(crate) raw: UniquePtr<ffi::Device>,
}

/// Borrowed view of a device target.
pub struct Target<'a> {
    pub(crate) raw: &'a ffi::Target,
}

pub fn device_count() -> Result<u32, Error> {
    Ok(ffi::device_count()?)
}

pub fn get_device(id: u32) -> Result<Device, Error> {
    Ok(Device {
        inner: Arc::new(DeviceInner {
            raw: ffi::get_device(id)?,
        }),
    })
}

impl Device {
    pub fn id(&self) -> Result<u32, Error> {
        Ok(ffi::device_id(&self.inner.raw)?)
    }

    pub fn is_attached(&self) -> Result<bool, Error> {
        Ok(ffi::device_is_attached(&self.inner.raw)?)
    }

    /// Attaches to the hardware. Returns `false` when the device could not be attached.
    pub fn attach(&self) -> Result<bool, Error> {
        Ok(ffi::device_attach(&self.inner.raw)?)
    }

    pub fn detach(&self) -> Result<(), Error> {
        Ok(ffi::device_detach(&self.inner.raw)?)
    }

    pub fn target(&self) -> Result<Target<'_>, Error> {
        Ok(Target::from_raw(ffi::device_target(&self.inner.raw)?))
    }
}

impl<'a> Target<'a> {
    pub(crate) fn from_raw(raw: &'a ffi::Target) -> Self { Self { raw } }
}

impl Target<'_> {
    /// Architecture string, for example `ipu2`.
    pub fn arch(&self) -> Result<String, Error> {
        Ok(ffi::target_arch(self.raw)?)
    }

    pub fn num_ipus(&self) -> Result<u32, Error> {
        Ok(ffi::target_num_ipus(self.raw)?)
    }

    pub fn tiles_per_ipu(&self) -> Result<u32, Error> {
        Ok(ffi::target_tiles_per_ipu(self.raw)?)
    }

    pub fn bytes_per_tile(&self) -> Result<u32, Error> {
        Ok(ffi::target_bytes_per_tile(self.raw)?)
    }
}

impl Target<'_> {
    pub fn num_worker_contexts(&self) -> Result<u32, Error> {
        Ok(ffi::target_num_worker_contexts(self.raw)?)
    }

    pub fn exchange_bytes_per_cycle(&self) -> Result<u32, Error> {
        Ok(ffi::target_exchange_bytes_per_cycle(self.raw)?)
    }

    pub fn memcpy_bytes_per_cycle(&self) -> Result<u32, Error> {
        Ok(ffi::target_memcpy_bytes_per_cycle(self.raw)?)
    }

    pub fn min_ipu_sync_delay(&self) -> Result<u32, Error> {
        Ok(ffi::target_min_ipu_sync_delay(self.raw)?)
    }

    pub fn global_sync_cycles(&self) -> Result<u32, Error> {
        Ok(ffi::target_global_sync_cycles(self.raw)?)
    }

    pub fn interleaved_memory_element_index(&self) -> Result<u32, Error> {
        Ok(ffi::target_interleaved_memory_element_index(self.raw)?)
    }

    pub fn num_stride_bits(&self) -> Result<u32, Error> {
        Ok(ffi::target_num_stride_bits(self.raw)?)
    }

    pub fn data_path_width(&self) -> Result<u32, Error> {
        Ok(ffi::target_data_path_width(self.raw)?)
    }

    pub fn fp8_conv_unit_max_pipeline_depth(&self) -> Result<u32, Error> {
        Ok(ffi::target_fp8_conv_unit_max_pipeline_depth(self.raw)?)
    }

    pub fn fp16_conv_unit_max_pipeline_depth(&self) -> Result<u32, Error> {
        Ok(ffi::target_fp16_conv_unit_max_pipeline_depth(self.raw)?)
    }

    pub fn fp32_conv_unit_max_pipeline_depth(&self) -> Result<u32, Error> {
        Ok(ffi::target_fp32_conv_unit_max_pipeline_depth(self.raw)?)
    }

    pub fn fp8_conv_unit_input_load_elems_per_cycle(&self) -> Result<u32, Error> {
        Ok(ffi::target_fp8_conv_unit_input_load_elems_per_cycle(self.raw)?)
    }

    pub fn fp16_conv_unit_input_load_elems_per_cycle(&self) -> Result<u32, Error> {
        Ok(ffi::target_fp16_conv_unit_input_load_elems_per_cycle(self.raw)?)
    }

    pub fn fp32_conv_unit_input_load_elems_per_cycle(&self) -> Result<u32, Error> {
        Ok(ffi::target_fp32_conv_unit_input_load_elems_per_cycle(self.raw)?)
    }

    pub fn fp16_in_fp16_out_conv_units_per_tile(&self) -> Result<u32, Error> {
        Ok(ffi::target_fp16_in_fp16_out_conv_units_per_tile(self.raw)?)
    }

    pub fn fp16_in_fp32_out_conv_units_per_tile(&self) -> Result<u32, Error> {
        Ok(ffi::target_fp16_in_fp32_out_conv_units_per_tile(self.raw)?)
    }

    pub fn fp32_in_fp32_out_conv_units_per_tile(&self) -> Result<u32, Error> {
        Ok(ffi::target_fp32_in_fp32_out_conv_units_per_tile(self.raw)?)
    }

    pub fn fp8_in_fp16_out_conv_units_per_tile(&self) -> Result<u32, Error> {
        Ok(ffi::target_fp8_in_fp16_out_conv_units_per_tile(self.raw)?)
    }

    pub fn conv_unit_coeff_load_bytes_per_cycle(&self) -> Result<u32, Error> {
        Ok(ffi::target_conv_unit_coeff_load_bytes_per_cycle(self.raw)?)
    }

    pub fn rpt_count_max(&self) -> Result<u32, Error> {
        Ok(ffi::target_rpt_count_max(self.raw)?)
    }

    pub fn tiles_per_shared_exchange_bus(&self) -> Result<u32, Error> {
        Ok(ffi::target_tiles_per_shared_exchange_bus(self.raw)?)
    }

    pub fn num_tiles(&self) -> Result<u32, Error> {
        Ok(ffi::target_num_tiles(self.raw)?)
    }

    pub fn float_vector_width(&self) -> Result<u32, Error> {
        Ok(ffi::target_float_vector_width(self.raw)?)
    }

    pub fn half_vector_width(&self) -> Result<u32, Error> {
        Ok(ffi::target_half_vector_width(self.raw)?)
    }

    pub fn quarter_vector_width(&self) -> Result<u32, Error> {
        Ok(ffi::target_quarter_vector_width(self.raw)?)
    }

    pub fn quarter_metadata_vector_width(&self) -> Result<u32, Error> {
        Ok(ffi::target_quarter_metadata_vector_width(self.raw)?)
    }

    pub fn max_ipu_sync_delay(&self) -> Result<u32, Error> {
        Ok(ffi::target_max_ipu_sync_delay(self.raw)?)
    }

    pub fn num_tiles_per_xb_context(&self) -> Result<u32, Error> {
        Ok(ffi::target_num_tiles_per_xb_context(self.raw)?)
    }

    pub fn num_contexts_per_xb(&self) -> Result<u32, Error> {
        Ok(ffi::target_num_contexts_per_xb(self.raw)?)
    }

    pub fn fp_ictl_reg_index(&self) -> Result<u32, Error> {
        Ok(ffi::target_fp_ictl_reg_index(self.raw)?)
    }

    pub fn dbg_data_reg_index(&self) -> Result<u32, Error> {
        Ok(ffi::target_dbg_data_reg_index(self.raw)?)
    }

    pub fn ipu_link_domain_size(&self) -> Result<u32, Error> {
        Ok(ffi::target_ipu_link_domain_size(self.raw)?)
    }

    pub fn instance_size(&self) -> Result<u32, Error> {
        Ok(ffi::target_instance_size(self.raw)?)
    }

    pub fn atomic_store_granularity(&self) -> Result<usize, Error> {
        Ok(ffi::target_atomic_store_granularity(self.raw)?)
    }

    pub fn tile_clock_frequency(&self) -> Result<f64, Error> {
        Ok(ffi::target_tile_clock_frequency(self.raw)?)
    }

    pub fn gateway_mode(&self) -> Result<bool, Error> {
        Ok(ffi::target_gateway_mode(self.raw)?)
    }

}

impl Target<'_> {
    /// Raw cxx handle for the per-library bridges. Re-import with `type Target = crate::ffi::Target;` (`poplar/CORE_INTERFACES.md`).
    pub fn raw(&self) -> &poplar_sys::ffi::Target {
        self.raw
    }
}

/// `IPUAttributes::AttributeId` (graphcore_target_access/IPUAttributes.h:24); the value is the SDK enumerator.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct IpuAttributeId(pub u32);
impl IpuAttributeId {
    pub const DEVICE_ID: Self = Self(0);
    pub const BOARD_TYPE: Self = Self(4);
    pub const CLOCK_FREQUENCY: Self = Self(5);
    pub const DRIVER_VERSION: Self = Self(7);
    pub const IPU_ARCHITECTURE: Self = Self(18);
    /// Highest enumerator in the Poplar 3.3.0 header (`ICUBootloaderVersion`).
    pub const MAX: Self = Self(77);
}

impl Device {
    pub(crate) fn from_raw(raw: UniquePtr<ffi::Device>) -> Self {
        Self { inner: Arc::new(DeviceInner { raw }) }
    }

    /// Driver version `(major, minor, point)`. Poplar throws unless the device is an attached IPU.
    pub fn driver_version(&self) -> Result<(u32, u32, u32), Error> {
        let v = rt::device_driver_version(&self.inner.raw)?;
        match v.as_slice() {
            [major, minor, point] => Ok((*major, *minor, *point)),
            _ => Err(Error::invalid_input("Poplar driver version must have three components")),
        }
    }

    /// Poplar throws unless the device is an attached IPU.
    pub fn supports_remote_buffers(&self) -> Result<bool, Error> {
        Ok(rt::device_supports_remote_buffers(&self.inner.raw)?)
    }

    /// Poplar throws unless the device is an attached IPU.
    pub fn has_gateway(&self) -> Result<bool, Error> {
        Ok(rt::device_has_gateway(&self.inner.raw)?)
    }

    /// All device attributes as `(name, value)` pairs, in Poplar's map order.
    #[deprecated(note = "Poplar deprecates Device::getAttributes; use Device::attribute")]
    pub fn attributes(&self) -> Result<Vec<(String, String)>, Error> {
        let mut flat = rt::device_attributes(&self.inner.raw)?.into_iter();
        let mut out = Vec::new();
        while let (Some(key), Some(value)) = (flat.next(), flat.next()) {
            out.push((key, value));
        }
        Ok(out)
    }

    pub fn attribute(&self, id: IpuAttributeId) -> Result<String, Error> {
        if id.0 > IpuAttributeId::MAX.0 {
            return Err(Error::invalid_input("unknown IPUAttributes::AttributeId"));
        }
        Ok(rt::device_attribute(&self.inner.raw, id.0)?)
    }

    pub fn numa_topology(&self) -> Result<Vec<i32>, Error> {
        Ok(rt::device_numa_topology(&self.inner.raw)?)
    }

    /// `-1` entries mean NUMA pinning is disabled for that IPU.
    pub fn numa_nodes_used_for_ipus(&self) -> Result<Vec<i32>, Error> {
        Ok(rt::device_numa_nodes_used_for_ipus(&self.inner.raw)?)
    }

    pub fn driver_ids(&self) -> Result<Vec<u32>, Error> {
        Ok(rt::device_driver_ids(&self.inner.raw)?)
    }

    /// Resets the device state.
    // WARN: hardware side effect; this project's IPU safety rules forbid calling it outside an approved run.
    pub fn reset(&self) -> Result<(), Error> {
        Ok(rt::device_reset(&self.inner.raw)?)
    }

    /// Moves the underlying device into a virtual device exposing `tiles_per_ipu` tiles per IPU.
    /// Requires the only handle to this device (no clones, no loaded engine).
    pub fn create_virtual_device(self, tiles_per_ipu: u32) -> Result<Device, Error> {
        let mut inner = Arc::try_unwrap(self.inner)
            .map_err(|_| Error::invalid_input("create_virtual_device needs the only handle to the device"))?;
        Ok(Device::from_raw(rt::device_create_virtual(inner.raw.pin_mut(), tiles_per_ipu)?))
    }

    #[cfg(feature = "non-ipu-targets")]
    pub fn create_cpu_device(num_ipus: u32) -> Result<Device, Error> {
        Ok(Device::from_raw(rt::device_create_cpu(num_ipus)?))
    }

    /// Poplar marks this constructor internal-use only.
    #[cfg(feature = "non-ipu-targets")]
    pub fn create_simulator_device(target: &Target<'_>, options: &crate::options::OptionFlags) -> Result<Device, Error> {
        Ok(Device::from_raw(rt::device_create_simulator(target.raw, &options.raw)?))
    }
}

/// Owned `poplar::DeviceManager`. Listing devices never attaches them.
pub struct DeviceManager {
    raw: UniquePtr<rt::DeviceManager>,
}

impl DeviceManager {
    /// `DeviceManager::createDeviceManager()` for the current host.
    pub fn new() -> Result<Self, Error> {
        Ok(Self { raw: rt::device_manager_create()? })
    }

    pub fn num_devices(&self) -> Result<usize, Error> {
        Ok(rt::device_manager_num_devices(&self.raw)?)
    }

    pub fn get_device(&self, id: u32, options: &crate::options::OptionFlags) -> Result<Device, Error> {
        Ok(Device::from_raw(rt::device_manager_get_device(&self.raw, id, &options.raw)?))
    }

    pub fn get_devices(&self, options: &crate::options::OptionFlags) -> Result<Vec<Device>, Error> {
        take_devices(rt::device_manager_get_devices(&self.raw, &options.raw)?)
    }

    /// Devices of `target_type` with `required_num_ipus` IPUs. IPU model and CPU types need `non-ipu-targets`.
    pub fn get_devices_of_type(
        &self,
        target_type: crate::core_types::small_types::TargetType,
        required_num_ipus: u32,
        options: &crate::options::OptionFlags,
    ) -> Result<Vec<Device>, Error> {
        if !cfg!(feature = "non-ipu-targets") && target_type != crate::core_types::small_types::TargetType::Ipu {
            return Err(Error::invalid_input("IPU model and CPU devices require the non-ipu-targets feature"));
        }
        take_devices(rt::device_manager_get_devices_typed(&self.raw, target_type as u32, required_num_ipus, &options.raw)?)
    }

    pub fn child_device_ids(&self, parent_id: u32, num_child_device_ipus: u32) -> Result<Vec<u32>, Error> {
        Ok(rt::device_manager_child_device_ids(&self.raw, parent_id, num_child_device_ipus)?)
    }
}

fn take_devices(mut list: UniquePtr<rt::DeviceList>) -> Result<Vec<Device>, Error> {
    let len = rt::device_list_size(&list);
    let mut out = Vec::with_capacity(len);
    for index in 0..len {
        out.push(Device::from_raw(rt::device_list_take(list.pin_mut(), index)?));
    }
    Ok(out)
}

/// `poplar::IPUModel::RelativeSyncDelayType` (IPUModel.hpp:53).
#[cfg(feature = "non-ipu-targets")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum RelativeSyncDelayType {
    Auto = 0,
    NoDelay = 1,
}

/// `poplar::IPUModel`: a CPU-run performance model of an IPU (IPUModel.hpp:15).
#[cfg(feature = "non-ipu-targets")]
pub struct IpuModel {
    raw: UniquePtr<rt::IPUModel>,
}

#[cfg(feature = "non-ipu-targets")]
impl IpuModel {
    /// `IPUModel(const char *IPUVersion)`; Poplar accepts `"ipu1"` and `"ipu2"`.
    pub fn new(ipu_version: &str) -> Result<Self, Error> {
        if ipu_version.contains('\0') {
            return Err(Error::invalid_input("IPU version must not contain NUL"));
        }
        Ok(Self { raw: rt::ipu_model_new(ipu_version)? })
    }

    pub fn ipu_version(&self) -> String {
        rt::ipu_model_version(&self.raw)
    }

    pub fn num_ipus(&self) -> u32 {
        rt::ipu_model_num_ipus(&self.raw)
    }

    pub fn set_num_ipus(&mut self, value: u32) {
        rt::ipu_model_set_num_ipus(self.raw.pin_mut(), value)
    }

    pub fn tiles_per_ipu(&self) -> u32 {
        rt::ipu_model_tiles_per_ipu(&self.raw)
    }

    pub fn set_tiles_per_ipu(&mut self, value: u32) {
        rt::ipu_model_set_tiles_per_ipu(self.raw.pin_mut(), value)
    }

    pub fn compile_ipu_code(&self) -> bool {
        rt::ipu_model_compile_ipu_code(&self.raw)
    }

    pub fn set_compile_ipu_code(&mut self, value: bool) {
        rt::ipu_model_set_compile_ipu_code(self.raw.pin_mut(), value)
    }

    pub fn relative_sync_delay(&self) -> Result<RelativeSyncDelayType, Error> {
        match rt::ipu_model_relative_sync_delay(&self.raw) {
            0 => Ok(RelativeSyncDelayType::Auto),
            1 => Ok(RelativeSyncDelayType::NoDelay),
            _ => Err(Error::invalid_input("unknown IPUModel::RelativeSyncDelayType")),
        }
    }

    pub fn set_relative_sync_delay(&mut self, value: RelativeSyncDelayType) -> Result<(), Error> {
        Ok(rt::ipu_model_set_relative_sync_delay(self.raw.pin_mut(), value as u32)?)
    }

    /// `createDevice(opts, accurateHalf, deviceManagerId)`; `None` uses Poplar's default id.
    pub fn create_device(
        &self,
        options: &crate::options::OptionFlags,
        accurate_half: bool,
        device_manager_id: Option<u32>,
    ) -> Result<Device, Error> {
        let id = device_manager_id.unwrap_or(u32::MAX);
        Ok(Device::from_raw(rt::ipu_model_create_device(&self.raw, &options.raw, accurate_half, id)?))
    }
}

/// `IPUModel::operator==` / `operator!=` (IPUModel.hpp:119-120).
#[cfg(feature = "non-ipu-targets")]
impl PartialEq for IpuModel {
    fn eq(&self, other: &Self) -> bool {
        rt::ipu_model_equal(&self.raw, &other.raw)
    }
    #[allow(clippy::partialeq_ne_impl)]
    fn ne(&self, other: &Self) -> bool {
        rt::ipu_model_not_equal(&self.raw, &other.raw)
    }
}
