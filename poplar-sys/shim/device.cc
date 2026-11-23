#include "device.h"

#include <poplar/DeviceManager.hpp>

namespace poplar_shim {

std::unique_ptr<poplar::Device> get_device(std::uint32_t id) {
  auto manager = poplar::DeviceManager::createDeviceManager();
  return std::make_unique<poplar::Device>(manager.getDevice(id));
}

std::uint32_t device_count() {
  auto manager = poplar::DeviceManager::createDeviceManager();
  return static_cast<std::uint32_t>(manager.getNumDevices());
}

std::uint32_t device_id(const poplar::Device &device) { return device.getId(); }

bool device_is_attached(const poplar::Device &device) { return device.isAttached(); }

const poplar::Target &device_target(const poplar::Device &device) { return device.getTarget(); }

std::uint32_t target_num_ipus(const poplar::Target &target) { return target.getNumIPUs(); }

std::uint32_t target_tiles_per_ipu(const poplar::Target &target) { return target.getTilesPerIPU(); }

std::uint32_t target_bytes_per_tile(const poplar::Target &target) { return target.getBytesPerTile(); }

} // namespace poplar_shim

namespace poplar_shim {

std::uint32_t target_num_worker_contexts(const poplar::Target &target) {
  return target.getNumWorkerContexts();
}

std::uint32_t target_exchange_bytes_per_cycle(const poplar::Target &target) {
  return target.getExchangeBytesPerCycle();
}

std::uint32_t target_memcpy_bytes_per_cycle(const poplar::Target &target) {
  return target.getMemcpyBytesPerCycle();
}

std::uint32_t target_min_ipu_sync_delay(const poplar::Target &target) {
  return target.getMinIPUSyncDelay();
}

std::uint32_t target_global_sync_cycles(const poplar::Target &target) {
  return target.getGlobalSyncCycles();
}

std::uint32_t target_interleaved_memory_element_index(const poplar::Target &target) {
  return target.getInterleavedMemoryElementIndex();
}

std::uint32_t target_num_stride_bits(const poplar::Target &target) {
  return target.getNumStrideBits();
}

std::uint32_t target_data_path_width(const poplar::Target &target) {
  return target.getDataPathWidth();
}

std::uint32_t target_fp8_conv_unit_max_pipeline_depth(const poplar::Target &target) {
  return target.getFp8ConvUnitMaxPipelineDepth();
}

std::uint32_t target_fp16_conv_unit_max_pipeline_depth(const poplar::Target &target) {
  return target.getFp16ConvUnitMaxPipelineDepth();
}

std::uint32_t target_fp32_conv_unit_max_pipeline_depth(const poplar::Target &target) {
  return target.getFp32ConvUnitMaxPipelineDepth();
}

std::uint32_t target_fp8_conv_unit_input_load_elems_per_cycle(const poplar::Target &target) {
  return target.getFp8ConvUnitInputLoadElemsPerCycle();
}

std::uint32_t target_fp16_conv_unit_input_load_elems_per_cycle(const poplar::Target &target) {
  return target.getFp16ConvUnitInputLoadElemsPerCycle();
}

std::uint32_t target_fp32_conv_unit_input_load_elems_per_cycle(const poplar::Target &target) {
  return target.getFp32ConvUnitInputLoadElemsPerCycle();
}

std::uint32_t target_fp16_in_fp16_out_conv_units_per_tile(const poplar::Target &target) {
  return target.getFp16InFp16OutConvUnitsPerTile();
}

std::uint32_t target_fp16_in_fp32_out_conv_units_per_tile(const poplar::Target &target) {
  return target.getFp16InFp32OutConvUnitsPerTile();
}

std::uint32_t target_fp32_in_fp32_out_conv_units_per_tile(const poplar::Target &target) {
  return target.getFp32InFp32OutConvUnitsPerTile();
}

std::uint32_t target_fp8_in_fp16_out_conv_units_per_tile(const poplar::Target &target) {
  return target.getFp8InFp16OutConvUnitsPerTile();
}

std::uint32_t target_conv_unit_coeff_load_bytes_per_cycle(const poplar::Target &target) {
  return target.getConvUnitCoeffLoadBytesPerCycle();
}

std::uint32_t target_rpt_count_max(const poplar::Target &target) {
  return target.getRptCountMax();
}

std::uint32_t target_tiles_per_shared_exchange_bus(const poplar::Target &target) {
  return target.getTilesPerSharedExchangeBus();
}

std::uint32_t target_num_tiles(const poplar::Target &target) {
  return target.getNumTiles();
}

std::uint32_t target_float_vector_width(const poplar::Target &target) {
  return target.getFloatVectorWidth();
}

std::uint32_t target_half_vector_width(const poplar::Target &target) {
  return target.getHalfVectorWidth();
}

std::uint32_t target_quarter_vector_width(const poplar::Target &target) {
  return target.getQuarterVectorWidth();
}

std::uint32_t target_quarter_metadata_vector_width(const poplar::Target &target) {
  return target.getQuarterMetadataVectorWidth();
}

std::uint32_t target_max_ipu_sync_delay(const poplar::Target &target) {
  return target.getMaxIPUSyncDelay();
}

std::uint32_t target_num_tiles_per_xb_context(const poplar::Target &target) {
  return target.getNumTilesPerXBContext();
}

std::uint32_t target_num_contexts_per_xb(const poplar::Target &target) {
  return target.getNumContextsPerXB();
}

std::uint32_t target_fp_ictl_reg_index(const poplar::Target &target) {
  return target.getFpIctlRegIndex();
}

std::uint32_t target_dbg_data_reg_index(const poplar::Target &target) {
  return target.getDbgDataRegIndex();
}

std::uint32_t target_ipu_link_domain_size(const poplar::Target &target) {
  return target.getIpuLinkDomainSize();
}

std::uint32_t target_instance_size(const poplar::Target &target) {
  return target.getInstanceSize();
}

std::size_t target_atomic_store_granularity(const poplar::Target &target) {
  return target.getAtomicStoreGranularity();
}

double target_tile_clock_frequency(const poplar::Target &target) {
  return target.getTileClockFrequency();
}

bool target_gateway_mode(const poplar::Target &target) {
  return target.getGatewayMode();
}

} // namespace poplar_shim
