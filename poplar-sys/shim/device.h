#pragma once

#include <cstdint>
#include <memory>

#include <poplar/Device.hpp>
#include <poplar/Target.hpp>

namespace poplar_shim {

// Device handles are obtained without attaching; no graph is compiled or run.
std::unique_ptr<poplar::Device> get_device(std::uint32_t id);
std::uint32_t device_count();
std::uint32_t device_id(const poplar::Device &device);
bool device_is_attached(const poplar::Device &device);
const poplar::Target &device_target(const poplar::Device &device);
std::uint32_t target_num_ipus(const poplar::Target &target);
std::uint32_t target_tiles_per_ipu(const poplar::Target &target);
std::uint32_t target_bytes_per_tile(const poplar::Target &target);

} // namespace poplar_shim

namespace poplar_shim {

std::uint32_t target_num_worker_contexts(const poplar::Target &target);
std::uint32_t target_exchange_bytes_per_cycle(const poplar::Target &target);
std::uint32_t target_memcpy_bytes_per_cycle(const poplar::Target &target);
std::uint32_t target_min_ipu_sync_delay(const poplar::Target &target);
std::uint32_t target_global_sync_cycles(const poplar::Target &target);
std::uint32_t target_interleaved_memory_element_index(const poplar::Target &target);
std::uint32_t target_num_stride_bits(const poplar::Target &target);
std::uint32_t target_data_path_width(const poplar::Target &target);
std::uint32_t target_fp8_conv_unit_max_pipeline_depth(const poplar::Target &target);
std::uint32_t target_fp16_conv_unit_max_pipeline_depth(const poplar::Target &target);
std::uint32_t target_fp32_conv_unit_max_pipeline_depth(const poplar::Target &target);
std::uint32_t target_fp8_conv_unit_input_load_elems_per_cycle(const poplar::Target &target);
std::uint32_t target_fp16_conv_unit_input_load_elems_per_cycle(const poplar::Target &target);
std::uint32_t target_fp32_conv_unit_input_load_elems_per_cycle(const poplar::Target &target);
std::uint32_t target_fp16_in_fp16_out_conv_units_per_tile(const poplar::Target &target);
std::uint32_t target_fp16_in_fp32_out_conv_units_per_tile(const poplar::Target &target);
std::uint32_t target_fp32_in_fp32_out_conv_units_per_tile(const poplar::Target &target);
std::uint32_t target_fp8_in_fp16_out_conv_units_per_tile(const poplar::Target &target);
std::uint32_t target_conv_unit_coeff_load_bytes_per_cycle(const poplar::Target &target);
std::uint32_t target_rpt_count_max(const poplar::Target &target);
std::uint32_t target_tiles_per_shared_exchange_bus(const poplar::Target &target);
std::uint32_t target_num_tiles(const poplar::Target &target);
std::uint32_t target_float_vector_width(const poplar::Target &target);
std::uint32_t target_half_vector_width(const poplar::Target &target);
std::uint32_t target_quarter_vector_width(const poplar::Target &target);
std::uint32_t target_quarter_metadata_vector_width(const poplar::Target &target);
std::uint32_t target_max_ipu_sync_delay(const poplar::Target &target);
std::uint32_t target_num_tiles_per_xb_context(const poplar::Target &target);
std::uint32_t target_num_contexts_per_xb(const poplar::Target &target);
std::uint32_t target_fp_ictl_reg_index(const poplar::Target &target);
std::uint32_t target_dbg_data_reg_index(const poplar::Target &target);
std::uint32_t target_ipu_link_domain_size(const poplar::Target &target);
std::uint32_t target_instance_size(const poplar::Target &target);
std::size_t target_atomic_store_granularity(const poplar::Target &target);
double target_tile_clock_frequency(const poplar::Target &target);
bool target_gateway_mode(const poplar::Target &target);

} // namespace poplar_shim
