#!/usr/bin/env bash
# Generates the Target getter family from one table. Usage: gen_target_getters.sh h|cc|bridge|rust
# Fields: rust_name  poplar_getter  scalar_type (u32 | usize | f64 | bool)
set -euo pipefail
TABLE='num_worker_contexts getNumWorkerContexts u32
exchange_bytes_per_cycle getExchangeBytesPerCycle u32
memcpy_bytes_per_cycle getMemcpyBytesPerCycle u32
min_ipu_sync_delay getMinIPUSyncDelay u32
global_sync_cycles getGlobalSyncCycles u32
interleaved_memory_element_index getInterleavedMemoryElementIndex u32
num_stride_bits getNumStrideBits u32
data_path_width getDataPathWidth u32
fp8_conv_unit_max_pipeline_depth getFp8ConvUnitMaxPipelineDepth u32
fp16_conv_unit_max_pipeline_depth getFp16ConvUnitMaxPipelineDepth u32
fp32_conv_unit_max_pipeline_depth getFp32ConvUnitMaxPipelineDepth u32
fp8_conv_unit_input_load_elems_per_cycle getFp8ConvUnitInputLoadElemsPerCycle u32
fp16_conv_unit_input_load_elems_per_cycle getFp16ConvUnitInputLoadElemsPerCycle u32
fp32_conv_unit_input_load_elems_per_cycle getFp32ConvUnitInputLoadElemsPerCycle u32
fp16_in_fp16_out_conv_units_per_tile getFp16InFp16OutConvUnitsPerTile u32
fp16_in_fp32_out_conv_units_per_tile getFp16InFp32OutConvUnitsPerTile u32
fp32_in_fp32_out_conv_units_per_tile getFp32InFp32OutConvUnitsPerTile u32
fp8_in_fp16_out_conv_units_per_tile getFp8InFp16OutConvUnitsPerTile u32
conv_unit_coeff_load_bytes_per_cycle getConvUnitCoeffLoadBytesPerCycle u32
rpt_count_max getRptCountMax u32
tiles_per_shared_exchange_bus getTilesPerSharedExchangeBus u32
num_tiles getNumTiles u32
float_vector_width getFloatVectorWidth u32
half_vector_width getHalfVectorWidth u32
quarter_vector_width getQuarterVectorWidth u32
quarter_metadata_vector_width getQuarterMetadataVectorWidth u32
max_ipu_sync_delay getMaxIPUSyncDelay u32
num_tiles_per_xb_context getNumTilesPerXBContext u32
num_contexts_per_xb getNumContextsPerXB u32
fp_ictl_reg_index getFpIctlRegIndex u32
dbg_data_reg_index getDbgDataRegIndex u32
ipu_link_domain_size getIpuLinkDomainSize u32
instance_size getInstanceSize u32
atomic_store_granularity getAtomicStoreGranularity usize
tile_clock_frequency getTileClockFrequency f64
gateway_mode getGatewayMode bool'
cpp_type() { case "$1" in u32) echo 'std::uint32_t' ;; usize) echo 'std::size_t' ;; f64) echo 'double' ;; bool) echo 'bool' ;; esac; }
rust_type() { case "$1" in u32) echo 'u32' ;; usize) echo 'usize' ;; f64) echo 'f64' ;; bool) echo 'bool' ;; esac; }
part=${1:?usage: gen_target_getters.sh h|cc|bridge|rust}
while read -r name getter kind; do
  case "$part" in
    h)      echo "$(cpp_type "$kind") target_$name(const poplar::Target &target);" ;;
    cc)     printf '%s target_%s(const poplar::Target &target) {\n  return target.%s();\n}\n\n' "$(cpp_type "$kind")" "$name" "$getter" ;;
    bridge) echo "        fn target_$name(target: &Target) -> Result<$(rust_type "$kind")>;" ;;
    rust)   printf '    pub fn %s(&self) -> Result<%s, Error> {\n        Ok(ffi::target_%s(self.raw)?)\n    }\n\n' "$name" "$(rust_type "$kind")" "$name" ;;
  esac
done <<< "$TABLE"
