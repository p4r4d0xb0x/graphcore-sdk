#pragma once

// Custom rust::behavior::trycatch (cxx 1.0.205 replaces the default when this header is
// include!'d by the bridge). Every Poplar exception is encoded as
// "POPLAR|<CppTypeName>|<RecoveryAction or ->|<what()>" and parsed in poplar::error.

#include <exception>
#include <string>

#include <poplar/exceptions.hpp>
#include <poputil/exceptions.hpp>

namespace poplar_shim {

inline const char *recovery_name(poplar::RecoveryAction action) {
  switch (action) {
  case poplar::RecoveryAction::IPU_RESET:
    return "IPU_RESET";
  case poplar::RecoveryAction::LINK_RESET:
    return "LINK_RESET";
  case poplar::RecoveryAction::PARTITION_RESET:
    return "PARTITION_RESET";
  case poplar::RecoveryAction::FULL_RESET:
    return "FULL_RESET";
  }
  return "-";
}

template <typename Fail>
void fail_encoded(Fail &&fail, const char *kind, const char *recovery, const char *what) {
  const std::string message = std::string("POPLAR|") + kind + "|" + recovery + "|" + what;
  fail(message.c_str());
}

} // namespace poplar_shim

#define POPLAR_SHIM_CATCH(Type)                                                    \
  catch (const poplar::Type &e) {                                                  \
    poplar_shim::fail_encoded(fail, #Type, "-", e.what());                         \
  }

namespace rust {
namespace behavior {

template <typename Try, typename Fail>
static void trycatch(Try &&func, Fail &&fail) noexcept try {
  func();
}
catch (const poplar::recoverable_runtime_error &e) {
  poplar_shim::fail_encoded(fail, "recoverable_runtime_error",
                            poplar_shim::recovery_name(e.getRecoveryAction()), e.what());
}
POPLAR_SHIM_CATCH(unrecoverable_runtime_error)
POPLAR_SHIM_CATCH(unknown_runtime_error)
POPLAR_SHIM_CATCH(application_runtime_error)
POPLAR_SHIM_CATCH(system_runtime_error)
POPLAR_SHIM_CATCH(runtime_error)
POPLAR_SHIM_CATCH(graph_program_compilation_error)
POPLAR_SHIM_CATCH(graph_object_creation_error)
POPLAR_SHIM_CATCH(graph_object_load_error)
POPLAR_SHIM_CATCH(no_environment)
POPLAR_SHIM_CATCH(unknown_vertex_type)
POPLAR_SHIM_CATCH(unknown_field)
POPLAR_SHIM_CATCH(control_program_error)
POPLAR_SHIM_CATCH(type_error)
POPLAR_SHIM_CATCH(index_error)
POPLAR_SHIM_CATCH(no_size_specified)
POPLAR_SHIM_CATCH(graph_connection_error)
POPLAR_SHIM_CATCH(graph_cycle_error)
POPLAR_SHIM_CATCH(graph_recursion_error)
POPLAR_SHIM_CATCH(graph_replication_error)
POPLAR_SHIM_CATCH(profiling_disabled)
POPLAR_SHIM_CATCH(missing_profile_data)
POPLAR_SHIM_CATCH(missing_graph_profile)
POPLAR_SHIM_CATCH(missing_perf_estimate)
POPLAR_SHIM_CATCH(invalid_tile_mapping)
POPLAR_SHIM_CATCH(tensor_creation_error)
POPLAR_SHIM_CATCH(tensor_io_state_error)
POPLAR_SHIM_CATCH(tensor_metadata_error)
POPLAR_SHIM_CATCH(stream_connection_error)
POPLAR_SHIM_CATCH(overflow_error)
POPLAR_SHIM_CATCH(memory_elem_constraints_error)
POPLAR_SHIM_CATCH(graph_memory_allocation_error)
POPLAR_SHIM_CATCH(stream_memory_allocation_error)
POPLAR_SHIM_CATCH(invalid_machine_model)
POPLAR_SHIM_CATCH(invalid_option)
POPLAR_SHIM_CATCH(link_error)
POPLAR_SHIM_CATCH(symbol_error)
POPLAR_SHIM_CATCH(file_load_error)
POPLAR_SHIM_CATCH(parse_error)
POPLAR_SHIM_CATCH(poplar_error)
catch (const poputil::poplibs_error &e) {
  poplar_shim::fail_encoded(fail, "poplibs_error", "-", e.what());
}
catch (const std::exception &e) {
  poplar_shim::fail_encoded(fail, "std_exception", "-", e.what());
}

} // namespace behavior
} // namespace rust

#undef POPLAR_SHIM_CATCH
