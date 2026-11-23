#pragma once

#include <memory>

#include "rust/cxx.h"
#include <poplar/OptionFlags.hpp>

namespace poplar_shim {

std::unique_ptr<poplar::OptionFlags> new_option_flags();
void option_flags_set(poplar::OptionFlags &flags, rust::Str key, rust::Str value);
// Writes the summary to std::cout exactly like poplar::printGraphSummary in the C++ tools.
void print_graph_summary_stdout(rust::Str database_path, const poplar::OptionFlags &flags);

} // namespace poplar_shim
