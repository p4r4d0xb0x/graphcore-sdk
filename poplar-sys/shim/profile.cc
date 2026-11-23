#include "profile.h"

#include <iostream>
#include <string>

#include <poplar/ProfileValue.hpp>

namespace poplar_shim {

std::unique_ptr<poplar::OptionFlags> new_option_flags() {
  return std::make_unique<poplar::OptionFlags>();
}

void option_flags_set(poplar::OptionFlags &flags, rust::Str key, rust::Str value) {
  flags.set(std::string(key.data(), key.size()), std::string(value.data(), value.size()));
}

void print_graph_summary_stdout(rust::Str database_path, const poplar::OptionFlags &flags) {
  poplar::printGraphSummary(std::cout, std::string(database_path.data(), database_path.size()),
                            flags);
}

} // namespace poplar_shim
