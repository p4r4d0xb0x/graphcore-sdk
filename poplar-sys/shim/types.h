#pragma once

// Opaque Poplar types re-importable by the per-library bridges. Declared in the core bridge (src/lib.rs) and
// re-imported with `type X = crate::ffi::X;` (see CORE_INTERFACES.md, "Core additions round 3").
#include <poplar/Interval.hpp>
#include <poplar/ProfileValue.hpp>
#include <poplar/Quarter.hpp>

#include <memory>

namespace poplar_shim {

// Factories that make core cxx instantiate UniquePtr<T> for these opaque types. Sibling bridges can then
// return UniquePtr<ProfileValue> / UniquePtr<QuarterMetadata> (see CORE_INTERFACES.md "UniquePtr of core opaques").
inline std::unique_ptr<poplar::ProfileValue> profile_value_new() {
  return std::make_unique<poplar::ProfileValue>();
}

inline std::unique_ptr<poplar::QuarterMetadata> quarter_metadata_new() {
  return std::make_unique<poplar::QuarterMetadata>();
}

} // namespace poplar_shim
