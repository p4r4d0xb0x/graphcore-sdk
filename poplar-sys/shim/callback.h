#pragma once

#include <cstddef>

#include "rust/cxx.h"
#include <poplar/Engine.hpp>

namespace poplar_shim {

// Connects a stream to a Rust closure. `state` is an opaque pointer owned by the callback object:
// it is freed exactly once by drop_callback in the destructor of the StreamCallback.
void engine_connect_stream_callback(poplar::Engine &engine, rust::Str handle, std::size_t nbytes,
                                    std::size_t state);

} // namespace poplar_shim

#include <functional>
#include <memory>
#include <vector>

#include <poplar/Program.hpp>
#include <poplar/Tensor.hpp>

namespace poplar_shim {

// Builders for C++ callers (popnn loop/gather bodies, poplin reduce callback). C++ asks Rust, through
// `state`, for a Sequence or tensor list on every call. The Rust state is freed once, when the last copy of
// the returned function is destroyed. Poplar calls these on the building thread (not thread-safe by design).
std::function<poplar::program::Sequence()> make_sequence_builder(std::size_t state);
std::function<std::vector<poplar::Tensor>()> make_tensor_builder(std::size_t state);

// Test hooks: invoke a builder from Rust with no graph or device (exercises the adapter only).
std::unique_ptr<poplar::program::Sequence> test_invoke_sequence_builder(std::size_t state);
std::size_t test_invoke_tensor_builder(std::size_t state);

} // namespace poplar_shim

namespace poplar_shim {

// Borrowed-Sequence adapter: C++ calls Rust with the address of the caller's Sequence, valid only during the call.
std::function<void(poplar::program::Sequence &)> make_sequence_appender(std::size_t state);
void test_invoke_sequence_appender(std::size_t state, poplar::program::Sequence &sequence);

} // namespace poplar_shim

namespace poplar_shim {

// Graph-argument adapter. C++ passes the address of the poplar::Graph it was given; Rust checks it against the
// owning root graph object (see poplar/src/callback.rs). Shares the append state with the Sequence adapter.
std::function<void(poplar::Graph &)> make_graph_appender(std::size_t state);

// Test hooks. The address form matches the calling convention: the Rust caller passes an address and holds
// no RefCell borrow across the call.
void test_invoke_graph_appender_addr(std::size_t state, std::size_t graph_address);
std::unique_ptr<poplar::Graph> test_graph_new();

} // namespace poplar_shim
