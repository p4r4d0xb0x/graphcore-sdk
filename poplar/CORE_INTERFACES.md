# Core interfaces (contributor notes)

Maintainer notes from the development of 0.1.0: ownership rules, bridge rules and the work split
used while the wrappers were written. The user-facing documentation is the crate rustdoc and the
repository README.

Source of truth: `poplar/src/*.rs` and `poplar-sys/src/lib.rs` (bridge) + `poplar-sys/shim/*.{h,cc}`.
Any change here is a core change owned by `code`, not by an editor.

## Ownership rules

- `Device` = `Arc<DeviceInner>` (clone is cheap). `Engine` holds a clone after `load`.
- `Graph` = `Rc<RefCell<UniquePtr<ffi::Graph>>>`. `Graph` is `Clone` (shared root); `!Send`.
- `Tensor`, `ComputeSet`, `Vertex`, `DataStream`, `Sequence` hold a `GraphCell` clone.
- Every combination of objects is checked by `Rc::ptr_eq` on the root graph **before** any FFI
  call; a mismatch returns `Err(ErrorKind::ForeignGraph)`.
- `Engine::compile(&Graph, &Sequence)`: both must share the root graph.
- Host handles (`create_host_write/read`, `add_*_fifo_f32`) must be registered before `compile`.
  `connect_stream_f32` must precede `load`.
- Borrowing: `Graph` methods take `&self` and borrow the `RefCell` mutably for one call.
  Never hold a `Ref`/`RefMut` across another `Graph` method.

## Public surface (current)

| Module | Items |
|---|---|
| `device` | `device_count() -> Result<u32>`, `get_device(u32) -> Result<Device>`, `Device::{id, is_attached, attach, detach, target}`, `Target::{arch, num_ipus, tiles_per_ipu, bytes_per_tile}` |
| `graph` | `Graph::{new(&Device), add_variable_f32(&str,&[usize]), set_tile_mapping(&Tensor,u32), create_host_write/read(&str,&Tensor), add_codelets(&str), add_compute_set(), add_vertex(&ComputeSet,&str), connect(&mut Vertex,&str,&Tensor), set_vertex_tile(&Vertex,u32), add_host_to_device_fifo_f32(&str,usize), add_device_to_host_fifo_f32(&str,usize)}` |
| `program` | `Sequence::{new(&Graph), copy(&Tensor,&Tensor), execute(&ComputeSet), copy_from_stream(&DataStream,&Tensor), copy_to_stream(&Tensor,&DataStream)}` |
| `engine` | `Engine::{compile(&Graph,&Sequence), load(&Device), run(u32), write_f32(&str,&[f32]), read_f32(&str,&mut [f32]), connect_stream_f32(&str,&mut [f32])}` |
| `error` | `Error::{kind(), recovery(), message()}`, `ErrorKind` (C++ type names + `ForeignGraph`, `Unknown`), `RecoveryAction` |
| `options` | `OptionFlags::{new, set(&str,&str)}` |
| `profile` | `print_graph_summary_stdout(&str,&OptionFlags)` |

## Error mapping (`poplar-sys/shim/error.h`)

Every C++ exception is caught by the custom `rust::behavior::trycatch` and encoded as
`POPLAR|<C++ type>|<RecoveryAction or ->|<what()>`. `poplar::Error::from_encoded` parses it.
Editors never add `catch` blocks in shim code; a shim function may throw, and the bridge
converts it to `Result`.

## Bridge rules (cxx 1.0.205)

- Overloads become distinct names. Defaults become explicit parameters.
- `Pin<&mut T>` for every non-const C++ member call. Free functions in the shim take references.
- `rust::Str`/`rust::Slice` for strings and arrays. `&[usize]` maps to `rust::Slice<const size_t>`.
- `rust::String` return type when the value is a string (cxx does not convert `std::string`).
- Templates are not exposed. Only `f32` is wrapped so far; the `Element` trait and `TensorList`
  are **planned, not implemented**; P4–P7 add them with `code` before editors start.

## Codelets

- Vertex source: `codelets/<name>.cpp`, compiled with `scripts/build_codelets.sh` to
  `codelets/build/<name>.gp` (gitignored). `Graph::add_codelets(path)` loads the `.gp`.
- Rust refers to the vertex by class name (`ScaleByTwo` in `codelets/scale.cpp`).

## Not yet frozen (P3 residual)

- `StreamCallback` / `HostFunction` closure adapters (D8 uses slices only).
- `Element` trait (templated `addConstant`, `setInitialValue`, `readTensor`, `writeTensor`).
- `TensorList`, `Program` variants beyond Copy/Execute/Sequence, `DebugContext` partial.

## Update (typed core, 2026-11-20)

- `element::Element` (sealed): `CODE: u8`, `SIZE: usize`, `encode(&[T]) -> Vec<u8>`, `decode(&[u8], &mut [T])`
  (length mismatch leaves `out` untouched). Implemented for `bool`(0), `i8`(1), `i16`(2), `i32`(3),
  `i64`(4), `u8`(5), `u16`(6), `u32`(7), `u64`(8), `Half`(9), `f32`(10). Codes map in
  `poplar-sys/shim/graph.cc::element_type`; unknown codes throw `std::invalid_argument`.
- `element::Half`: `repr(transparent)` u16 bits; `from_f32` (round-to-nearest-even), `to_f32`,
  `from_bits`, `to_bits`. CPU-tested over all non-NaN bit patterns.
- Typed API: `Graph::add_variable::<T>`, `add_host_to_device_fifo::<T>`, `add_device_to_host_fifo::<T>`;
  `Engine::write::<T>`, `Engine::read::<T>`, `Engine::connect_stream_bytes(&str, &mut [u8])`.
  Host buffers are raw bytes; Rust encodes/decodes, so no template crosses the FFI.
- f32-only methods (`add_variable_f32`, `write_f32`, `read_f32`, `connect_stream_f32`) remain.
- Not provided: f64 (no `DOUBLE` in `Type.hpp`), Quarter (needs `QuarterMetadata`; deferred).
- `Tensor::same_graph` removed.

## Still not implemented (blocks editor launch)

- `StreamCallback` / `HostFunction` closure adapter (`Box<dyn FnMut + Send>`, `catch_unwind`, C++ subclass
  calling a cxx `extern "Rust"` trampoline). Not in the tested path yet.
- `TensorList` (opaque `std::vector<poplar::Tensor>` wrapper).
- Error contract for templated APIs beyond `Element` (readTensor/writeTensor via bytes is the only path).

## Update (callbacks and TensorList, 2026-11-20) — implemented, IPU-tested

- `Engine::connect_stream_callback::<F>(&str, nbytes, F: FnMut(&mut [u8]) + Send + 'static)`.
  Host-to-device only; `prefetch` always returns NotAvailable, so each transfer is one `fetch`.
  Ownership: the Rust state is leaked (`poplar_sys::leak_callback`) and owned by the C++
  `RustFetchCallback`, which frees it once in its destructor (`drop_callback`). Do not free it in Rust.
  A panic inside the closure: buffer zeroed, message stored in a shared `CallbackError` slot,
  and the next `Engine::run` returns `Err` with `ErrorKind::CallbackFailed`. Nothing unwinds across FFI.
- `TensorList::{new, push(&Tensor), len, is_empty}` and `Graph::connect_list(&mut Vertex, &str, &TensorList)`
  (`ArrayRef<Tensor>` fields). All members must share the graph. Compiled, not yet run on IPU.
- Device-to-host callbacks (`StreamCallback` write side) and `HostFunction` are NOT implemented.
- Error kinds added: `ErrorKind::CallbackFailed`, `ErrorKind::ForeignGraph`.
- Build note: `shim/callback.cc` includes the cxx-generated `poplar-sys/src/lib.rs.h`; `fill_callback`
  and `drop_callback` live at the crate root (cxx pattern), not in `mod ffi`.

# Sibling contract for P4–P7 (frozen 2026-11-20)

## 1. Library bridge: re-importing core types (proven by D2-ext-smoke, `ipu_popops`)

Each library bridge lives in `poplar-sys/src/bridge/<lib>.rs` and re-imports the core types by alias,
never by redeclaring them:

```rust
#[cxx::bridge(namespace = "poplar_shim::<lib>")]
pub mod ffi {
    unsafe extern "C++" {
        include!("error.h");
        include!("<lib>.h");
        #[namespace = "poplar"]        type Graph  = crate::ffi::Graph;
        #[namespace = "poplar"]        type Tensor = crate::ffi::Tensor;
        #[namespace = "poplar::program"] type Sequence = crate::ffi::Sequence;
        // library-specific declarations below
    }
}
```

- Core opaque types available for aliasing: `Device`, `Target`, `OptionFlags`, `Graph`, `Tensor`,
  `ComputeSet`, `VertexRef`, `DataStream`, `Sequence` (`poplar::program`), `Engine`, `TensorList`
  (`poplar_shim`). Alias the ones you use; a new library-internal opaque type is declared in your own bridge.
- Namespace of your bridge functions: `poplar_shim::<lib>` (so names never collide across libraries).
- `Pin` and `UniquePtr` are used by name, no import needed.

## 2. Shim files (`poplar-sys/shim/<lib>.{h,cc}`)

- Header includes the Poplar headers needed, `"rust/cxx.h"`, and declares functions in
  `namespace poplar_shim::<lib> { ... }`. The `.cc` defines them.
- Inside `poplar_shim::<lib>`, write `::popops::add(...)` (fully qualified) so the shim namespace does not shadow the library.
- Return a value through `std::unique_ptr<T>` when the Rust side expects `UniquePtr<T>`.
- Strings: `rust::Str` in, `rust::String` out. Use `to_std()`-style conversion inside the `.cc`.

## 3. Errors

- Shim functions may throw. The bridge's `include!("error.h")` installs the `rust::behavior::trycatch`
  that encodes every Poplar exception as `POPLAR|<type>|<recovery>|<what>`. The Rust side turns it into
  `poplar::Error` with `ErrorKind`. Never add `try/catch` in shim code. Never `unwrap` in Rust on
  external data.
- Bridge signature returns `Result<T>`; the C++ function returns plain `T` (or `void`).
- Rust-side invariant checks (ownership, arity) return `Error` before any FFI call (see `Error::foreign_graph`).

## 4. Argument conventions (safe layer, `poplar/src/<lib>/mod.rs`)

| C++ | Bridge type | Safe Rust argument |
|---|---|---|
| `Graph &` (mutating) | `Pin<&mut Graph>` | `&Graph` (use `graph.cell.borrow_mut()` then `pin_mut()`) |
| `const Graph &` | `&Graph` | `&Graph` (`graph.cell.borrow()`) |
| `const Tensor &` | `&Tensor` | `&Tensor` (field `raw`) |
| `Sequence &` | `Pin<&mut Sequence>` | `&mut Sequence` (field `raw`, `.pin_mut()`) |
| `TensorList` | `&TensorList` | `&TensorList` (field `raw`) |
| `OptionFlags` | `&OptionFlags` | `&OptionFlags` (method `raw()` is `pub(crate)`) |
| `DebugContext` (name) | `&str` in bridge; shim wraps `poplar::DebugContext(std::string)` | `&str` |
| `ArrayRef<size_t>` | `&[usize]` | `&[usize]` |
| `ArrayRef<Tensor>` | `TensorList` | build a `TensorList` and pass `&TensorList` |

Every safe function checks ownership first: `Rc::ptr_eq(&graph.cell, &tensor.graph)` for each tensor,
`seq.graph`, `set.graph`, and returns `Error::foreign_graph()` on mismatch (no FFI call).

## 5. Element-generic APIs

- Constrain generics with `T: crate::element::Element` (sealed; `CODE`, `SIZE`, `encode`, `decode`).
- Host data crosses the FFI as `&[u8]` / `&mut [u8]`; the shim takes `element_type(code)` (`u8`) and
  never a template. Copy the typed variant pattern from `shim/graph.cc` (`graph_add_variable_typed`).
- f64 is excluded (no `DOUBLE` in `Type.hpp`). Quarter is deferred (needs `QuarterMetadata`).

## 6. File ownership (strict; do not touch files you do not own)

| Owner | Files |
|---|---|
| root | `poplar-sys/build.rs`, `poplar-sys/Cargo.toml`, `poplar-sys/src/lib.rs`, `poplar-sys/shim/{error.h,device.*,profile.*,graph.*,callback.*}`, `poplar/src/{lib,device,engine,graph,program,element,error,options,profile,tensor_list}.rs`, `poplar/Cargo.toml`, `poplar/CORE_INTERFACES.md`, `poplar-testkit/**`, `scripts/**`, `api-manifest.toml`, `.gitignore` |
| sibling `popops+poputil` | `poplar-sys/src/bridge/{popops,poputil}.rs`, `poplar-sys/shim/{popops,poputil}.{h,cc}`, `poplar/src/{popops,poputil}/**`, `poplar/tests/ipu_{popops,poputil}.rs` |
| sibling `poplin` | `poplar-sys/src/bridge/poplin.rs`, `poplar-sys/shim/poplin.{h,cc}`, `poplar/src/poplin/**`, `poplar/tests/ipu_poplin.rs` |
| sibling `popnn+poprand` | `poplar-sys/src/bridge/{popnn,poprand}.rs`, `poplar-sys/shim/{popnn,poprand}.{h,cc}`, `poplar/src/{popnn,poprand}/**`, `poplar/tests/ipu_{popnn,poprand}.rs` |
| sibling `popsparse+perf` | `poplar-sys/src/bridge/popsparse.rs`, `poplar-sys/shim/popsparse.{h,cc}`, `poplar/src/popsparse/**`, `poplar/tests/ipu_popsparse.rs` |
| `code` (ownership of the manifest) | `scripts/api_coverage.py`, `api-manifest.d/*.toml` |

Need a change to a root-owned file: stop and report it to root with the exact diff. Do not edit it.
`build.rs` already discovers `src/bridge/*.rs` and `shim/*.cc`, so a new file needs no build.rs edit.

## 7. Build-check (siblings) and IPU runs (root only)

Build-check with a per-sibling target dir, so builds never contend:

```sh
source <toolchain>/env.sh          # puts the pinned Rust toolchain on PATH, if not already there
cd <workspace root>
CARGO_TARGET_DIR=<workspace root>/target-<lib> cargo build --locked --release -p poplar
```

`target-*/` is gitignored. Siblings run no IPU job, no `scripts/run_ipu_tests.sh`, and never `cargo update`.
A `cargo test --no-run` compile check is allowed (`--features ipu-tests`), but it does not execute a device.

## 8. Manifest rows

Each sibling records one row per public declaration it wraps in its own fragment
`api-manifest.d/<lib>.toml` (owned by `code`; the sibling reports the rows to root and root or `code` writes them).
Status values: `wrapped | excluded(reason) | deferred(reason)`.

## 9. Acceptance per sibling

- `cargo build --locked --release -p poplar` passes with the sibling's `CARGO_TARGET_DIR`.
- Each wrapped function has a CPU-only test where meaningful, and an IPU test in `poplar/tests/ipu_<lib>.rs`
  for the root to run later (feature `ipu-tests`, `#[ignore]`).
- Report: changed files, wrapped declaration list, excluded/deferred list with reasons.

# Core additions round 2 (2026-11-20, additive; §1–§9 unchanged)

## T1 Tensor introspection and views (implemented, IPU-confirmed by `ipu_slice::d_view_transpose_readback`)

Safe methods on `poplar::Tensor` (all `&self`; views return a new `Tensor` on the same graph):

| Method | C++ | Returns |
|---|---|---|
| `shape()` | `Tensor::shape()` | `Result<Vec<usize>>` |
| `rank()` | `Tensor::rank()` | `Result<usize>` |
| `num_elements()` | `Tensor::numElements()` | `Result<usize>` |
| `is_contiguous()` | `Tensor::isContiguous()` | `Result<bool>` |
| `element_type()` | `Tensor::elementType().toString()` | `Result<String>` (for example `float`) |
| `flatten()` | `Tensor::flatten()` | `Result<Tensor>` |
| `reshape(&[usize])` | `Tensor::reshape(ArrayRef<size_t>)` | `Result<Tensor>` |
| `dim_shuffle(&[u32])` | `Tensor::dimShuffle(ArrayRef<unsigned>)` | `Result<Tensor>` |
| `transpose()` | `dimShuffle({1,0})` | `Result<Tensor>` |
| `slice(begin, end, dim)` | `Tensor::slice(size_t, size_t, unsigned)` | `Result<Tensor>` |

Shim: `poplar_shim::tensor_*` in `shim/graph.{h,cc}`. Bridge: `poplar-sys/src/lib.rs` (`fn tensor_*`).
Still to do (T1 Tensor, next): `expand`, `squeeze`, `index`, `subSample`, `upsample`, `broadcast`, `reverse`,
and the free `concat`. Add each with the same pattern: shim function, bridge line, one safe method.

## Callback-style APIs (NOT implemented yet; design fixed here so siblings can plan)

- (1b) popnn Rnn `LoopBodyType`/`GatherBodyType` (`std::function<Sequence(...)>`): a Rust closure that
  builds a `Sequence` for C++. Planned shape: the closure receives `&mut SequenceSink` (an opaque C++ slot the
  shim fills with a `poplar::program::Sequence`), and returns `()`. C++ side is a `std::function` that calls a
  Rust trampoline, then takes the sink's sequence. Same ownership rule as §callbacks: Rust state leaked to C++,
  freed by the owning destructor; panic → error recorded and returned from the next `run`/compile.
- (1c) poplin `DistributedNormReduceCallback` (`std::function<std::vector<Tensor>(...)>`): planned as a Rust
  closure that writes its result into a `TensorList` sink (`TensorList` already exists). Same pattern.
- Neither is needed for the first popnn/poplin wrappers that take fixed tensors; siblings should expose
  those functions with a clear `unsupported(callback)` mark in their manifest rows until the adapters land.

## Remaining core T1 (for the next round)

Order by header: rest of Tensor (`expand`, `squeeze`, `index`, `subSample`, `upsample`, `broadcast`,
`reverse`, free `concat`), Graph (`~80 decls`), Program variants, Engine remaining, GraphElements/DataStream,
DebugContext, OptionFlags, Target getters, then the rest. Do not start the rest before the view-op set is complete.

# Core additions round 3 (additive; §1–§9 unchanged)

## Callback argument primitives (implemented)

- `poplar::callback::SequenceRef<'a>`: borrowed, non-owning handle to a caller-owned `Sequence`, valid only
  inside its callback. Methods: `copy`, `execute`, `copy_from_stream`, `copy_to_stream`; the same
  ownership checks as `Sequence` (the graph identity is captured from the caller).
- `poplar::callback::sequence_appender(&Graph, F) -> usize` where `F: FnMut(&mut SequenceRef<'_>) -> Result<(), Error> + 'static`.
  Returns the state for C++: `poplar_shim::make_sequence_appender(state)` gives
  `std::function<void(poplar::program::Sequence &)>`. Each call passes the address of the C++ Sequence to Rust;
  errors and panics become a C++ exception, which the Poplar call returns as `Err` with the message.
- Builder variants (previous round): `poplar_shim::make_sequence_builder`, `make_tensor_builder`
  (`TensorList` out).
- TensorList in/out: `poplar::TensorList` (exists) and `poplar::TensorList::concat(dimension)`.

Re-import path for siblings: `poplar_sys::leak_append_state`, `poplar_sys::AppendFn` (Rust side) and
`poplar_shim::make_sequence_appender` (C++ side, `shim/callback.h`).

Not provided yet, and not safe to add without a convention: a borrowed `Graph` handle. A Poplar callback gets a
`poplar::Graph&` that the Rust caller's safe wrapper is still using (its `RefCell` borrow / `&mut` is alive
during the Poplar call). Sibling wrappers that invoke callbacks must therefore pass graphs to Poplar as a raw
address (no Rust borrow held across the call), and the callback must receive a checked address. This is the
GraphRef design still open; it is not shipped.

## Opaque types for sibling bridges (implemented, `shim/types.h` and `shim/interval.h`)

Re-import pattern (same as §1 of the sibling contract):

```rust
#[namespace = "poplar"]       type Interval     = crate::ffi::Interval;
#[namespace = "poplar"]       type ProfileValue = crate::ffi::ProfileValue;
#[namespace = "poplar"]       type QuarterMetadata = crate::ffi::QuarterMetadata;
#[namespace = "poplar_shim"]  type IntervalList = crate::ffi::IntervalList;
```

- `Interval`: opaque C++ `poplar::Interval`, NOT a cxx shared struct. A shared struct would generate a second
  `poplar::Interval` definition and clash with the real class. Safe API: `Interval::new(begin, end)`,
  `begin()`, `end()` (`poplar::interval`); `Tensor::slice_interval(&Interval, dim)`.
- `IntervalList` (`poplar_shim::IntervalList`, opaque wrapper of `std::vector<poplar::Interval>`): safe API
  `IntervalList::{new, push(&Interval), len, is_empty}`. Nested tile mappings
  (`std::vector<std::vector<Interval>>`) are NOT provided yet: they need a second wrapper type and are next.
- `ProfileValue` and `QuarterMetadata`: opaque types declared in the core bridge for re-import. Their
  constructors and accessors are not wrapped yet; the Quarter Element still depends on the
  `QuarterMetadata` format/scale constructors (next round).
- `Target::raw(&self) -> &poplar_sys::ffi::Target`: re-import with `#[namespace = "poplar"] type Target = crate::ffi::Target;`
  so a sibling shim can take `const poplar::Target &` directly.

<!-- GRAPHREF_DOC_APPENDED -->
# Callback argument primitives — FINAL contract (2026-11-20, root-approved raw-address convention)

Covers Sequence (`SequenceRef`), TensorList (in/out) and Graph (`GraphRef`). Frozen; siblings may rely on it.

## Primitives (safe layer, `poplar/src/callback.rs`)

| Primitive | Rust | C++ side (shim/callback.h) |
|---|---|---|
| Borrowed Sequence | `SequenceRef<'_>` (`copy`, `execute`, `copy_from_stream`, `copy_to_stream`) | `make_sequence_appender(state)` → `std::function<void(poplar::program::Sequence&)>` |
| Borrowed Graph | `GraphRef<'_>` (`add_variable_f32`, `set_tile_mapping`, `add_compute_set`, `add_vertex`, `connect`) | `make_graph_appender(state)` → `std::function<void(poplar::Graph&)>` |
| Owned TensorList out | closure returns `TensorList` | `make_tensor_builder(state)` → `std::function<std::vector<poplar::Tensor>()>` |
| Owned Sequence out | closure returns `Sequence` | `make_sequence_builder(state)` → `std::function<poplar::program::Sequence()>` |
| TensorList in | `TensorList::push` / `len` / `concat` | `poplar_shim::TensorList` (opaque, `std::vector<Tensor>`) |

Constructors (safe): `poplar::callback::sequence_appender(&Graph, F)` and `poplar::callback::graph_appender(&Graph, F)`,
both returning `Result<usize>` (the state to pass to C++). `F: FnMut(&mut SequenceRef<'_>) | FnMut(&mut GraphRef<'_>) -> Result<(), Error> + 'static`.

## Calling discipline (the invariants a sibling wrapper must follow)

1. **No borrow across the Poplar call.** A wrapper that calls a Poplar API which can invoke a graph/sequence callback
   must not hold a `RefCell` borrow or a Rust `&mut` to the graph during that call. It passes the graph by raw address:
   `poplar::callback::root_address(&graph.cell)?` takes a short borrow, returns a `usize`, and releases it. The bridge
   function that calls Poplar takes that address (`usize`) and casts it inside C++. Creating a graph callback while the
   graph is borrowed returns `Err` (checked with `try_borrow`).
2. **Scope.** `GraphRef` and `SequenceRef` are valid only inside the closure. The closure receives `&mut`, so the view
   cannot be stored; the view is `!Send` and `!Sync` (`PhantomData<*const ()>`). Deviation from the ruling: the closure
   receives `&mut GraphRef<'_>`, not `&GraphRef<'_>`, because every Poplar call that mutates the graph takes `Pin<&mut Graph>`.
   The restriction (no escape, no sharing) is unchanged.
3. **Identity.** The callback accepts only the exact root `Graph` object it was created from: the C++ address must equal
   `root_address` captured at creation. Deviation from the ruling: `getTopLevelGraph()` returns a `Graph` by value and the
   public API has no handle identity or `operator==`, so a top-level comparison cannot be made soundly. A virtual-graph
   argument is therefore rejected with an error, never accepted unverified. If a sibling's Poplar call hands a virtual graph
   to the callback, that call must not be wrapped until a public identity check exists (report it; do not work around it).
4. **Tensors and compute sets created inside the closure** belong to the root graph (the `Rc` identity shared with the
   caller), so the ForeignGraph checks apply to them exactly as to owned objects.
5. **Errors.** A closure `Err(Error)` or a panic becomes `Err` from the Poplar call with the message. Nothing unwinds across
   FFI. The state is freed by the C++ holder when the last copy of the callback is destroyed.

## Tests

- `poplar-sys --lib`: builder and appender tests (ownership, error, panic). `poplar --lib`: `callback::graph_tests`
  (root object received without a borrow; a non-root graph object rejected; creation while borrowed fails; closure errors
  surface). CPU only: host graph from the default C++ `Graph()`, no device, no attach.
- IPU confirmation: run by root when the first sibling wrapper uses a graph callback (not required yet).

## Re-import (for siblings)

```rust
#[namespace = "poplar"] type Graph = crate::ffi::Graph;
#[namespace = "poplar::program"] type Sequence = crate::ffi::Sequence;
// C++ callback factories are declared in your own bridge; the shim header is shim/callback.h.
```

## Core family split (2026-11-20, root decision; owners by api-manifest.d/poplar.toml header)

After publication the stub files `poplar-sys/src/bridge/{core_runtime,core_types}.rs`,
`poplar-sys/shim/{core_runtime,core_types}.{h,cc}` and `poplar/src/{core_runtime,core_types}/mod.rs` belong to the
sibling of their family. Do not edit them from the root after that. Root keeps the rest.

Core-types bridge consumers re-import the opaque Poplar program as `type Program = crate::bridge::core_types::ffi::Program;`.
The core-types bridge returns `std::unique_ptr<poplar::program::Program>` for `Copy` construction; sibling APIs should accept this
base `Program` handle rather than declaring a second CXX opaque type. `Sequence` remains the existing root-owned
`crate::ffi::Sequence` type.

- **core_runtime** (sibling): Engine, Executable, Module, Preallocations, EngineOptions, RuntimeOptions,
  DataStream, StreamCallback, HostFunctionCallback, LateInitCallback, ProfileValue, OptionFlags, DebugContext,
  PrintTensor, CycleCount, RandomSeed, MetadataCreation, CSRFunctions, SerializationFormat, ReplicatedStreamMode,
  DataStreamType.
- **core_types** (sibling): Program, GraphElements, Type, TypeTraits, TypeConversion, Half, StringRef, ArrayRef,
  SSOPointer, CallbackTraits, CodeletFileType, FunctionBufferMappingType, SyncType, TargetType,
  TensorCloneMethod, VariableMappingMethod, VectorLayout, replication_factor, IpuLinkConfiguration,
  IpuLinkTopology, GlobalExchangeConstraints.
- **root**: Graph, Tensor, Interval, Target, Device, DeviceManager, VariableRef, VertexIntrospector,
  PerfEstimateFunc, TensorRearranger, IPUModel (feature `non-ipu-targets`), Quarter/QuarterMetadata,
  exceptions.hpp, Error.hpp (error.h / error.rs), upsample/UpsampleMethod, Tensor Interval-slice overloads,
  and all manifest marking.

Safe-type fields that sibling impl blocks may use (`pub(crate)`): `Engine.{raw, device, callback_errors}`,
`OptionFlags.raw`, `Target.raw`, `Sequence.{graph, raw}`, `ComputeSet.{graph, raw}`, `Vertex.{graph, raw}`,
`DataStream.{graph, raw}`, `Tensor.{graph, raw}`, `Graph.cell`, `Device.inner`, `TensorList.{graph, raw}`.
Siblings add their types in their own module and must not change these field types or semantics.

## Stable sibling contract: callback ABI (documented 2026-11-20; do not rename or remove without root approval)

Preferred API for sibling shims: the `poplar_shim` factories in `shim/callback.h`:
`make_sequence_appender`, `make_graph_appender` (`std::function<void(poplar::program::Sequence&|poplar::Graph&)>`),
`make_sequence_builder`, `make_tensor_builder`. The Rust side creates the state with `poplar_sys::leak_append_state`
(builders: `leak_sequence_state`, `leak_tensor_state`) and hands the `usize` to the factory.

Low-level functions that the shims call (declared in the `extern "Rust"` block of `poplar-sys/src/lib.rs`, so they
appear in the generated `poplar-sys/src/lib.rs.h`): `run_append_state(state: usize, sequence: usize) -> bool`,
`append_state_error(state: usize) -> String`, `drop_append_state(state: usize)`. Their contract:
- `state` comes only from `leak_append_state`; `drop_append_state` is called exactly once, by the C++ holder.
- `sequence` is the address of the caller's `poplar::program::Sequence` or `poplar::Graph` for the duration of the call.
- Returns `false` on a Rust error or panic; `append_state_error` then gives the message the C++ side throws.
A sibling that includes `poplar-sys/src/lib.rs.h` directly must use these exact names; root will announce any change.

## Ownership notes for planning

- `poplar::program::Program` (ProgramFunction rows) is re-imported by the core_types sibling's bridge.
- `poplar::DebugNameAndId` (DebugContext family) belongs to the core_runtime sibling (`DebugContext` owner).

## UniquePtr of core opaques (2026-11-20)

A sibling bridge may return `UniquePtr<T>` for a core opaque `T` (`Interval`, `IntervalList`, `ProfileValue`,
`QuarterMetadata`, `TileMapping`, `Graph`, `Tensor`, ...). cxx instantiates `UniquePtr<T>` in the bridge that uses it,
so core keeps those instantiations alive with factory functions: `interval_new`, `interval_list_new`,
`profile_value_new`, `quarter_metadata_new` (`shim/types.h`, `shim/interval.h`). A sibling therefore re-imports the type
(`type ProfileValue = crate::ffi::ProfileValue;`) and returns `UniquePtr<ProfileValue>` directly.
Note: `impl UniquePtr<T> {}` is not valid Rust (cxx owns `UniquePtr`, orphan rule); do not write it.

## lib.rs ownership (2026-11-20)

Only the core owner publishes `poplar-sys/src/lib.rs` and `poplar/src/lib.rs`. A sibling that needs a crate-root
`extern "Rust"` item must not edit those files. Put the ABI in its own bridge module (the implementations go in the
module that contains the `#[cxx::bridge]`, as `poplar-sys/src/bridge/poplin.rs` does), or request it from core.

## Stable sibling contract: lib.rs.h coupling (2026-11-20)

`shim/poputil.cc` includes the cxx-generated `poplar-sys/src/lib.rs.h` and calls three crate-root `extern "Rust"`
functions: `run_append_state`, `append_state_error`, `drop_append_state`. Core keeps these names and signatures
stable (the same contract as the callback ABI section above). Changing or removing them is a core change that must be
announced before publishing. Sibling bridges should prefer the `poplar_shim::make_*` factories in `shim/callback.h`.

## Additive core signatures from poplin3 (scoped exception, 2026-11-20)

Core-owned again. Added under a scoped exception by poplin3; signatures below are the contract.

- `callback::GraphRef::from_root_address(address: usize, root: &GraphCell) -> Result<GraphRef<'a>, Error>`
  (poplar/src/callback.rs): wraps the root Graph object at `address` as a scoped, identity-checked view.
- `callback::SequenceRef::from_address(address: usize, graph: &GraphCell) -> Result<SequenceRef<'a>, Error>`
  (poplar/src/callback.rs): wraps a caller-owned Sequence at `address` for the duration of one callback.
- `TensorList::from_raw(raw: UniquePtr<ffi::TensorList>, graph: Option<GraphCell>) -> Self` and
  `TensorList::into_raw(self) -> UniquePtr<ffi::TensorList>` (poplar/src/tensor_list.rs).
- `TensorList::get(&self, index: usize) -> Result<Tensor, Error>` (poplar/src/tensor_list.rs).
- `poplar::poplin::DistributedNormReduceFn` (poplar/src/poplin/norms.rs): public callback type for the
  distributed norm reduce.

Grep check of these names in poplar/src: {"GraphRef::from_root_address": ["poplar/src/callback.rs"], "SequenceRef::from_address": ["poplar/src/callback.rs"], "TensorList::from_raw": ["poplar/src/tensor_list.rs", "poplar/src/core_runtime/mod.rs", "poplar/src/poplin/plan.rs"], "TensorList::into_raw": ["poplar/src/tensor_list.rs"], "TensorList::get": ["poplar/src/tensor_list.rs", "poplar/src/core_runtime/mod.rs"], "DistributedNormReduceFn": ["poplar/src/poplin/norms.rs"]}

## core_runtime re-import paths (2026-11-20)

- `DebugNameAndId` (C++ namespace `poplar`): `type DebugNameAndId = crate::bridge::core_runtime::ffi::DebugNameAndId;`
- `RemoteBuffer`: opaque re-import path not yet published by core_runtime. Path to be confirmed by core_runtime
  when it exports the type; until then no sibling may depend on it.

## Cargo feature: non-ipu-targets

`non-ipu-targets` (poplar/Cargo.toml, default off) gates IPUModel, CPU/simulator targets and offline `Target::create*`. Hardware rule: never used by tests or tools; model compile and execution only on a physical IPU.

## core_runtime re-export paths (family split)

- `poplar_sys::bridge::core_runtime::ffi::RemoteBuffer` (C++ namespace `poplar`). core_types re-imports it at `poplar-sys/src/bridge/core_types.rs:30`.
- core_runtime re-exports the core_types `Program` opaque (`poplar::program::Program`) for its own bridge.
