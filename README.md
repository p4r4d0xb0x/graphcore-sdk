# graphcore-sdk

Rust bindings for the **Graphcore Poplar SDK 3.3.0**: the Poplar graph library and the PopLibs
libraries (`popops`, `poplin`, `popnn`, `poprand`, `poputil`, `popsparse`), wrapped with
[`cxx`](https://cxx.rs) and a thin C++ shim.

The authoritative API surface is the installed SDK header set (`<sdk>/include`). Every public
declaration of the seven libraries is tracked in [`api-manifest.d/`](api-manifest.d/README.md) and is
either wrapped or excluded with a recorded reason.

> **Status:** 0.1.0, published on crates.io as
> [`graphcore-poplar`](https://crates.io/crates/graphcore-poplar) and
> [`graphcore-poplar-sys`](https://crates.io/crates/graphcore-poplar-sys). The GitHub repository
> is private; the published crate sources on crates.io are public. Built and unit-tested on the reference host
> (Poplar SDK 3.3.0, gcc 9.4, glibc 2.31, Rust 1.100). The IPU integration tests in
> `poplar/tests/` compile (`--features ipu-tests --tests --no-run`); this release does not claim that
> every one of them has passed on hardware.

## Crates

| Package (crates.io) | Library name | Path | Purpose |
|---|---|---|---|
| `graphcore-poplar-sys` | `poplar_sys` | [`poplar-sys/`](poplar-sys/README.md) | Raw cxx bridge, C++ shim (`shim/*.{h,cc}`), build script, link policy (`link/exports.map`). |
| `graphcore-poplar` | `poplar` | [`poplar/`](poplar/README.md) | Safe Rust API: devices, graphs, tensors, programs, engines, typed elements, and every PopLibs library. |
| `poplar-tools` (not published) | `poplar_tools` | [`poplar-tools/`](poplar-tools/README.md) | Host tools `target_info`, `all_targets`, `graph_summary`. |
| `poplar-testkit` (not published) | `poplar_testkit` | [`poplar-testkit/`](poplar-testkit/README.md) | IPU reservation helpers and the `ipu-guard` runner used by the IPU tests. |

The package names carry a `graphcore-` prefix because `poplar` is taken on crates.io; the library
names are unchanged, so code writes `use poplar::...` and `use poplar_sys::...`.

## Install

```toml
[dependencies]
graphcore-poplar = "0.1"
```

The library is imported as `poplar`. To rename the dependency key as well, write
`poplar = { package = "graphcore-poplar", version = "0.1" }`. Executables also need the link flags
below.

Other directories:

- `api-manifest.d/`: per-library API coverage manifest, maintained by `scripts/api_coverage.py`.
- `codelets/`: device-side vertex sources (C++, compiled by `popc` with `scripts/build_codelets.sh`).
- `scripts/`: `run_ipu_tests.sh`, `build_codelets.sh`, `api_coverage.py`, `gen_target_getters.sh`.
- `dist/crates/`: the two published `.crate` archives of this release (see [Packaging](#packaging)).

## Requirements

- **Linux x86_64** with the **Poplar SDK 3.3.0** installed. The SDK root is `$POPLAR_SDK_ENABLED`
  (set by the SDK's `enable.sh`) or `/opt/poplar`. The `poplar-sys` build script fails unless
  `<sdk>/bin/popc --version` reports `POPLAR version 3.3.0` and `<sdk>/include/poplar/Graph.hpp`
  exists. SDK headers and libraries are not part of this repository.
- A C++17 compiler (`g++`; `-std=c++17` is required, C++14 fails in `poputil/OptionParsing.hpp`).
  The default C++11 ABI is used.
- **Rust 1.100** (pinned in `rust-toolchain.toml`).
- A **Graphcore IPU** to compile and run graphs. Development and testing used Bow IPUs (`ipu2`
  architecture, 1472 tiles). IPUModel, CPU and simulator targets are not used by anything in this
  repository (see [Features](#features)).

## Build

```sh
source /opt/poplar/enable.sh        # or the enable.sh of your SDK install
cargo build --locked --release --workspace
cargo test  --locked --release --workspace --lib   # host-only unit tests; no device is attached
```

Always build with `--locked`; `Cargo.lock` pins `cxx`/`cxx-build` `=1.0.205`.

## Link flags

Every executable that links Poplar (binaries, tests, examples) needs two linker flags:

| Flag | Why |
|---|---|
| `-Wl,-rpath,<sdk>/lib` | The SDK libraries are found at run time without `LD_LIBRARY_PATH`. |
| `-Wl,--version-script=<poplar-sys>/link/exports.map` | `local: *` — the executable exports **no** symbols. |

The version script is required for correctness, not hygiene: `libpva.so` defines its own copy of
the `rust::cxxbridge1::*` runtime (and C++ template instances) and `libpoplar.so` references it. If
the executable exported its own copies, the shared libraries would bind to them at run time and the
heap would be corrupted (`free(): invalid pointer`, observed in `pva::internal::FileReader`).
Check a binary with `nm -D --defined-only <binary> | wc -l`; the result must be `0`.

**Inside this workspace nothing has to be configured.** `poplar-sys/build.rs` emits both flags for
its own targets and publishes them as `links = "poplar"` metadata. The build scripts of `poplar` and
`poplar-tools` read `DEP_POPLAR_LIB_DIR` and `DEP_POPLAR_EXPORTS_MAP` and apply the flags to their
own executables. (`cargo:rustc-link-arg` from a dependency never reaches another package's
executables, which is why each package forwards them.)

**Downstream crates** that build an executable linking `poplar` must do the same. Either add a
direct dependency on the sys crate (same version as `graphcore-poplar`), for example
`poplar-sys = { package = "graphcore-poplar-sys", version = "0.1" }`, and this `build.rs`:

```rust
// build.rs
fn main() {
    let lib_dir = std::env::var("DEP_POPLAR_LIB_DIR").expect("set by poplar-sys");
    let exports_map = std::env::var("DEP_POPLAR_EXPORTS_MAP").expect("set by poplar-sys");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");
    println!("cargo:rustc-link-arg=-Wl,--version-script={exports_map}");
}
```

or set the flags in the downstream workspace's `.cargo/config.toml` with absolute paths:

```toml
[target.x86_64-unknown-linux-gnu]
rustflags = [
  "-C", "link-arg=-Wl,-rpath,/opt/poplar/lib",
  "-C", "link-arg=-Wl,--version-script=/path/to/poplar-sys/link/exports.map",
]
```

Use only one of the two; passing the version script twice makes the linker reject it. A `cdylib`
gets its own version script from rustc and is not a supported target of this policy.

## Quick start

```rust,no_run
use poplar::{get_device, Engine, Graph, Sequence};

fn main() -> Result<(), poplar::Error> {
    let device = get_device(0)?;              // Poplar device id, as listed by `gc-info -l`
    assert!(device.attach()?, "device 0 is busy");

    let graph = Graph::new(&device)?;
    let src = graph.add_variable_f32("src", &[4])?;
    let dst = graph.add_variable_f32("dst", &[4])?;
    graph.set_tile_mapping(&src, 0)?;
    graph.set_tile_mapping(&dst, 1)?;
    graph.create_host_write("src", &src)?;
    graph.create_host_read("dst", &dst)?;

    let mut program = Sequence::new(&graph)?;
    program.copy(&src, &dst)?;

    let mut engine = Engine::compile(&graph, &program)?;
    engine.load(&device)?;
    engine.write_f32("src", &[1.0, 2.0, 3.0, 4.0])?;
    engine.run(0)?;
    let mut out = [0.0_f32; 4];
    engine.read_f32("dst", &mut out)?;
    assert_eq!(out, [1.0, 2.0, 3.0, 4.0]);

    drop(engine);
    device.detach()
}
```

Running this attaches a physical IPU. On a shared host, run it under `ipu-guard` (see
[Safety](#safety-on-a-shared-ipu-host)). Host-only examples: `cargo run --release -p graphcore-poplar
--example device_count` and the `poplar-tools` binaries, which never attach a device.

## Features

| Crate | Feature | Default | Effect |
|---|---|---|---|
| `graphcore-poplar` | `non-ipu-targets` | off | IPUModel, CPU and simulator devices and offline `Target::create*` constructors. No test or tool uses them. |
| `graphcore-poplar` | `ipu-tests` | off | Compiles the IPU integration tests in `poplar/tests/`. They are `#[ignore]`d and must be run through `scripts/run_ipu_tests.sh`. |
| `graphcore-poplar-sys` | `non-ipu-targets` | off | Reserved; the bridge declarations are not gated. |

## API coverage

`api-manifest.d/<lib>.toml` lists every public declaration that `scripts/api_coverage.py` scans
from `<sdk>/include/<lib>/` (including `experimental/`). Status at 0.1.0:

| Library | Declarations | Wrapped | Excluded | Pending |
|---|---:|---:|---:|---:|
| poplar | 1230 | 961 | 269 | 0 |
| popops | 724 | 693 | 31 | 0 |
| poplin | 183 | 163 | 20 | 0 |
| popnn | 229 | 223 | 6 | 0 |
| poprand | 10 | 10 | 0 | 0 |
| poputil | 183 | 124 | 59 | 0 |
| popsparse | 169 | 148 | 21 | 0 |
| **Total** | **2728** | **2322** | **406** | **0** |

Every exclusion carries a reason. The largest groups are declarations that `cxx` cannot express or
that have no Rust meaning (exception constructors, template metaprogramming, destructors, move and
assignment operators, view types replaced by `&str`/`&[T]`, hash specialisations), internal/detail
namespaces and private implementation accessors, deprecated declarations, and `double` element
APIs (Poplar 3.3.0 declares no `DOUBLE` element type). Run `python3 scripts/api_coverage.py` on a
host with the SDK to re-check the manifest against the headers.

Out of scope: PopTorch, PopART, Python bindings, and the SDK libraries `pva`, `popfloat`, `popef`,
`popdist`, `gcl`, `poprithms`, `pvti`, `popsolver`. Device-side vertex code stays C++ compiled by
`popc`; the build script never invokes `popc` beyond the version check.

## Error model

- Every shim function may throw. `poplar-sys/shim/error.h` installs a custom
  `rust::behavior::trycatch` that catches every exception and encodes it as
  `POPLAR|<C++ type>|<RecoveryAction or ->|<what()>`.
- `poplar::Error` parses that encoding: `kind()` is a `poplar::ErrorKind` named after the Poplar
  exception type (`GraphProgramCompilationError`, `InvalidTileMapping`, `RecoverableRuntimeError`,
  ...), `recovery()` is the `RecoveryAction` of a recoverable runtime error, `message()` is `what()`.
- Rust-side checks use the same type: combining objects of two different root graphs returns
  `ErrorKind::ForeignGraph` before any C++ call; a panicking stream callback is reported as
  `ErrorKind::CallbackFailed`. No exception or panic unwinds across the FFI boundary.

## Safety on a shared IPU host

- Compile and run models only on a physical IPU. Non-IPU targets exist only behind
  `non-ipu-targets`.
- Check occupancy with `gc-monitor` before using a device; run one job per IPU.
- IPU integration tests are `#[ignore]` and run **only** through `scripts/run_ipu_tests.sh
  <test-binary> [filter]`. The script builds `ipu-guard` and one test binary, then runs it under
  `ipu-guard`, which takes a non-blocking `flock` on the device's pre-created
  `ipu{N}.lock` file(s) and one of four compile slots, checks `gc-monitor` before and after, and wraps
  the run in `timeout 3600` with `--test-threads=1`. `DEVICE=<id>` selects the device (default 0).
- The lock directories are host policy: `/tmp/looped-ssm-ipu-locks` and, for compile slots,
  `poplar_testkit::lock::COMPILE_SLOT_DIR` unless `POPLAR_TESTKIT_COMPILE_SLOT_DIR` is set. The
  lock files must already exist (owner-only modes); they are never created, replaced, unlinked or
  chmod-ed.
- Never run `gc-reset` from tooling.

## Packaging

Only the two library crates are published; `poplar-tools` and `poplar-testkit` are
`publish = false`.

```sh
cargo package --locked -p graphcore-poplar-sys -p graphcore-poplar
```

The archives published to crates.io are kept in `dist/crates/` with `SHA256SUMS`:

- `dist/crates/graphcore-poplar-sys-0.1.0.crate`
- `dist/crates/graphcore-poplar-0.1.0.crate`

docs.rs has no Poplar SDK. When `DOCS_RS` is set, the build scripts skip the SDK check, the C++
shim compile and all link directives, so rustdoc builds from the Rust sources alone. A crate built
that way cannot be linked or run.

## Documentation

```sh
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --workspace --open
```

API documentation: [docs.rs/graphcore-poplar](https://docs.rs/graphcore-poplar),
[docs.rs/graphcore-poplar-sys](https://docs.rs/graphcore-poplar-sys).
Contributor notes on ownership and bridge rules: [`poplar/CORE_INTERFACES.md`](poplar/CORE_INTERFACES.md).
Changes: [`CHANGELOG.md`](CHANGELOG.md).

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option. This license covers the code in this repository only. The Graphcore Poplar SDK is
a separate product under its own license and is not included.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
this work, as defined in the Apache-2.0 license, shall be dual licensed as above, without any
additional terms or conditions.
