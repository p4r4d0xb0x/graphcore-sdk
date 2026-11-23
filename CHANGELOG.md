# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-11-23

First release of the Rust bindings for the Graphcore Poplar SDK 3.3.0, published on crates.io as
`graphcore-poplar` and `graphcore-poplar-sys`:

```toml
[dependencies]
graphcore-poplar = "0.1"
```

### Added

- `poplar-sys`: cxx bridge (`cxx =1.0.205`) and C++17 shim for Poplar and the PopLibs libraries
  `popops`, `poplin`, `popnn`, `poprand`, `poputil` and `popsparse`; C++ exceptions encoded as
  `POPLAR|<type>|<recovery>|<what>` by a custom `rust::behavior::trycatch`.
- `poplar`: safe API for devices and targets, graphs, tensors, compute sets, vertices, streams,
  every program kind, engines, typed elements (including `Half` and FP8 quarter metadata), option
  flags, profiling, callbacks, and one module per PopLibs library. Typed `Error` with
  `ErrorKind`, `RecoveryAction` and a Rust-side `ForeignGraph` check.
- `poplar-tools`: host binaries `target_info`, `all_targets` and `graph_summary`.
- `poplar-testkit`: `flock`-based IPU and compile-slot reservations, `gc-monitor` / `gc-info`
  parsing, and the `ipu-guard` runner used by `scripts/run_ipu_tests.sh`.
- API coverage manifest (`api-manifest.d/`, `scripts/api_coverage.py`): 2728 public declarations,
  2322 wrapped, 406 excluded with a reason, 0 pending.
- Features `non-ipu-targets` (IPUModel / CPU / simulator, off) and `ipu-tests` (IPU integration
  tests, off).
- Link policy carried by the crates: `poplar-sys` publishes the rpath and the empty-export version
  script through `links = "poplar"` metadata, and `poplar` / `poplar-tools` apply them in their build
  scripts, so no absolute path is needed in `.cargo/config.toml`.
- `POPLAR_TESTKIT_COMPILE_SLOT_DIR` overrides the compile-slot lock directory (default unchanged).
- Dual license MIT OR Apache-2.0, crate metadata, per-crate READMEs and API documentation.
- Package names `graphcore-poplar-sys` and `graphcore-poplar` (`poplar` is taken on crates.io);
  library names stay `poplar_sys` and `poplar`. `poplar-tools` and `poplar-testkit` are
  `publish = false`.
- `DOCS_RS` builds skip the SDK check, the C++ shim compile and linking, so docs.rs can render the
  documentation without the Poplar SDK.
