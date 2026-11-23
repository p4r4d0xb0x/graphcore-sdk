# graphcore-poplar-sys

Raw [`cxx`](https://cxx.rs) bridge and C++ shim for the **Graphcore Poplar SDK 3.3.0** (Poplar and
the PopLibs libraries `popops`, `poplin`, `popnn`, `poprand`, `poputil`, `popsparse`).

Package `graphcore-poplar-sys`, library name `poplar_sys`. Most users want the safe
[`graphcore-poplar`](https://crates.io/crates/graphcore-poplar) crate instead.

```toml
[dependencies]
poplar-sys = { package = "graphcore-poplar-sys", version = "0.1" }
```

## Contents

- `src/lib.rs`: the core bridge `ffi` and the callback trampolines.
- `src/bridge/*.rs`: one bridge per core area and per PopLibs library; each re-imports the opaque
  core types from `ffi`.
- `shim/*.{h,cc}`: C++ adapters for overloads, default arguments, templates, callbacks and the
  exception encoding (`shim/error.h`).
- `link/exports.map`: the empty-export version script required by every executable that links
  Poplar.

## Build requirements

- Poplar SDK 3.3.0 at `$POPLAR_SDK_ENABLED` (default `/opt/poplar`). The build script checks
  `<sdk>/bin/popc --version` for `POPLAR version 3.3.0` and `<sdk>/include/poplar/Graph.hpp`.
- A C++17 compiler; the shim is compiled with `-std=c++17` against `<sdk>/include`.
- Linked libraries, in order: `popsparse popnn poplin poprand popops poputil poplar`, then `stdc++`.

## Link metadata

`links = "poplar"`. The build script adds `-Wl,-rpath,<sdk>/lib` and
`-Wl,--version-script=<this crate>/link/exports.map` to this crate's own executables and publishes:

| Variable in dependent build scripts | Value |
|---|---|
| `DEP_POPLAR_ROOT` | SDK root |
| `DEP_POPLAR_LIB_DIR` | `<sdk>/lib` |
| `DEP_POPLAR_EXPORTS_MAP` | absolute path of `link/exports.map` |

A crate that builds executables linking Poplar must forward the two flags from its own build
script:

```rust
// build.rs
fn main() {
    let lib_dir = std::env::var("DEP_POPLAR_LIB_DIR").expect("set by graphcore-poplar-sys");
    let exports_map = std::env::var("DEP_POPLAR_EXPORTS_MAP").expect("set by graphcore-poplar-sys");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");
    println!("cargo:rustc-link-arg=-Wl,--version-script={exports_map}");
}
```

The version script keeps the executable from exporting its copy of the `rust::cxxbridge1` runtime,
which `libpva.so` also defines; exported copies corrupt the heap at run time.

## docs.rs

When `DOCS_RS` is set the build script returns immediately: no SDK check, no C++ compile, no link
directives. That only serves documentation builds.

## Errors

Every shim function may throw. Exceptions are caught by a custom `rust::behavior::trycatch` and
encoded as `POPLAR|<C++ type>|<RecoveryAction or ->|<what()>` in a `cxx::Exception`.

## License

MIT OR Apache-2.0. The Poplar SDK itself is not included and has its own license.
