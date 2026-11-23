# graphcore-poplar

Safe Rust API for the **Graphcore Poplar SDK 3.3.0**: devices and targets, graphs and tensors,
control programs, engines, typed elements, and the PopLibs libraries `popops`, `poplin`, `popnn`,
`poprand`, `poputil` and `popsparse`. Built on
[`graphcore-poplar-sys`](https://crates.io/crates/graphcore-poplar-sys).

```toml
[dependencies]
graphcore-poplar = "0.1"   # imported as `poplar`
```

Requires the Poplar SDK 3.3.0 (`$POPLAR_SDK_ENABLED` or `/opt/poplar`) at build time and a
Graphcore IPU to run graphs.

## Example

```rust,no_run
use poplar::{get_device, Engine, Graph, Sequence};

fn main() -> Result<(), poplar::Error> {
    let device = get_device(0)?;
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

## Modules

| Module | Contents |
|---|---|
| `device`, `graph`, `program`, `engine` | Devices and targets, graphs/tensors/compute sets/vertices/streams, `Sequence`, compile/load/run and host I/O. |
| `element`, `quarter`, `interval`, `tile_mapping`, `tensor_list`, `options`, `profile`, `error` | Element types, FP8 metadata, intervals, tile mappings, tensor lists, option flags, profile summaries, errors. |
| `core_graph`, `core_types`, `core_runtime`, `core_misc`, `callback` | The rest of the `poplar/` headers: graph extensions, every program kind, runtime/debug/profile types, remaining tensor and target APIs, callback primitives. |
| `popops`, `poplin`, `popnn`, `poprand`, `poputil`, `popsparse` | One module per PopLibs library. |

## Object model and errors

- `Graph` is a shared, single-threaded root handle (`Clone`, `!Send`); tensors, compute sets,
  vertices, streams and programs remember their root graph. Mixing root graphs returns
  `ErrorKind::ForeignGraph` before any C++ call.
- Every C++ exception becomes a `poplar::Error` with `kind()`, `recovery()` and `message()`.

## Features

- `non-ipu-targets` (off): IPUModel, CPU and simulator devices and offline `Target::create*`.
- `ipu-tests` (off): compiles the IPU integration tests in `tests/`; they are `#[ignore]`d and must
  be run through `scripts/run_ipu_tests.sh`.

## Linking

Executables need `-Wl,-rpath,<sdk>/lib` and the empty-export version script from
`graphcore-poplar-sys`. This crate's `build.rs` applies both to its own tests and examples.
Downstream binaries must do the same: add
`poplar-sys = { package = "graphcore-poplar-sys", version = "0.1" }` and forward
`DEP_POPLAR_LIB_DIR` / `DEP_POPLAR_EXPORTS_MAP` from `build.rs` (see the `graphcore-poplar-sys`
README).

## License

MIT OR Apache-2.0. The Poplar SDK itself is not included and has its own license.
