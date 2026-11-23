# poplar-tools

Host-side Poplar SDK 3.3.0 utilities built on the `graphcore-poplar` crate
(library `poplar`). Workspace-internal, not published to crates.io. None of
them attaches a device or compiles a graph.

| Binary | Usage | Output |
|---|---|---|
| `target_info` | `target_info` | `key=value` target metadata of device 0 (id, attached, IPUs, tiles, bytes per tile, tile memory). |
| `all_targets` | `all_targets` | One line of target metadata per device id 0..8. |
| `graph_summary` | `graph_summary <profile.pop>` | Per-IPU memory graph summary of a Poplar profile database (`printGraphSummary` with `showPerIpuMemoryUsage=true`, `colours=false`). |

```sh
cargo build --locked --release -p poplar-tools
target/release/target_info
target/release/graph_summary path/to/profile.pop
```

`build.rs` applies the Poplar link flags from `poplar-sys` to the binaries.

## License

MIT OR Apache-2.0.
