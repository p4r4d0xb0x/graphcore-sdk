# poplar-testkit

IPU reservation helpers for running Poplar tests on a shared IPU host. Workspace-internal, not
published to crates.io. No dependency on the Poplar
SDK at build time; it shells out to `gc-monitor`, `gc-info` and `timeout` at run time.

## `ipu-guard`

```sh
ipu-guard --device N -- <command> [args...]
```

1. Resolves the member IPU ids of Poplar device `N` with `gc-info -l` (ids 0-7 are single IPUs;
   ids 8-16 are multi-IPU devices).
2. Takes a non-blocking `flock` on every member's `ipu{ID}.lock` and on one free compile slot
   `slot{0..3}.lock` (at most four concurrent compiles).
3. Checks with `gc-monitor` that no member IPU is attached.
4. Runs the command under `timeout 3600`.
5. Checks with `gc-monitor` that no member IPU is still attached, releases the locks and exits with
   the command's exit code.

`scripts/run_ipu_tests.sh` uses it for every IPU integration test. The numbered "IPU SAFETY rules"
in the source comments refer to these steps (1: SDK environment, 2/7: `gc-monitor` pre/postflight,
3: IPU lock, 4: compile slot, 5: timeout, 6: one job per IPU, 8: exit code, 10: IPU tests only
through the runner script).

## Library

- `lock::reserve_ipu(id)` / `lock::reserve_compile_slot()`: RAII reservations; dropping releases
  the lock.
- `gcmon::snapshot()` / `gcmon::device_members(id)`: parsed `gc-monitor` / `gc-info` output.

## Lock files

The lock files must already exist, be owned by the current user and have mode `0600` in a `0700`
directory. They are opened without following symlinks, never created, replaced, unlinked or
chmod-ed, and the locked inode is re-checked against the path. Missing or unsafe files fail closed.

| Lock | Directory |
|---|---|
| IPU | `lock::IPU_LOCK_DIR` (`/tmp/looped-ssm-ipu-locks`) |
| Compile slot | `$POPLAR_TESTKIT_COMPILE_SLOT_DIR` (absolute path) if set, else `lock::COMPILE_SLOT_DIR` (the reference host's directory) |

All processes on one host must use the same directories; the reservation only works on the shared
inodes.

## License

MIT OR Apache-2.0.
