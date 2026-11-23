#!/usr/bin/env bash
# Runs one IPU integration-test binary under ipu-guard (IPU SAFETY rules 1-10).
# Usage: scripts/run_ipu_tests.sh <integration-test-name> [test-name-filter...]
# Environment:
#   DEVICE              Poplar device id from `gc-info -l` (default 0).
#   POPLAR_SDK_ENABLED  Poplar SDK root whose enable.sh is sourced (default /opt/poplar).
#   RUST_TOOLCHAIN_ENV  optional script that puts cargo on PATH; default <workspace>/../.toolchain/env.sh
#                       when that file exists, otherwise cargo must already be on PATH.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEVICE="${DEVICE:-0}"
TARGET="${1:?usage: run_ipu_tests.sh <integration-test-name> [filter...]}"
shift

SDK_ROOT="${POPLAR_SDK_ENABLED:-/opt/poplar}"
TOOLCHAIN_ENV="${RUST_TOOLCHAIN_ENV:-$ROOT/../.toolchain/env.sh}"

set +u
source "$SDK_ROOT/enable.sh"                       # rule 1
if [[ -f "$TOOLCHAIN_ENV" ]]; then
  source "$TOOLCHAIN_ENV"
fi
set -u

cd "$ROOT"
cargo build --locked --release -p poplar-testkit --bin ipu-guard
# rule 6: exactly one test binary is built and run; no concurrent IPU jobs from this script.
BIN_REL=$(cargo test --locked --release -p graphcore-poplar --features ipu-tests --test "$TARGET" --no-run 2>&1 \
  | sed -n 's/.*Executable .*(\(target\/[^)]*\)).*/\1/p' | tail -1)
if [[ -z "$BIN_REL" ]]; then
  echo "run_ipu_tests: test binary not found for $TARGET" >&2
  exit 1
fi
# rules 2-5, 7-8 are enforced by ipu-guard: reservation, slot, gc-monitor pre/post, timeout 3600.
exec "$ROOT/target/release/ipu-guard" --device "$DEVICE" -- "$ROOT/$BIN_REL" --ignored --test-threads=1 "$@"
