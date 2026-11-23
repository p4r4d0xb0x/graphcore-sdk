#!/usr/bin/env bash
# Compiles every codelets/*.cpp into codelets/build/<name>.gp with popc -O3.
# Vertex code stays C++ compiled by popc (never invoked from build.rs). IPU SAFETY does not apply:
# compilation here is host-side only and loads no device.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set +u
source "${POPLAR_SDK_ENABLED:-/opt/poplar}/enable.sh"
set -u
mkdir -p "$ROOT/codelets/build"
shopt -s nullglob
for src in "$ROOT"/codelets/*.cpp; do
  name="$(basename "$src" .cpp)"
  popc -O3 "$src" -o "$ROOT/codelets/build/$name.gp"
  echo "built codelets/build/$name.gp"
done
