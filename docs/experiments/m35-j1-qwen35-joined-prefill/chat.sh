#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Slice J1's Qwen3.8-27B chat cells (README.md): F1's batch client
# (../m35-qwen38-27b/bench.py through its job.sh, the same slots, context,
# prompts and 128 greedy tokens) with C1, C2 and C4 each run five times, for
# medians of five. One supervised `spark-job --gpu` job per engine.
#
#   chat.sh llama  OUT     llama-server v0.6.0, -np 12 (F1's reference settings)
#   chat.sh native OUT     this tree's llmp-runtime, 12 slots, 4,096-row chunks
#
# LLMP_QG_DATA (default ~/.local/share/llmp/m35-j1/f1data) holds `store`
# (a v1 store with 9bdf990c) and `ids1/ids.i32` (F1's IDs, f9b22d93…).
# The job prints the bounds' and the runtime's SHA-256 first.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
f1="$here/../m35-qwen38-27b"
repo="$(cd "$here/../../.." && pwd)"
export LLMP_QG_DATA="${LLMP_QG_DATA:-$HOME/.local/share/llmp/m35-j1/f1data}"
engine="${1:?engine}" out="${2:?OUT}"
cells=1,2,4,1,2,4,1,2,4,1,2,4,1,2,4
ids="$LLMP_QG_DATA/ids1/ids.i32"
echo "f9b22d93eb798d1ba00d3e61dc59a793df6cadc4bb111ac9138fe4e8a13e603b  $ids" | sha256sum --check
[[ -f "$here/bounds-chat.json" ]] && sha256sum "$here/bounds-chat.json"
case "$engine" in
  native)
    sha256sum "$repo/build/spark-native/src/runtime/llmp-runtime"
    exec "$f1/job.sh" native "$out" 9bdf990c405a8b7bbef3fe2074320265a269665161efabdaf90f37cfda8a40e6 \
      12 4096 -- batch --ids "$ids" --cells "$cells" ;;
  llama)
    exec "$f1/job.sh" llama "$out" 12 18432 -- batch --ids "$ids" --cells "$cells" ;;
  *) echo "unknown engine $engine" >&2; exit 2 ;;
esac
