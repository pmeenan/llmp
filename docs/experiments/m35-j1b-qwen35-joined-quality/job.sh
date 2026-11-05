#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# One supervised `spark-job --gpu` job of slice J1b's matched A/B (README.md):
# the same llmp-runtime served once per arm (arms.py), prompts alone and
# joined, in ORDER. The job prints prereg-j1b.json's and the runtime's
# SHA-256 first.
#
#   job.sh prefill OUT ORDER LENGTHS CELLS CONTEXT [--no-e2e]
#        prefill.py's waves (time to first token, aggregate prefill rate,
#        end-to-end latency), 8 slots, 4,096-row chunks
#   job.sh chat OUT ORDER
#        J1's chat cells (../m35-qwen38-27b/bench.py batch, C1/C2/C4 five
#        times each, 1,024-ID prompts, 128 greedy tokens; 12 slots, context
#        4,096, 4,096-row chunks)
#
# LLMP_QG_DATA (default ~/.local/share/llmp/m35-j1b/f1data) holds `store`
# (a v1 store with 9bdf990c) and `ids1/ids.i32` (F1's IDs, f9b22d93…).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
data="${LLMP_QG_DATA:-$HOME/.local/share/llmp/m35-j1b/f1data}"
runtime="$repo/build/spark-native/src/runtime/llmp-runtime"
artifact=9bdf990c405a8b7bbef3fe2074320265a269665161efabdaf90f37cfda8a40e6
ids="$data/ids1/ids.i32"
sha256sum "$here"/prereg-j1b*.json "$runtime"
echo "f9b22d93eb798d1ba00d3e61dc59a793df6cadc4bb111ac9138fe4e8a13e603b  $ids" | sha256sum --check
mode="${1:?mode}" out="${2:?OUT}" order="${3:?ORDER}"
shift 3
case "$mode" in
  prefill)
    lengths="${1:?LENGTHS}" cells="${2:?CELLS}" context="${3:?CONTEXT}"
    shift 3
    exec python3 "$here/arms.py" --runtime "$runtime" --store "$data/store" --artifact "$artifact" \
      --out "$out" --arms "$order" --slots 8 --context "$context" --chunk 4096 -- \
      python3 "$here/prefill.py" --ids "$ids" --lengths "$lengths" --cells "$cells" "$@" ;;
  chat)
    exec python3 "$here/arms.py" --runtime "$runtime" --store "$data/store" --artifact "$artifact" \
      --out "$out" --arms "$order" --slots 12 --context 4096 --chunk 4096 -- \
      bash -c 'exec python3 "$0" batch --api llmp --base "$LLMP_BASE" --model "$LLMP_MODEL" --ids "$1" --cells 1,2,4,1,2,4,1,2,4,1,2,4,1,2,4 --out "$LLMP_ARM_OUT/bench.json"' \
      "$here/../m35-qwen38-27b/bench.py" "$ids" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
