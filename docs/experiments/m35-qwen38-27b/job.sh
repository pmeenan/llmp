#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# One supervised Spark job of the Qwen3.8-27B Q-gate's speed and concurrency
# runs (README.md): an engine serving on loopback while bench.py drives it.
#
#   job.sh native OUT ARTIFACT SLOTS CONTEXT -- BENCH_ARGS...
#   job.sh llama  OUT SLOTS CONTEXT -- BENCH_ARGS...
#
# BENCH_ARGS are bench.py's (mode first); --api, --base and --out are added.
# The native runtime is this tree's spark-native build with its production
# defaults (only context and slots set); llama-server is the pinned v0.6.0
# image with its normal settings: all layers on the GPU, flash attention,
# F16 K/V, continuous batching, SLOTS parallel sequences (LLMP_QG_LLAMA_FA=off turns flash
# attention off, an arm that checks whether FA is the reference's bottleneck).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
data="${LLMP_QG_DATA:-$HOME/.local/share/llmp/m35-f1}"  # LLMP_QG_*: run.sh
engine="${1:?engine}" out="${2:?OUT}"
shift 2
LLMP_MEM_BEFORE_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
export LLMP_MEM_BEFORE_KB
if [[ "$engine" == native ]]; then
  artifact="$1" slots="$2" context="$3"; shift 3; [[ "$1" == -- ]] && shift
  mkdir -p "$(dirname "$out")"
  # F1_RUNTIME: another build's runtime (a matched speed A/B, G1).
  python3 "$here/native.py" serve --runtime "${F1_RUNTIME:-$repo/build/${LLMP_QG_BUILD:-spark-native}/src/runtime/llmp-runtime}" \
    --store "${LLMP_QG_STORE:-$data/store}" --artifact "$artifact" --out "$out" --slots "$slots" \
    --context "$context" --chunk "${F1_CHUNK:-0}" --alias "${LLMP_QG_ALIAS:-qwen27}" -- \
    bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$here/bench.py" "$@" \
    --model "${LLMP_QG_ALIAS:-qwen27}" --out "$out/bench.json"
  exit
fi
[[ "$engine" == llama ]] || exit 2
slots="$1" context="$2"; shift 2; [[ "$1" == -- ]] && shift
port=18928
"$here/run.sh" server "$out" "$port" -m "/model/${LLMP_QG_MODEL_FILE:-Qwen3.8-27B-Q4_K_M.gguf}" -ngl 999 -fa "${LLMP_QG_LLAMA_FA:-on}" \
  -ctk f16 -ctv f16 -c "$context" -np "$slots" &
server=$!
trap 'sudo -n docker rm -f "${LLMP_QG_PREFIX:-llmp-f1}-$(basename "$out")" > /dev/null 2>&1 || true; wait $server || true' EXIT
for _ in $(seq 600); do
  curl -sf "http://127.0.0.1:$port/health" > /dev/null && break
  kill -0 $server 2> /dev/null || { echo "server exited" >&2; exit 1; }
  sleep 1
done
python3 "$here/bench.py" "$@" --model "${LLMP_QG_ALIAS:-qwen27}" --api llama --base "http://127.0.0.1:$port" --out "$out/bench.json"
