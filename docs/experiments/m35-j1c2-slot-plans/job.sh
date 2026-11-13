#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# One step of a supervised `spark-job --gpu` job of the J1c follow-up (plans
# across slots; README.md, prereg-j1c2.json) against one runtime RUNTIME on
# Qwen3.8-27B Q4_K_M (F1's artifact 9bdf990c..., F1's ids), joined prompts
# (the production setting). Prints the prereg's and RUNTIME's SHA-256 first.
#
#   job.sh chat    RUNTIME OUT   J1c's chat cells (C1, C2, C4, five rounds), 12 slots
#   job.sh c1      RUNTIME OUT   J1c's c1gate.py: each of 12 slots' first lone 1,024-ID
#                                prompt, then 5 warm ones
#   job.sh prefill RUNTIME OUT   J1c's prefill waves, L 64/256/1,024 x C 2/4/8, 8 slots
#   job.sh cap     RUNTIME OUT   K1's cap waves (2 x 4,096 and 8 x 1,024 IDs, one warm and
#                                five timed), joined at caps 2,048 and 0 (unbounded)
#
# LLMP_QG_DATA (default ~/.local/share/llmp/m35-f1) holds `store` and
# `ids1/ids.i32`.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
j1b="$here/../m35-j1b-qwen35-joined-quality"
j1c="$here/../m35-j1c-qwen35-joined-adopt"
k1="$here/../m35-k1-mmq-width"
data="${LLMP_QG_DATA:-$HOME/.local/share/llmp/m35-f1}"
artifact=9bdf990c405a8b7bbef3fe2074320265a269665161efabdaf90f37cfda8a40e6
ids="$data/ids1/ids.i32"
mode="${1:?mode}" runtime="${2:?RUNTIME}" out="${3:?OUT}"
sha256sum "$here/prereg-j1c2.json" "$runtime"
arms=(python3 "$j1b/arms.py" --runtime "$runtime" --store "$data/store" --artifact "$artifact"
      --arms joined)
case "$mode" in
  chat)
    exec "${arms[@]}" --out "$out" --slots 12 --context 4096 --chunk 4096 -- \
      bash -c 'exec python3 "$0" batch --api llmp --base "$LLMP_BASE" --model "$LLMP_MODEL" --ids "$1" --cells 1,2,4,1,2,4,1,2,4,1,2,4,1,2,4 --out "$LLMP_ARM_OUT/bench.json"' \
      "$here/../m35-qwen38-27b/bench.py" "$ids" ;;
  c1)
    exec "${arms[@]}" --out "$out" --slots 12 --context 4096 --chunk 4096 -- \
      python3 "$j1c/c1gate.py" --ids "$ids" --slots 12 --runs 5 ;;
  prefill)
    exec "${arms[@]}" --out "$out" --slots 8 --context 2048 --chunk 4096 -- \
      python3 "$j1b/prefill.py" --ids "$ids" --lengths 64,256,1024 --cells 2,4,8 ;;
  cap)
    status=0
    for cap in 2048 0; do
      for shape in 2x4096 8x1024; do
        python3 "$k1/arms.py" --runtime "$runtime" --store "$data/store" --artifact "$artifact" \
          --alias qwen27 --ids "$ids" --out "$out/$cap-$shape" --chunks 4096 --first grouped \
          --single --length "${shape#*x}" --cells "${shape%x*}" --slots 8 \
          --env LLMP_DIAGNOSTIC_PROMPTS_ALONE=0 --env "LLMP_DIAGNOSTIC_JOINED_PROMPT_ROWS=$cap" \
          || status=1
      done
    done
    exit $status ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
