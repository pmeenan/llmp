#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# One supervised `spark-job --gpu` job of slice J1c's final runs (README.md,
# prereg-j1c.json). It prints the prereg's and the binary's SHA-256 first.
#
#   job.sh chat    OUT ORDER       J1b's chat cells, both arms in ORDER
#   job.sh prefill OUT ORDER       J1b's prefill waves, L 64/256/1024 x C 2/4/8, context 2,048
#   job.sh c1      OUT ORDER       c1gate.py per arm
#   job.sh dec     ARM REGEX       DecisionServingGpu tests matching REGEX, ARM alone|joined
#   job.sh qgate   OUT             F1's qgate.sh final against J1b's copy of the reference dumps
#
# LLMP_QG_DATA (default ~/.local/share/llmp/m35-j1b/f1data) holds `store` and
# `ids1/ids.i32`, as for J1b.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
j1b="$here/../m35-j1b-qwen35-joined-quality"
data="${LLMP_QG_DATA:-$HOME/.local/share/llmp/m35-j1b/f1data}"
runtime="$repo/build/spark-native/src/runtime/llmp-runtime"
artifact=9bdf990c405a8b7bbef3fe2074320265a269665161efabdaf90f37cfda8a40e6
ids="$data/ids1/ids.i32"
mode="${1:?mode}"
shift
case "$mode" in
  dec) sha256sum "$here/prereg-j1c.json" "$repo/build/spark-native/tests/unit/decision_serving_gpu_test" ;;
  *) sha256sum "$here/prereg-j1c.json" "$runtime" ;;
esac
case "$mode" in
  chat)
    out="${1:?OUT}" order="${2:?ORDER}"
    exec python3 "$j1b/arms.py" --runtime "$runtime" --store "$data/store" --artifact "$artifact" \
      --out "$out" --arms "$order" --slots 12 --context 4096 --chunk 4096 -- \
      bash -c 'exec python3 "$0" batch --api llmp --base "$LLMP_BASE" --model "$LLMP_MODEL" --ids "$1" --cells 1,2,4,1,2,4,1,2,4,1,2,4,1,2,4 --out "$LLMP_ARM_OUT/bench.json"' \
      "$here/../m35-qwen38-27b/bench.py" "$ids" ;;
  prefill)
    out="${1:?OUT}" order="${2:?ORDER}"
    exec python3 "$j1b/arms.py" --runtime "$runtime" --store "$data/store" --artifact "$artifact" \
      --out "$out" --arms "$order" --slots 8 --context 2048 --chunk 4096 -- \
      python3 "$j1b/prefill.py" --ids "$ids" --lengths 64,256,1024 --cells 2,4,8 ;;
  c1)
    out="${1:?OUT}" order="${2:?ORDER}"
    exec python3 "$j1b/arms.py" --runtime "$runtime" --store "$data/store" --artifact "$artifact" \
      --out "$out" --arms "$order" --slots 12 --context 4096 --chunk 4096 -- \
      python3 "$here/c1gate.py" --ids "$ids" --slots 12 --runs 5 ;;
  dec)
    arm="${1:?ARM}" regex="${2:?REGEX}"
    case "$arm" in alone) value=1 ;; joined) value=0 ;; *) echo "arm is alone or joined" >&2; exit 2 ;; esac
    cd "$repo"
    LLMP_DIAGNOSTIC_PROMPTS_ALONE=$value exec ~/.local/bin/mise run test -- spark-native \
      --target decision_serving_gpu_test -- \
      -R "$regex" -L 'gpu|models' -V ;;
  qgate)
    out="${1:?OUT}"
    exec env LLMP_QG_DATA="$data" bash "$here/../m35-qwen38-27b/qgate.sh" final "$out" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
