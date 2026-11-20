#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# GDNP's same-day speed gate (a copy of ../m35-fp8p/gate.sh; prereg.json "speed") for KEY (default q38-27b-fp8) on a Spark, under
# `spark-job --gpu`: REPEATS rounds, each three arms in an order rotating by round: this tree's
# runtime on the FP8P import (NEW_ARTIFACT), main's runtime ($MAIN_RT) on main's import (keys.sh)
# and vLLM v0.33.0 (F17's speed.sh reference). Each arm: 8K prefill (bench.py speed --depths 8192,
# 3 repeats, median of 2-3) then C1/C2/C4 (bench.py batch, 1,024-ID prompts, 128 tokens); every
# arm drops its files from the page cache first (speed.sh, run.sh). Results:
# $OUT/<arm>-<speed|batch>-<round>.json; summary.py tabulates them.
#
#   NEW_ARTIFACT=... MAIN_RT=... gate.sh OUT [REPEATS]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
exp="$here/.."
key="${KEY:-q38-27b-fp8}" out="${1:?OUT}" repeats="${2:-3}"
: "${NEW_ARTIFACT:?NEW_ARTIFACT}" "${MAIN_RT:?MAIN_RT}"
ids="${LLMP_F17_DATA:-$HOME/.local/share/llmp/m35-f17}/ids/ids.i32"
store="$HOME/.local/share/llmp/artifacts"
mkdir -p "$out"
native() {  # ARM RT ARTIFACT ROUND
  local arm=$1 rt=$2 art=$3 r=$4
  for mode in speed batch; do
    local o="$out/$arm-$mode-$r.d"; rm -rf "$o"
    local args=(speed --depths 8192); [[ $mode == batch ]] && args=(batch --cells 1,2,4)
    python3 -I - "$store/$art" << 'EOF2'
import os, sys
for d, _, files in os.walk(sys.argv[1]):
    for f in files:
        try:
            fd = os.open(os.path.join(d, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
        except OSError:
            pass
EOF2
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$rt" --store "$store" --artifact "$art" \
      --out "$o" --slots 4 --context 40960 --chunk 0 --alias "$key" -- \
      bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$exp/m35-qwen38-27b/bench.py" \
      "${args[@]}" --ids "$ids" --model "$key" --out "$o/bench.json"
    cp "$o/bench.json" "$out/$arm-$mode-$r.json"; rm -rf "$o"
  done
}
reference() {  # ROUND
  for mode in speed batch; do
    local o="$out/vllm-$mode-$1.d"; rm -rf "$o"
    local args=(speed --depths 8192); [[ $mode == batch ]] && args=(batch --cells 1,2,4)
    bash "$exp/m35-f17-qwen35/speed.sh" reference "$key" "$o" -- "${args[@]}" --ids "$ids"
    cp "$o/bench.json" "$out/vllm-$mode-$1.json"; rm -rf "$o"
  done
}
ref() { [[ ${NO_REF:-0} == 1 ]] || reference "$1"; }  # NO_REF=1: no reference arm
source "$exp/m35-f17-qwen35/keys.sh" "$key"
main_artifact=$artifact
for r in $(seq "$repeats"); do
  case $((r % 3)) in
    1) native new "$repo/build/spark-native/src/runtime/llmp-runtime" "$NEW_ARTIFACT" "$r"
       native main "$MAIN_RT" "$main_artifact" "$r"; ref "$r" ;;
    2) ref "$r"; native new "$repo/build/spark-native/src/runtime/llmp-runtime" "$NEW_ARTIFACT" "$r"
       native main "$MAIN_RT" "$main_artifact" "$r" ;;
    0) native main "$MAIN_RT" "$main_artifact" "$r"; ref "$r"
       native new "$repo/build/spark-native/src/runtime/llmp-runtime" "$NEW_ARTIFACT" "$r" ;;
  esac
done
python3 "$exp/m35-fp8p/summary.py" "$out"
