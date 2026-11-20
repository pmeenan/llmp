#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# XM5's end-to-end check (prereg.json "speed") of the block-FP8 GEMM's measured tile and
# swizzle on F17's q38-27b-fp8, under `spark-job --gpu`: REPEATS rounds alternating the arm
# order, this tree's runtime against main's ($MAIN_RT), both on main's import (keys.sh; the
# change is runtime-only). Each arm: prefill at 1,024 IDs (the rows where the swizzle changes)
# and 4,448 IDs (a 4,096-row chunk and a 352-row tail, where the tile changes for N 1,024),
# 3 repeats each, then C1/C2/C4 (bench.py batch: 1,024-ID prompts, 128 tokens); every arm
# drops its artifact from the page cache first. FP8P's gate.sh, without the vLLM arm.
#
#   MAIN_RT=... gate.sh OUT [REPEATS]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
exp="$here/.."
key=q38-27b-fp8 out="${1:?OUT}" repeats="${2:-3}"
: "${MAIN_RT:?MAIN_RT}"
ids="${LLMP_F17_DATA:-$HOME/.local/share/llmp/m35-f17}/ids/ids.i32"
store="$HOME/.local/share/llmp/artifacts"
mkdir -p "$out"
native() {  # ARM RT ARTIFACT ROUND
  local arm=$1 rt=$2 art=$3 r=$4
  for mode in speed batch; do
    local o="$out/$arm-$mode-$r.d"; rm -rf "$o"
    local args=(speed --depths 1024,4448); [[ $mode == batch ]] && args=(batch --cells 1,2,4)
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
source "$exp/m35-f17-qwen35/keys.sh" "$key"
new_rt="$repo/build/spark-native/src/runtime/llmp-runtime"
for r in $(seq "$repeats"); do
  if (( r % 2 )); then
    native new "$new_rt" "$artifact" "$r"; native main "$MAIN_RT" "$artifact" "$r"
  else
    native main "$MAIN_RT" "$artifact" "$r"; native new "$new_rt" "$artifact" "$r"
  fi
done
python3 "$here/summary.py" "$out"
