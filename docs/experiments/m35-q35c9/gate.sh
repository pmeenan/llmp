#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Q35-C9's same-day speed gate (prereg.json) for one of F17's keys on a Spark, under
# `spark-job --gpu`: REPEATS rounds, each three arms in an order rotating by round: this
# tree's runtime (new), main's ($MAIN_RT, a refbuild) on the same shared-store artifact
# (keys.sh) and the key's reference (F17's speed.sh: llama-server or TensorFold). Each arm:
# C1/C2/C4 (bench.py batch, 1,024-ID prompts, 128 tokens), then with SPEED=1 8K prefill
# (bench.py speed --depths 8192, 3 repeats, median of 2-3); every arm drops its files from
# the page cache first. Results: $OUT/<arm>-<speed|batch>-<round>.json; summary.py.
#
#   MAIN_RT=... [NEW_RT=... SPEED=1] gate.sh KEY OUT [REPEATS]   (NEW_RT: a frozen copy of this tree's runtime)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
exp="$here/.."
key="${1:?KEY}" out="${2:?OUT}" repeats="${3:-3}"
: "${MAIN_RT:?MAIN_RT}"
ids="${LLMP_F17_DATA:-$HOME/.local/share/llmp/m35-f17}/ids/ids.i32"
store="$HOME/.local/share/llmp/artifacts"
source "$exp/m35-f17-qwen35/keys.sh" "$key"
modes=(batch); [[ "${SPEED:-0}" == 1 ]] && modes=(batch speed)
nosolo=(); [[ "$engine" == tensorfold ]] && nosolo=(--no-solo)
args_of() { if [[ $1 == batch ]]; then echo "batch --cells 1,2,4"; else echo "speed --depths 8192"; fi; }
native() {  # ARM RT ROUND
  local arm=$1 rt=$2 r=$3 mode o
  for mode in "${modes[@]}"; do
    o="$out/$arm-$mode-$r.d"; rm -rf "$o"
    python3 -I - "$store/$artifact" << 'EOF2'
import os, sys
for d, _, files in os.walk(sys.argv[1]):
    for f in files:
        try:
            fd = os.open(os.path.join(d, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
        except OSError:
            pass
EOF2
    # shellcheck disable=SC2046
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$rt" --store "$store" --artifact "$artifact" \
      --out "$o" --slots 4 --context 40960 --chunk 0 --alias "$key" -- \
      bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$exp/m35-qwen38-27b/bench.py" \
      $(args_of "$mode") --ids "$ids" --model "$key" --out "$o/bench.json"
    cp "$o/bench.json" "$out/$arm-$mode-$r.json"; rm -rf "$o"
  done
}
reference() {  # ROUND
  local mode o
  for mode in "${modes[@]}"; do
    o="$out/ref-$mode-$1.d"; rm -rf "$o"
    # shellcheck disable=SC2046
    bash "$exp/m35-f17-qwen35/speed.sh" reference "$key" "$o" -- $(args_of "$mode") --ids "$ids" "${nosolo[@]}"
    cp "$o/bench.json" "$out/ref-$mode-$1.json"; rm -rf "$o"
  done
}
new_rt="${NEW_RT:-$repo/build/spark-native/src/runtime/llmp-runtime}"
mkdir -p "$out"
for r in $(seq "$repeats"); do
  case $((r % 3)) in
    1) native new "$new_rt" "$r"; native main "$MAIN_RT" "$r"; reference "$r" ;;
    2) reference "$r"; native new "$new_rt" "$r"; native main "$MAIN_RT" "$r" ;;
    0) native main "$MAIN_RT" "$r"; reference "$r"; native new "$new_rt" "$r" ;;
  esac
done
python3 "$here/summary.py" "$out"
