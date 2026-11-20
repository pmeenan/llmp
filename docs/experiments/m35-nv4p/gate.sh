#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# NV4P's same-day speed gate on a Spark, under `spark-job --gpu` (FP8P's gate.sh for any
# F17 key, ../m35-f17-qwen35/keys.sh): REPEATS rounds, each arm in an order rotating by round.
# Arms (ARMS, default "new main vllm"): `new` this tree's runtime ($NEW_RT, default
# build/spark-native) on $NEW_ARTIFACT (default the key's) in $NEW_STORE (default the shared
# store; a same-ID re-import's A/B arm), `main` $MAIN_RT on the key's
# artifact, `vllm` F17's speed.sh reference. MODES (default "speed batch"): 8K prefill
# (bench.py speed --depths 8192, 3 repeats, median of 2-3) and C1/C2/C4 (bench.py batch,
# 1,024-ID prompts, 128 tokens). Every arm drops its files from the page cache first.
# Results: $OUT/<arm>-<mode>-<round>.json; ../m35-fp8p/summary.py tabulates them.
#
#   [ARMS=...] [MODES=...] [NEW_ARTIFACT=...] MAIN_RT=... gate.sh KEY OUT [REPEATS]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
exp="$here/.."
key="${1:?KEY}" out="${2:?OUT}" repeats="${3:-3}"
arms=(${ARMS:-new main vllm}) modes=(${MODES:-speed batch})
ids="${LLMP_F17_DATA:-$HOME/.local/share/llmp/m35-f17}/ids/ids.i32"
store="$HOME/.local/share/llmp/artifacts"
source "$exp/m35-f17-qwen35/keys.sh" "$key"
new_rt="${NEW_RT:-$repo/build/spark-native/src/runtime/llmp-runtime}"
new_art="${NEW_ARTIFACT:-$artifact}"
mkdir -p "$out"
drop() {
  python3 -I - "$@" << 'EOF2'
import os, sys
for root in sys.argv[1:]:
    for d, _, files in os.walk(root):
        for f in files:
            try:
                fd = os.open(os.path.join(d, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
            except OSError:
                pass
EOF2
}
args_of() { if [[ $1 == batch ]]; then echo "batch --cells 1,2,4"; else echo "speed --depths 8192"; fi; }
native() {  # ARM RT ARTIFACT ROUND [STORE]
  local arm=$1 rt=$2 art=$3 r=$4 store=${5:-$store}
  for mode in "${modes[@]}"; do
    local o="$out/$arm-$mode-$r.d"; rm -rf "$o"
    drop "$store/$art"
    grep -E '^(MemFree|Cached):' /proc/meminfo > "$out/$arm-$mode-$r.meminfo.txt"
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$rt" --store "$store" --artifact "$art" \
      --out "$o" --slots 4 --context 40960 --chunk 0 --alias "$key" -- \
      bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$exp/m35-qwen38-27b/bench.py" \
      $(args_of "$mode") --ids "$ids" --model "$key" --out "$o/bench.json"
    cp "$o/bench.json" "$out/$arm-$mode-$r.json"; rm -rf "$o"
  done
}
reference() {  # ROUND
  for mode in "${modes[@]}"; do
    local o="$out/vllm-$mode-$1.d"; rm -rf "$o"
    bash "$exp/m35-f17-qwen35/speed.sh" reference "$key" "$o" -- $(args_of "$mode") --ids "$ids"
    cp "$o/bench.json" "$out/vllm-$mode-$1.json"; rm -rf "$o"
  done
}
run_arm() {  # ARM ROUND
  case $1 in
    new) native new "$new_rt" "$new_art" "$2" "${NEW_STORE:-$store}" ;;
    main) native main "${MAIN_RT:?MAIN_RT}" "$artifact" "$2" ;;
    vllm) reference "$2" ;;
  esac
}
n=${#arms[@]}
for r in $(seq "$repeats"); do
  for i in $(seq 0 $((n - 1))); do run_arm "${arms[$(((i + r - 1) % n))]}" "$r"; done
done
python3 "$exp/m35-fp8p/summary.py" "$out"
