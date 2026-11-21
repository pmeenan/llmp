#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Q35PF's neighbour cells (prereg.json speed.others) on a Spark, under `spark-job --gpu`: 8K
# prefill (m35-qwen38-27b/bench.py speed --depths 8192, 3 repeats, median of 2-3) of one
# shared-store artifact, REPEATS rounds of new (this tree) and main ($MAIN_RT) alternated by
# round, each arm's files dropped from the page cache first. Results: $OUT/<arm>-speed-<round>.json.
#
#   MAIN_RT=... others.sh ARTIFACT ALIAS OUT [REPEATS]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
exp="$here/.."
artifact="${1:?ARTIFACT}" alias="${2:?ALIAS}" out="${3:?OUT}" repeats="${4:-3}"
: "${MAIN_RT:?MAIN_RT}"
ids="$HOME/.local/share/llmp/m35-f17/ids/ids.i32"
store="$HOME/.local/share/llmp/artifacts"
new_rt="$repo/build/spark-native/src/runtime/llmp-runtime"
mkdir -p "$out"
arm() {  # ARM RT ROUND
  local o="$out/$1-$3.d"; rm -rf "$o"
  python3 -I - "$store/$artifact" << 'EOF2'
import os, sys
for d, _, files in os.walk(sys.argv[1]):
    for f in files:
        try:
            fd = os.open(os.path.join(d, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
        except OSError:
            pass
EOF2
  python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$2" --store "$store" --artifact "$artifact" \
    --out "$o" --slots 4 --context 40960 --chunk 0 --alias "$alias" -- \
    bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$exp/m35-qwen38-27b/bench.py" \
    speed --depths 8192 --ids "$ids" --model "$alias" --out "$o/bench.json"
  cp "$o/bench.json" "$out/$1-speed-$3.json"; rm -rf "$o"
}
for r in $(seq "$repeats"); do
  if (( r % 2 )); then arm new "$new_rt" "$r"; arm main "$MAIN_RT" "$r"
  else arm main "$MAIN_RT" "$r"; arm new "$new_rt" "$r"; fi
done
python3 "$here/../m35-q35c9/summary.py" "$out" || true
