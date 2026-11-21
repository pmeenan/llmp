#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# NORMW-2's same-day A/B under `spark-job --gpu`: ROUNDS rounds, arms old (shared store) and new
# (temporary store) alternated, the order flipping each round, one runtime; every arm drops its
# artifact files from the page cache first. Per arm: 8K prefill (bench.py speed --depths 8192)
# and C1/C2/C4 (bench.py batch, 1,024-ID prompts, 128 tokens), the slots/context of F11's gate
# (4 slots, 16,384), plan chunk by the model's own policy. Same shape as m35-nv4p/gate.sh.
#
# MODES="batch" runs one mode; FLIP=1 starts with the old arm (a rerun, prereg decision tree).
#   speed.sh OUT ALIAS ARTIFACT OLD_STORE NEW_STORE RUNTIME IDS_I32 [ROUNDS]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
f1="$here/../m35-qwen38-27b"
out="${1:?OUT}" alias="${2:?ALIAS}" art="${3:?ARTIFACT}" old="${4:?OLD_STORE}" new="${5:?NEW_STORE}" rt="${6:?RUNTIME}" ids="${7:?IDS}" rounds="${8:-3}"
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
arm() {  # ARM ROUND
  local a=$1 r=$2 store=$old; [[ $a == new ]] && store=$new
  for mode in ${MODES:-speed batch}; do
    local o="$out/$a-$mode-$r.d" args="speed --depths 8192"; [[ $mode == batch ]] && args="batch --cells 1,2,4"
    rm -rf "$o"; drop "$store/$art"
    grep -E '^(MemFree|Cached):' /proc/meminfo > "$out/$a-$mode-$r.meminfo.txt"
    python3 "$f1/native.py" serve --runtime "$rt" --store "$store" --artifact "$art" --out "$o" \
      --slots 4 --context 16384 --chunk 0 --alias "$alias" -- \
      bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$f1/bench.py" $args \
      --ids "$ids" --model "$alias" --out "$o/bench.json"
    cp "$o/bench.json" "$out/$a-$mode-$r.json"; rm -rf "$o"
  done
}
for r in $(seq "$rounds"); do
  if (( (r + ${FLIP:-0}) % 2 )); then arm new "$r"; arm old "$r"; else arm old "$r"; arm new "$r"; fi
done
python3 "$here/../m35-fp8p/summary.py" "$out"
