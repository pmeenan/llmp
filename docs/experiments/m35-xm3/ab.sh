#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# XM3's end-to-end A/B (README.md, "Decode lookahead") on a Spark, under
# `spark-job --gpu`: for each KEY=ARTIFACT[@MODEL_TOML], REPS alternated pairs of
# runs (arm order flipping each pair), each a fresh llmp-runtime with 4 slots and
# an 8,192-token context after the artifact's pages are dropped from the page
# cache, serving stagger.py's rounds. $OUT/<key>.<arm>.<rep>.json stay.
#
#   A=.../llmp-runtime B=.../llmp-runtime OUT=DIR [REPS=3] ab.sh KEY=ARTIFACT...
# CLIENT: the client (default stagger.py; client.py for the census rounds);
# CLIENT_ARGS: its options.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exp="$here/.."
: "${A:?A}" "${B:?B}" "${OUT:?OUT}"
reps="${REPS:-3}"
store="${STORE:-$HOME/.local/share/llmp/artifacts}"
mkdir -p "$OUT"
drop() {
  python3 -I - "$store/$1" << 'PY'
import os, sys
for d, _, files in os.walk(sys.argv[1]):
    for f in files:
        try:
            fd = os.open(os.path.join(d, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
        except OSError:
            pass
PY
}
for kv in "$@"; do
  key="${kv%%=*}" artifact="${kv#*=}" extra=""
  if [[ "$artifact" == *@* ]]; then extra="${artifact#*@}"; artifact="${artifact%%@*}"; fi
  export F1_EXTRA_TOML="$extra"
  for rep in $(seq "$reps"); do
    order="A B"; (( rep % 2 == 0 )) && order="B A"
    for arm in $order; do
      rt="$A"; [[ "$arm" == B ]] && rt="$B"
      w="$OUT/$key.$arm.$rep.d"; rm -rf "$w"; mkdir -p "$w"
      drop "$artifact"
      grep -E '^(MemFree|Cached):' /proc/meminfo | tr -s ' ' | tr '\n' ' '; echo "($key $arm $rep)"
      python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$rt" --store "$store" --artifact "$artifact" \
        --out "$w/run" --slots 4 --context 8192 --alias "$key" -- \
        bash -c 'LLMP_MODEL="$0" exec python3 "$1" --out "$2" "${@:3}"' "$key" "$here/${CLIENT:-stagger.py}" \
        "$OUT/$key.$arm.$rep.json" ${CLIENT_ARGS:-} \
        || { echo "$key $arm $rep: run failed"; tail -5 "$w/run"/*.log 2>/dev/null || true; }
      grep -hE 'lookahead|graphs' "$w/run"/*.log 2>/dev/null | tail -2 > "$OUT/$key.$arm.$rep.stats" || true
      rm -rf "$w"
    done
  done
done
