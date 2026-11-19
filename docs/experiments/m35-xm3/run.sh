#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# XM3's idle-gap census (README.md) on a Spark, under `spark-job --gpu`: for each
# KEY=ARTIFACT, one llmp-runtime ($RT) serves under nsys (CUDA API and graph-node
# tracing) while client.py runs its rounds; census.py reads the trace. With
# PLAIN=1 a second, untraced server runs the same rounds (client timing only).
# Raw traces are deleted; $OUT/<key>.census.json, <key>.client.json and
# <key>.plain.json stay (KEEP=1 keeps the trace's sqlite export too).
#
#   RT=.../llmp-runtime OUT=DIR run.sh KEY=ARTIFACT[@MODEL_TOML]...
# CLIENT_ARGS: client.py's options (e.g. --cells '' for prefill only).
# (MODEL_TOML: extra keys for the model's table, e.g. history_rows = 0)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exp="$here/.."
: "${RT:?RT}" "${OUT:?OUT}"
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
  w="$OUT/$key.d"; rm -rf "$w"; mkdir -p "$w"
  drop "$artifact"
  NSYS_REAL="$RT" NSYS_OUT="$w/trace" python3 "$exp/m35-qwen38-27b/native.py" serve \
    --runtime "$exp/m35-q35c4/nsys_wrap.sh" --store "$store" --artifact "$artifact" \
    --out "$w/run" --slots 4 --context 8192 --alias "$key" -- \
    bash -c 'LLMP_MODEL="$0" exec python3 "$1" --out "$2" "${@:3}"' "$key" "$here/client.py" "$OUT/$key.client.json" ${CLIENT_ARGS:-} \
    || { echo "$key: traced run failed"; tail -5 "$w/run"/*.log 2>/dev/null || true; rm -rf "$w"; continue; }
  for _ in $(seq 60); do [[ -f "$w/trace.nsys-rep" ]] && break; sleep 2; done
  nsys export --type sqlite --force-overwrite true --output "$w/trace.sqlite" "$w/trace.nsys-rep" > /dev/null
  python3 "$here/census.py" "$w/trace.sqlite" "$OUT/$key.client.json" --json "$OUT/$key.census.json" \
    || { echo "$key: census failed; trace kept in $w"; continue; }
  [[ "${KEEP:-0}" == 1 ]] && { echo "$key: trace kept in $w"; continue; }
  if [[ "${PLAIN:-0}" == 1 ]]; then
    drop "$artifact"
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$RT" --store "$store" --artifact "$artifact" \
      --out "$w/plain" --slots 4 --context 8192 --alias "$key" -- \
      bash -c 'LLMP_MODEL="$0" exec python3 "$1" --out "$2" "${@:3}"' "$key" "$here/client.py" "$OUT/$key.plain.json" \
      || echo "$key: plain run failed"
  fi
  rm -rf "$w"
done
