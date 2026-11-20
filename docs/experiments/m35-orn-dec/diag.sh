#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# ORN-DEC diagnostic cells (README.md) under `spark-job --gpu`: one artifact, one runtime, the
# F1 harness (../m35-qwen38-27b/job.sh, bench.py) with 1,024-ID prompts and 128 tokens.
#   RT=runtime ART=artifact-id [STORE=dir] diag.sh OUT CASE...
# A CASE is NAME:SLOTS:CONTEXT:CELLS[:nosolo], e.g. s12:12:4096:1,2,4 or s1:1:4096:1:nosolo.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
f1="$here/../m35-qwen38-27b"
out="${1:?OUT}"; shift
export F1_RUNTIME="${RT:?RT}" LLMP_QG_ALIAS="${ALIAS:-ornith}" LLMP_QG_PREFIX=llmp-orndec F1_CHUNK=0
export LLMP_QG_STORE="${STORE:-$HOME/.local/share/llmp/artifacts}"
ids="${IDS:-$HOME/.local/share/llmp/m35-f17/ids/ids.i32}"
mkdir -p "$out"
for c in "$@"; do
  IFS=: read -r name slots ctx cells extra <<< "$c"
  python3 -I - "$LLMP_QG_STORE/$ART" << 'EOF2'
import os, sys
for d, _, files in os.walk(sys.argv[1]):
    for f in files:
        try:
            fd = os.open(os.path.join(d, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
        except OSError:
            pass
EOF2
  o="$out/$name.d"; rm -rf "$o"
  args=(batch --cells "$cells" --ids "$ids")
  [[ "${extra:-}" == nosolo ]] && args+=(--no-solo)
  "$f1/job.sh" native "$o" "$ART" "$slots" "$ctx" -- "${args[@]}" > "$out/$name.log" 2>&1 || echo "case $name failed" >&2
  cp "$o/bench.json" "$out/$name.json" 2> /dev/null || true
  grep -h '"cell"' "$out/$name.log" | sed "s/^/$name /" || true
done
