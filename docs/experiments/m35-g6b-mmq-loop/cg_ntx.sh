#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# G6b iteration (not registered; job g6b-cg2): expert shapes, upstream order vs one expert per
# column group (group = rows/128 = column tiles per expert at J 128), for each bench binary named
# in $B. Kept as run: its binaries bench-base (main) and bench-a5 (the loop pipeline) are iteration
# builds; bench-base has since been deleted.
set -uo pipefail
B=~/.local/share/llmp/m35-g6b/bin
for bin in "$@"; do
  echo "== $bin $(sha256sum $B/$bin | cut -c1-12)"
  for r in 512 1024 2048 4096 8192; do
    g=$((r/128))
    echo "== rows $r unset"; $B/$bin --rows $r --samples 9 | grep -v "^#" | grep -Ev "dense|qwen|^model"
    echo "== rows $r group $g"; LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP=$g $B/$bin --rows $r --samples 9 | grep -v "^#" | grep -Ev "dense|qwen|^model"
  done
done
