#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# G6b: column-group sweep on expert shapes (iteration, not registered; job g6b-cg1): a bench
# binary in $B under LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP. Kept as run: bench-base was main's
# llmp_fp4_activation_bench at the time and has since been deleted, so rerunning it needs BIN.
set -uo pipefail
B=~/.local/share/llmp/m35-g6b/bin
bin="${BIN:-bench-base}"; rows="${ROWS:-512,4096}"
echo "== $bin $(sha256sum $B/$bin | cut -c1-12)"
for g in "$@"; do
  echo "== group $g"
  if [ "$g" = unset ]; then $B/$bin --rows $rows --samples 9 | grep -v "^#" | grep -v dense | grep -v qwen
  else LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP=$g $B/$bin --rows $rows --samples 9 | grep -v "^#" | grep -v dense | grep -v qwen; fi
done
