#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# The Q-gate's swap (README.md): `llmp-runtime swap-table` over Ornith-1.5-35B
# and M3's Gemma 3 4B QAT, A->B->A both ways, first use and prepared, with
# 8K and 0 tokens of A's context; A's restored state must hash as it left
# and its 16-token continuation equal, token and logit, the unswapped one.
#
#   swap.sh OUT ORNITH_ARTIFACT GEMMA3_ARTIFACT
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
data="$HOME/.local/share/llmp/m35-f2"
out="${1:?OUT}" ornith="${2:?ORNITH}" gemma="${3:?GEMMA3}"
context="$HOME/.local/share/llmp/m36-baselines/inputs/gemma-context.txt"
[[ ! -e "$out" ]] || { echo "$out exists" >&2; exit 2; }
mkdir -p "$out"
cat > "$out/node.toml" << EOF
schema_version = 2
[storage]
data_dir = "$out/data"
installed = "$data/store"
[models.ornith]
artifact = "$ornith"
context = 16384
[models.gemma3]
artifact = "$gemma"
context = 16384
EOF
runtime="$repo/build/spark-native/src/runtime/llmp-runtime"
sha256sum "$runtime" "$context" > "$out/inputs.sha256"
status=0
"$runtime" --config "$out/node.toml" --anchor "$out/enrollment" swap-table \
  --pairs ornith:gemma3,gemma3:ornith --context-text "$context" --context-tokens 8192 \
  --continue 16 --report "$out/report.json" > "$out/table.out" 2> "$out/table.log" || status=$?
rm -rf "$out/data"
exit $status
