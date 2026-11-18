#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# MLA-MHA's plan census (README.md section 4): one chat turn of WORDS corpus words (the
# prefill) plus 8 decoded tokens with --debug-plans under RUNTIME at CONTEXT, the prompt form
# ARM (LLMP_DIAGNOSTIC_MLA_PREFILL); every plan's kernel list goes to OUT/plans.txt and the
# kernel census to OUT/census.txt, so two arms' decode plans can be diffed.
#
#   plans.sh RUNTIME ARTIFACT CONTEXT ARM WORDS OUT
set -euo pipefail
rt="${1:?RUNTIME}" artifact="${2:?ARTIFACT}" context="${3:?CONTEXT}" arm="${4:?ARM}"
words="${5:?WORDS}" out="${6:?OUT}"
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
rm -rf "$out"; mkdir -p "$out"
cat > "$out/node.toml" << TOML
schema_version = 2
[storage]
data_dir = "$out/data"
installed = "$HOME/.local/share/llmp/artifacts"
[models.mla]
artifact = "$artifact"
context = $context
max_slots = 1
TOML
tr -s '[:space:]' ' ' < "$corpus" | cut -d' ' -f1-"$words" > "$out/prompt.txt"
LLMP_DIAGNOSTIC_MLA_PREFILL="$arm" "$rt" --config "$out/node.toml" --anchor "$out/enrollment" \
  chat --debug-plans --plain --max-tokens 8 --turn mla "$(cat "$out/prompt.txt")" \
  > "$out/chat.out" 2> "$out/chat.log"
rm -rf "$out/data"
grep -E "plan|phase|rows|flash_attn" "$out/chat.log" > "$out/plans.txt" || true
{ grep -o -E "(exl3|llmp|ggml|fused|cublas|cutlass)\.[a-z0-9_.]+" "$out/chat.log" || true; } |
  sort | uniq -c | sort -rn > "$out/census.txt"
cat "$out/census.txt"
