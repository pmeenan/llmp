#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# One prefill's plan, as the runtime reports it (`--debug-plans`): a ~6K-token turn on
# GLM-4.7-Flash. The log lists the recipes the plan selects.
#
#   plans.sh OUT [CONTEXT [CHUNK [CHARS]]]     (PLANS_EXTRA: more model keys, `\n` for newlines,
#                                              e.g. 'kv_cache_encoding = "q8_0"')
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/env.sh"
repo="$(cd "$here/../../.." && pwd)"
out="${1:?OUT}" context="${2:-16384}" chunk="${3:-4096}" chars="${4:-24000}"
mkdir -p "$out"
cat > "$out/node.toml" << TOML
schema_version = 2
[storage]
data_dir = "$out/data"
installed = "$LLMP_QG_DATA/store"
[models.$LLMP_QG_ALIAS]
artifact = "$LLMP_QG_ARTIFACT"
context = $context
prefill_chunk = $chunk
max_slots = 1
$(printf '%b' "${PLANS_EXTRA:-}")
TOML
head -c "$chars" "$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt" > "$out/prompt.txt"
sha256sum "$repo/build/spark-native/src/runtime/llmp-runtime" "$out/prompt.txt"
"$repo/build/spark-native/src/runtime/llmp-runtime" --config "$out/node.toml" --anchor "$out/enrollment" \
  chat --debug-plans --plain --max-tokens 4 --turn "$LLMP_QG_ALIAS" "$(cat "$out/prompt.txt")" \
  > "$out/chat.out" 2> "$out/chat.log" || true
rm -rf "$out/data"
grep -i -E "recipe|plan|expert|fallback|primitive|attention|flash|refus|ready|serving|error" "$out/chat.log" | cut -c1-400 | head -150
tail -5 "$out/chat.log" | cut -c1-400
