#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# One prefill's plan, as the runtime reports it (`--debug-plans`): a ~6K-token turn on one
# artifact (README.md section 9, the prefill gap). The log lists the recipes the plan selects.
#
#   plans.sh OUT ARTIFACT
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
out="${1:?OUT}" artifact="${2:?ARTIFACT}"
data="$HOME/.local/share/llmp/m35-f2"
mkdir -p "$out"
cat > "$out/node.toml" << TOML
schema_version = 2
[storage]
data_dir = "$out/data"
installed = "$data/store"
[models.ornith]
artifact = "$artifact"
context = 16384
prefill_chunk = 4096
max_slots = 1
TOML
head -c 24000 "$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt" > "$out/prompt.txt"
sha256sum "$repo/build/spark-native/src/runtime/llmp-runtime" "$out/prompt.txt"
"$repo/build/spark-native/src/runtime/llmp-runtime" --config "$out/node.toml" --anchor "$out/enrollment" \
  chat --debug-plans --plain --max-tokens 1 --turn ornith "$(cat "$out/prompt.txt")" \
  > "$out/chat.out" 2> "$out/chat.log" || true
rm -rf "$out/data"
grep -i -E "recipe|plan|fp8|nvfp4|expert|fallback|primitive" "$out/chat.log" | cut -c1-400 | head -120
