#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# NORMW-2's logits identity check, under `spark-job --gpu-functional --mem PEAK`: one native dump
# of the short prompts (1,024 IDs, chunk 512, F16 K/V default, 1 slot, top-20; NORMW-Q27's
# protocol) per arm, the OLD artifact in the shared store and the NEW one in the temporary
# store, on one runtime; the dumps are then compared as bytes.
#
#   ident.sh OUT ALIAS ARTIFACT OLD_STORE NEW_STORE RUNTIME [IDS_DIR]
#
# IDS_DIR (default OUT/ids) holds ids.i32 and ids-short.json; when absent, mkids.py makes them
# with the OLD arm's server (the family's own tokenizer).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
f1="$here/../m35-qwen38-27b"
out="${1:?OUT}" alias="${2:?ALIAS}" art="${3:?ARTIFACT}" old="${4:?OLD_STORE}" new="${5:?NEW_STORE}" rt="${6:?RUNTIME}"
ids="${7:-$out/ids}"
corpus="${CORPUS:-$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt}"
mkdir -p "$out"
if [[ ! -f $ids/ids-short.json ]]; then
  python3 "$f1/native.py" serve --runtime "$rt" --store "$old" --artifact "$art" --out "$out/ids-run" \
    --slots 1 --context 10240 --chunk 512 --alias "$alias" -- \
    python3 -I -B "$here/mkids.py" --corpus "$corpus" --out "$ids"
fi
[[ -f $ids/prompts-short.json ]] || python3 -I -B "$repo/tools/reference/logits.py" prompts \
  --ids-json "$ids/ids-short.json" --out "$ids/prompts-short.json" \
  --source "m3-reference-corpus.txt head via the runtime's own tokenizer, no BOS, first 1,024 IDs"
for arm in old new; do
  store=$old; [[ $arm == new ]] && store=$new
  python3 "$f1/native.py" serve --runtime "$rt" --store "$store" --artifact "$art" --out "$out/$arm-run" \
    --slots 1 --context 10240 --chunk 512 --alias "$alias" -- \
    bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
    "$repo/tools/reference/logits.py" --prompts "$ids/prompts-short.json" --top-k 20 --engine llmpalooza \
    --engine-pin "llmp-runtime $(sha256sum "$rt" | cut -c1-64)" --checkpoint "$alias" --out "$out/$arm.jsonl"
  rm -rf "$out/$arm-run"
done
sha256sum "$out/old.jsonl" "$out/new.jsonl"
if cmp -s "$out/old.jsonl" "$out/new.jsonl"; then echo "IDENTICAL $alias $(wc -c < "$out/old.jsonl") bytes"; else echo "DIFFERENT $alias"; exit 3; fi
