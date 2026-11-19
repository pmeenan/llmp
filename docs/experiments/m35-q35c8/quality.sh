#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Q35-C8's quality cells (prereg.json) on the Spark that keeps F17's dumps
# (~/.local/share/llmp/m35-f17/q): F17's native dump (gate.sh native) with the
# alias's recurrent_state_encoding ENC at prefill_chunk CHUNK, into
# $D/ENC-cCHUNK (F17's prompts, reference, truth and variance files linked in),
# then its distances to the truth (truth_verdict.py) and F17's reference bound.
#
#   quality.sh KEY ENC CHUNK TRUTH     e.g. q38-27b-exl3-4 f16 512 truth-Qwen3.8-27B-depth
#   quality.sh table                    the primary and secondary verdicts (prereg.json)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
f17="$here/../m35-f17-qwen35"
q17="${LLMP_F17_DATA:-$HOME/.local/share/llmp/m35-f17}/q"
D="$HOME/.local/share/llmp/q35c8/q"
if [[ "$1" == table ]]; then
  exec python3 -I -B "$here/summarize.py" quality "$D" "$f17"
fi
key="${1:?KEY}" enc="${2:?ENC}" chunk="${3:?CHUNK}" truth="${4:?TRUTH}"
out="$D/$enc-c$chunk"; mkdir -p "$out"
for f in prompts-depth.json "reference-$key-depth.jsonl" "variance-$key-depth.json" "$truth.jsonl"; do
  ln -sf "$q17/$f" "$out/$f"
done
F1_RECURRENT_ENCODING="$enc" bash "$f17/gate.sh" native "$key" "$out" depth "$chunk"
[[ "$chunk" == 512 ]] || ln -sf "native-$key-depth-c$chunk.jsonl" "$out/native-$key-depth.jsonl"
python3 -I -B "$f17/truth_verdict.py" --q "$out" --key "$key" --phase depth --truth "$out/$truth.jsonl" \
  --json "$out/verdict-$key.json" || true
bash "$f17/gate.sh" compare "$key" "$out" depth "native-$key-depth" "reference-$key-depth" \
  "$f17/bounds-$key-depth.json" > /dev/null || true
rm -rf "$out/native-$key-depth${chunk/#512/}-run" "$out/native-$key-depth-c$chunk-run"
