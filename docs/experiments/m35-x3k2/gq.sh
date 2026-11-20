#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# X3K2's Gemma 4 31B EXL3 2.0 bpw quality gate (prereg.json "quality_gemma"): 1,023 text targets
# scored in Gemma 4's own model turn (RE-056; D2f-2's quality_turn_format: <bos>, GEMMA4_TURN, then
# the first 1,023 runtime-tokenizer IDs of the reference corpus; only rows at text_from and after
# count, turn_rows.py), by the BF16 truth (transformers, google/gemma-4-31B-it), ExLlamaV3 v1.6.6 on
# the EXL3 checkpoint, and native at 1-row steps (every target through the decode plans) for the
# candidate and main. (The first attempt, <bos> and raw text, left every engine at a mean NLL of 9-10
# nats, the low-likelihood regime D2f-2 recorded; its dumps were discarded unscored.) Dumps under
# $D/q (outside Git). Run on the Spark that holds the artifact, under spark-job --gpu-functional.
#
#   gq.sh prompts                      prompts-short.json, prompts-short-turn.json
#   gq.sh truth                        truth-turn.jsonl (transformers BF16)
#   gq.sh ref                          reference-turn.jsonl (ExLlamaV3)
#   gq.sh native ARM RUNTIME CHUNK     native-ARM-cCHUNK-turn.jsonl
#   gq.sh cut                          every *-turn.jsonl cut to its text rows (*-turn-text.jsonl)
#   gq.sh score ARM...                 truth_spread.py of native-ARM-cCHUNK-turn-text (first = candidate)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exp="$here/.."
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
D="$HOME/.local/share/llmp/x3k2/g31-2"; q="$D/q"; mkdir -p "$q"
store="$HOME/.local/share/llmp/artifacts"
archive=/mnt/llm/checkpoints/hf
bf16=google/gemma-4-31B-it@842da3794eaa0b77d5f08bae87a17459d91ff475
ck="$HOME/.local/share/llmp/models/turboderp/gemma-4-31b-it-exl3@37c1d76c"
[[ -f "$ck/llmp-archive.json" ]] || ck=$archive/turboderp/gemma-4-31b-it-exl3@37c1d76c7d1a43592f97078478948447e1f98cea
img() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]])" "$ref/images/images.json" "$1" "$2"; }
common=(--rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" -e HOME=/tmp
  -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g)
mode="${1:?mode}"; shift
case "$mode" in
  prompts)
    python3 -I -B -c "import json,struct,sys,pathlib;r=pathlib.Path(sys.argv[1]).read_bytes();i=list(struct.unpack(f'<{len(r)//4}i',r));pathlib.Path(sys.argv[2]).write_text(json.dumps({'short':i[:1023]}))" "$D/ids/ids.i32" "$q/ids-short.json"
    python3 -I -B "$ref/logits.py" prompts --ids-json "$q/ids-short.json" --out "$q/prompts-short.json" \
      --source "m3-reference-corpus.txt, the runtime's tokenizer of the Gemma 4 31B EXL3 checkpoint, no BOS, first 1,023 IDs"
    echo '{"format": "llmp-logit-prompts/1", "documents": []}' > "$q/prompts-short-docs.json"
    sudo -n docker run "${common[@]}" -v "$q:/out" -v "$exp/m35-d2f2-moe-experts:/exp:ro" \
      -v "$archive/$bf16:/ckpt:ro" "$(img hf image_id)" python3 -I -B /exp/turn_prompts.py --tokenizer /ckpt \
      --short /out/prompts-short.json --docs /out/prompts-short-docs.json --out /out/prompts-short-turn.json
    sha256sum "$q/prompts-short-turn.json" ;;
  truth)
    sudo -n docker run "${common[@]}" -v "$q:/out" -v "$ref:/llmp:ro" -v "$archive/$bf16:/ckpt:ro" "$(img hf image_id)" \
      python3 -I -B /llmp/logits_hf.py --model /ckpt --prompts /out/prompts-short-turn.json --dtype bfloat16 \
      --attn default --checkpoint "$bf16" --image "$(img hf tag)@$(img hf image_id)" --out /out/truth-turn.jsonl
    sha256sum "$q/truth-turn.jsonl" ;;
  ref)
    sudo -n docker run "${common[@]}" -v "$q:/out" -v "$ref:/llmp:ro" -v "$ck:/ckpt:ro" "$(img exl3 image_id)" \
      python3 -I -B /llmp/logits_exl3.py --model /ckpt --prompts /out/prompts-short-turn.json \
      --checkpoint "$(basename "$(dirname "$ck")")/$(basename "$ck")" \
      --image "llmp-exl3-reference:20261103@$(img exl3 image_id)" --out /out/reference-turn.jsonl
    sha256sum "$q/reference-turn.jsonl" ;;
  native)
    arm=$1 rt=$2 chunk=$3; a="$(cat "$D/artifact.id")"
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$rt" --store "$store" --artifact "$a" \
      --out "$q/native-$arm-c$chunk-turn-run" --slots 1 --context 4096 --chunk "$chunk" --alias g31-2 -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$q/prompts-short-turn.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$rt" | cut -c1-64)" \
      --checkpoint "$(basename "$(dirname "$ck")")/$(basename "$ck")" --out "$q/native-$arm-c$chunk-turn.jsonl"
    rm -rf "$q/native-$arm-c$chunk-turn-run"; sha256sum "$q/native-$arm-c$chunk-turn.jsonl" ;;
  cut)
    python3 -I -B "$exp/m35-d2f2-moe-experts/turn_rows.py" --prompts "$q/prompts-short-turn.json" "$q"/*-turn.jsonl ;;
  score)
    cand=$1; shift; v=()
    for x in "$@"; do v+=("$q/$x.jsonl"); done
    python3 -I -B "$here/truth_spread.py" "$q/$cand.jsonl" "$q/truth-turn-text.jsonl" "${v[@]}" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
