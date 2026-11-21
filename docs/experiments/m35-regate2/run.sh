#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# REGATE-2's quality gate (prereg.json): Qwen3.8-27B EXL3 4.0 / 3.0 on 20 documents, G4-31's large rule.
# Run on a Spark under spark-job. Data (outside Git): $Q (default ~/.local/share/llmp/regate2/q).
# KEY is q38-27b-exl3-4 or q38-27b-exl3-3 (m35-f10a/keys.sh); RT is the main refbuild's llmp-runtime.
#
#   run.sh prompts                  prompts-large.json (20 documents)
#   run.sh truth sdpa|eager         transformers BF16 truth -> truth-sdpa.jsonl / truth-eager.jsonl
#   run.sh exl3 KEY CHUNK           ExLlamaV3 v1.6.6 (CHUNK 0: one uncached forward) -> exl3-KEY-cCHUNK.jsonl
#   run.sh bounds KEY               bounds-KEY-truthspread.json (--truth-additive; refuses to overwrite)
#   run.sh native KEY CHUNK         llmp-runtime at CHUNK-row prefill -> native-KEY-cCHUNK.jsonl
#   run.sh compare KEY CHUNK        native against the sdpa truth under the bounds (governing), then vs ExLlamaV3 c0
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
f10a="$here/../m35-f10a"
Q="${REGATE2_Q:-$HOME/.local/share/llmp/regate2/q}"
ids="$HOME/.local/share/llmp/m35-f17/ids/ids.i32"
store="$HOME/.local/share/llmp/artifacts"
archive=/mnt/llm/checkpoints/hf
image() { python3 -c "import json,sys;d=json.load(open(sys.argv[1]))[sys.argv[2]];print(d[sys.argv[3]])" "$ref/images/images.json" "$1" "$2"; }
docker_common=(--rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" -e HOME=/tmp
  -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g)
mode="${1:?mode}"; shift
case "$mode" in
  prompts)
    mkdir -p "$Q"
    python3 -I -B - "$ids" "$Q/ids-large.json" << 'EOF2'
import array, json, sys
a = array.array("i"); a.frombytes(open(sys.argv[1], "rb").read())
docs = [{"id": f"corpus-{o}", "ids": [248044] + list(a[o:o + 1023])} for o in range(10240, 10240 + 20 * 1024, 1024)]
assert len(docs) == 20 and all(len(d["ids"]) == 1024 for d in docs), len(a)
json.dump(docs, open(sys.argv[2], "w"))
EOF2
    python3 -I -B "$ref/logits.py" prompts --ids-json "$Q/ids-large.json" --out "$Q/prompts-large.json" \
      --source "m3-reference-corpus.txt, F17 Q-gate IDs (f9b22d93...), bos_token_id 248044 then 1,023 IDs at twenty offsets from 10,240 (REGATE-2 prereg.json)"
    sha256sum "$Q/prompts-large.json" ;;
  truth)
    attn="${1:?sdpa|eager}"; [[ $attn == sdpa ]] && attn=default
    truth=Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0
    name=truth-${1}.jsonl
    sudo -n docker run "${docker_common[@]}" -v "$Q:/out" -v "$ref:/llmp:ro" -v "$archive/$truth:/ckpt:ro" \
      "$(image hf image_id)" python3 -I -B /llmp/logits_hf.py --model /ckpt --prompts /out/prompts-large.json \
      --dtype bfloat16 --attn "$attn" --checkpoint "$truth" --image "$(image hf tag)@$(image hf image_id)" --out "/out/$name"
    sha256sum "$Q/$name" ;;
  exl3)
    key="${1:?KEY}" chunk="${2:?CHUNK}"; source "$f10a/keys.sh" "$key"
    sudo -n docker run "${docker_common[@]}" -v "$Q:/out" -v "$ref:/llmp:ro" -v "$(ckpt_dir):/ckpt:ro" \
      "$(image exl3 image_id)" python3 -I -B /llmp/logits_exl3.py --model /ckpt --prompts /out/prompts-large.json \
      --checkpoint "$ckpt" --image "$(image exl3 tag)@$(image exl3 image_id)" --chunk "$chunk" \
      --out "/out/exl3-$key-c$chunk.jsonl"
    sha256sum "$Q/exl3-$key-c$chunk.jsonl" ;;
  bounds)
    key="${1:?KEY}"
    python3 -I -B "$here/../m35-g4-31/truth_spread_bounds.py" --logits "$ref" --truth "$Q/truth-sdpa.jsonl" \
      --eager "$Q/truth-eager.jsonl" --out "$here/bounds-$key-truthspread.json" --label large --truth-additive \
      "$Q/exl3-$key"-c{0,512,64}.jsonl
    cat "$here/bounds-$key-truthspread.json" ;;
  native)
    key="${1:?KEY}" chunk="${2:?CHUNK}"; source "$f10a/keys.sh" "$key"
    rt="${RT:?RT: the main refbuild llmp-runtime}"
    rm -rf "$Q/native-$key-c$chunk-run" "$Q/native-$key-c$chunk.jsonl"
    python3 "$here/../m35-qwen38-27b/native.py" serve --runtime "$rt" --store "$store" --artifact "$artifact" \
      --out "$Q/native-$key-c$chunk-run" --slots 1 --context 2048 --chunk "$chunk" --alias "$key" -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$Q/prompts-large.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$rt" | cut -c1-64)" --checkpoint "$ckpt" \
      --out "$Q/native-$key-c$chunk.jsonl"
    sha256sum "$Q/native-$key-c$chunk.jsonl" ;;
  compare)
    key="${1:?KEY}" chunk="${2:?CHUNK}"
    sha256sum "$here/bounds-$key-truthspread.json"
    python3 -I -B "$ref/logits.py" compare --candidate "$Q/native-$key-c$chunk.jsonl" --reference "$Q/truth-sdpa.jsonl" \
      --bounds "$here/bounds-$key-truthspread.json" --report "$Q/compare-$key-c$chunk-truth.json" || true
    python3 -I -B "$ref/logits.py" compare --candidate "$Q/native-$key-c$chunk.jsonl" --reference "$Q/exl3-$key-c0.jsonl" \
      --bounds "$here/bounds-$key-truthspread.json" --report "$Q/compare-$key-c$chunk-exl3.json" > /dev/null || true ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
