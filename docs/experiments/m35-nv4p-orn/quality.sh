#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# NV4P-ORN's quality gate (README.md): F2q's NVFP4-against-BF16-truth gate
# (../m35-ornith-35b/gate2.sh hf|qcompare, bounds-short-nvfp4-quality.json) and F2's vLLM
# agreement (gate2.sh vllm, bounds-short-nvfp4-v3.json), with the data directory, runtime and
# store named so the old and the new import score on one build. F2's dumps and ids were deleted
# in the 2026-11 cleanups: ids, truth and the vLLM dumps are regenerated here before any native run.
#
#   quality.sh ids                                    HF tokenizer ids of the corpus -> $DATA/ids/ids.i32 (40,000) and qg/prompts-short.json
#   quality.sh native NAME RUNTIME STORE ARTIFACT     -> $DATA/qg/native-short-NAME.jsonl (chunk 512, F16 K/V, 1 slot)
#   quality.sh truth                                  gate2.sh hf (transformers BF16) into $DATA/qg
#   quality.sh vllm TAG BATCHED                       gate2.sh vllm (--kv-cache-dtype bfloat16) -> reference-short-nvfp4TAG.jsonl
#   quality.sh compare NAME                           NAME against the BF16 truth (F2q bounds), then against each vLLM dump present (v3 bounds)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
source "$here/env.sh"
f2="$here/../m35-ornith-35b"
ref="$repo/tools/reference"
data="$LLMP_QG_DATA" out="$LLMP_QG_DATA/qg"
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
nvfp4=/mnt/llm/checkpoints/hf/ornith-ai/Ornith-1.5-35B-A3B-NVFP4@94e431d9cc47fa1986a7a1a4e9a80f7f118b03aa
mkdir -p "$out" "$data/ids"
case "${1:?mode}" in
  ids)
    hf_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['hf']['image_id'])" "$ref/images/images.json")
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=2g --user "$(id -u):$(id -g)" -e HOME=/tmp \
      --network none -v "$data/ids:/out" -v "$corpus:/corpus.txt:ro" -v "$nvfp4:/ckpt:ro" "$hf_image" python3 -I -B -c '
import struct, transformers
tok = transformers.AutoTokenizer.from_pretrained("/ckpt")
ids = tok(open("/corpus.txt", encoding="utf-8").read(), add_special_tokens=False)["input_ids"][:40000]
assert len(ids) == 40000, len(ids)
open("/out/ids.i32", "wb").write(struct.pack(f"<{len(ids)}i", *ids))
print("ids", len(ids), "first", ids[:8], "vocab", len(tok))'
    python3 -I -B - "$data/ids/ids.i32" "$out" << 'EOF2'
import json, struct, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
pathlib.Path(sys.argv[2], "ids-short.json").write_text(json.dumps({"short": ids[:1024]}))
EOF2
    python3 -I -B "$ref/logits.py" prompts --ids-json "$out/ids-short.json" --out "$out/prompts-short.json" \
      --source "m3-reference-corpus.txt (55381941...), the NVFP4 checkpoint's HF tokenizer (transformers), no BOS, first IDs"
    sha256sum "$data/ids/ids.i32" "$out/prompts-short.json" ;;
  native)
    name="${2:?NAME}" rt="${3:?RUNTIME}" store="${4:?STORE}" artifact="${5:?ARTIFACT}"
    python3 "$here/../m35-qwen38-27b/native.py" serve --runtime "$rt" --store "$store" \
      --artifact "$artifact" --out "$out/native-short-$name-run" --slots 1 --context 10240 --chunk 512 \
      --alias "$LLMP_QG_ALIAS" -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$out/prompts-short.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$rt" | cut -c1-64)" \
      --checkpoint "$name" --out "$out/native-short-$name.jsonl"
    sha256sum "$out/native-short-$name.jsonl" ;;
  truth) "$f2/gate2.sh" hf "$out" ;;
  vllm) F2_VLLM_TAG="${2:?TAG}" F2_VLLM_BATCHED="${3:?BATCHED}" "$f2/gate2.sh" vllm "$out" ;;
  compare)
    name="${2:?NAME}"; status=0
    sha256sum "$f2/bounds-short-nvfp4-quality.json" "$f2/bounds-short-nvfp4-v3.json"
    show() { python3 -I -B -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],sys.argv[3],'pass' if d['pass'] else 'FAIL','targets',r['targets'],'ppl%',round(r['ppl_delta_pct'],4),'mean',round(r['mean_abs_nll_diff'],5),'hard',r['hard_mismatches'],'near',r['near_tie_mismatches'])" "$1" "$2" "$3"; }
    python3 -I -B "$ref/logits.py" compare --candidate "$out/native-short-$name.jsonl" \
      --reference "$out/reference-short-bf16.jsonl" --bounds "$f2/bounds-short-nvfp4-quality.json" \
      --report "$out/compare-short-$name-vs-bf16.json" --json > /dev/null || status=$?
    show "$out/compare-short-$name-vs-bf16.json" "$name" bf16-truth
    for g in b256 b512 b1024; do
      [[ -f "$out/reference-short-nvfp4-$g.jsonl" ]] || continue
      python3 -I -B "$ref/logits.py" compare --candidate "$out/native-short-$name.jsonl" \
        --reference "$out/reference-short-nvfp4-$g.jsonl" --bounds "$f2/bounds-short-nvfp4-v3.json" \
        --report "$out/compare-short-$name-vs-vllm-$g.json" --json > /dev/null || true
      show "$out/compare-short-$name-vs-vllm-$g.json" "$name" "vllm-$g"
    done
    exit $status ;;
esac
