#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# D3a-h's decode-path quality measure (README.md, "D3a-h"; prereg-d3ah-quality.json):
# teacher-forced full-vocabulary NLL of the same token IDs from llama.cpp (the
# independent truth, tools/reference/logits.py's llamacpp driver in the pinned v0.6.0
# reference image) and from llmp-runtime with every position scored in one-row (or
# four-row) prefill chunks, so each scored row runs the decode-row products the
# block32 signed-16 grant changes. On a Spark under `spark-job --gpu`.
#
#   d3ah-qgate.sh ids       FAMILY OUT          four 1,024-target documents, tokenized by the
#                                               reference image's llama-tokenize (the GGUF's
#                                               own tokenizer, its default BOS)
#   d3ah-qgate.sh reference FAMILY OUT TAG [DUMPER_ARGS...]
#                                               llamacpp_logits; default one-row batches
#                                               (--n-batch 1 --n-ubatch 1), flash attention on
#   d3ah-qgate.sh native    FAMILY OUT TAG CHUNK RUNTIME [NAME=VALUE...]
#                                               llmp-runtime (F16 K/V, one slot), CHUNK-row
#                                               prefill chunks; NAME=VALUE are diagnostic
#                                               switches (LLMP_DIAGNOSTIC_*), e.g. the I16
#                                               candidate policy
#   d3ah-qgate.sh compare   FAMILY OUT CAND REF [BOUNDS]
#                                               logits.py compare (with BOUNDS, against them)
#
# FAMILY is dsv4 (DeepSeek V4 Flash 0731 UD-Q2_K_XL, the served artifact), dsv4iq2 (the
# served community IQ2_XXS target, antirez's AProjQ8 GGUF, whose attn_q_a is Q8_0) or qwen38q3
# (Qwen3.8 Flash Next UD-Q3_K_XL, whose attention.qsa q/k/v/output are Q8_0; its import
# lives in a slice store named by D3AH_QWEN_STORE and D3AH_QWEN_ARTIFACT).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
share="$HOME/.local/share/llmp"
corpus="$share/corpus/m3-reference-corpus.txt"
mode="${1:?mode}" family="${2:?family}" out="${3:?OUT}"
shift 3
case "$family" in
  dsv4)
    models="$share/models/unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93/UD-Q2_K_XL"
    model_file="DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00001-of-00003.gguf"
    ckpt="unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93fb787c21338159b0af3318bb3f4d9768/UD-Q2_K_XL"
    store="$share/artifacts"
    artifact="$(python3 -c "import sys; sys.path.insert(0, sys.argv[1]); import speed_gate; print(speed_gate.DSV4_V1)" "$repo/tools")"
    alias=deepseek extra="" ;;
  dsv4iq2)
    models="$share/models/antirez/deepseek-v4-gguf@f71f23d5"
    model_file="DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf"
    ckpt="antirez/deepseek-v4-gguf@f71f23d552d664e523b422157b2befbf74040380/$model_file"
    store="$share/artifacts"
    artifact="$(python3 -c "import json, sys; d = json.load(open(sys.argv[1])); print(d['artifacts']['cd39d504dc2dbfe911a4a521fa8efc8053dc3e80e99738a9b25fa6b70c97a1ac'])" "$repo/tests/unit/data/v1_frozen/v1-ids.json")"
    alias=deepseek extra="" ;;
  qwen38q3)
    models="$share/models/unsloth/Qwen3.8-Flash-Next-GGUF@38bb39ee/UD-Q3_K_XL"
    model_file="Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00003.gguf"
    ckpt="unsloth/Qwen3.8-Flash-Next-GGUF@38bb39ee97821de2c9009abb7e93950eec396e66/UD-Q3_K_XL"
    store="${D3AH_QWEN_STORE:-$share/d3ah-store}"
    artifact="${D3AH_QWEN_ARTIFACT:-}"
    tok="$share/models/Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6"
    alias=qwen38q3
    extra="tokenizer = \"$tok/tokenizer.json\"\\nchat_template = \"$tok/chat_template.jinja\"\\n" ;;
  *) echo "unknown family $family" >&2; exit 2 ;;
esac
image_id=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['image_id'])" "$ref/images/images.json")
image_tag=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['tag'])" "$ref/images/images.json")
pin=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['source_pin'])" "$ref/images/images.json")
mkdir -p "$out"
docker_common=(run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)"
               -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none)
case "$mode" in
  ids)
    # Four passages of the corpus at fixed offsets (speed_gate.passage's spacing), each
    # cut to its first 1,025 IDs: 4,096 scored targets.
    python3 -I -B - "$corpus" "$out" << 'EOF'
import pathlib, sys
corpus = pathlib.Path(sys.argv[1]).read_text()
out = pathlib.Path(sys.argv[2])
for d, index in enumerate((100003, 200003, 300007, 400009)):
    span = len(corpus) - 8000 - 1
    start = (index * 7919 * 211) % span
    newline = corpus.find("\n", start)
    start = newline + 1 if 0 <= newline < span else start
    (out / f"text{d}.txt").write_text(corpus[start:start + 8000])
EOF
    for d in 0 1 2 3; do
      docker "${docker_common[@]}" -v "$out:/out" -v "$models:/ckpt:ro" --entrypoint /app/llama-tokenize \
        "$image_id" -m "/ckpt/$model_file" -f "/out/text$d.txt" --ids --log-disable > "$out/ids$d.txt"
    done
    python3 -I -B - "$out" << 'EOF'
import ast, json, pathlib, sys
out = pathlib.Path(sys.argv[1])
docs = {}
for d in range(4):
    ids = ast.literal_eval((out / f"ids{d}.txt").read_text().strip().splitlines()[-1])
    if len(ids) < 1025:
        raise SystemExit(f"passage {d}: {len(ids)} IDs, fewer than 1,025")
    docs[f"passage{d}"] = ids[:1025]
(out / "ids.json").write_text(json.dumps(docs))
EOF
    python3 -I -B "$ref/logits.py" prompts --ids-json "$out/ids.json" --out "$out/prompts.json" \
      --source "m3-reference-corpus.txt (55381941...), four 8,000-character passages at speed_gate offsets 100003/200003/300007/400009, the GGUF's tokenizer via llama.cpp v0.6.0 llama-tokenize (its default BOS), first 1,025 IDs each"
    sha256sum "$out/prompts.json" ;;
  reference)
    tag="${1:?TAG}"; shift
    dumper=(--n-batch 1 --n-ubatch 1 --flash-attn on)
    if [[ $# -gt 0 ]]; then dumper=("$@"); fi
    ref_env=()
    for setting in ${D3AH_REF_ENV:-}; do ref_env+=(-e "$setting"); done
    docker "${docker_common[@]}" "${ref_env[@]}" --gpus all \
      -v "$out:/out" -v "$ref:/llmp:ro" -v "$models:/ckpt:ro" "$image_id" \
      python3 -I -B /llmp/logits.py llamacpp --binary /opt/llmp-reference/llamacpp_logits \
      --model "/ckpt/$model_file" --prompts /out/prompts.json --top-k 20 \
      --engine-pin "$pin" --checkpoint "$ckpt" --image "$image_tag@$image_id" \
      --out "/out/reference-$tag.jsonl" -- "${dumper[@]}"
    sha256sum "$out/reference-$tag.jsonl" ;;
  native)
    tag="${1:?TAG}" chunk="${2:?CHUNK}" runtime="${3:?RUNTIME}"; shift 3
    [[ -n "$artifact" ]] || { echo "no artifact for $family" >&2; exit 2; }
    runtime_env=""
    for setting in "$@"; do runtime_env+="${runtime_env:+,}$setting"; done
    F1_RUNTIME_ENV="$runtime_env" F1_EXTRA_TOML="$extra" \
    python3 "$here/../m35-qwen38-27b/native.py" serve --runtime "$runtime" \
      --store "$store" --artifact "$artifact" --out "$out/native-$tag-run" --slots 1 \
      --context 8192 --chunk "$chunk" --alias "$alias" -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$out/prompts.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$runtime" | cut -c1-64)" \
      --checkpoint "$ckpt" --out "$out/native-$tag.jsonl"
    rm -rf "$out/native-$tag-run/data"
    sha256sum "$out/native-$tag.jsonl" ;;
  compare)
    cand="${1:?CAND}" refr="${2:?REF}" bounds="${3:-}"
    if [[ -z "$bounds" ]]; then
      bounds="$out/bounds-report-only.json"
      echo '{"format": "llmp-logit-bounds/1", "bounds": {"expected_targets": 4096}}' > "$bounds"
    fi
    python3 -I -B "$ref/logits.py" compare --candidate "$out/$cand.jsonl" \
      --reference "$out/$refr.jsonl" --bounds "$bounds" \
      --report "$out/compare-$cand-vs-$refr.json" --json > /dev/null || true
    python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],sys.argv[3],'pass' if d['pass'] else 'FAIL',r['targets'],'ppl',round(r['candidate']['ppl'],4),round(r['reference']['ppl'],4),'dppl%',round(r['ppl_delta_pct'],4),'mean|d|',round(r['mean_abs_nll_diff'],5),'max|d|',round(r['max_abs_nll_diff'],4),'hard',r['hard_mismatches'],'ties',r['near_tie_mismatches'],'top1',round(r['top1_agreement'],4))" \
      "$out/compare-$cand-vs-$refr.json" "$cand" "$refr" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
