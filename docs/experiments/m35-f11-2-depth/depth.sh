#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# F11-2c (README.md, prereg.json): native's error against an FP32 truth by position, on the
# served dense models, teacher-forced over 9,216 IDs (Qwen2.5: 8,000). On spark-b, from the repository root.
#   depth.sh prompts OUT                 OUT/prompts-llama.json (F11's Llama 3 depth IDs) and
#                                        OUT/prompts-qwen.json (the corpus's first 8,000 Qwen IDs: the qwen2 runner's context is 8,192)
#   depth.sh import                      llmp import of the three GGUFs into $DATA/store
#   depth.sh truth OUT MODEL             transformers FP32 over the GGUF -> OUT/truth-MODEL.jsonl
#   depth.sh native OUT MODEL ARTIFACT TAG
#                                        llmp-runtime ($F11_RUNTIME), chunk 512, F16 K/V
#                                        -> OUT/native-MODEL-TAG.jsonl
#   depth.sh ninths OUT MODEL            every native dump of MODEL against its truth, by ninths
# MODEL is l32q8, l32q4 (Llama 3.2 1B Q8_0, Q4_K_M) or q25 (Qwen2.5 0.5B FP16).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
f1="$here/../m35-qwen38-27b"
data="${DATA:-$HOME/.local/share/llmp/m35-f11-2}"
models="$HOME/.local/share/llmp/models"
qg="$HOME/.local/share/llmp/m35-f11/qg"
runtime="${F11_RUNTIME:-$repo/build/spark-native/src/runtime/llmp-runtime}"
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
corpus_sha=55381941fdb19f99a88c5170f25d7cbc3e091d7d839a8776ac491a593c978ceb
hf_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['hf']['image_id'])" "$ref/images/images.json")
llama_repo=bartowski/Llama-3.2-1B-Instruct-GGUF@067b946cf014b7c697f3654f621d577a3e3afd1c
qwen_repo=Qwen/Qwen2.5-0.5B-Instruct-GGUF@9217f5db79a29953eb74d5343926648285ec7e67
# Llama 3.2's published rope_scaling (meta-llama/Llama-3.2-1B-Instruct config.json); truth_gguf.py
# checks it against the GGUF's rope_freqs.
llama3_rope='{"factor": 32.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}'
model() {  # MODEL -> "staged-dir gguf repo@rev prompts"
  case "$1" in
    l32q8) echo "$models/${llama_repo%@*}@067b946c Llama-3.2-1B-Instruct-Q8_0.gguf $llama_repo llama" ;;
    l32q4) echo "$models/${llama_repo%@*}@067b946c Llama-3.2-1B-Instruct-Q4_K_M.gguf $llama_repo llama" ;;
    q25) echo "$models/${qwen_repo%@*}@9217f5db qwen2.5-0.5b-instruct-fp16.gguf $qwen_repo qwen" ;;
    *) echo "unknown model $1" >&2; return 2 ;;
  esac
}
mode="${1:?mode}"; out="${2:-}"
[[ -z "$out" || "$mode" == import ]] || mkdir -m 700 -p "$out"
case "$mode" in
  prompts)
    cp "$qg/prompts-depth.json" "$out/prompts-llama.json"
    echo "$corpus_sha  $corpus" | sha256sum --check --quiet
    read -r dir gguf _ _ <<< "$(model q25)"
    sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=1g \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -v "$out:/out" \
      -v "$corpus:/corpus.txt:ro" -v "$dir:/ckpt:ro" --entrypoint python3 "$hf_image" -I -B -c '
import json, sys, transformers
tok = transformers.AutoTokenizer.from_pretrained("/ckpt", gguf_file=sys.argv[1])
ids = tok.encode(open("/corpus.txt", encoding="utf-8").read(), add_special_tokens=False)[:8000]
assert len(ids) == 8000, len(ids)
json.dump({"depth": ids}, open("/out/ids-qwen.json", "w"))
print("transformers", transformers.__version__)' "$gguf"
    python3 -I -B "$ref/logits.py" prompts --ids-json "$out/ids-qwen.json" --out "$out/prompts-qwen.json" \
      --source "m3-reference-corpus.txt (55381941...), the first 8,000 IDs of the Qwen2.5 GGUF tokenizer via transformers in llmp-hf-reference (no BOS)"
    sha256sum "$out"/prompts-*.json ;;
  import)
    mkdir -m 700 -p "$data/store"
    for m in l32q8 l32q4 q25; do
      read -r dir gguf _ _ <<< "$(model "$m")"
      echo "== $m"; "$repo/build/spark-native/src/cli/llmp" import "$dir/$gguf" --store "$data/store"
    done ;;
  truth)
    m="${3:?MODEL}"; read -r dir gguf ckpt prompts <<< "$(model "$m")"
    sha256sum "$here/truth_gguf.py" "$ref/logits_hf.py" "$out/prompts-$prompts.json"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e LLAMA3_ROPE="$llama3_rope" \
      --network none --gpus all --shm-size 8g \
      -v "$out:/out" -v "$ref:/llmp:ro" -v "$here/truth_gguf.py:/truth_gguf.py:ro" -v "$dir:/ckpt:ro" \
      --entrypoint python3 "$hf_image" -I -B /truth_gguf.py --model /ckpt --gguf "$gguf" \
      --prompts "/out/prompts-$prompts.json" --dtype float32 --attn sdpa --checkpoint "$ckpt/$gguf" \
      --image "llmp-hf-reference:20261103@$hf_image" --out "/out/truth-$m.jsonl"
    sha256sum "$out/truth-$m.jsonl" ;;
  native)
    m="${3:?MODEL}" artifact="${4:?ARTIFACT}" tag="${5:?TAG}"; read -r _ gguf ckpt prompts <<< "$(model "$m")"
    context=10240; [[ "$prompts" == qwen ]] && context=8192
    python3 "$f1/native.py" serve --runtime "$runtime" --store "$data/store" --artifact "$artifact" \
      --out "$out/native-$m-$tag-run" --slots 1 --context "$context" --chunk 512 --alias "$m" -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$out/prompts-$prompts.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$runtime" | cut -c1-64)" \
      --checkpoint "$ckpt/$gguf" --out "$out/native-$m-$tag.jsonl"
    rm -rf "$out/native-$m-$tag-run/data"
    sha256sum "$out/native-$m-$tag.jsonl" ;;
  ninths)
    m="${3:?MODEL}"
    python3 -I -B "$here/ninths.py" "$out/truth-$m.jsonl" "$out"/native-"$m"-*.jsonl ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
