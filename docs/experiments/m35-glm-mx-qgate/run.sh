#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
f1="$repo/docs/experiments/m35-qwen38-27b"
g431="$repo/docs/experiments/m35-g4-31"
glm="$repo/docs/experiments/m35-glm-4-7-flash"

DATA="${GLMMX_QGATE_DATA:-$HOME/.local/share/llmp/m35-glm-mx-qgate}"
Q="$DATA/q"
STORE="$HOME/.local/share/llmp/artifacts"
BF16="zai-org/GLM-4.7-Flash@7dd20894a642a0aa287e9827cb1a1f7f91386b67"
BF16_DIR="$HOME/.local/share/llmp/models/zai-org/GLM-4.7-Flash@7dd20894"
RT="${GLMMX_RT:-$repo/build/spark-native/src/runtime/llmp-runtime}"

img() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]])" "$ref/images/images.json" "$1" "$2"; }

quant_vars() {
  case "$1" in
    MXFP4_MOE)
      ART="7553a485a352007ae435fce22103aefef499f33e2653949811b38a9ece1f8d86"
      CKPT="unsloth/GLM-4.7-Flash-GGUF@0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-MXFP4_MOE.gguf"
      F5_DIR="$HOME/.local/share/llmp/m35-glmf5-MXFP4_MOE"
      ;;
    Q4_K_M)
      ART="9e694681c83c3e3cf0e86f1c2d951a34362947f1c9b47119ec64ad3330fac5ba"
      CKPT="unsloth/GLM-4.7-Flash-GGUF@0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-Q4_K_M.gguf"
      F5_DIR="$HOME/.local/share/llmp/m35-glmf5-Q4_K_M"
      ;;
    *) echo "unknown quant $1" >&2; exit 2 ;;
  esac
}

mode="${1:?mode}"; shift
mkdir -m 700 -p "$DATA" "$Q"

case "$mode" in
  truth)
    phase="${1:?short|depth}"
    attn="${2:?sdpa|eager}"
    prompts="$HOME/.local/share/llmp/m35-glmf5-MXFP4_MOE/qg/prompts-$phase.json"
    cp "$prompts" "$Q/prompts-$phase.json"
    hf_image="$(img hf image_id)"
    hf_tag="$(img hf tag)"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$Q:/out" -v "$ref:/llmp:ro" -v "$BF16_DIR:/ckpt:ro" "$hf_image" \
      python3 -I -B /llmp/logits_hf.py --model /ckpt --prompts "/out/prompts-$phase.json" \
      --dtype bfloat16 --attn "$attn" --checkpoint "$BF16" \
      --image "$hf_tag@$hf_image" --out "/out/truth-$attn-$phase.jsonl"
    sha256sum "$Q/truth-$attn-$phase.jsonl"
    ;;

  bounds)
    quant="${1:?MXFP4_MOE|Q4_K_M}"
    phase="${2:?short|depth}"
    quant_vars "$quant"
    python3 -I -B "$g431/truth_spread_bounds.py" --logits "$ref" \
      --truth "$Q/truth-sdpa-$phase.jsonl" \
      --eager "$Q/truth-eager-$phase.jsonl" \
      --out "$here/bounds-$quant-$phase.json" \
      --label "$quant-$phase" --truth-additive \
      "$F5_DIR/qg/reference-$phase.jsonl" \
      "$F5_DIR/qg/reference-$phase-b8.jsonl" \
      "$F5_DIR/qg/reference-$phase-b64.jsonl" \
      "$F5_DIR/qg/reference-$phase-b2048.jsonl" \
      "$F5_DIR/qg/reference-$phase-faoff.jsonl"
    sha256sum "$here/bounds-$quant-$phase.json"
    ;;

  native)
    quant="${1:?MXFP4_MOE|Q4_K_M}"
    phase="${2:?short|depth}"
    chunk="${3:?512|8|1}"
    quant_vars "$quant"
    prompts="$HOME/.local/share/llmp/m35-glmf5-MXFP4_MOE/qg/prompts-$phase.json"
    tag="$quant-$phase-c$chunk"
    rm -rf "$Q/native-$tag-run" "$Q/native-$tag.jsonl"
    python3 "$f1/native.py" serve --runtime "$RT" --store "$STORE" --artifact "$ART" \
      --out "$Q/native-$tag-run" --slots 1 --context 10240 --chunk "$chunk" --alias glm47 -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$prompts" --top-k 20 --max-tokens 1 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$RT" | cut -c1-64)" --checkpoint "$CKPT" \
      --out "$Q/native-$tag.jsonl"
    rm -rf "$Q/native-$tag-run/data"
    sha256sum "$Q/native-$tag.jsonl"
    ;;

  compare)
    quant="${1:?MXFP4_MOE|Q4_K_M}"
    phase="${2:?short|depth}"
    chunk="${3:?512|8|1}"
    quant_vars "$quant"
    tag="$quant-$phase-c$chunk"
    sha256sum "$here/bounds-$quant-$phase.json"
    python3 -I -B "$ref/logits.py" compare \
      --candidate "$Q/native-$tag.jsonl" \
      --reference "$Q/truth-sdpa-$phase.jsonl" \
      --bounds "$here/bounds-$quant-$phase.json" \
      --report "$Q/compare-$tag-vs-truth.json" || true
    python3 -I -B "$ref/logits.py" compare \
      --candidate "$Q/native-$tag.jsonl" \
      --reference "$F5_DIR/qg/reference-$phase.jsonl" \
      --bounds "$here/bounds-$quant-$phase.json" \
      --report "$Q/compare-$tag-vs-llamacpp512.json" > /dev/null || true
    ;;

  contamination)
    quant="${1:?MXFP4_MOE|Q4_K_M}"
    quant_vars "$quant"
    rm -rf "$DATA/contam-$quant"
    mkdir -p "$DATA/contam-$quant"
    python3 "$f1/native.py" serve --runtime "$RT" --store "$STORE" --artifact "$ART" \
      --out "$DATA/contam-$quant/run" --slots 4 --context 4096 --chunk 4096 --alias glm47 -- \
      bash -c 'exec python3 "$0" --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$glm/contamination.py" --ids "$F5_DIR/ids2/ids.i32" \
      --out "$DATA/contam-$quant/contamination.json"
    rm -rf "$DATA/contam-$quant/run/data"
    ;;

  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
