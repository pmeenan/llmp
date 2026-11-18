#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Step 2 of the Q-gate with R0's tooling (tools/reference/logits.py,
# docs/reference-comparisons.md "The Q-gate's logit dumps"), on spark-b under
# `spark-job --gpu`. The IDs are the GGUF tokenizer's (run.sh prepare: the
# reference's own tokenizer), no BOS; phase short = the first 1,024, phase
# depth = the first 9,216, every position scored.
#
#   qgate.sh prompts   OUT          the two prompts files from ids1/ids.i32
#   (LLMP_QG_IMAGE_KEY picks another images.json llama.cpp image, e.g. llamacpp-v090;
#   LLMP_QG_CONTEXT the native runtime's context, default 10,240; LLMP_QG_MAX_TOKENS the
#   completion tokens a scoring request asks for, default 1, 0 for a prompt as long as the context;
#   LLMP_QG_STORE the artifact store, default DATA/store)
#   qgate.sh reference OUT PHASE [TAG DUMPER_ARGS...]
#                                   llamacpp_logits in the pinned reference image (default
#                                   512-row batches, flash attention on); with TAG, a variant
#                                   (other dumper arguments) written to reference-PHASE-TAG.jsonl;
#                                   LLMP_QG_REF_ENV (space-separated NAME=VALUE) passes upstream
#                                   environment settings into the container, e.g.
#                                   GGML_CUDA_MMQ_PREC=q8 (G2: Q8_1 activations for FP4 weights)
#   qgate.sh native    OUT PHASE [CHUNK]
#                                   llmp-runtime (CHUNK-row prefill chunks, default 512, F16 K/V),
#                                   the openai driver; another CHUNK writes native-PHASE-cCHUNK.jsonl
#   qgate.sh compare   OUT PHASE    logits.py compare against bounds-PHASE.json
#   qgate.sh final     OUT          the closing run: the bounds' and runtime's SHA-256 first, then
#                                   fresh native short and depth dumps (native-PHASE-final.jsonl)
#                                   against the governing reference dumps, short with
#                                   bounds-short.json, depth with bounds-depth-v2.json
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
# LLMP_QG_* override these for another family (its env.sh; run.sh).
data="${LLMP_QG_DATA:-$HOME/.local/share/llmp/m35-f1}"
models="${LLMP_QG_MODELS:-$HOME/.local/share/llmp/models/ggml-org/Qwen3.8-27B-GGUF@71bc7b62}"
model_file="${LLMP_QG_MODEL_FILE:-Qwen3.8-27B-Q4_K_M.gguf}"
ckpt="${LLMP_QG_CKPT:-ggml-org/Qwen3.8-27B-GGUF@71bc7b627595dc8a91039addd9c791ae548d6747/Qwen3.8-27B-Q4_K_M.gguf}"
artifact="${LLMP_QG_ARTIFACT:-9bdf990c405a8b7bbef3fe2074320265a269665161efabdaf90f37cfda8a40e6}"
bounds_dir="${LLMP_QG_BOUNDS:-$here}"
alias="${LLMP_QG_ALIAS:-qwen27}"
image_id=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]]['image_id'])" "$ref/images/images.json" "${LLMP_QG_IMAGE_KEY:-llamacpp}")
image_tag=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]]['tag'])" "$ref/images/images.json" "${LLMP_QG_IMAGE_KEY:-llamacpp}")
pin=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]]['source_pin'])" "$ref/images/images.json" "${LLMP_QG_IMAGE_KEY:-llamacpp}")
mode="${1:?mode}" out="${2:?OUT}" phase="${3:-}"
shift 3 2> /dev/null || shift $#
mkdir -p "$out"
case "$mode" in
  prompts)
    python3 -I -B - "$data/ids1/ids.i32" "$out" << 'EOF'
import json, struct, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
out = pathlib.Path(sys.argv[2])
for name, count in (("short", 1024), ("depth", 9216)):
    (out / f"ids-{name}.json").write_text(json.dumps({name: ids[:count]}))
EOF
    for p in short depth; do
      python3 -I -B "$ref/logits.py" prompts --ids-json "$out/ids-$p.json" --out "$out/prompts-$p.json" \
        --source "m3-reference-corpus.txt (55381941...), GGUF tokenizer via llama.cpp v0.6.0, no BOS, first IDs${LLMP_QG_SOURCE_NOTE:-}"
    done
    sha256sum "$out"/prompts-*.json ;;
  reference)
    suffix="" dumper=(--n-batch 512 --n-ubatch 512 --flash-attn on)
    if [[ $# -gt 0 ]]; then suffix="-$1"; shift; dumper=("$@"); fi
    ref_env=()
    for setting in ${LLMP_QG_REF_ENV:-}; do ref_env+=(-e "$setting"); done
    sudo -n docker run "${ref_env[@]}" --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all \
      -v "$out:/out" -v "$ref:/llmp:ro" -v "$models:/ckpt:ro" "$image_id" \
      python3 -I -B /llmp/logits.py llamacpp --binary /opt/llmp-reference/llamacpp_logits \
      --model "/ckpt/$model_file" --prompts "/out/prompts-$phase.json" --top-k 20 \
      --engine-pin "$pin" --checkpoint "$ckpt" --image "$image_tag@$image_id" \
      --out "/out/reference-$phase$suffix.jsonl" -- "${dumper[@]}"
    sha256sum "$out/reference-$phase$suffix.jsonl" ;;
  native)
    chunk="${1:-512}" suffix="${2:-}"
    [[ "$chunk" == 512 || -n "$suffix" ]] || suffix="-c$chunk"
    python3 "$here/native.py" serve --runtime "$repo/build/${LLMP_QG_BUILD:-spark-native}/src/runtime/llmp-runtime" \
      --store "${LLMP_QG_STORE:-$data/store}" --artifact "$artifact" --out "$out/native-$phase$suffix-run" --slots 1 \
      --context "${LLMP_QG_CONTEXT:-10240}" --chunk "$chunk" --alias "$alias" -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$out/prompts-$phase.json" --top-k 20 --max-tokens "${LLMP_QG_MAX_TOKENS:-1}" --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$repo/build/${LLMP_QG_BUILD:-spark-native}/src/runtime/llmp-runtime" | cut -c1-64)" \
      --checkpoint "$ckpt" --out "$out/native-$phase$suffix.jsonl"
    sha256sum "$out/native-$phase$suffix.jsonl" ;;
  compare)
    python3 -I -B "$ref/logits.py" compare --candidate "$out/native-$phase.jsonl" \
      --reference "$out/reference-$phase.jsonl" --bounds "$bounds_dir/bounds-$phase.json" \
      --report "$out/compare-$phase.json" ;;
  final)
    sha256sum "$bounds_dir/bounds-short.json" "$bounds_dir/bounds-${LLMP_QG_DEPTH_BOUNDS:-depth-v2}.json" \
      "$repo/build/${LLMP_QG_BUILD:-spark-native}/src/runtime/llmp-runtime"
    status=0
    for p in short depth; do
      "$0" native "$out" "$p" 512 -final
      bounds="$bounds_dir/bounds-$p.json"
      [[ "$p" == depth ]] && bounds="$bounds_dir/bounds-${LLMP_QG_DEPTH_BOUNDS:-depth-v2}.json"
      python3 -I -B "$ref/logits.py" compare --candidate "$out/native-$p-final.jsonl" \
        --reference "$out/reference-$p.jsonl" --bounds "$bounds" \
        --report "$out/compare-$p-final.json" --json > /dev/null || status=$?
      python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),r['hard_mismatches'],r['near_tie_mismatches'])" "$out/compare-$p-final.json" "$p"
    done
    exit $status ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
