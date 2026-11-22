#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# INK-4b: the full-model logits gate of Inkling 2 Mini against vLLM's dumps (INK-1,
# ../m35-ink/README.md), on spark-b under spark-job (--gpu-functional --mem PEAK).
#
#   gate.sh native  OUT PHASE [CHUNK]   copies the reference's prompts-PHASE.json (byte for byte) and
#                                       writes native-ink-PHASE.jsonl (llmp-runtime, teacher-forced
#                                       prompt_logprobs top-20; CHUNK 0: the model's own prefill chunk)
#   gate.sh compare OUT PHASE           native-ink-PHASE against vLLM's 8192 dump with the
#                                       pre-registered bounds (ink4b-gate-prereg.json)
#
# LLMP_INK_STORE / LLMP_INK_ARTIFACT: the imported artifact (default the INK-4b scratch store).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
refdir="$HOME/.local/share/llmp/references/m35-ink"
store="${LLMP_INK_STORE:-$HOME/scratch/ink4b-store}"
artifact="${LLMP_INK_ARTIFACT:-f447ea0a4ef1d438321791104dee29948ffb7f0efc8d3517ba2bf4309f626257}"
runtime="${INK_RUNTIME:-$repo/build/spark-native/src/runtime/llmp-runtime}"
ckpt=thinkingmachines/Inkling-2-Mini@ed40e7da625f594fc9c4990f5f66be24873c22d7
mode="${1:?mode}" out="${2:?OUT}" phase="${3:?PHASE}"
mkdir -p "$out"
case "$mode" in
  native)
    chunk="${4:-0}" suffix=""; [[ "$chunk" == 0 ]] || suffix="-c$chunk"
    cp "$refdir/prompts-$phase.json" "$out/prompts-$phase.json"
    python3 "$repo/docs/experiments/m35-qwen38-27b/native.py" serve --runtime "$runtime" \
      --store "$store" --artifact "$artifact" --out "$out/native-ink-$phase$suffix-run" --slots 1 \
      --context 10240 --chunk "$chunk" --alias ink -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$out/prompts-$phase.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$runtime" | cut -c1-64)" \
      --checkpoint "$ckpt" --out "$out/native-ink-$phase$suffix.jsonl"
    sha256sum "$out/native-ink-$phase$suffix.jsonl" ;;
  compare)
    cand="${4:-native-ink-$phase}"
    python3 -I -B "$ref/logits.py" compare --candidate "$out/$cand.jsonl" \
      --reference "$refdir/reference-ink-$phase.jsonl" --bounds "$here/ink4b-bounds-$phase.json" \
      --report "$out/compare-$cand-vs-vllm8192.json" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
