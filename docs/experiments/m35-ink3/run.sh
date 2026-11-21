#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# INK-3: single-op golden dumps for Inkling 2 Mini from transformers PR #51050
# (golden.py), in the vLLM Inkling reference image, on a Spark under spark-job:
#
#   ssh spark-b 'cd ~/src/llmp-wt/ink3 && ~/.local/bin/spark-job start --gpu-functional --mem 48G \
#     --timeout 1800 --name ink3-golden -- docs/experiments/m35-ink3/run.sh'
#
#   run.sh [CASES]   CASES: comma list (default all: attn0,attn5,attn5far,sconv0,moe0,embed,head)
#
# The PR tree (src/ of transformers@6173a2f6) must be at $PR (fetched once from
# https://github.com/huggingface/transformers/archive/6173a2f679ff4ed393afc499aefc569da7e68bc1.tar.gz).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
refs="$HOME/.local/share/llmp/references"
PR="${PR:-$refs/m35-ink3/transformers-6173a2f6/src}"
OUT="${OUT:-$refs/m35-ink3/golden}"
CKPT="${CKPT:-$HOME/.local/share/llmp/models/thinkingmachines/Inkling-2-Mini@ed40e7da}"
PROMPTS="${PROMPTS:-$refs/m35-ink/prompts-depth.json}"
IMAGE="${IMAGE:-llmp-vllm-ink-reference:20261120}"
cases="${1:-attn0,attn5,attn5far,sconv0,moe0,embed,head}"
[[ -f $PR/transformers/models/inkling2_loop/modeling_inkling2_loop.py ]] || { echo "no PR tree at $PR" >&2; exit 2; }
[[ -f $CKPT/model-00001-of-00001.safetensors ]] || { echo "checkpoint not staged at $CKPT" >&2; exit 2; }
mkdir -p "$OUT"
name="llmp-ink3-golden-$$"
trap 'sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
echo "golden: cases $cases (timeout sized for the 9,004-row FP32+BF16 attention case and 8 GB of weight dumps)"
sudo -n docker run --rm --name "$name" --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 --network none --gpus all --shm-size 8g \
  -v "$here:/golden:ro" -v "$PR:/pr/src:ro" -v "$CKPT:/ckpt:ro" -v "$PROMPTS:/prompts.json:ro" -v "$OUT:/out" \
  "$IMAGE" python3 -I -B /golden/golden.py --pr-src /pr/src --ckpt /ckpt --prompts /prompts.json --out /out \
  --cases "$cases"
