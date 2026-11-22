#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# INK-4b diagnosis: truth.py (the PR's full model, BF16) in the vLLM Inkling image on spark-b:
#   truth.sh OUT PHASE [HIDDEN_ROWS]   writes OUT/truth-pr-PHASE.jsonl (and _hidden/ with HIDDEN_ROWS)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
refs="$HOME/.local/share/llmp/references"
PR="${PR:-$refs/m35-ink3/transformers-6173a2f6/src}"
CKPT="${CKPT:-$HOME/.local/share/llmp/models/thinkingmachines/Inkling-2-Mini@ed40e7da}"
IMAGE="${IMAGE:-llmp-vllm-ink-reference:20261120}"
out="${1:?OUT}" phase="${2:?PHASE}" hidden="${3:-0}"
mkdir -p "$out"
cp "$refs/m35-ink/prompts-$phase.json" "$out/prompts-$phase.json"
name="llmp-ink4b-truth-$$"
trap 'sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
sudo -n docker run --rm --name "$name" --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 --network none --gpus all --shm-size 8g \
  -v "$here:/ink4:ro" -v "$repo/tools/reference:/llmp:ro" -v "$PR:/pr/src:ro" -v "$CKPT:/ckpt:ro" -v "$out:/out" \
  "$IMAGE" python3 -I -B /ink4/truth.py --pr-src /pr/src --ckpt /ckpt --prompts "/out/prompts-$phase.json" \
  --logits /llmp/logits.py --out "/out/truth-pr-$phase.jsonl" --hidden "$hidden"
sha256sum "$out/truth-pr-$phase.jsonl"
