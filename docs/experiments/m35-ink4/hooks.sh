#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
# INK-4b diagnosis: hooks.py in the vLLM reference image (as truth.sh runs truth.py).
#   hooks.sh OUT LAYERS [TOKENS]   (OUT holds prompts-short.json; outputs in OUT/hooks)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
refs="$HOME/.local/share/llmp/references"
PR="${PR:-$refs/m35-ink3/transformers-6173a2f6/src}"
CKPT="${CKPT:-$HOME/.local/share/llmp/models/thinkingmachines/Inkling-2-Mini@ed40e7da}"
IMAGE="${IMAGE:-llmp-vllm-ink-reference:20261120}"
out="${1:?OUT}" layers="${2:?LAYERS}" tokens="${3:-64}"
name="llmp-ink4b-hooks-$$"
trap 'sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
sudo -n docker run --rm --name "$name" --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 --network none --gpus all --shm-size 8g \
  -v "$here:/ink4:ro" -v "$PR:/pr/src:ro" -v "$CKPT:/ckpt:ro" -v "$out:/out" \
  "$IMAGE" python3 -I -B /ink4/hooks.py --pr-src /pr/src --ckpt /ckpt --prompts /out/prompts-short.json \
  --out /out/hooks --layers "$layers" --tokens "$tokens"
