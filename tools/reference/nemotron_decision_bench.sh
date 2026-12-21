#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Run tools/reference/nemotron_decision_bench.py inside llmp-hf-reference:20261207
# offline (--network none, read-only root, model mounted read-only, only OUT writable).
#
# Usage:
#   nemotron_decision_bench.sh BACKEND OUT_JSON [EXTRA_ARGS...]
#
# Environment overrides:
#   MODEL_DIR  (default: /home/pmeenan/.local/share/llmp/models/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16@23d5cfcf)
#   HF_IMAGE   (default: llmp-hf-reference:20261207)
set -euo pipefail
umask 077

backend="${1:?backend (sdpa|flash_attention_2|flex_attention|flex_attention_compiled|flash_attention_2_compiled)}"
out_json="$(realpath -m "${2:?OUT_JSON}")"
shift 2

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
model_dir="${MODEL_DIR:-/home/pmeenan/.local/share/llmp/models/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16@23d5cfcf}"
hf_image="${HF_IMAGE:-llmp-hf-reference:20261207}"

out_dir="$(dirname "$out_json")"
out_name="$(basename "$out_json")"
mkdir -p "$out_dir"

docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
  --tmpfs /tmp:rw,exec,size=16g \
  -e HOME=/tmp \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e HF_MODULES_CACHE=/tmp/hf_modules \
  -e TRITON_CACHE_DIR=/tmp/triton \
  -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  --shm-size 4g --gpus all \
  -v "$model_dir:/ckpt:ro" \
  -v "$here:/gen:ro" \
  -v "$out_dir:/out" \
  "$hf_image" \
  python3 -I -B /gen/nemotron_decision_bench.py \
    --model-path /ckpt \
    --backend "$backend" \
    --out "/out/$out_name" \
    "$@"
