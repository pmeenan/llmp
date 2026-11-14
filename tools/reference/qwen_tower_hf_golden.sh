#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Slice P1c's tower check (qwen_tower_hf_golden.py), on a Spark under
# `spark-job --gpu`: transformers' Qwen3_5VisionModel of Cloudflare/clef in
# float32 and BF16, stage by stage, in the pinned llmp-hf-reference image,
# offline (--network none, read-only root, the archive and the inputs
# read-only, only OUT writable).
#
#   qwen_tower_hf_golden.sh OUT
#
# OUT/qwen_tower_hf.json and OUT/provenance.json are committed under
# docs/experiments/m35-p1c-clef-images/tower/golden/; the safetensors
# (about 100 MB) is held on both Sparks beside that provenance, at
# LLMP_TEST_MODELS/references/m35-p1c/m35-p1c-clef-images/tower/golden/.
set -euo pipefail
umask 077
out="$(realpath -m "${1:?OUT}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
inputs="$(cd "$here/../../docs/experiments/m35-p3b1-tower/inputs" && pwd)"
archive=/mnt/llm/checkpoints/hf
hf_image="llmp-hf-reference:20261103@sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b"
hf_id="sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b"
repo="Cloudflare/clef@2f3de3dd85f379784083b0814d997ab627200f0c"
mkdir -p "$out"
sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
  --tmpfs /tmp:rw,exec,size=8g -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
  -e "LLMP_REFERENCE_HOST=$(hostname -s)" --shm-size 4g --gpus all \
  -v "$archive/Cloudflare:/ckpt/Cloudflare:ro" -v "$here:/gen:ro" -v "$inputs:/inputs:ro" \
  -v "$out:/out" "$hf_id" \
  python3 -I -B /gen/qwen_tower_hf_golden.py --hf-root /ckpt --repo "$repo" --inputs /inputs \
    --out-dir /out --image "$hf_image" --command "tools/reference/qwen_tower_hf_golden.sh OUT"
