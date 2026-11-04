#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Produces OUT_DIR/clef_head_golden.json and OUT_DIR/provenance.json (the
# golden convention, golden.py): upstream Clef JointSchemaHead outputs on the
# archived checkpoints (clef_head_golden.py).
#
# Runs on a Spark under `spark-job --gpu` (CPU torch; no GPU is passed in),
# in the pinned PyTorch container with no network. The archive is mounted
# read-only and Python writes no bytecode; the only writable mount is OUT_DIR,
# outside the repository and the archive. Copy both files into
# docs/experiments/m35-clef-decision-head-and-execution/golden/ afterwards.
#
# Usage: tools/reference/clef_head_golden.sh OUT_DIR [ARCHIVE_ROOT]

set -euo pipefail

IMAGE="nvcr.io/nvidia/pytorch@sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c"
IMAGE_TAG="nvcr.io/nvidia/pytorch:26.07-py3"

out_dir="$(realpath "${1:?usage: clef_head_golden.sh OUT_DIR [ARCHIVE_ROOT]}")"
archive="${2:-/mnt/llm/checkpoints/hf}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$out_dir"

command="tools/reference/clef_head_golden.sh OUT_DIR $archive"
docker run --rm --network none --read-only --tmpfs /tmp --user "$(id -u):$(id -g)" \
  -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -e LLMP_REFERENCE_HOST="$(hostname -s)" \
  -v "$archive/Cloudflare:/ckpt/Cloudflare:ro" \
  -v "$here:/gen:ro" \
  -v "$out_dir:/out" \
  "$IMAGE" \
  python -I -B /gen/clef_head_golden.py \
    --out-dir /out \
    --container "$IMAGE_TAG@${IMAGE#*@}" \
    --command "$command" \
    --checkpoint /ckpt Cloudflare/clef-flash@17f0b0ad64efb65d273590632833508766b2aae6 \
    --checkpoint /ckpt Cloudflare/clef@2f3de3dd85f379784083b0814d997ab627200f0c \
    --checkpoint /ckpt Cloudflare/clef-omni@0db1cd2607d76a7bdb2a382f659e7b313079f84b
