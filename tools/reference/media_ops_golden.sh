#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Produces OUT_DIR/media_ops_golden.json and OUT_DIR/provenance.json (the
# golden convention, golden.py): upstream PyTorch and Hugging Face
# transformers outputs for the IR's media operations (media_ops_golden.py)
# on hashed synthetic inputs; no checkpoint is read.
#
# Runs on a Spark under `spark-job` (CPU torch; no GPU is passed in), in the
# pinned hf reference image (tools/reference/images/images.json) with no
# network and a read-only root; Python writes no bytecode and the only
# writable mount is OUT_DIR, outside the repository. Copy both files into
# docs/experiments/m35-media-ops/golden/ afterwards.
#
# Usage: tools/reference/media_ops_golden.sh OUT_DIR

set -euo pipefail

IMAGE_TAG="llmp-hf-reference:20261103"
IMAGE_ID="sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b"

out_dir="$(realpath "${1:?usage: media_ops_golden.sh OUT_DIR}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$out_dir"

# A locally built image: refuse any other than the registered ID.
id="$(docker image inspect --format '{{.Id}}' "$IMAGE_TAG")"
if [[ "$id" != "$IMAGE_ID" ]]; then
  echo "media_ops_golden.sh: $IMAGE_TAG is $id, not the registered $IMAGE_ID" >&2
  exit 1
fi

command="tools/reference/media_ops_golden.sh OUT_DIR"
docker run --rm --network none --read-only --tmpfs /tmp --user "$(id -u):$(id -g)" \
  -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -e LLMP_REFERENCE_HOST="$(hostname -s)" \
  -v "$here:/gen:ro" \
  -v "$out_dir:/out" \
  --entrypoint python3 \
  "$IMAGE_ID" \
  -I -B /gen/media_ops_golden.py \
    --out-dir /out \
    --container "$IMAGE_TAG@$IMAGE_ID" \
    --command "$command"
