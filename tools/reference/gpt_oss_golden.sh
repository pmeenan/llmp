#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Produces OUT_DIR/gpt_oss_yarn_golden.json, OUT_DIR/gpt_oss_harmony_golden.json
# and OUT_DIR/provenance.json (the golden convention, golden.py): Hugging Face
# transformers' YaRN frequencies and chat-template renderings for gpt-oss
# (gpt_oss_golden.py) from the archived openai/gpt-oss-120b config, template
# and tokenizer; no weights are read.
#
# Runs on a Spark under `spark-job` (CPU torch; no GPU is passed in), in the
# pinned hf reference image (tools/reference/images/images.json) with no
# network and a read-only root; the archive is mounted read-only and the only
# writable mount is OUT_DIR, outside the repository. Copy both files into
# docs/experiments/m35-gpt-oss-120b/golden/ afterwards.
#
# Usage: tools/reference/gpt_oss_golden.sh OUT_DIR [ARCHIVE_HF_ROOT]

set -euo pipefail

IMAGE_TAG="llmp-hf-reference:20261103"
IMAGE_ID="sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b"
REVISION="openai/gpt-oss-120b@b5c939de8f754692c1647ca79fbf85e8c1e70f8a"

mkdir -p "${1:?usage: gpt_oss_golden.sh OUT_DIR [ARCHIVE_HF_ROOT]}"
out_dir="$(realpath "$1")"
archive="${2:-/mnt/llm/checkpoints/hf}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
conversations="$(realpath "$here/../../tests/unit/data/chat/corpus-conversations.json")"

id="$(docker image inspect --format '{{.Id}}' "$IMAGE_TAG")"
if [[ "$id" != "$IMAGE_ID" ]]; then
  echo "gpt_oss_golden.sh: $IMAGE_TAG is $id, not the registered $IMAGE_ID" >&2
  exit 1
fi

command="tools/reference/gpt_oss_golden.sh OUT_DIR $archive"
docker run --rm --network none --read-only --tmpfs /tmp --user "$(id -u):$(id -g)" \
  -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -e LLMP_REFERENCE_HOST="$(hostname -s)" \
  -v "$archive/$REVISION:/hf/$REVISION:ro" \
  -v "$here:/gen:ro" \
  -v "$conversations:/conversations.json:ro" \
  -v "$out_dir:/out" \
  --entrypoint python3 \
  "$IMAGE_ID" \
  -I -B /gen/gpt_oss_golden.py \
    --hf-root /hf \
    --conversations /conversations.json \
    --out-dir /out \
    --container "$IMAGE_TAG@$IMAGE_ID" \
    --command "$command"
