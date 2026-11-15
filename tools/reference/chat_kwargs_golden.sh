#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Produces OUT_DIR/chat_template_kwargs_golden.json and OUT_DIR/provenance.json (the golden
# convention, golden.py): Hugging Face transformers' renderings of every supported chat
# template (tests/unit/data/chat/templates) under each chat_template_kwargs the template
# reads, with the token IDs of its tokenizer (chat_kwargs_golden.py); no weights are read.
#
# Runs on a Spark or the workstation (CPU torch; no GPU is passed in), in the pinned hf
# reference image (tools/reference/images/images.json) with no network and a read-only root;
# the archive is mounted read-only and the only writable mount is OUT_DIR, outside the
# repository. Copy both files into docs/experiments/m35-ctk/golden/ afterwards.
#
# Usage: tools/reference/chat_kwargs_golden.sh OUT_DIR [ARCHIVE_HF_ROOT]

set -euo pipefail

IMAGE_TAG="llmp-hf-reference:20261103"
IMAGE_ID="sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b"

mkdir -p "${1:?usage: chat_kwargs_golden.sh OUT_DIR [ARCHIVE_HF_ROOT]}"
out_dir="$(realpath "$1")"
archive="${2:-/mnt/llm/checkpoints/hf}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
data="$(realpath "$here/../../tests/unit/data/chat")"

id="$(docker image inspect --format '{{.Id}}' "$IMAGE_TAG")"
if [[ "$id" != "$IMAGE_ID" ]]; then
  echo "chat_kwargs_golden.sh: $IMAGE_TAG is $id, not the registered $IMAGE_ID" >&2
  exit 1
fi

command="tools/reference/chat_kwargs_golden.sh OUT_DIR $archive"
docker run --rm --network none --read-only --tmpfs /tmp --user "$(id -u):$(id -g)" \
  -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -e LLMP_REFERENCE_HOST="$(hostname -s)" \
  -v "$archive:/hf:ro" \
  -v "$here:/gen:ro" \
  -v "$data/templates:/templates:ro" \
  -v "$data/corpus-conversations.json:/conversations.json:ro" \
  -v "$out_dir:/out" \
  --entrypoint python3 \
  "$IMAGE_ID" \
  -I -B /gen/chat_kwargs_golden.py \
    --hf-root /hf \
    --templates /templates \
    --conversations /conversations.json \
    --out-dir /out \
    --container "$IMAGE_TAG@$IMAGE_ID" \
    --command "$command"
