#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# One stage of gpt_oss_forward.py (transformers' own gpt-oss modules, layer by
# layer) in the pinned hf reference image (tools/reference/images/images.json),
# offline, read-only root, the archived openai/gpt-oss-120b revision mounted
# read-only. Runs on a Spark under `spark-job --gpu`; a 9,216-token prompt
# runs as several stages (--layers A:B), each a job of at most 600 s, the stream
# between them in STATE_DIR.
#
# Usage: tools/reference/gpt_oss_forward.sh PROMPTS.json OUT_DIR STATE_DIR LAYERS VARIANTS NAME
#   writes OUT_DIR/NAME-VARIANT.jsonl (llmp-logits/1) after the last layer.
#   MODEL_DIR overrides the staged revision (default: the staged copy, which tools/require-staged
#   checks; stage it first as its own shared job);
#   GGUF_FILE (a diagnostic) takes the Q8_0 attention, embedding and head from that GGUF.

set -euo pipefail

IMAGE_TAG="llmp-hf-reference:20261103"
IMAGE_ID="sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b"
REVISION="openai/gpt-oss-120b@b5c939de8f754692c1647ca79fbf85e8c1e70f8a"

prompts="$(realpath "${1:?usage: gpt_oss_forward.sh PROMPTS OUT_DIR STATE_DIR LAYERS VARIANTS NAME}")"
mkdir -p "${2:?OUT_DIR}" "${3:?STATE_DIR}"
out_dir="$(realpath "$2")" state_dir="$(realpath "$3")"
layers="${4:?LAYERS}" variants="${5:?VARIANTS}" name="${6:?NAME}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Staged on demand, by its own shared job before this one (tools/require-staged).
model="${MODEL_DIR:-$("$here/../require-staged" "$REVISION" --file config.json)}"

id="$(sudo -n docker image inspect --format '{{.Id}}' "$IMAGE_TAG")"
if [[ "$id" != "$IMAGE_ID" ]]; then
  echo "gpt_oss_forward.sh: $IMAGE_TAG is $id, not the registered $IMAGE_ID" >&2
  exit 1
fi
sha256sum "$here/gpt_oss_forward.py" "$here/logits.py" "$prompts"
container="llmp-gpt-oss-forward-$$"
trap 'sudo -n docker rm -f "$container" > /dev/null 2>&1 || true' EXIT
sudo -n docker run --rm --name "$container" --network none --read-only --tmpfs /tmp:rw,size=4g --gpus all \
  --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp \
  -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 -e NVIDIA_TF32_OVERRIDE=0 \
  -v "$model:/ckpt:ro" -v "$here:/gen:ro" -v "$prompts:/prompts.json:ro" \
  -v "$out_dir:/out" -v "$state_dir:/state" \
  ${GGUF_FILE:+-v "$GGUF_FILE:/weights.gguf:ro"} \
  --entrypoint python3 "$IMAGE_ID" \
  -I -B /gen/gpt_oss_forward.py --model /ckpt --prompts /prompts.json \
    --checkpoint "$REVISION" --image "$IMAGE_TAG@$IMAGE_ID" \
    --out-prefix "/out/$name" --state /state --layers "$layers" --variants "$variants" \
    ${GGUF_FILE:+--gguf /weights.gguf}
