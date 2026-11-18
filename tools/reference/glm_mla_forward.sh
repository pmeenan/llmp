#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# glm_mla_forward.py (transformers' own Glm4MoeLite modules in float32, layer by layer, over
# the GLM-4.7-Flash Q8_0 GGUF's dequantized weights) in the pinned hf reference image
# (tools/reference/images/images.json), offline, read-only root, the GGUF mounted read-only.
# Runs on a Spark under `spark-job --gpu-functional`.
#
# Usage: tools/reference/glm_mla_forward.sh GGUF OUT_DIR NAME NAME=PROMPTS.json...
#   writes OUT_DIR/NAME-ARM-<prompts name>.jsonl (llmp-logits/1) for the arms f32 and f64attn;
#   ARMS=f32 runs one arm; LAYERS=N runs the first N layers only (a probe, no dumps).
set -euo pipefail

IMAGE_TAG="llmp-hf-reference:20261103"
IMAGE_ID="sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b"
CHECKPOINT="unsloth/GLM-4.7-Flash-GGUF@0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-Q8_0.gguf"

gguf="$(realpath "${1:?usage: glm_mla_forward.sh GGUF OUT_DIR NAME NAME=PROMPTS...}")"
mkdir -p "${2:?OUT_DIR}"
out_dir="$(realpath "$2")" name="${3:?NAME}"
shift 3
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

id="$(docker image inspect --format '{{.Id}}' "$IMAGE_TAG")"
if [[ "$id" != "$IMAGE_ID" ]]; then
  echo "glm_mla_forward.sh: $IMAGE_TAG is $id, not the registered $IMAGE_ID" >&2
  exit 1
fi
mounts=() prompts=()
i=0
for item in "$@"; do
  file="$(realpath "${item#*=}")"
  mounts+=(-v "$file:/prompts/$i.json:ro")
  prompts+=("${item%%=*}=/prompts/$i.json")
  sha256sum "$file"
  i=$((i + 1))
done
sha256sum "$here/glm_mla_forward.py" "$here/logits.py"
container="llmp-glm-forward-$$"
trap 'docker rm -f "$container" > /dev/null 2>&1 || true' EXIT
docker run --rm --name "$container" --network none --read-only --tmpfs /tmp:rw,size=4g --gpus all \
  --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -e HF_HUB_OFFLINE=1 \
  -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 -e NVIDIA_TF32_OVERRIDE=0 \
  -v "$gguf:/weights.gguf:ro" -v "$here:/gen:ro" -v "$out_dir:/out" "${mounts[@]}" \
  --entrypoint python3 "$IMAGE_ID" \
  -I -B /gen/glm_mla_forward.py --gguf /weights.gguf --prompts "${prompts[@]}" \
    --checkpoint "$CHECKPOINT" --image "$IMAGE_TAG@$IMAGE_ID" --out-prefix "/out/$name" \
    ${ARMS:+--arms "$ARMS"} ${LAYERS:+--layers "$LAYERS"}
