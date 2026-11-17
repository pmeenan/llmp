#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llama_quant_forward.py (transformers' own Llama modules in float32, layer by layer, over a
# 4-bit checkpoint's dequantized weights) in the pinned hf reference image
# (tools/reference/images/images.json), offline, read-only root, the revision and the
# upstream decode goldens mounted read-only. Runs on a Spark under `spark-job --gpu`.
#
# Usage: tools/reference/llama_quant_forward.sh MODEL_DIR|- REPO@REV OUT_DIR NAME NAME=PROMPTS.json...
#   writes OUT_DIR/NAME-<prompts name>.jsonl (llmp-logits/1); ROPE_F64=1 computes RoPE's angles
#   and their cos and sin in float64 (--rope-f64).
set -euo pipefail

IMAGE_TAG="llmp-hf-reference:20261103"
IMAGE_ID="sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b"

model_arg="${1:?usage: llama_quant_forward.sh MODEL_DIR|- REPO@REV OUT_DIR NAME NAME=PROMPTS...}"
revision="${2:?REPO@REV}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# `-` takes the staged copy (tools/require-staged prints the stage command and fails when it is
# absent; stage it first as its own shared job, never inside the --gpu job).
if [[ "$model_arg" == "-" ]]; then model_arg="$("$here/../require-staged" "$revision" --file config.json)"; fi
model="$(realpath "$model_arg")"
mkdir -p "${3:?OUT_DIR}"
out_dir="$(realpath "$3")" name="${4:?NAME}"
shift 4
experiments="$(cd "$here/../../docs/experiments" && pwd)"

id="$(sudo -n docker image inspect --format '{{.Id}}' "$IMAGE_TAG")"
if [[ "$id" != "$IMAGE_ID" ]]; then
  echo "llama_quant_forward.sh: $IMAGE_TAG is $id, not the registered $IMAGE_ID" >&2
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
sha256sum "$here/llama_quant_forward.py" "$here/logits.py"
container="llmp-llama-forward-$$"
trap 'sudo -n docker rm -f "$container" > /dev/null 2>&1 || true' EXIT
sudo -n docker run --rm --name "$container" --network none --read-only --tmpfs /tmp:rw,size=4g --gpus all \
  --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -e HF_HUB_OFFLINE=1 \
  -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 -e NVIDIA_TF32_OVERRIDE=0 \
  -v "$model:/ckpt:ro" -v "$here:/gen:ro" -v "$out_dir:/out" "${mounts[@]}" \
  -v "$experiments/m35-c9-affine-decode/golden/affine_decode.json:/goldens/affine.json:ro" \
  -v "$experiments/m35-f11b-actorder-decode/golden/actorder_decode.json:/goldens/actorder.json:ro" \
  --entrypoint python3 "$IMAGE_ID" \
  -I -B /gen/llama_quant_forward.py --model /ckpt --prompts "${prompts[@]}" \
    --checkpoint "$revision" --image "$IMAGE_TAG@$IMAGE_ID" \
    --goldens /goldens/affine.json /goldens/actorder.json --out-prefix "/out/$name" ${ROPE_F64:+--rope-f64}
