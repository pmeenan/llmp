#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Independent-reference PyTorch/Transformers golden generator for M3.11 step 0
# (NVIDIA-Nemotron-3.5-Decision-8B BF16 & NVFP4). Runs inside the pinned
# llmp-hf-reference:20261207 image, offline (--network none, read-only root,
# checkpoints mounted read-only, only OUT writable).
#
# Run on spark under:
#   ~/.local/bin/spark-job --host spark --gpu-functional --mem 48 --timeout 600 -- ...
#
# Usage:
#   tools/reference/nemotron_decision_golden.sh [bf16|nvfp4|both|dry-run] OUT
set -euo pipefail
umask 077

mode="${1:?usage: nemotron_decision_golden.sh [bf16|nvfp4|both|dry-run] OUT}"
out="$(realpath -m "${2:?OUT}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

IMAGE_TAG="llmp-hf-reference:20261207"
IMAGE_ID="sha256:816592bf9dcc3b9c9fb8a782d9755b34a4ff6369bb63b1356f00d386d60d361f"
IMAGE_PIN="${IMAGE_TAG}@${IMAGE_ID}"

BF16_DIR="/home/pmeenan/.local/share/llmp/models/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16@23d5cfcf"
NVFP4_DIR="/home/pmeenan/.local/share/llmp/models/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4@ef1a265d"
BF16_REPO="nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16@23d5cfcfa6df559b92b1d4be81c7d980055f829e"
NVFP4_REPO="nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4@ef1a265d1bb1cf78685ef48cf249a9e3e0b28535"

id="$(sudo -n docker image inspect --format '{{.Id}}' "$IMAGE_TAG")"
if [[ "$id" != "$IMAGE_ID" ]]; then
  echo "nemotron_decision_golden.sh: $IMAGE_TAG is $id, not pinned $IMAGE_ID" >&2
  exit 1
fi

mkdir -p "$out"

run_bf16() {
  local extra=("$@")
  sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,exec,size=8g -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
    -e HF_HUB_OFFLINE=1 -e "LLMP_REFERENCE_HOST=$(hostname -s)" \
    --shm-size 4g --gpus all \
    -v "$BF16_DIR:/ckpt_bf16:ro" -v "$here:/gen:ro" -v "$out:/out" \
    --entrypoint python3 "$IMAGE_ID" \
    -I -B /gen/nemotron_decision_golden.py \
      --model /ckpt_bf16 --repo "$BF16_REPO" --out-dir /out \
      --image "$IMAGE_PIN" \
      --command "tools/reference/nemotron_decision_golden.sh $mode OUT" \
      "${extra[@]}"
}

run_nvfp4() {
  local bf16_cmp=()
  if [[ -f "$out/nemotron_decision_bf16_golden.json" ]]; then
    bf16_cmp=(--bf16-golden /out/nemotron_decision_bf16_golden.json)
  fi
  sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,exec,size=8g -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
    -e HF_HUB_OFFLINE=1 -e "LLMP_REFERENCE_HOST=$(hostname -s)" \
    -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 -e NVIDIA_TF32_OVERRIDE=0 \
    --shm-size 4g --gpus all \
    -v "$NVFP4_DIR:/ckpt_nvfp4:ro" -v "$BF16_DIR:/ckpt_bf16:ro" \
    -v "$here:/gen:ro" -v "$out:/out" \
    --entrypoint python3 "$IMAGE_ID" \
    -I -B /gen/nemotron_decision_nvfp4_forward.py \
      --model /ckpt_nvfp4 --bf16-dir /ckpt_bf16 --repo "$NVFP4_REPO" \
      --out-dir /out --image "$IMAGE_PIN" \
      --command "tools/reference/nemotron_decision_golden.sh $mode OUT" \
      "${bf16_cmp[@]}"
}

case "$mode" in
  dry-run) run_bf16 --dry-run-tokens ;;
  bf16) run_bf16 ;;
  nvfp4) run_nvfp4 ;;
  both) run_bf16; run_nvfp4 ;;
  *) echo "unknown mode $mode (expected bf16|nvfp4|both|dry-run)" >&2; exit 2 ;;
esac
