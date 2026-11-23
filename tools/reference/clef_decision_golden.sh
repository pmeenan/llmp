#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Slice P1's golden decisions (clef_decision_golden.py), on a Spark under
# `spark-job --gpu`: upstream joint_schema_model.py over transformers in the
# pinned llmp-hf-reference image, offline (--network none, read-only root,
# the archive read-only, only OUT writable).
#
#   clef_decision_golden.sh flash OUT   Cloudflare/clef-flash (float32 truth too)
#   clef_decision_golden.sh clef  OUT   Cloudflare/clef (BF16 only: its float32
#                                       copy does not fit the Spark)
#   clef_decision_golden.sh MODE OUT images
#                                       slice P1c: IMAGE_REQUESTS with the
#                                       files of docs/experiments/m35-p3b1-tower/inputs
#                                       (mounted read-only) through the revision's
#                                       processor
#   clef_decision_golden.sh MODE OUT images-t32
#                                       the same with the visual tower in
#                                       float32 and TF32 off (P1c's tower
#                                       check's truth; the image's TF32
#                                       overrides cleared)
#   clef_decision_golden.sh MODE OUT images-nt
#                                       TF32 off, the tower BF16: the
#                                       reference that truth replaces
#
# Copy OUT/* into docs/experiments/m35-p1-clef-decision/golden/ (Clef-Flash).
set -euo pipefail
umask 077
mode="${1:?mode}" out="$(realpath -m "${2:?OUT}")" set="${3:-}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
inputs="$(cd "$here/../../docs/experiments/m35-p3b1-tower/inputs" && pwd)"
archive=/mnt/llm/checkpoints/hf
hf_image="llmp-hf-reference:20261103@sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b"
hf_id="sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b"
case "$mode" in
  flash) repo="Cloudflare/clef-flash@17f0b0ad64efb65d273590632833508766b2aae6"; extra=() ;;
  clef) repo="Cloudflare/clef@2f3de3dd85f379784083b0814d997ab627200f0c"; extra=(--no-fp32) ;;
  omni) repo="Cloudflare/clef-omni@0db1cd2607d76a7bdb2a382f659e7b313079f84b"; extra=(--no-fp32) ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
mkdir -p "$out"
mount=() images=() env=()
case "$set" in
  "") ;;
  images) mount=(-v "$inputs:/inputs:ro"); images=(--images /inputs) ;;
  images-t32) mount=(-v "$inputs:/inputs:ro"); images=(--images /inputs --fp32-tower --no-tf32)
    env=(-e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 -e NVIDIA_TF32_OVERRIDE=0) ;;
  images-nt) mount=(-v "$inputs:/inputs:ro"); images=(--images /inputs --no-tf32)
    env=(-e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 -e NVIDIA_TF32_OVERRIDE=0) ;;
  *) echo "unknown set $set" >&2; exit 2 ;;
esac
sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
  --tmpfs /tmp:rw,exec,size=8g -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 "${env[@]}" \
  -e "LLMP_REFERENCE_HOST=$(hostname -s)" --shm-size 4g --gpus all \
  -v "$archive/Cloudflare:/ckpt/Cloudflare:ro" -v "$here:/gen:ro" -v "$out:/out" "${mount[@]}" \
  "$hf_id" \
  python3 -I -B /gen/clef_decision_golden.py --hf-root /ckpt --repo "$repo" --out-dir /out \
    --image "$hf_image" --command "tools/reference/clef_decision_golden.sh $mode OUT${set:+ $set}" \
    "${extra[@]}" "${images[@]}"
