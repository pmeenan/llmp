#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Slice P3a's preprocessing golden (vision_preprocess_golden.py) in the
# pinned hf reference image (Pillow), on a Spark under `spark-job`: no
# network, a read-only root, no checkpoint read; the only writable mount is
# the output directory, outside the repository.
#
#   vision_preprocess_golden.sh images OUT   the committed inputs: OUT/inputs/
#   vision_preprocess_golden.sh large OUT    P3a-2's client-sized inputs: OUT/inputs/
#   vision_preprocess_golden.sh golden OUT   Pillow's fitted images: OUT/golden/
#   vision_preprocess_golden.sh jpegs OUT    P3a-3c's JPEG fixtures: OUT/inputs/
#   vision_preprocess_golden.sh decode OUT   P3a-3c's Pillow JPEG decodes and mtmd fits:
#                                            OUT/golden/ (to m35-p3a3c-jpeg-decode/golden/)
#
# Copy OUT/inputs/* into docs/experiments/m35-p3a-vision/inputs/ (images)
# and OUT/golden/* into its golden/ (golden).
set -euo pipefail
umask 077
IMAGE_TAG="llmp-hf-reference:20261103"
IMAGE_ID="sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b"
mode="${1:?mode}" out="$(realpath -m "${2:?OUT}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
inputs="$repo/docs/experiments/m35-p3a-vision/inputs"
id="$(sudo -n docker image inspect --format '{{.Id}}' "$IMAGE_TAG")"
if [[ "$id" != "$IMAGE_ID" ]]; then
  echo "vision_preprocess_golden.sh: $IMAGE_TAG is $id, not the registered $IMAGE_ID" >&2
  exit 1
fi
run() {
  sudo -n docker run --rm --network none --read-only --tmpfs /tmp --user "$(id -u):$(id -g)" \
    -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -e LLMP_REFERENCE_HOST="$(hostname -s)" \
    -v "$here:/gen:ro" "$@"
}
case "$mode" in
  large)
    mkdir -p "$out/inputs"
    run -v "$out/inputs:/out" --entrypoint python3 "$IMAGE_ID" \
      -I -B /gen/vision_preprocess_golden.py large --out-dir /out
    sha256sum "$out"/inputs/*
    ;;
  images)
    mkdir -p "$out/inputs"
    cp "$repo/docs/experiments/m35-i3-embedding-injection/inputs/shapes.png" "$out/inputs/"
    run -v "$out/inputs:/out" --entrypoint python3 "$IMAGE_ID" \
      -I -B /gen/vision_preprocess_golden.py images --out-dir /out
    sha256sum "$out"/inputs/*
    ;;
  golden)
    mkdir -p "$out/golden"
    run -v "$inputs:/inputs:ro" -v "$out/golden:/out" --entrypoint python3 "$IMAGE_ID" \
      -I -B /gen/vision_preprocess_golden.py golden --inputs /inputs --out-dir /out \
      --container "$IMAGE_TAG@$IMAGE_ID" \
      --command "tools/reference/vision_preprocess_golden.sh golden OUT"
    ;;
  jpegs)
    mkdir -p "$out/inputs"
    run -v "$out/inputs:/out" --entrypoint python3 "$IMAGE_ID" \
      -I -B /gen/vision_preprocess_golden.py jpegs --out-dir /out
    sha256sum "$out"/inputs/*
    ;;
  decode)
    mkdir -p "$out/golden"
    run -v "$inputs:/inputs:ro" -v "$out/golden:/out" --entrypoint python3 "$IMAGE_ID" \
      -I -B /gen/vision_preprocess_golden.py decode --inputs /inputs --out-dir /out \
      --container "$IMAGE_TAG@$IMAGE_ID" \
      --command "tools/reference/vision_preprocess_golden.sh decode OUT"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
