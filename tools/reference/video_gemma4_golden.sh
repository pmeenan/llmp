#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# The video reference for slice P5 (video_gemma4_golden.py), in the pinned
# images, on a Spark (the HF image lives there):
#
#   video_gemma4_golden.sh inputs OUT   # clips -> OUT/inputs (media image)
#   video_gemma4_golden.sh events OUT   # P5b's G4 clips -> OUT/inputs (media image)
#   video_gemma4_golden.sh vfr OUT      # P5b's variable-rate WebM and PyAV's rate -> OUT/vfr
#   video_gemma4_golden.sh decode OUT   # PyAV decode -> OUT/decoded (media image)
#   video_gemma4_golden.sh golden OUT   # transformers -> OUT/golden (HF image)
#   video_gemma4_golden.sh hf-score OUT DTYPE CLIP...  # G4: the HF forward teacher-forced
#       on the BF16 greedy reply -> OUT/score (HF image, GPU; bfloat16 first, then float32)
#
# OUT/golden/index.json goes to docs/experiments/m35-p5-video/golden/; the
# PNGs and ids stay on the Sparks under
# ~/.local/share/llmp/references/m35-p5/golden/. The committed MediaIn clips
# (tests/unit/data/media/inputs/video) are seeded into OUT/inputs.
set -euo pipefail
umask 022
mode="${1:?mode}" out="$(realpath -m "${2:?OUT}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
media_tag="llmp-media-reference:20261114"
media_id="sha256:4b16784e573375e787c5b1aa1cb5aa17e465ca23ed0a3eeb84fa9cda2a527102"
hf_tag="llmp-hf-reference:20261103"
hf_id="sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b"
# HF_REPO overrides the checkpoint (P5b scores 31B with
# google/gemma-4-31B-it@842da3794eaa0b77d5f08bae87a17459d91ff475).
hf_repo="${HF_REPO:-google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52}"
archive=/mnt/llm/checkpoints/hf
check() {
  local id
  id="$(sudo -n docker image inspect --format '{{.Id}}' "$1")"
  [[ "$id" == "$2" ]] || { echo "video_gemma4_golden.sh: $1 is $id, not $2" >&2; exit 1; }
}
run() {
  sudo -n docker run --rm --network none --read-only --tmpfs /tmp --user "$(id -u):$(id -g)" \
    -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -e HF_HUB_OFFLINE=1 -v "$here:/gen:ro" "$@"
}
case "$mode" in
  inputs)
    check "$media_tag" "$media_id"
    mkdir -p "$out/inputs"
    run -v "$repo/tests/unit/data/media/inputs/video:/seed:ro" -v "$out/inputs:/out" \
      --entrypoint python3 "$media_id" -I -B /gen/video_gemma4_golden.py inputs --out-dir /out --seed-dir /seed
    ;;
  events)
    check "$media_tag" "$media_id"
    mkdir -p "$out/inputs"
    run -v "$out/inputs:/out" --entrypoint python3 "$media_id" -I -B /gen/video_gemma4_golden.py \
      events --out-dir /out
    ;;
  vfr)
    check "$media_tag" "$media_id"
    mkdir -p "$out/vfr"
    run -v "$out:/out" --entrypoint python3 "$media_id" -I -B /gen/video_gemma4_golden.py \
      vfr --out-dir /out
    ;;
  decode)
    check "$media_tag" "$media_id"
    mkdir -p "$out/decoded"
    run -v "$out/inputs:/inputs:ro" -v "$out/decoded:/out" --entrypoint python3 "$media_id" \
      -I -B /gen/video_gemma4_golden.py decode --inputs /inputs --out-dir /out
    ;;
  golden)
    check "$hf_tag" "$hf_id"
    mkdir -p "$out/golden"
    run -v "$archive/${hf_repo}:/hf:ro" -v "$out/decoded:/decoded:ro" -v "$out/golden:/out" \
      --entrypoint python3 "$hf_id" -I -B /gen/video_gemma4_golden.py golden --decoded /decoded \
      --model-dir /hf --out-dir /out --container "$hf_tag@$hf_id ($hf_repo)" \
      --command "tools/reference/video_gemma4_golden.sh golden OUT"
    ;;
  hf-score)
    check "$hf_tag" "$hf_id"
    dtype="${3:?DTYPE}"
    shift 3
    mkdir -p "$out/score" "$out/offload"
    # Extra arguments before the clips (--reply-tokens N, --max-gpu-gib N) pass through.
    run --gpus all --shm-size 4g -v "$archive/${hf_repo}:/hf:ro" -v "$out/decoded:/decoded:ro" \
      -v "$out/score:/out" -v "$out/offload:/offload" --entrypoint python3 "$hf_id" -I -B /gen/video_gemma4_golden.py hf-score \
      --decoded /decoded --model-dir /hf --out-dir /out --dtype "$dtype" \
      --container "$hf_tag@$hf_id ($hf_repo)" "$@"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
