#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Slice P6a's Qwen3-TTS 12 Hz codec-decoder references (qwen3_tts_codec_golden.py) on a Spark
# under `spark-job --gpu-functional --mem 24G`. Every reference run is offline: --network none,
# a read-only root, the archive and the inputs mounted read-only, the only writable mount the
# run's output directory (outside the repository).
#
#   qwen3_tts_codec_golden.sh codes OUT NAME
#       four English clips' codec codes (0.6B-CustomVoice, BF16, seed 0): OUT/runs/NAME/
#   qwen3_tts_codec_golden.sh decode OUT NAME CODES_RUN DEVICE DTYPE
#       Qwen3TTSTokenizerV2Decoder.forward of that run's codes, DEVICE cpu|cuda, DTYPE
#       float32|bfloat16 (TF32 off for float32): OUT/runs/NAME/<clip>.wav.f32
#   qwen3_tts_codec_golden.sh spread OUT NAME RUN_A RUN_B...
#       SNR, max abs diff and log-mel distance between the decode runs: OUT/runs/NAME/spread.json
#   qwen3_tts_codec_golden.sh time OUT NAME CODES_RUN
#       the speed comparator: F32 CUDA forward times (TF32 off), warm, median of 5, under
#       `spark-job --gpu` (exclusive): OUT/runs/NAME/time.json
#
# Keep OUT on the Spark (~/.local/share/llmp/references/m35-p6a/); copy provenance.json and
# spread.json (and, if each is under 64 KiB, the codes) into docs/experiments/m35-p6a-qwen3-tts/.
set -euo pipefail
umask 022
mode="${1:?mode}" out="$(realpath -m "${2:?OUT}")" name="${3:?NAME}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
archive=/mnt/llm/checkpoints/hf
tts_image="llmp-tts-reference:20261103@sha256:5ee17aa5009907e14c9d982b739622c6360ae2117790a86d2d3b0b9b25a42437"
tts_id="sha256:5ee17aa5009907e14c9d982b739622c6360ae2117790a86d2d3b0b9b25a42437"
talker="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice@85e237c12c027371202489a0ec509ded67b5e4b5"
tokenizer="Qwen/Qwen3-TTS-Tokenizer-12Hz@7dd38ad4e9bad454aae9cd937d0cd577604fe229"
run_dir="$out/runs/$name"
mkdir -p "$run_dir"

docker_run() {  # [docker args...] -- [python args...]
  local extra=()
  while [[ "$1" != -- ]]; do extra+=("$1"); shift; done
  shift
  sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,exec,size=8g -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
    -e HF_HUB_OFFLINE=1 -e LLMP_REFERENCE_HOST="$(hostname)" --shm-size 4g --gpus all \
    -v "$archive:/archive:ro" -v "$here:/gen:ro" -v "$run_dir:/out" "${extra[@]}" \
    --entrypoint python3 "$tts_id" -I -B /gen/qwen3_tts_codec_golden.py "$@"
}

case "$mode" in
  codes)
    docker_run -- codes --talker "/archive/$talker" --out-dir /out --image "$tts_image" \
      --command "tools/reference/qwen3_tts_codec_golden.sh codes OUT $name" | tee "$run_dir/codes.log"
    ;;
  decode)
    codes_run="${4:?CODES_RUN}" device="${5:?DEVICE}" dtype="${6:?DTYPE}"
    docker_run -v "$out/runs/$codes_run:/codes:ro" -- decode --tokenizer "/archive/$tokenizer" \
      --codes-dir /codes --out-dir /out --device "$device" --dtype "$dtype" --image "$tts_image" \
      --command "tools/reference/qwen3_tts_codec_golden.sh decode OUT $name $codes_run $device $dtype" \
      | tee "$run_dir/decode.log"
    ;;
  time)
    codes_run="${4:?CODES_RUN}"
    docker_run -v "$out/runs/$codes_run:/codes:ro" -- time --tokenizer "/archive/$tokenizer" \
      --codes-dir /codes --out-dir /out | tee "$run_dir/time.log"
    ;;
  spread)
    shift 3
    mounts=() runs=()
    for r in "$@"; do mounts+=(-v "$out/runs/$r:/runs/$r:ro"); runs+=("/runs/$r"); done
    docker_run "${mounts[@]}" -- spread --run "${runs[@]}" --out-dir /out | tee "$run_dir/spread.log"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
