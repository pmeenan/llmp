#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Slice P6a-2c's Qwen3-TTS talker and code-predictor references (qwen3_tts_talker_golden.py) on a
# Spark under `spark-job --gpu-functional --mem 24G`, offline: --network none, a read-only root,
# the archive and the inputs mounted read-only, the only writable mount the run's output.
#
#   qwen3_tts_talker_golden.sh forced OUT NAME
#       F32 greedy frames of the four clips, then teacher-forced F32 and BF16 talker and code
#       predictor logits: OUT/runs/NAME/
#
#   qwen3_tts_talker_golden.sh e2e OUT NAME
#       F32 and BF16 greedy generation and decode of the four clips, Whisper's transcripts and the
#       BF16-vs-F32 log-mel distance: OUT/runs/NAME/e2e.json (`--gpu-functional --mem 32G`)
#   qwen3_tts_talker_golden.sh time OUT NAME
#       the speed comparator, BF16 generate and decode at C1, C2 and C4 (`spark-job --gpu`)
#   qwen3_tts_talker_golden.sh score OUT NAME E2E_RUN OURS_DIR
#       our waveforms (OURS_DIR/<clip>.<tag>.wav.f32) against the e2e run: OUT/runs/NAME/score.json
#
# Keep OUT on the Spark (~/.local/share/llmp/references/m35-p6a/); copy provenance.json and
# summary.json into docs/experiments/m35-p6a-qwen3-tts/golden/talker-forced/.
set -euo pipefail
umask 022
mode="${1:?mode}" out="$(realpath -m "${2:?OUT}")" name="${3:?NAME}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
inputs="$(cd "$here/../../docs/experiments/m35-p6a-qwen3-tts/inputs" && pwd)"
archive=/mnt/llm/checkpoints/hf
tts_image="llmp-tts-reference:20261103@sha256:5ee17aa5009907e14c9d982b739622c6360ae2117790a86d2d3b0b9b25a42437"
tts_id="sha256:5ee17aa5009907e14c9d982b739622c6360ae2117790a86d2d3b0b9b25a42437"
talker="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice@85e237c12c027371202489a0ec509ded67b5e4b5"
run_dir="$out/runs/$name"
mkdir -p "$run_dir"

docker_run() {  # [docker args...] -- [python args...]
  local extra=()
  while [[ "$1" != -- ]]; do extra+=("$1"); shift; done
  shift
  sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,exec,size=8g -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
    -e HF_HUB_OFFLINE=1 -e LLMP_REFERENCE_HOST="$(hostname)" --shm-size 4g --gpus all \
    -v "$archive:/archive:ro" -v "$here:/gen:ro" -v "$inputs:/inputs:ro" -v "$run_dir:/out" \
    "${extra[@]}" --entrypoint python3 "$tts_id" -I -B /gen/qwen3_tts_talker_golden.py "$@"
}

case "$mode" in
  e2e|time)
    docker_run -- "$mode" --talker "/archive/$talker" --inputs /inputs --out-dir /out \
      --image "$tts_image" --command "tools/reference/qwen3_tts_talker_golden.sh $mode OUT $name" \
      | tee "$run_dir/$mode.log"
    ;;
  score)
    e2e_run="${4:?E2E_RUN}" ours="$(realpath "${5:?OURS_DIR}")"
    docker_run -v "$out/runs/$e2e_run:/truth:ro" -v "$ours:/ours:ro" -- score --truth /truth \
      --ours /ours --out-dir /out | tee "$run_dir/score.log"
    ;;
  forced)
    sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=8g -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
      -e HF_HUB_OFFLINE=1 -e LLMP_REFERENCE_HOST="$(hostname)" --shm-size 4g --gpus all \
      -v "$archive:/archive:ro" -v "$here:/gen:ro" -v "$inputs:/inputs:ro" -v "$run_dir:/out" \
      --entrypoint python3 "$tts_id" -I -B /gen/qwen3_tts_talker_golden.py forced \
      --talker "/archive/$talker" --inputs /inputs --out-dir /out --image "$tts_image" \
      --command "tools/reference/qwen3_tts_talker_golden.sh forced OUT $name" \
      | tee "$run_dir/forced.log"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
