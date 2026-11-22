#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Slice AUDIO-3's combined image + audio teacher-forced reference
# (mixed_gemma4_golden.py) on a Spark under `spark-job --gpu-functional`.
# Every run is offline: --network none, a read-only root, the archive and the
# inputs mounted read-only, the only writable mount the run's output
# directory (outside the repository).
#
#   mixed_gemma4_golden.sh hf-mixed OUT NAME DTYPE [ANSWERS_RUN]
#                              transformers' whole model on the ten (image, clip) samples; without
#                              ANSWERS_RUN it generates the greedy answers (the F32 arm), with it
#                              it teacher-forces run ANSWERS_RUN's answers
#   mixed_gemma4_golden.sh pack OUT LABEL=NAME...    the arms' golden (labels f32, f32b, bf16)
#
# The golden lands in OUT/golden/mixed/; copy its provenance.json into
# docs/experiments/m35-audio3/golden/mixed/ and keep the golden itself on the
# Spark under ~/.local/share/llmp/references/m35-audio3/mixed/golden/.
set -euo pipefail
umask 022
mode="${1:?mode}" out="$(realpath -m "${2:?OUT}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
audio_inputs="$repo/docs/experiments/m35-p4-audio/inputs"
vision_inputs="$repo/docs/experiments/m35-p3a-vision/inputs"
archive=/mnt/llm/checkpoints/hf
hf_image="llmp-hf-reference:20261103@sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b"
hf_id="sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b"
hf_repo="google/gemma-4-E4B-it@ee0ef6023621cff504d758262d4e04895a5af4a2"

case "$mode" in
  hf-mixed)
    name="${3:?NAME}" dtype="${4:?DTYPE}" answers="${5:-}"
    run_dir="$out/runs/$name"
    mkdir -p "$run_dir"
    extra=() args=()
    if [[ -n "$answers" ]]; then
      extra=(-v "$out/runs/$answers:/answers:ro")
      args=(--answers /answers)
    fi
    sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=8g -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
      -e HF_HUB_OFFLINE=1 --shm-size 4g --gpus all -v "$archive/$hf_repo:/hf:ro" \
      -v "$audio_inputs:/inputs:ro" -v "$vision_inputs:/vinputs:ro" -v "$here:/gen:ro" \
      -v "$run_dir:/out" "${extra[@]}" --entrypoint python3 "$hf_id" -I -B \
      /gen/mixed_gemma4_golden.py hf-mixed --model-dir /hf --out-dir /out --device cuda \
      --dtype "$dtype" --images /vinputs --clips /inputs "${args[@]}"
    ;;
  pack)
    shift 2
    golden_dir="$out/golden/mixed"
    rm -rf "$golden_dir"
    mkdir -p "$golden_dir"
    runs=()
    for spec in "$@"; do runs+=(--run "${spec%%=*}=/runs/${spec#*=}"); done
    images=(photo.jpg shapes.png small.png tall.png wide.png)
    clips=(lights.wav library.wav garden.wav forecast.wav)
    ins=() dirs=()
    for f in "${images[@]}"; do
      ins+=("/vinputs/$f"); dirs+=(docs/experiments/m35-p3a-vision/inputs)
    done
    for f in "${clips[@]}"; do
      ins+=("/inputs/$f"); dirs+=(docs/experiments/m35-p4-audio/inputs)
    done
    for i in 01 02 03 04 05 06; do
      ins+=("/inputs/spread/sp$i.wav"); dirs+=(docs/experiments/m35-p4-audio/inputs/spread)
    done
    sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=1g -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
      -e LLMP_REFERENCE_HOST="$(hostname)" -v "$audio_inputs:/inputs:ro" \
      -v "$vision_inputs:/vinputs:ro" -v "$here:/gen:ro" -v "$out/runs:/runs:ro" \
      -v "$golden_dir:/out" -v "$archive:/archive:ro" --entrypoint python3 "$hf_id" \
      -I -B /gen/mixed_gemma4_golden.py pack "${runs[@]}" --out-dir /out \
      --golden audio3_mixed.safetensors --image "$hf_image" \
      --source-pin "transformers==5.22.1 (llmp-hf-reference:20261103): models/gemma4 Gemma4ForConditionalGeneration, Gemma4Processor" \
      --repo "$hf_repo" --files config.json processor_config.json model.safetensors \
      tokenizer.json tokenizer_config.json chat_template.jinja \
      --verify config.json processor_config.json tokenizer.json tokenizer_config.json chat_template.jinja \
      --hf-root /archive --inputs "${ins[@]}" --inputs-repo-dirs "${dirs[@]}" \
      --command "tools/reference/mixed_gemma4_golden.sh pack OUT $*"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
