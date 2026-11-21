#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Slice P4's audio goldens (audio_gemma4_golden.py) on a Spark under
# `spark-job --gpu`. Every reference run is offline: --network none, a
# read-only root, the archive and the inputs mounted read-only, the only
# writable mount the run's output directory (outside the repository).
#
#   audio_gemma4_golden.sh clips OUT              Kokoro's clips into OUT/clips (copy them into
#                                                 docs/experiments/m35-p4-audio/inputs/)
#   audio_gemma4_golden.sh resample OUT NAME      soxr VHQ and scipy resample_poly of the 24 kHz
#                                                 clips and the synthetic signals
#   audio_gemma4_golden.sh hf-encode OUT NAME [DEVICE] [DTYPE]
#                                                 transformers' feature extractor and audio
#                                                 tower on the 16 kHz clips
#   audio_gemma4_golden.sh rates OUT NAME         the 24 kHz clips at 44.1 and 48 kHz, and every
#                                                 rate's 16 kHz by the reference pipeline (soxr HQ)
#   audio_gemma4_golden.sh hf-transcribe OUT NAME DTYPE RATES_RUN [INSTRUCTION [HISTORY]]
#                                                 transformers' whole model: teacher-forced
#                                                 transcript scores and greedy transcripts;
#                                                 INSTRUCTION short (default) or card (the model
#                                                 card's ASR prompt, before the clip); HISTORY an
#                                                 earlier turn's clip (inputs/), whose ground
#                                                 truth answers it: then the input is library
#   audio_gemma4_golden.sh long-clip OUT NAME     garden, 0.5 s of silence and forecast as one WAV
#   audio_gemma4_golden.sh resamplers OUT NAME    lights and library at 24/44.1/48 kHz, each at 16 kHz
#                                                 by soxr HQ, soxr VHQ and resample_poly (F32)
#   audio_gemma4_golden.sh hf-score OUT NAME DTYPE INSTRUCTION SRC_RUN KIND
#                                                 hf-transcribe on SRC_RUN's six <clip>.<rate>.KIND.f32
#                                                 (a resampler's 16 kHz: resamplers' or llmp16's)
#   audio_gemma4_golden.sh mtmd-transcribe OUT NAME LONG_RUN
#                                                 llama.cpp's llama-mtmd-cli greedy transcript of
#                                                 that clip with the card's prompt (Q8_0)
#   audio_gemma4_golden.sh resample16 OUT NAME   the 24 kHz clips at 16 kHz by soxr VHQ and HQ and
#                                                 resample_poly (F32), for the resampler gate v2
#   audio_gemma4_golden.sh hf-encode-resampled OUT NAME RESAMPLE16_RUN
#                                                 transformers' tower on those (F32, CUDA)
#   audio_gemma4_golden.sh mtmd-encode OUT NAME FA GPU
#                                                 llama.cpp mtmd's audio rows (gemma4a), encoder
#                                                 flash attention FA, on the GPU or not; needs
#                                                 `vision_mtmd_golden.sh compile OUT` first
#   audio_gemma4_golden.sh pack-hf OUT LABEL=NAME...      the encoder golden of hf-encode runs
#   audio_gemma4_golden.sh pack-resample OUT NAME         the resampler golden
#   audio_gemma4_golden.sh pack-mtmd OUT LABEL=NAME...    the mtmd rows' golden
#   audio_gemma4_golden.sh pack-hft OUT LABEL=NAME...     hf-transcribe runs' golden (P4b);
#                                                         pack-hft2 the card-prompt runs', pack-hft3
#                                                         the re-gate's runs on our resampling,
#                                                         pack-hft4 the multi-sample spread's arms
#                                                         (hf-spread runs; labels <prompt>.<arm>)
#
# Goldens land in OUT/golden/<what>/; copy each provenance.json into
# docs/experiments/m35-p4-audio/golden/<what>/ and keep the golden itself on
# the Spark under ~/.local/share/llmp/references/m35-p4/<what>/golden/.
set -euo pipefail
umask 022
mode="${1:?mode}" out="$(realpath -m "${2:?OUT}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
inputs="$repo/docs/experiments/m35-p4-audio/inputs"
archive=/mnt/llm/checkpoints/hf
hf_image="llmp-hf-reference:20261103@sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b"
hf_id="sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b"
tts_image="llmp-tts-reference:20261103@sha256:5ee17aa5009907e14c9d982b739622c6360ae2117790a86d2d3b0b9b25a42437"
tts_id="sha256:5ee17aa5009907e14c9d982b739622c6360ae2117790a86d2d3b0b9b25a42437"
ll_image="llmp-llamacpp-reference:20261103@sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b"
ll_id="sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b"
ll_pin="llama.cpp v0.6.0 d81235049384534c167caea52b85a694f6103d14 (b11429)"
hf_repo="google/gemma-4-E4B-it@ee0ef6023621cff504d758262d4e04895a5af4a2"
gguf_repo="unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3"
gguf_model=gemma-4-E4B-it-Q8_0.gguf
gguf_mmproj=mmproj-BF16.gguf
kokoro_repo="hexgrad/Kokoro-82M@f3ff3571791e39611d31c381e3a41a3af07b4987"
# The encoder's clips: four of Kokoro's, and garden, half a second of silence
# and forecast as one clip longer than a 30 s window.
clips=(lights.wav library.wav forecast.wav garden.wav)
long_clip=garden.wav+forecast.wav
# The resampler's sources (24 kHz).
sources=(lights.24k.wav library.24k.wav)

docker_run() {  # IMAGE_ID RUN_DIR [docker args...] -- [python args...]
  local id="$1" run_dir="$2"; shift 2
  mkdir -p "$run_dir"
  local extra=()
  while [[ "$1" != -- ]]; do extra+=("$1"); shift; done
  shift
  sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,exec,size=8g -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
    -e HF_HUB_OFFLINE=1 --shm-size 4g --gpus all -v "$inputs:/inputs:ro" -v "$here:/gen:ro" \
    -v "$run_dir:/out" "${extra[@]}" --entrypoint python3 "$id" -I -B /gen/audio_gemma4_golden.py \
    "$@"
}

case "$mode" in
  clips)
    mkdir -p "$out"
    docker_run "$tts_id" "$out/clips" -v "$archive/$kokoro_repo:/kokoro:ro" -- \
      clips --kokoro /kokoro --out-dir /out | tee "$out/clips.log"
    ;;
  spread-clips)
    # The multi-sample spread's twelve clips (SPREAD_CLIPS): copy OUT/spread-clips/*.wav (16 kHz)
    # and transcripts.json into docs/experiments/m35-p4-audio/inputs/spread/.
    mkdir -p "$out"
    docker_run "$tts_id" "$out/spread-clips" -v "$archive/$kokoro_repo:/kokoro:ro" -- \
      clips --kokoro /kokoro --out-dir /out --set spread | tee "$out/spread-clips.log"
    ;;
  hf-spread)
    # One arm of the spread (hf-transcribe on the twelve spread clips): NAME DTYPE ATTN PROMPT.
    name="${3:?NAME}" dtype="${4:?DTYPE}" attn="${5:?ATTN}" instruction="${6:?short|card}"
    args=()
    for i in 01 02 03 04 05 06 07 08 09 10 11 12; do args+=("/inputs/spread/sp$i.wav"); done
    docker_run "$hf_id" "$out/runs/$name" -v "$archive/$hf_repo:/hf:ro" -- hf-transcribe \
      --model-dir /hf --out-dir /out --device cuda --dtype "$dtype" --attn "$attn" \
      --transcripts /inputs/spread/transcripts.json --instruction "$instruction" \
      --input "${args[@]}" | tail -n 1
    ;;
  resample)
    name="${3:?NAME}"
    args=()
    for clip in "${sources[@]}"; do args+=("/inputs/$clip"); done
    docker_run "$tts_id" "$out/runs/$name" -- resample --out-dir /out --input "${args[@]}" \
      | tail -n 1
    ;;
  rates)
    # P4b's resampled inputs (44.1/48 kHz of the 24 kHz clips) and the
    # reference pipeline's 16 kHz (soxr HQ) of every source rate.
    name="${3:?NAME}"
    args=()
    for clip in "${sources[@]}"; do args+=("/inputs/$clip"); done
    docker_run "$tts_id" "$out/runs/$name" -- rates --out-dir /out --input "${args[@]}" | tail -n 1
    ;;
  hf-transcribe)
    # P4b's score and transcription references: the clips at 16 kHz, and the
    # 24/44.1/48 kHz sources as the reference pipeline resamples them.
    name="${3:?NAME}" dtype="${4:?DTYPE}" rates_run="${5:?RATES_RUN}"
    instruction="${6:-short}" history="${7:-}"
    args=()
    extra=(--instruction "$instruction")
    if [[ -n "$history" ]]; then
      # The follow-up case: one earlier turn, then library.
      args=(/inputs/library.wav)
      extra+=(--history "/inputs/$history")
    else
      for clip in "${clips[@]}"; do args+=("/inputs/$clip"); done
      for clip in lights library; do
        for rate in 24000 44100 48000; do args+=("/rates/$clip.$rate.hq16.f32"); done
      done
    fi
    docker_run "$hf_id" "$out/runs/$name" -v "$archive/$hf_repo:/hf:ro" \
      -v "$out/runs/$rates_run:/rates:ro" -- hf-transcribe --model-dir /hf --out-dir /out \
      --device cuda --dtype "$dtype" --transcripts /inputs/transcripts.json "${extra[@]}" \
      --input "${args[@]}"
    ;;
  resamplers)
    name="${3:?NAME}"
    args=()
    for clip in lights library; do
      for r in 24k 44k 48k; do args+=("/inputs/$clip.$r.wav"); done
    done
    docker_run "$tts_id" "$out/runs/$name" -- resamplers --out-dir /out --input "${args[@]}" \
      | tail -n 1
    ;;
  hf-score)
    name="${3:?NAME}" dtype="${4:?DTYPE}" instruction="${5:?INSTRUCTION}"
    src="${6:?SRC_RUN}" kind="${7:?KIND}"
    args=()
    for clip in lights library; do
      for rate in 24000 44100 48000; do args+=("/src/$clip.$rate.$kind.f32"); done
    done
    docker_run "$hf_id" "$out/runs/$name" -v "$archive/$hf_repo:/hf:ro" \
      -v "$out/runs/$src:/src:ro" -- hf-transcribe --model-dir /hf --out-dir /out \
      --device cuda --dtype "$dtype" --transcripts /inputs/transcripts.json \
      --instruction "$instruction" --input "${args[@]}"
    ;;
  long-clip)
    name="${3:?NAME}"
    docker_run "$tts_id" "$out/runs/$name" -- long-clip --out-dir /out \
      --input "/inputs/${long_clip//+/+/inputs/}" | tail -n 1
    ;;
  mtmd-transcribe)
    # The 41.5 s clip through llama.cpp's own CLI (two 30 s chunks in one
    # <|audio>...<audio|> wrap, mtmd.cpp), greedy, the card's prompt before
    # the clip (the marker after the text).
    name="${3:?NAME}" long_run="${4:?LONG_RUN}"
    run_dir="$out/runs/$name"
    mkdir -p "$run_dir"
    prompt="$(python3 -I -c 'import importlib.util as u, sys
s = u.spec_from_file_location("g", sys.argv[1]); m = u.module_from_spec(s); s.loader.exec_module(m)
print(m.CARD_ASR, end="")' "$here/audio_gemma4_golden.py")<__media__>"
    sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=8g -e HOME=/tmp --shm-size 4g --gpus all \
      -v "$archive/$gguf_repo:/model:ro" -v "$out/runs/$long_run:/clip:ro" -v "$run_dir:/out" \
      --env LD_LIBRARY_PATH=/app --entrypoint /app/llama-mtmd-cli "$ll_id" \
      -m "/model/$gguf_model" --mmproj "/model/$gguf_mmproj" --audio /clip/garden+forecast.wav \
      -p "$prompt" --jinja --temp 0 -n 256 --seed 0 -c 8192 > "$run_dir/transcript.txt" \
      2> "$run_dir/mtmd.log"
    printf '%s\n' "$ll_pin" > "$run_dir/pin.txt"
    cat "$run_dir/transcript.txt"
    ;;
  resample16)
    # v2 (after the v1 resampled-path check failed): the 24 kHz clips by
    # three reference resamplers, encoded by hf-encode-resampled.
    name="${3:?NAME}"
    args=()
    for clip in "${sources[@]}"; do args+=("/inputs/$clip"); done
    docker_run "$tts_id" "$out/runs/$name" -- resample16 --out-dir /out --input "${args[@]}" \
      | tail -n 1
    ;;
  hf-encode-resampled)
    name="${3:?NAME}" from="${4:?RESAMPLE16_RUN}"
    args=()
    for clip in lights library; do
      for kind in soxr_vhq soxr_hq poly; do args+=("/resampled/$clip.$kind.f32"); done
    done
    docker_run "$hf_id" "$out/runs/$name" -v "$archive/$hf_repo:/hf:ro" \
      -v "$out/runs/$from:/resampled:ro" -- encode --model-dir /hf --out-dir /out --device cuda \
      --dtype float32 --input "${args[@]}" | tail -n 1
    ;;
  hf-encode)
    name="${3:?NAME}" device="${4:-cuda}" dtype="${5:-float32}"
    args=()
    for clip in "${clips[@]}"; do args+=("/inputs/$clip"); done
    args+=("/inputs/${long_clip//+/+/inputs/}")
    docker_run "$hf_id" "$out/runs/$name" -v "$archive/$hf_repo:/hf:ro" -- \
      encode --model-dir /hf --out-dir /out --device "$device" --dtype "$dtype" \
      --input "${args[@]}" | tail -n 1
    ;;
  mtmd-encode)
    name="${3:?NAME}" fa="${4:?FA}" gpu="${5:?GPU}"
    run_dir="$out/runs/$name"
    mkdir -p "$run_dir"
    args=()
    for clip in "${clips[@]}"; do args+=(--image "/inputs/$clip"); done
    sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=8g -e HOME=/tmp --shm-size 4g --gpus all \
      -v "$archive/$gguf_repo:/model:ro" -v "$inputs:/inputs:ro" \
      -v "$out/bin:/bin-llmp:ro" -v "$run_dir:/out" --env LD_LIBRARY_PATH=/app \
      --entrypoint /bin-llmp/llamacpp_mtmd_vision "$ll_id" \
      --model "/model/$gguf_model" --mmproj "/model/$gguf_mmproj" --out-dir /out "${args[@]}" \
      --encoder-flash-attn "$fa" --encoder-gpu "$gpu" > "$run_dir/settings.json"
    tail -n 1 "$run_dir/settings.json"
    ;;
  pack-hf|pack-mtmd|pack-resample|pack-hft|pack-hft2|pack-hft3|pack-hft4)
    what="${mode#pack-}"
    shift 2
    golden_dir="$out/golden/$what"
    rm -rf "$golden_dir"
    mkdir -p "$golden_dir"
    runs=()
    if [[ "$what" == resample ]]; then
      runs=(--run "resample=/runs/${1:?NAME}")
    else
      for spec in "$@"; do runs+=(--run "${spec%%=*}=/runs/${spec#*=}"); done
    fi
    case "$what" in
      hf) image="$hf_image" pin="transformers==5.22.1 (llmp-hf-reference:20261103): models/gemma4 Gemma4AudioFeatureExtractor, Gemma4AudioModel, Gemma4MultimodalEmbedder"
          ckpt=(--repo "$hf_repo" --files config.json processor_config.json model.safetensors
                --verify config.json processor_config.json)
          ins=("${clips[@]/#/\/inputs\/}") ;;
      hft|hft2|hft3|hft4) image="$hf_image" pin="transformers==5.22.1 (llmp-hf-reference:20261103): models/gemma4 Gemma4ForConditionalGeneration, Gemma4Processor"
           ckpt=(--repo "$hf_repo" --files config.json processor_config.json model.safetensors
                 tokenizer.json tokenizer_config.json chat_template.jinja
                 --verify config.json processor_config.json tokenizer.json tokenizer_config.json
                 chat_template.jinja)
           ins=("${clips[@]/#/\/inputs\/}" /inputs/transcripts.json)
           repo_dir=docs/experiments/m35-p4-audio/inputs
           if [[ "$what" == hft4 ]]; then  # the multi-sample spread's twelve clips
             ins=(/inputs/spread/sp{01..12}.wav /inputs/spread/transcripts.json)
             repo_dir=docs/experiments/m35-p4-audio/inputs/spread
           fi ;;
      mtmd) image="$ll_image" pin="$ll_pin"
            ckpt=(--repo "$gguf_repo" --files "$gguf_model" "$gguf_mmproj")
            ins=("${clips[@]/#/\/inputs\/}") ;;
      resample) image="$tts_image" pin="soxr and scipy in llmp-tts-reference:20261103"
                ckpt=()
                ins=()
                for clip in "${sources[@]}"; do ins+=("/inputs/$clip"); done ;;
    esac
    hf_mount=()
    [[ ${#ckpt[@]} -gt 0 ]] && hf_mount=(-v "$archive:/archive:ro") && ckpt+=(--hf-root /archive)
    sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=1g -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
      -e LLMP_REFERENCE_HOST="$(hostname)" -v "$inputs:/inputs:ro" -v "$here:/gen:ro" \
      -v "$out/runs:/runs:ro" -v "$golden_dir:/out" "${hf_mount[@]}" --entrypoint python3 "$hf_id" \
      -I -B /gen/audio_gemma4_golden.py pack "${runs[@]}" --out-dir /out \
      --golden "audio_$what.safetensors" --image "$image" --source-pin "$pin" "${ckpt[@]}" \
      --inputs "${ins[@]}" --inputs-repo-dir "${repo_dir:-docs/experiments/m35-p4-audio/inputs}" --command "tools/reference/audio_gemma4_golden.sh $mode OUT $*"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
