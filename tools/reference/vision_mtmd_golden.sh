#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Slice P3a's vision goldens (vision_mtmd_golden.py) from llama.cpp mtmd, on a
# Spark under `spark-job --gpu`. Every reference run is offline: --network
# none, read-only root, the archive and the inputs mounted read-only, the only
# writable mount the output directory (outside the repository and the archive).
#
#   vision_mtmd_golden.sh compile OUT                 llamacpp_mtmd_vision, built with the pinned
#                                                     SDK against the release's headers and libraries
#   vision_mtmd_golden.sh encode OUT TOWER NAME FA GPU  the tower's encoder rows of its encoder
#                                                     images, encoder flash attention FA
#                                                     (on|off|auto) on the GPU or not (GPU on|off)
#   vision_mtmd_golden.sh encode-all OUT TOWER NAME FA GPU  the same over the comparison
#                                                     images (compare.py)
#   vision_mtmd_golden.sh score OUT TOWER NAME FA TB [EFA]  the tower's two-image prompt scored,
#                                                     text flash attention FA, text decodes of TB,
#                                                     encoder flash attention EFA (default auto)
#   vision_mtmd_golden.sh pack-encoder OUT TOWER NAME [SUFFIX]  the encoder golden from run NAME
#   vision_mtmd_golden.sh pack-encoder-all OUT TOWER NAME [SUFFIX]  the same over encode-all's images
#   vision_mtmd_golden.sh pack-logits OUT TOWER NAME  the logits golden from run NAME
#   vision_mtmd_golden.sh encoder-variance OUT TOWER REF NAME...
#   vision_mtmd_golden.sh logits-variance OUT TOWER REF NAME...
#
# Copy OUT/golden/<tower>-encoder/* into docs/experiments/m35-p3a-<tower>-encoder/golden/,
# OUT/golden/<tower>-logits/* into docs/experiments/m35-p3a-<tower>-logits/golden/ and
# OUT/variance/<tower>-*.json into its variance/.
set -euo pipefail
umask 022
mode="${1:?mode}" out="$(realpath -m "${2:?OUT}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
inputs="$repo/docs/experiments/m35-p3a-vision/inputs"
inputs_repo_dir="docs/experiments/m35-p3a-vision/inputs"
archive=/mnt/llm/checkpoints/hf
ll_image="llmp-llamacpp-reference:20261103@sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b"
ll_id="sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b"
ll_pin="llama.cpp v0.6.0 d81235049384534c167caea52b85a694f6103d14 (b11429)"
ll_commit=d81235049384534c167caea52b85a694f6103d14
source_sha=6b58785f0a82898f4c3442417ff962e2d4b231b1bee5d033902ad90b27901e14
source_tar="$HOME/.cache/llmp/downloads/$source_sha/llama.cpp-$ll_commit.tar.gz"
scratch="$HOME/.local/share/llmp/llama-reference-v060"
sdk="$HOME/.local/share/llmp/sdk/aarch64-c09daba6ac31edee"
near_tie=0.05

tower() {
  case "$1" in
    gemma3)
      ckpt_repo="ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d065076c47042838c0675c602411b0dd4c"
      model=gemma-3-4b-it-qat-Q4_0.gguf mmproj=mmproj-model-f16-4B.gguf
      placeholder='<image_soft_token>'
      encoder_images=(photo.jpg tall.png) encoder_names=(photo tall)
      compare_images=(photo.jpg tall.png shapes.png) compare_names=(photo tall shapes)
      prompt=two-images.txt prompt_images=(shapes.png photo.jpg)
      ;;
    *) echo "unknown tower $1" >&2; exit 2 ;;
  esac
  ckpt="$archive/$ckpt_repo"
}

reference() {
  local run_dir="$1"; shift
  mkdir -p "$run_dir"
  sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,exec,size=8g -e HOME=/tmp --shm-size 4g --gpus all \
    -v "$ckpt:/model:ro" -v "$inputs:/inputs:ro" -v "$out/bin:/bin-llmp:ro" \
    -v "$run_dir:/out" --env LD_LIBRARY_PATH=/app \
    --entrypoint /bin-llmp/llamacpp_mtmd_vision "$ll_id" \
    --model "/model/$model" --mmproj "/model/$mmproj" --out-dir /out "$@" \
    > "$run_dir/settings.json"
  tail -n 1 "$run_dir/settings.json"
}

case "$mode" in
  compile)
    mkdir -p "$out/bin" "$out/headers"
    echo "$source_sha  $source_tar" | sha256sum -c -
    tar -xzf "$source_tar" -C "$out/headers" --strip-components=3 \
      "llama.cpp-$ll_commit/tools/mtmd/mtmd.h" "llama.cpp-$ll_commit/tools/mtmd/mtmd-helper.h"
    "$sdk/bin/clang++" --target=aarch64-linux-gnu -march=armv8-a \
      --gcc-install-dir="$sdk/gcc/aarch64-linux-gnu/lib/gcc/aarch64-linux-gnu/16" \
      -std=c++23 -O2 -Wall -Wextra -Werror -static-libstdc++ -static-libgcc \
      -I"$scratch/headers/include" -I"$scratch/headers/ggml/include" -I"$out/headers" \
      "$here/llamacpp_mtmd_vision.cc" \
      -L"$scratch/image-closure1/lib" -Wl,-rpath,/app -Wl,--allow-shlib-undefined \
      -lmtmd -lllama -lggml -lggml-base -o "$out/bin/llamacpp_mtmd_vision"
    sha256sum "$here/llamacpp_mtmd_vision.cc" "$out/headers/mtmd.h" "$out/headers/mtmd-helper.h" \
      "$out/bin/llamacpp_mtmd_vision" | tee "$out/bin/binaries.sha256"
    ;;
  encode)
    tower "${3:?TOWER}"; name="${4:?NAME}" fa="${5:?FA}" gpu="${6:?GPU}"
    args=()
    for image in "${encoder_images[@]}"; do args+=(--image "/inputs/$image"); done
    reference "$out/runs/$3/$name" "${args[@]}" --encoder-flash-attn "$fa" --encoder-gpu "$gpu"
    ;;
  encode-all)
    # The comparison set (compare.py): every image the native test checks.
    tower "${3:?TOWER}"; name="${4:?NAME}" fa="${5:?FA}" gpu="${6:?GPU}"
    args=()
    for image in "${compare_images[@]}"; do args+=(--image "/inputs/$image"); done
    reference "$out/runs/$3/$name" "${args[@]}" --encoder-flash-attn "$fa" --encoder-gpu "$gpu"
    ;;
  score)
    tower "${3:?TOWER}"; name="${4:?NAME}" fa="${5:?FA}" tb="${6:?TB}" efa="${7:-auto}"
    args=()
    for image in "${prompt_images[@]}"; do args+=(--image "/inputs/$image"); done
    reference "$out/runs/$3/$name" "${args[@]}" --prompt "/inputs/$prompt" \
      --placeholder "$placeholder" --top-k 32 --text-batch "$tb" --flash-attn "$fa" \
      --encoder-flash-attn "$efa"
    ;;
  pack-encoder|pack-encoder-all|pack-logits)
    # An optional suffix names a later gate's golden (OUT/golden/<tower>-<kind><suffix>).
    tower "${3:?TOWER}"; name="${4:?NAME}" suffix="${5:-}"
    if [[ "$mode" == pack-encoder-all ]]; then
      encoder_images=("${compare_images[@]}") encoder_names=("${compare_names[@]}")
      mode=pack-encoder
    fi
    run_dir="$out/runs/$3/$name"
    golden_dir="$out/golden/$3-${mode#pack-}$suffix"
    mkdir -p "$golden_dir"
    common=(--repo "$ckpt_repo" --files "$model" "$mmproj" --hf-root "$archive"
            --run "$run_dir" --settings "$run_dir/settings.json" --inputs-dir "$inputs"
            --inputs-repo-dir "$inputs_repo_dir" --out-dir "$golden_dir" --image "$ll_image"
            --source-pin "$ll_pin"
            --binary-sha256 "$(sha256sum "$out/bin/llamacpp_mtmd_vision" | cut -d' ' -f1)")
    if [[ "$mode" == pack-encoder ]]; then
      python3 -I -B "$here/vision_mtmd_golden.py" pack-encoder "${common[@]}" \
        --golden "$3_encoder.safetensors" --input "${encoder_images[@]}" \
        --name "${encoder_names[@]}" \
        --command "tools/reference/vision_mtmd_golden.sh pack-encoder OUT $3 $name (after: encode OUT $3 $name ...)"
    else
      python3 -I -B "$here/vision_mtmd_golden.py" pack-logits "${common[@]}" \
        --golden "$3_logits.safetensors" --input "${prompt_images[@]}" --prompt "$inputs/$prompt" \
        --command "tools/reference/vision_mtmd_golden.sh pack-logits OUT $3 $name (after: score OUT $3 $name ...)"
    fi
    ;;
  encoder-variance|logits-variance)
    t="${3:?TOWER}"; tower "$t"; ref="${4:?REF}"
    shift 4
    mkdir -p "$out/variance"
    runs=(--run "$ref=$out/runs/$t/$ref")
    for name in "$@"; do runs+=(--run "$name=$out/runs/$t/$name"); done
    if [[ "$mode" == encoder-variance ]]; then
      python3 -I -B "$here/vision_mtmd_golden.py" encoder-variance "${runs[@]}" --reference "$ref" \
        --images "${#encoder_images[@]}" \
        --width "$(python3 -c 'import json,sys; print(json.loads(open(sys.argv[1]).read().strip().splitlines()[-1])["n_embd"])' "$out/runs/$t/$ref/settings.json")" \
        --out "$out/variance/$t-encoder.json"
    else
      python3 -I -B "$here/vision_mtmd_golden.py" logits-variance "${runs[@]}" --reference "$ref" \
        --images "${#prompt_images[@]}" --near-tie "$near_tie" --out "$out/variance/$t-logits.json"
    fi
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
