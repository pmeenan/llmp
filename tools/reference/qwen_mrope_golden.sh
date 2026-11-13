#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Slice P3b-1's M-RoPE goldens from llama.cpp mtmd (llamacpp_mtmd_mrope.cc):
# Qwen3.8-27B's Q4_K_M text model with its archived BF16 mmproj (Qwen3-VL's
# qwen3vl_merger tower), two images in a chat prompt, the teacher-forced
# scores of its text rows and the images' encoder rows. On a Spark under
# `spark-job --gpu`. Every reference run is offline: --network none,
# read-only root, the archive and the inputs mounted read-only, the only
# writable mount the output directory (outside the repository and the
# archive).
#
#   qwen_mrope_golden.sh compile OUT              llamacpp_mtmd_mrope, built with the pinned SDK
#                                                 against the release's headers and libraries
#   qwen_mrope_golden.sh score OUT NAME FA TB     the prompt scored, text flash attention FA
#                                                 (on|off|auto), text decodes of TB rows
#   qwen_mrope_golden.sh pack OUT NAME            the encoder and logits goldens from run NAME
#                                                 (OUT/golden/qwen38-{encoder,logits}/)
#   qwen_mrope_golden.sh logits-variance OUT REF NAME...  mtmd's own spread against run REF
#
# Copy OUT/golden/qwen38-logits/* into docs/experiments/m35-p3b1-mrope/golden/,
# OUT/golden/qwen38-encoder/* into docs/experiments/m35-p3b1-mrope-encoder/golden/
# and OUT/variance/qwen38-logits.json into m35-p3b1-mrope/variance/.
set -euo pipefail
umask 022
mode="${1:?mode}" out="$(realpath -m "${2:?OUT}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
images_dir="$repo/docs/experiments/m35-p3a-vision/inputs"
images_repo_dir="docs/experiments/m35-p3a-vision/inputs"
prompt_dir="$repo/docs/experiments/m35-p3b1-mrope/inputs"
prompt_repo_dir="docs/experiments/m35-p3b1-mrope/inputs"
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
ckpt_repo="ggml-org/Qwen3.8-27B-GGUF@71bc7b627595dc8a91039addd9c791ae548d6747"
ckpt="$archive/$ckpt_repo"
model=Qwen3.8-27B-Q4_K_M.gguf mmproj=mmproj-Qwen3.8-27B-BF16.gguf
placeholder='<|image_pad|>'
prompt=two-images-qwen.txt prompt_images=(shapes.png photo.jpg) image_names=(shapes photo)
binary=llamacpp_mtmd_mrope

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
      "$here/$binary.cc" \
      -L"$scratch/image-closure1/lib" -Wl,-rpath,/app -Wl,--allow-shlib-undefined \
      -lmtmd -lllama -lggml -lggml-base -o "$out/bin/$binary"
    sha256sum "$here/$binary.cc" "$out/headers/mtmd.h" "$out/headers/mtmd-helper.h" \
      "$out/bin/$binary" | tee "$out/bin/binaries.sha256"
    ;;
  score)
    name="${3:?NAME}" fa="${4:?FA}" tb="${5:?TB}"
    run_dir="$out/runs/qwen38/$name"
    mkdir -p "$run_dir"
    args=()
    for image in "${prompt_images[@]}"; do args+=(--image "/images/$image"); done
    sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=8g -e HOME=/tmp --shm-size 4g --gpus all \
      -v "$ckpt:/ckpt:ro" -v "$images_dir:/images:ro" -v "$prompt_dir:/prompt:ro" \
      -v "$out/bin:/bin-llmp:ro" -v "$run_dir:/out" --env LD_LIBRARY_PATH=/app \
      --entrypoint "/bin-llmp/$binary" "$ll_id" \
      --model "/ckpt/$model" --mmproj "/ckpt/$mmproj" --out-dir /out "${args[@]}" \
      --prompt "/prompt/$prompt" --placeholder "$placeholder" --top-k 32 --text-batch "$tb" \
      --flash-attn "$fa" > "$run_dir/settings.json"
    tail -n 1 "$run_dir/settings.json"
    ;;
  pack)
    name="${3:?NAME}"
    run_dir="$out/runs/qwen38/$name"
    common=(--repo "$ckpt_repo" --files "$model" "$mmproj" --hf-root "$archive"
            --run "$run_dir" --settings "$run_dir/settings.json" --inputs-dir "$images_dir"
            --inputs-repo-dir "$images_repo_dir" --image "$ll_image" --source-pin "$ll_pin"
            --binary-sha256 "$(sha256sum "$out/bin/$binary" | cut -d' ' -f1)"
            --binary-source "tools/reference/$binary.cc" --input "${prompt_images[@]}")
    mkdir -p "$out/golden/qwen38-encoder" "$out/golden/qwen38-logits"
    python3 -I -B "$here/vision_mtmd_golden.py" pack-encoder "${common[@]}" \
      --out-dir "$out/golden/qwen38-encoder" --golden qwen38_encoder.safetensors \
      --name "${image_names[@]}" \
      --command "tools/reference/qwen_mrope_golden.sh pack OUT $name (after: score OUT $name ...)"
    python3 -I -B "$here/vision_mtmd_golden.py" pack-logits "${common[@]}" \
      --out-dir "$out/golden/qwen38-logits" --golden qwen38_logits.safetensors \
      --prompt "$prompt_dir/$prompt" \
      --command "tools/reference/qwen_mrope_golden.sh pack OUT $name (after: score OUT $name ...)"
    ;;
  logits-variance)
    ref="${3:?REF}"
    shift 3
    mkdir -p "$out/variance"
    runs=(--run "$ref=$out/runs/qwen38/$ref")
    for name in "$@"; do runs+=(--run "$name=$out/runs/qwen38/$name"); done
    python3 -I -B "$here/vision_mtmd_golden.py" logits-variance "${runs[@]}" --reference "$ref" \
      --images "${#prompt_images[@]}" --near-tie "$near_tie" --out "$out/variance/qwen38-logits.json"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
