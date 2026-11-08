#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Slice I3's golden (gemma3_mtmd_golden.py), on a Spark under `spark-job
# --gpu`. Every reference run is offline: --network none, read-only root, the
# archive and the inputs mounted read-only, the only writable mount the
# output directory (outside the repository and the archive).
#
#   gemma3_mtmd_golden.sh compile OUT          llamacpp_mtmd built with the pinned SDK against the
#                                              release's llama.h and mtmd headers (from the
#                                              release's authenticated source archive) and libraries
#   gemma3_mtmd_golden.sh run OUT NAME FA TB   one llama.cpp run: flash attention FA (on|off),
#                                              text chunks TB tokens a decode: OUT/runs/NAME
#   gemma3_mtmd_golden.sh pack OUT NAME        the golden from run NAME: OUT/golden/
#   gemma3_mtmd_golden.sh variance OUT REF NAME...  every run against run REF:
#                                              OUT/variance/llamacpp.json
#
# LLMP_LL_REFERENCE=v0.9.0 selects D3a's pinned image and authenticated headers.
# Copy OUT/golden/* into docs/experiments/m35-i3-embedding-injection/golden/
# and OUT/variance/llamacpp.json into its variance/.
set -euo pipefail
umask 077
mode="${1:?mode}" out="$(realpath -m "${2:?OUT}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
inputs="$repo/docs/experiments/m35-i3-embedding-injection/inputs"
archive=/mnt/llm/checkpoints/hf
ckpt="$archive/ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d065076c47042838c0675c602411b0dd4c"
ll_image="llmp-llamacpp-reference:20261103@sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b"
ll_id="sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b"
ll_pin="llama.cpp v0.6.0 d81235049384534c167caea52b85a694f6103d14 (b11429)"
ll_commit=d81235049384534c167caea52b85a694f6103d14
source_sha=6b58785f0a82898f4c3442417ff962e2d4b231b1bee5d033902ad90b27901e14
source_tar="$HOME/.cache/llmp/downloads/$source_sha/llama.cpp-$ll_commit.tar.gz"
scratch="$HOME/.local/share/llmp/llama-reference-v060"
sdk="$HOME/.local/share/llmp/sdk/aarch64-c09daba6ac31edee"
case "${LLMP_LL_REFERENCE:-v0.6.0}" in
  v0.6.0) ;;
  v0.9.0)
    ll_id="sha256:8472ec766c5a2460aa40b0227cdbd635c283a623b82c6c3c95a031cacad19566"
    ll_image="llmp-llamacpp-reference:20261107-v090@$ll_id"
    ll_commit=cd959bae99ff4bed22bef2604f45241c09bbb8c8
    ll_pin="llama.cpp v0.9.0 $ll_commit (b12110)"
    source_sha=fbe74146a3cdc00f706773eb233bc4aedb7d8c3c7e2122440e492a99c1ec5a76
    source_tar="$HOME/.cache/llmp/downloads/$source_sha/llama.cpp-$ll_commit.tar.gz"
    scratch="$out/reference"
    ;;
  *) echo "unknown LLMP_LL_REFERENCE $LLMP_LL_REFERENCE" >&2; exit 2 ;;
esac
near_tie=0.05

case "$mode" in
  compile)
    mkdir -p "$out/bin" "$out/headers"
    echo "$source_sha  $source_tar" | sha256sum -c -
    if [[ "${LLMP_LL_REFERENCE:-v0.6.0}" == v0.9.0 ]]; then
      mkdir -p "$scratch/headers" "$scratch/image-closure1"
      tar -xzf "$source_tar" -C "$scratch/headers" --strip-components=1 \
        "llama.cpp-$ll_commit/include" "llama.cpp-$ll_commit/ggml/include"
      actual="$(sudo -n docker image inspect --format '{{.Id}}' "$ll_id")"
      [[ "$actual" == "$ll_id" ]]
      container="$(sudo -n docker create "$ll_id" /bin/true)"
      trap 'sudo -n docker rm "$container" >/dev/null' EXIT
      sudo -n docker cp "$container:/app/." "$scratch/image-closure1/"
      sudo -n docker rm "$container" >/dev/null
      trap - EXIT
      # v0.9.0 ships its shared libraries directly under /app.
      mkdir -p "$scratch/image-closure1/lib"
      cp -P "$scratch/image-closure1/"*.so* "$scratch/image-closure1/lib/"
    fi
    tar -xzf "$source_tar" -C "$out/headers" --strip-components=3 \
      "llama.cpp-$ll_commit/tools/mtmd/mtmd.h" "llama.cpp-$ll_commit/tools/mtmd/mtmd-helper.h"
    "$sdk/bin/clang++" --target=aarch64-linux-gnu -march=armv8-a \
      --gcc-install-dir="$sdk/gcc/aarch64-linux-gnu/lib/gcc/aarch64-linux-gnu/16" \
      -std=c++23 -O2 -Wall -Wextra -Werror -static-libstdc++ -static-libgcc \
      -I"$scratch/headers/include" -I"$scratch/headers/ggml/include" -I"$out/headers" \
      "$here/llamacpp_mtmd.cc" \
      -L"$scratch/image-closure1/lib" -Wl,-rpath,/app -Wl,--allow-shlib-undefined \
      -lmtmd -lllama -lggml -lggml-base -o "$out/bin/llamacpp_mtmd"
    sha256sum "$here/llamacpp_mtmd.cc" "$out/headers/mtmd.h" "$out/headers/mtmd-helper.h" \
      "$out/bin/llamacpp_mtmd" | tee "$out/bin/binaries.sha256"
    ;;
  run)
    name="${3:?NAME}" fa="${4:?FA}" tb="${5:?TB}"
    mkdir -p "$out/runs/$name"
    sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=8g -e HOME=/tmp --shm-size 4g --gpus all \
      -v "$ckpt:/model:ro" -v "$inputs:/inputs:ro" -v "$out/bin:/bin-llmp:ro" \
      -v "$out/runs/$name:/out" --env LD_LIBRARY_PATH=/app \
      --entrypoint /bin-llmp/llamacpp_mtmd "$ll_id" \
      --model /model/gemma-3-4b-it-qat-Q4_0.gguf --mmproj /model/mmproj-model-f16-4B.gguf \
      --image /inputs/shapes.png --prompt /inputs/prompt.txt --placeholder '<image_soft_token>' \
      --out-dir /out --top-k 32 --text-batch "$tb" --flash-attn "$fa" \
      > "$out/runs/$name/settings.json"
    tail -n 1 "$out/runs/$name/settings.json"
    ;;
  pack)
    name="${3:?NAME}"
    mkdir -p "$out/golden"
    python3 -I -B "$here/gemma3_mtmd_golden.py" pack --hf-root "$archive" --run "$out/runs/$name" \
      --settings "$out/runs/$name/settings.json" --image-file "$inputs/shapes.png" \
      --prompt "$inputs/prompt.txt" --out-dir "$out/golden" --image "$ll_image" \
      --source-pin "$ll_pin" --binary-sha256 "$(sha256sum "$out/bin/llamacpp_mtmd" | cut -d' ' -f1)" \
      --command "tools/reference/gemma3_mtmd_golden.sh pack OUT $name (after: run OUT $name)"
    ;;
  variance)
    ref="${3:?REF}"
    shift 3
    mkdir -p "$out/variance"
    runs=(--run "$ref=$out/runs/$ref")
    for name in "$@"; do runs+=(--run "$name=$out/runs/$name"); done
    python3 -I -B "$here/gemma3_mtmd_golden.py" variance "${runs[@]}" --reference "$ref" \
      --near-tie "$near_tie" --out "$out/variance/llamacpp.json"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
