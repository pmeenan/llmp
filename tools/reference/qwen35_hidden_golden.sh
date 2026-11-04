#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Slice I2's golden hidden states (qwen35_hidden_golden.py), on a Spark under
# `spark-job --gpu`. Every reference run is offline: --network none, read-only
# root, the archive and corpus mounted read-only, the only writable mount the
# output directory (outside the repository and the archive).
#
#   qwen35_hidden_golden.sh hf      OUT     transformers on the BF16 checkpoint:
#                                           OUT/hf/{qwen35_hidden_hf.safetensors,provenance.json}
#                                           and OUT/ids/docN.i32
#   qwen35_hidden_golden.sh compile OUT     llamacpp_hidden built with the pinned SDK
#                                           against the release's headers and libraries
#   qwen35_hidden_golden.sh gguf    OUT     llama.cpp on the Clef-Flash GGUF over OUT/ids,
#                                           flash attention on and off, packed into
#                                           OUT/gguf/{qwen35_hidden_gguf.safetensors,provenance.json}
#
#   qwen35_hidden_golden.sh variance-hf OUT  transformers' own BF16 batched-vs-solo and
#                                           BF16-vs-float32 spread at every row
#                                           (qwen35_hidden_variance.py hf): OUT/variance/hf.json
#   qwen35_hidden_golden.sh variance-ll OUT  llama.cpp's flash-attention on/off spread at every
#                                           row, from the gguf mode's two runs:
#                                           OUT/variance/llamacpp.json
#
# Copy OUT/hf/* into docs/experiments/m35-i2-hidden-export/golden/ and
# OUT/gguf/* into docs/experiments/m35-i2-hidden-export-gguf/golden/.
set -euo pipefail
umask 077
mode="${1:?mode}" out="$(realpath -m "${2:?OUT}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
archive=/mnt/llm/checkpoints/hf
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
hf_image="llmp-hf-reference:20261103@sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b"
hf_id="sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b"
ll_image="llmp-llamacpp-reference:20261103@sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b"
ll_id="sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b"
ll_pin="llama.cpp v0.6.0 d81235049384534c167caea52b85a694f6103d14 (b11429)"
scratch="$HOME/.local/share/llmp/llama-reference-v060"
sdk="$HOME/.local/share/llmp/sdk/aarch64-c09daba6ac31edee"
gguf_dir="$archive/ggml-org/Clef-Flash-GGUF@4a192915ef971886004b5b13294f2b4c7a7fc39d"
common=(run --rm --network none --read-only --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,exec,size=8g
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e "LLMP_REFERENCE_HOST=$(hostname -s)"
  --shm-size 4g --gpus all)

case "$mode" in
  hf)
    mkdir -p "$out/hf"
    sudo -n docker "${common[@]}" \
      -v "$archive/Cloudflare:/ckpt/Cloudflare:ro" -v "$archive/ggml-org:/ckpt/ggml-org:ro" \
      -v "$corpus:/corpus.txt:ro" -v "$here:/gen:ro" -v "$out/hf:/out" "$hf_id" \
      python3 -I -B /gen/qwen35_hidden_golden.py hf --hf-root /ckpt --corpus /corpus.txt \
        --gguf "/ckpt/ggml-org/Clef-Flash-GGUF@4a192915ef971886004b5b13294f2b4c7a7fc39d/Clef-Flash-Q4_K_M.gguf" \
        --out-dir /out --image "$hf_image" --command "tools/reference/qwen35_hidden_golden.sh hf OUT"
    mkdir -p "$out/ids"
    mv "$out"/hf/doc*.i32 "$out/ids/"
    ;;
  compile)
    mkdir -p "$out/bin"
    "$sdk/bin/clang++" --target=aarch64-linux-gnu -march=armv8-a \
      --gcc-install-dir="$sdk/gcc/aarch64-linux-gnu/lib/gcc/aarch64-linux-gnu/16" \
      -std=c++23 -O2 -Wall -Wextra -Werror -static-libstdc++ -static-libgcc \
      -I"$scratch/headers/include" -I"$scratch/headers/ggml/include" \
      "$here/llamacpp_hidden.cc" \
      -L"$scratch/image-closure1/lib" -Wl,-rpath,/app -Wl,--allow-shlib-undefined \
      -lllama -lggml -lggml-base -o "$out/bin/llamacpp_hidden"
    sha256sum "$here/llamacpp_hidden.cc" "$out/bin/llamacpp_hidden" | tee "$out/bin/binaries.sha256"
    ;;
  gguf)
    mkdir -p "$out/gguf" "$out/ll-on" "$out/ll-off"
    docs=()
    for f in "$out"/ids/doc*.i32; do docs+=("/ids/$(basename "$f")"); done
    for fa in on off; do
      sudo -n docker "${common[@]}" -v "$gguf_dir:/model:ro" -v "$out/ids:/ids:ro" \
        -v "$out/bin:/bin-llmp:ro" -v "$out/ll-$fa:/out" --env LD_LIBRARY_PATH=/app \
        --entrypoint /bin-llmp/llamacpp_hidden "$ll_id" --model /model/Clef-Flash-Q4_K_M.gguf --out-dir /out \
        --flash-attn "$fa" -- "${docs[@]}" > "$out/ll-$fa/settings.json"
    done
    binary_sha=$(sha256sum "$out/bin/llamacpp_hidden" | cut -d' ' -f1)
    python3 -I -B "$here/qwen35_hidden_golden.py" pack --hf-root "$archive" --ids-dir "$out/ids" \
      --on-dir "$out/ll-on" --off-dir "$out/ll-off" --settings-on "$out/ll-on/settings.json" \
      --settings-off "$out/ll-off/settings.json" --out-dir "$out/gguf" --image "$ll_image" \
      --source-pin "$ll_pin" --binary-sha256 "$binary_sha" \
      --command "tools/reference/qwen35_hidden_golden.sh gguf OUT"
    ;;
  variance-hf)
    mkdir -p "$out/variance"
    sudo -n docker "${common[@]}" \
      -v "$archive/Cloudflare:/ckpt/Cloudflare:ro" -v "$out/ids:/ids:ro" -v "$here:/gen:ro" \
      -v "$out/variance:/out" "$hf_id" \
      python3 -I -B /gen/qwen35_hidden_variance.py hf --hf-root /ckpt --ids-dir /ids \
        --out /out/hf.json
    ;;
  variance-ll)
    # llama.cpp's own every-row spread from the golden's two runs (flash
    # attention on and off, OUT/ll-on and OUT/ll-off from the gguf mode).
    # The `clef` arch prefills as one encoder pass, so its ubatch cannot be
    # split (job i2-var-ll: GGML_ASSERT "encoder requires n_ubatch >=
    # n_tokens" at ubatch 512, docs/experiments/m35-i2-hidden-export).
    mkdir -p "$out/variance"
    python3 -I -B "$here/qwen35_hidden_variance.py" ll --ids-dir "$out/ids" \
      --pair fa_off_vs_on "$out/ll-off" "$out/ll-on" --source-pin "$ll_pin" \
      --binary-sha256 "$(sha256sum "$out/bin/llamacpp_hidden" | cut -d' ' -f1)" \
      --out "$out/variance/llamacpp.json"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
