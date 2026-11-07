#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Produces OUT_DIR/dsv4_forced_rows.json and OUT_DIR/provenance.json (the
# golden convention, golden.py): llama.cpp v0.6.0's teacher-forced top logits
# of Tokens(0, 1285) and eight forced tokens on the archived DeepSeek V4 Flash
# 0731 UD-Q2_K_XL GGUF, with fusion off and Q8_1 activations
# (GGML_CUDA_DISABLE_FUSION=1, GGML_CUDA_MMQ_PREC=q8; G6a). The harness is
# docs/experiments/m35-f12-frozen/forced_rows.cc, built against HEADERS_DIR
# (that release's include/llama.h and ggml/include) in the digest-pinned
# release image and run offline: --network none, read-only root, the archive
# read-only, the only writable mount WORK (outside the repository).
#
# Runs on a Spark under `spark-job --gpu`. Copy OUT_DIR's two files into
# docs/experiments/m35-f12-frozen/golden/ afterwards.
#
# Usage: tools/reference/dsv4_forced_rows_golden.sh WORK OUT_DIR HEADERS_DIR [ARCHIVE_HF_ROOT]
set -euo pipefail
umask 077
work="$(realpath "${1:?usage: dsv4_forced_rows_golden.sh WORK OUT_DIR HEADERS_DIR [ARCHIVE_HF_ROOT]}")"
mkdir -p "${2:?OUT_DIR}"
out_dir="$(realpath "$2")"
headers="$(realpath "${3:?HEADERS_DIR}")"
archive="${4:-/mnt/llm/checkpoints/hf}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
harness="$(realpath "$here/../../docs/experiments/m35-f12-frozen")"
image=ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f1c2e8d5c8b27d89fef727384d59e23c5b07e369cde5393820e0607db
checkpoint=unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93fb787c21338159b0af3318bb3f4d9768
model_dir="$archive/$checkpoint/UD-Q2_K_XL"
forced=563,42,509,818,5279,529,7001,42
watch="563,42;42,62684;509,818;818,5279;5279,529;529,7001;7001,17960;42,563"
mkdir -p "$work" "$out_dir"
shard="$(cd "$model_dir" && ls ./*-00001-of-*.gguf | head -1)"
common=(run --rm --network none --read-only --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=1g
        --mount "type=bind,src=$harness,dst=/harness,readonly"
        --mount "type=bind,src=$headers,dst=/headers,readonly"
        --mount "type=bind,src=$model_dir,dst=/model,readonly"
        --mount "type=bind,src=$work,dst=/output")
docker "${common[@]}" --entrypoint g++ "$image" \
  -std=c++17 -O2 -Wall -Wextra -Werror -I/headers/include -I/headers/ggml/include \
  /harness/forced_rows.cc -L/app -Wl,-rpath,/app -lllama -lggml -lggml-base -o /output/forced_rows
docker "${common[@]}" --device nvidia.com/gpu=all --env CUDA_DISABLE_PTX_JIT=1 \
  --env GGML_CUDA_DISABLE_FUSION=1 --env GGML_CUDA_MMQ_PREC=q8 \
  --entrypoint /output/forced_rows "$image" "/model/$shard" "$forced" "$watch" > "$work/rows.jsonl"
files=()
for f in "$model_dir"/*.gguf; do files+=(--file "UD-Q2_K_XL/$(basename "$f")"); done
command="tools/reference/dsv4_forced_rows_golden.sh WORK OUT_DIR HEADERS_DIR $archive"
LLMP_REFERENCE_HOST="$(hostname -s)" python3 -I -B "$here/dsv4_forced_rows_golden.py" \
  --rows "$work/rows.jsonl" --forced "$forced" --watch "$watch" \
  --hf-root "$archive" --checkpoint "$checkpoint" "${files[@]}" --out-dir "$out_dir" \
  --image "$image" --source-pin "llama.cpp v0.6.0 d81235049384534c167caea52b85a694f6103d14 (b11429)" \
  --arithmetic "GGML_CUDA_DISABLE_FUSION=1 GGML_CUDA_MMQ_PREC=q8" --command "$command"
sha256sum "$work/rows.jsonl" "$out_dir"/*
