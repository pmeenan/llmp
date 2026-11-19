#!/bin/sh
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
# XM8 census (prereg.json): decode-product times of the 4-bit formats that take
# floating-point activations, rows 1-16, on the GB10. Run from the tree root in a
# spark-job --gpu job, with build/cross/benchmarks/llmp_decode_templates present
# (tools/cross-run's layout: build/cross/cublas links the Spark's pinned cuBLAS).
# Output: JSON lines on stdout (one file per case under $1).
set -e
out=${1:?output directory}
mkdir -p "$out"
bin=build/cross/benchmarks/llmp_decode_templates
export LD_LIBRARY_PATH="$PWD/build/cross/cublas${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for only in llama qwen27 q38; do
  "$bin" --case affine_decode --only "$only" > "$out/affine-$only.jsonl"
done
for rows in 1 2 4 8; do
  "$bin" --case nvfp4_dense --rows "$rows" > "$out/nvfp4-r$rows.jsonl"
done
