#!/bin/sh
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
# XM8b operator screen (prereg.json "screen"): the affine decode products at rows 1-8 and 16
# in each arm, on the GB10. Run from the tree root in a spark-job --gpu job with
# build/cross/benchmarks/llmp_decode_templates present (tools/cross-run's layout).
# ARMS: space-separated arm names (default "two_part one_part one_part_nt2"); the mt2 arms
# (32 output rows a warp) run llmp_decode_templates_mt2, built with LLMP_XM8B_MT=2.
set -e
out=${1:?output directory}
mkdir -p "$out"
bin=build/cross/benchmarks/llmp_decode_templates
export LD_LIBRARY_PATH="$PWD/build/cross/cublas${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for arm in ${ARMS:-two_part one_part one_part_nt2}; do
  b=$bin
  case $arm in
    two_part) env= ;;
    one_part) env="LLMP_XM8B_PARTS=1" ;;
    one_part_nt2) env="LLMP_XM8B_PARTS=1 LLMP_XM8B_NT=2" ;;
    mt2) env= b=${bin}_mt2 ;;
    mt2_one_part) env="LLMP_XM8B_PARTS=1" b=${bin}_mt2 ;;
    *) echo "unknown arm $arm" >&2; exit 2 ;;
  esac
  for only in ${ONLY:-llama.down_proj llama.gate_up qwen27.gate_up q38}; do
    env $env "$b" --case affine_decode --only "$only" --reps 16 --batches 5 > "$out/$arm-$only.jsonl"
  done
done
