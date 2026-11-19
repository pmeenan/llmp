#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Runs ref_attention.py in the vLLM reference image (vLLM 0.33, FlashInfer 0.7.2.post1,
# torch 2.14) on SHAPES with REPEATS timed calls a shape, CSV to OUT. FlashInfer's JIT
# cache persists in ~/.cache/llmp-xm2-flashinfer so a functional warm-up compiles and the
# timed run (spark-job --gpu) does not.
#   ref_attention.sh SHAPES REPEATS OUT
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
shapes="$(realpath "${1:?SHAPES}")" repeats="${2:?REPEATS}" out="${3:?OUT}"
cache="$HOME/.cache/llmp-xm2-flashinfer"
mkdir -p "$cache" "$(dirname "$out")"
docker run --rm --network none --gpus all --user "$(id -u):$(id -g)" --shm-size 4g \
  --tmpfs /tmp:rw,exec,size=8g -e HOME=/cache -e FLASHINFER_WORKSPACE_BASE=/cache \
  -e PYTHONDONTWRITEBYTECODE=1 -v "$cache:/cache" -v "$here:/xm2:ro" -v "$shapes:/shapes.txt:ro" \
  --entrypoint python3 llmp-vllm-reference:20261103 -I /xm2/ref_attention.py /shapes.txt "$repeats" \
  | tee "$out"
