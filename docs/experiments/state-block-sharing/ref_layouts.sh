#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Runs ref_layouts.py in the pinned vLLM reference image (vLLM 0.35.0rc1.dev376,
# FlashInfer 0.7.6.post1, torch 2.14) with ROUNDS ABBA rounds a case, CSV to OUT.
# FlashInfer's JIT cache persists in ~/.cache/llmp-r0-flashinfer, so a functional
# warm-up (ROUNDS 1) compiles and the timed run (spark-job --gpu) does not.
#   ref_layouts.sh ROUNDS OUT
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rounds="${1:?ROUNDS}" out="${2:?OUT}"
cache="$HOME/.cache/llmp-r0-flashinfer"
mkdir -p "$cache" "$(dirname "$out")"
docker run --rm --network none --gpus all --user "$(id -u):$(id -g)" --shm-size 4g \
  --tmpfs /tmp:rw,exec,size=8g -e HOME=/cache -e FLASHINFER_WORKSPACE_BASE=/cache \
  -e PYTHONDONTWRITEBYTECODE=1 -v "$cache:/cache" -v "$here:/r0:ro" \
  --entrypoint python3 llmp-vllm-reference:20261207 -I /r0/ref_layouts.py "$rounds" \
  | tee "$out"
