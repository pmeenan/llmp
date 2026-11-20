#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# XM8c quality arm (prereg.json "quality"): F17's Qwen3.8-27B NVFP4 depth phase
# natively at one prefill chunk, with the NVFP4 decode products over F32 (off)
# or int8 activations (int8), into its own directory beside F17's prompts.
#
#   quality.sh ARM CHUNK     ARM off|int8; CHUNK 1 or 8
#
# off runs main's runtime (XM8C_OFF_RUNTIME, a refbuild's llmp-runtime), int8 this
# tree's. Run under `spark-job --gpu-functional --mem 40G`; verdict.py scores them.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
arm="${1:?ARM}" chunk="${2:?CHUNK}"
q="${XM8C_Q:-$HOME/.local/share/llmp/m35-xm8c}/q-$arm"
mkdir -p "$q"
ln -sf "$HOME/.local/share/llmp/m35-f17/q/prompts-depth.json" "$q/prompts-depth.json"
case "$arm" in
  off) export F17_RUNTIME="${XM8C_OFF_RUNTIME:?XM8C_OFF_RUNTIME}"; port=$((18930 + chunk)) ;;
  # (nvfp4_activation_encoding was withdrawn before landing: this arm needs the earlier tree.)
  int8) export F1_EXTRA_TOML='nvfp4_activation_encoding = "int8"\n'; port=$((18940 + chunk)) ;;
  *) echo "unknown arm $arm" >&2; exit 2 ;;
esac
export F1_PORT="$port"
exec bash "$here/../m35-f17-qwen35/gate.sh" native q38-27b-nvfp4 "$q" depth "$chunk"
