# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Ornith 1.5 35B-A3B NVFP4's inputs for F1's job.sh / bench.py / native.py (../m35-qwen38-27b/),
# which read these LLMP_QG_* overrides. Sourced by quality.sh and speed.sh.
export LLMP_QG_DATA="$HOME/.local/share/llmp/m35-orn"
export LLMP_QG_ALIAS=ornith
export LLMP_QG_PREFIX=llmp-orn
export F1_CHUNK="${F1_CHUNK:-0}"   # the model's own prefill chunk
