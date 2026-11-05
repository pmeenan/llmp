#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Muse Glimmer's corpus IDs (the GGUF tokenizer's, vocabulary only, no BOS)
# through F1's run.sh and collect_reference: ids1 (the first 40,000: the
# score runs) and ids2 (all of them: the speed, concurrency and long runs).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/env.sh"
R="$here/../m35-qwen38-27b/run.sh"
bin="$HOME/.local/share/llmp/m35-f1/bin1"
"$R" prepare "$LLMP_QG_DATA/ids1" "$bin" 40000
"$R" prepare "$LLMP_QG_DATA/ids2" "$bin" 193660  # the corpus has 193,660 tokens (ids1's PREPARE line)
