#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
# D2: the v1.6.6 reference image on both Qwen2.5 EXL3 rates, read-only and offline.
#   run_reference.sh screen OUT_DIR             C1/C2/C4 through exl3_screen.py
#   run_reference.sh score  OUT_DIR SCORES_DIR  per-target NLL of a native score's 803 IDs (ref_score.py)
set -euo pipefail
MODE=$1; OUT=$2
H=$(cd "$(dirname "$0")" && pwd); W=$(cd "$H/../../.." && pwd)
IMG=sha256:31246ea7c9a84dde43af18e58864c1a560a68baf25f8f4ef6acde6d1c9e2345a
CORPUS=$HOME/.local/share/llmp/m36-baselines/inputs/corpus-1facc957.md
mkdir -p "$OUT"
for R in 4.0bpw@7009334dc77ad71f6a98d942d6df3ec64017f565 4.5bpw@030d3a4173c5a3e27e3c27dd7f6ab0fc00636d00; do
  M=/mnt/llm/checkpoints/hf/blockblockblock/Qwen2.5-0.5B-Instruct-exl3-$R
  T=${R%%@*}
  RUN=(sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --network none --gpus all
       --user "$(id -u):$(id -g)" --shm-size 4g -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -v "$W":/w:ro -v "$OUT":/out
       -v "$M":/ckpt:ro -v "$CORPUS":/corpus.md:ro)
  if [ "$MODE" = screen ]; then
    rm -rf "$OUT/$T"
    "${RUN[@]}" $IMG python3 -B /w/docs/experiments/m35-d2-exllamav3/exl3_screen.py --model /ckpt --corpus /corpus.md --out "/out/$T"
  else
    rate=${T%bpw}; rate=${rate/./}
    "${RUN[@]}" -v "$3":/scores:ro $IMG python3 -B /w/docs/experiments/m35-d2-exllamav3/ref_score.py \
      --model /ckpt --score "/scores/quality-$rate-old/quality/qwen25-quality-old-score.json" --out "/out/ref-$rate.json"
  fi
done
