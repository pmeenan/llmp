#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Q35-C7's measurements on a Spark for F17's EXL3 keys (../m35-f17-qwen35/keys.sh). Raw output
# under $D (outside Git).
#
#   run.sh exl3-ops KEY DEPTH CONC    ExLlamaV3's per-module CUDA-event census and its
#                                     torch.profiler kernel table (D2f-1e's exl3_ops.py --profile)
#   run.sh nsys KEY DEPTH CONC [TAG]  native ($RT) under nsys: Q35-C4's run.sh nsys-c
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exp="$here/.."
D="$HOME/.local/share/llmp/q35c7"
ids="$HOME/.local/share/llmp/m35-f17/ids"
ref="$(cd "$here/../../.." && pwd)/tools/reference"
image() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]]['image_id'])" \
  "$ref/images/images.json" "$1"; }
mode="${1:?mode}"; shift
key="${1:?KEY}"; source "$exp/m35-f17-qwen35/keys.sh" "$key"; ckdir="$(ckpt_dir)"
case "$mode" in
  exl3-ops)
    depth=$2 conc=$3
    o="$D/out/exl3-ops-$key"; mkdir -p "$o"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$o:/out" -v "$exp/m35-d2f1e:/e:ro" -v "$ids:/ids:ro" -v "$ckdir:/ckpt:ro" "$(image exl3)" \
      python3 -I -B /e/exl3_ops.py --model /ckpt --ids /ids/ids.i32 --out "/out/ops-$depth-c$conc.json" \
      --depth "$depth" --gen 40 --steps 24 --concurrency "$conc" --profile > "$o/ops-$depth-c$conc.log" 2>&1
    rm -f "$o/ops-$depth-c$conc.trace.json"
    tail -80 "$o/ops-$depth-c$conc.log" ;;
  nsys)
    bash "$exp/m35-q35c4/run.sh" nsys-c "$key" "$2" "$3" "${4:-}"
    mkdir -p "$D/out"; cp "$HOME/.local/share/llmp/q35c4/out/nsys-$key-native-$2-c$3${4:+-$4}/census.txt" \
      "$D/out/census-$key-$2-c$3${4:+-$4}.txt"
    rm -rf "$HOME/.local/share/llmp/q35c4/out/nsys-$key-native-$2-c$3${4:+-$4}" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
