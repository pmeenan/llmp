#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
# D2: matched ABBA C1/C2/C4 of two runtimes on Qwen2.5 EXL3 4.0/4.5 (native_screen.py here), one
# session a rate: a priming run, then blocks 1..MAX, speed_gate's verdict after each block from MIN,
# stopping when the verdict is no longer CONTINUE.
#   run_native_ab.sh OLD_RUNTIME NEW_RUNTIME OUT_DIR [MIN_BLOCKS [MAX_BLOCKS]] [RATES]
set -euo pipefail
OLD=$1; NEW=$2; S=$3; MIN=${4:-4}; MAX=${5:-8}; RATES=${6:-"40 45"}
H=$(cd "$(dirname "$0")" && pwd)
NS=$H/native_screen.py
sha256sum "$OLD" "$NEW"
for rate in $RATES; do
  OUT=$S/native-$rate; rm -rf "$OUT"; mkdir -p "$OUT"
  T=$H/configs/exl3-$rate.toml
  SES=qwen25-d2-$rate-$(head -c4 /dev/urandom | od -An -tx1 | tr -d ' \n')
  python3 -B "$NS" run --family qwen25 --runtime "$OLD" --label old --out "$OUT" --prime --session "$SES" --config-template "$T"
  for b in $(seq 1 "$MAX"); do
    p=0
    for L in old new new old; do R=$OLD; [ $L = new ] && R=$NEW
      python3 -B "$NS" run --family qwen25 --runtime "$R" --label $L --out "$OUT" --block "$b" --position $p --session "$SES" --config-template "$T"
      p=$((p+1))
    done
    if [ "$b" -ge "$MIN" ]; then
      V=$(python3 -B "$NS" verdict "$OUT" --family qwen25 || true)
      echo "== rate $rate after block $b"; echo "$V"
      echo "$V" | head -1 | grep -q ': CONTINUE' || break
    fi
  done
done
