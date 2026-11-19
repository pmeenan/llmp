#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Q35-C8's speed gate (Q35-C7's gate.sh, its arms by name) for one of F17's keys on a Spark,
# under `spark-job --gpu`: REPEATS rounds of ARMS (default "cand main ref"), the order rotated
# by round: cand the candidate RT with recurrent_state_encoding ENC (default f16), f32 the
# candidate with "f32", main main's refbuild MAIN (the key unset), ref ExLlamaV3 (EXL3 keys).
# Decode tok/s at C1/C2/C4 by Q35-C4's run.sh batch. Results: $OUT/<key>-<arm>-<round>.json.
#
#   RT=.../llmp-runtime MAIN=.../llmp-runtime [ENC=f16] [ARMS="cand main"] gate.sh KEY OUT [REPEATS]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exp="$here/.."
key="${1:?KEY}" out="${2:?OUT}" repeats="${3:-3}"
: "${RT:?RT}" "${MAIN:?MAIN}"
enc="${ENC:-f16}" arms=(${ARMS:-cand main ref})
source "$exp/m35-f17-qwen35/keys.sh" "$key"
mkdir -p "$out"
native() {  # ARM RUNTIME ROUND [ENCODING]
  F1_RECURRENT_ENCODING="${4:-}" RT="$2" bash "$exp/m35-q35c4/run.sh" batch "$key" 1,2,4 "q35c8-$key-$1-$3"
  cp "$HOME/.local/share/llmp/q35c4/out/q35c8-$key-$1-$3/bench.json" "$out/$key-$1-$3.json"
  rm -rf "$HOME/.local/share/llmp/q35c4/out/q35c8-$key-$1-$3"
}
reference() {  # ROUND
  local o="$out/$key-ref-$1.d"; rm -rf "$o"
  for c in 1 2 4; do
    bash "$exp/m35-f17-qwen35/speed.sh" reference "$key" "$o/c$c" -- --depth 1024 --gen 128 --repeats 3 --concurrency "$c"
  done
  python3 - "$o" "$out/$key-ref-$1.json" << 'PY'
import json, sys, pathlib, statistics
o = pathlib.Path(sys.argv[1])
cells = []
for c in (1, 2, 4):
    d = json.loads((o / f"c{c}" / "exl3-speed.json").read_text())
    cells.append({"cell": c, "decode_tok_s": statistics.median(x["decode_tok_s"] for x in d["result"])})
pathlib.Path(sys.argv[2]).write_text(json.dumps({"result": {"cells": cells}}))
PY
  rm -rf "$o"
}
arm() {  # NAME ROUND
  case "$1" in
    cand) native cand "$RT" "$2" "$enc" ;;
    f32) native f32 "$RT" "$2" f32 ;;
    main) native main "$MAIN" "$2" ;;
    ref) reference "$2" ;;
  esac
}
n=${#arms[@]}
for r in $(seq "$repeats"); do
  for i in $(seq 0 $((n - 1))); do arm "${arms[$(( (i + r - 1) % n ))]}" "$r"; done
done
python3 -I -B "$here/summarize.py" speed "$out" "$key"
