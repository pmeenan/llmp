#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Q35-C7's same-day gate (prereg.json) for one of F17's EXL3 keys on a Spark, under
# `spark-job --gpu`: REPEATS rounds of three arms (the candidate RT, main's MAIN, both by
# Q35-C4's run.sh batch at C1/C2/C4, and ExLlamaV3 by Q35-C6's gate.sh reference arm), the
# arms' order rotated by round. Results: $OUT/<key>-<arm>-<round>.json; summary on stdout.
#
#   RT=.../llmp-runtime MAIN=.../llmp-runtime gate.sh KEY OUT [REPEATS]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exp="$here/.."
key="${1:?KEY}" out="${2:?OUT}" repeats="${3:-3}"
: "${RT:?RT}" "${MAIN:?MAIN}"
source "$exp/m35-f17-qwen35/keys.sh" "$key"
mkdir -p "$out"
native() {  # ARM RUNTIME ROUND
  RT="$2" bash "$exp/m35-q35c4/run.sh" batch "$key" 1,2,4 "q35c7-$key-$1-$3"
  cp "$HOME/.local/share/llmp/q35c4/out/q35c7-$key-$1-$3/bench.json" "$out/$key-$1-$3.json"
  rm -rf "$HOME/.local/share/llmp/q35c4/out/q35c7-$key-$1-$3"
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
    cells.append({"cell": c, "decode_tok_s": statistics.median(x["decode_tok_s"] for x in d["result"]), "raw": d})
pathlib.Path(sys.argv[2]).write_text(json.dumps({"result": {"cells": cells}}))
PY
  rm -rf "$o"
}
arm() {  # NAME ROUND
  case "$1" in
    cand) native cand "$RT" "$2" ;;
    main) native main "$MAIN" "$2" ;;
    ref) reference "$2" ;;
  esac
}
orders=("cand main ref" "ref cand main" "main ref cand")
for r in $(seq "$repeats"); do
  for a in ${orders[$(( (r - 1) % 3 ))]}; do arm "$a" "$r"; done
done
python3 "$here/summarize.py" "$out" "$key"
