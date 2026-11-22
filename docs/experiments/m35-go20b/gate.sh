#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# gpt-oss-20b MXFP4 Q-gate and speed gate through m35-qwen38-27b's scripts
# with this model's inputs (env.sh), on spark-b under spark-job.
#
#   gate.sh prompts
#   gate.sh reference PHASE [TAG DUMPER_ARGS...]
#   gate.sh variance PHASE
#   gate.sh bounds
#   gate.sh native PHASE [CHUNK]
#   gate.sh compare PHASE
#   gate.sh final
#   gate.sh speed|batch ENGINE NAME [BENCH_ARGS...]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$here/env.sh"
f1="$here/../m35-qwen38-27b"
out="$LLMP_QG_DATA/qg"
mode="${1:?mode}"
shift
case "$mode" in
  prompts) exec "$f1/qgate.sh" prompts "$out" ;;
  reference|native|compare) phase="${1:?PHASE}"; shift; exec "$f1/qgate.sh" "$mode" "$out" "$phase" "$@" ;;
  final) exec "$f1/qgate.sh" final "$out" ;;
  variance)
    phase="${1:?PHASE}"
    exec python3 -I -B "$f1/variance.py" --all-pairs --json "$out/variance-$phase.json" \
      "$out/reference-$phase.jsonl" "$out/reference-$phase-b8.jsonl" \
      "$out/reference-$phase-b64.jsonl" "$out/reference-$phase-b2048.jsonl" \
      "$out/reference-$phase-faoff.jsonl" ;;
  bounds)
    python3 -I -B - "$out" "$here" << 'PY'
import json, math, pathlib, sys
out, here = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
for phase, expected in {"short": 1023, "depth": 9215}.items():
    target = here / f"bounds-{phase}.json"
    if target.exists():
        raise SystemExit(f"{target} exists: bounds are never rewritten")
    pairs = json.loads((out / f"variance-{phase}.json").read_text())["pairs"]
    assert len(pairs) == 20 and all(p["targets"] == expected for p in pairs)
    hard = max(len(p["hard"]) for p in pairs)
    mean = max(p["mean_abs_nll_diff"] for p in pairs)
    ppl = max(abs(p["ppl_delta_pct"]) for p in pairs)
    bounds = {"expected_targets": expected, "near_tie": 0.5,
              "max_hard_mismatches": max(1, 3 * hard),
              "max_abs_ppl_delta_pct": max(2.0, round(2 * ppl, 4)),
              "max_mean_abs_nll_diff": math.ceil(mean * 1.25 * 1000) / 1000}
    note = (f"GO-20B gpt-oss-20b MXFP4 vs llama.cpp v0.6.0, phase {phase}, from llama.cpp's "
            f"5-geometry self-variance (qgate-prereg.json's rule over 20 ordered pairs), "
            f"written before any native run: worst hard {hard}, worst mean |dNLL| {mean:.5f}, "
            f"worst |PPL change| {ppl:.4f}%.")
    target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                                 indent=1) + "\n")
    print(target.name, bounds)
PY
    ;;
  speed|batch)
    engine="${1:?ENGINE}" name="${2:?NAME}"
    shift 2
    ids="$LLMP_QG_DATA/ids2/ids.i32"
    case "$mode/$engine" in
      speed/native) exec "$f1/job.sh" native "$LLMP_QG_DATA/$name" "$LLMP_QG_ARTIFACT" 1 16384 -- \
                      speed --depths 8192 --repeats 3 --ids "$ids" "$@" ;;
      speed/llama) exec "$f1/job.sh" llama "$LLMP_QG_DATA/$name" 1 16384 -- \
                     speed --depths 8192 --repeats 3 --ids "$ids" "$@" ;;
      batch/native) exec "$f1/job.sh" native "$LLMP_QG_DATA/$name" "$LLMP_QG_ARTIFACT" 4 4096 -- \
                      batch --cells 1,2,4 --ids "$ids" "$@" ;;
      batch/llama) exec "$f1/job.sh" llama "$LLMP_QG_DATA/$name" 4 16384 -- \
                     batch --cells 1,2,4 --ids "$ids" "$@" ;;
      *) echo "unknown engine $engine" >&2; exit 2 ;;
    esac ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
