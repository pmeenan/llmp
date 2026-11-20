#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# GLM-F5's K-quant / MXFP4_MOE Q-gate (copy of ../m35-glm-4-7-flash/gate.sh, QUANT-parameterized) through F1's scripts
# (../m35-qwen38-27b/qgate.sh, variance.py) with this family's inputs
# (quant.env), on spark under `spark-job --gpu`. Dumps and reports go to
# $LLMP_QG_DATA/qg (outside Git).
#
#   gate.sh prompts                       the two prompts files (short 1,024 IDs, depth 9,216)
#   gate.sh reference PHASE [TAG ARGS...] llamacpp_logits (default 512-row batches, flash
#                                         attention on; TAG: a variant geometry)
#   gate.sh variance PHASE                every ordered pair of the five reference geometries
#                                         (prereg.json), into variance-PHASE.json
#   gate.sh bounds                        bounds-{short,depth}.json from those, by prereg.json's
#                                         rule (refuses to overwrite)
#   gate.sh native PHASE [CHUNK]          llmp-runtime's dump
#   gate.sh compare PHASE                 R0's compare against bounds-PHASE.json
#   gate.sh compareall PHASE TAG          a native dump against all five reference geometries
#   gate.sh final                         the bounds' and runtime's SHA-256, fresh native dumps,
#                                         each compared with all five geometries
#   gate.sh speed|batch|long ENGINE NAME  F1's job.sh/bench.py (native or llama) into
#                                         $LLMP_QG_DATA/NAME: speed at 8K and 32K (2 repeats after a warmup, decode by the slope to a 512-token generation),
#                                         C1-C12, or one 202,000-ID prompt (context limit 202,752)
#   gate.sh contamination12 NAME          contamination12.py at 12 slots (C12's composition)
#   gate.sh chat NAME                     chat_smoke.py against the chat route
#   gate.sh swap NAME                     F1's swap.sh against M3's Gemma 3 4B QAT
#   gate.sh contamination NAME            contamination.py against llmp-runtime at 4 slots
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# QUANT (Q4_K_M or MXFP4_MOE) selects the file, artifact and data directory (quant.env).
QUANT="${QUANT:?QUANT=Q4_K_M|MXFP4_MOE}"
# shellcheck source=quant.env
source "$here/quant.env"
f1="$here/../m35-qwen38-27b"
out="$LLMP_QG_DATA/qg"
mode="${1:?mode}"
shift
case "$mode" in
  prompts) exec "$f1/qgate.sh" prompts "$out" ;;
  reference|native|compare) phase="${1:?PHASE}"; shift; exec "$f1/qgate.sh" "$mode" "$out" "$phase" "$@" ;;
  compareall)
    # A native dump against every one of the five reference geometries; all must pass.
    phase="${1:?PHASE}" tag="${2:?TAG}"
    status=0
    for g in "" -b8 -b64 -b2048 -faoff; do
      python3 -I -B "$here/../../../tools/reference/logits.py" compare \
        --candidate "$out/native-$phase$tag.jsonl" --reference "$out/reference-$phase$g.jsonl" \
        --bounds "$here/bounds-$QUANT-$phase.json" --report "$out/compare-$phase$tag-vs${g:--512}.json" \
        --json > /dev/null || status=$?
      python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],sys.argv[3],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),r['hard_mismatches'],r['near_tie_mismatches'])" "$out/compare-$phase$tag-vs${g:--512}.json" "$phase" "vs${g:--512}"
    done
    exit $status ;;
  final)
    # The governing run: the bounds' and runtime's SHA-256 first, fresh native dumps
    # (512-row chunks), each compared with all five reference geometries.
    sha256sum "$here/bounds-$QUANT-short.json" "$here/bounds-$QUANT-depth.json" "$here/prereg-quant.json" \
      "$here/../../../build/spark-native/src/runtime/llmp-runtime"
    status=0
    for p in short depth; do
      "$f1/qgate.sh" native "$out" "$p" 512 -final
      "$0" compareall "$p" -final || status=$?
    done
    exit $status ;;
  speed|batch|long)
    engine="${1:?ENGINE}" name="${2:?NAME}"
    shift 2  # further arguments go to bench.py (e.g. --cells 4,12)
    ids="$LLMP_QG_DATA/ids2/ids.i32"
    case "$mode/$engine" in
      speed/native) exec "$f1/job.sh" native "$LLMP_QG_DATA/$name" "$LLMP_QG_ARTIFACT" 1 40960 -- \
                      speed --depths 8192,32768 --repeats 2 --warmup --gen-long 512 --ids "$ids" "$@" ;;
      speed/llama) exec "$f1/job.sh" llama "$LLMP_QG_DATA/$name" 1 40960 -- \
                     speed --depths 8192,32768 --repeats 2 --warmup --gen-long 512 --ids "$ids" ;;
      batch/native) exec "$f1/job.sh" native "$LLMP_QG_DATA/$name" "$LLMP_QG_ARTIFACT" 12 4096 -- \
                      batch --ids "$ids" "$@" ;;
      batch/llama) exec "$f1/job.sh" llama "$LLMP_QG_DATA/$name" 12 18432 -- batch --ids "$ids" "$@" ;;
      long/native) exec "$f1/job.sh" native "$LLMP_QG_DATA/$name" "$LLMP_QG_ARTIFACT" 1 202752 -- \
                     long --length 202000 --gen 16 --ids "$ids" "$@" ;;
      long/llama) exec "$f1/job.sh" llama "$LLMP_QG_DATA/$name" 1 202752 -- \
                    long --length 202000 --gen 16 --ids "$ids" ;;
      *) echo "unknown engine $engine" >&2; exit 2 ;;
    esac ;;
  contamination)
    name="${1:?NAME}" repo="$(cd "$here/../../.." && pwd)"
    exec python3 "$f1/native.py" serve --runtime "$repo/build/spark-native/src/runtime/llmp-runtime" \
      --store "$LLMP_QG_DATA/store" --artifact "$LLMP_QG_ARTIFACT" --out "$LLMP_QG_DATA/$name" \
      --slots 4 --context 4096 --chunk 4096 --alias "$LLMP_QG_ALIAS" -- \
      bash -c 'exec python3 "$0" --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$here/../m35-glm-4-7-flash/contamination.py" --ids "$LLMP_QG_DATA/ids2/ids.i32" \
      --out "$LLMP_QG_DATA/$name/contamination.json" ;;
  contamination12)
    name="${1:?NAME}" repo="$(cd "$here/../../.." && pwd)"
    exec python3 "$f1/native.py" serve --runtime "$repo/build/spark-native/src/runtime/llmp-runtime" \
      --store "$LLMP_QG_DATA/store" --artifact "$LLMP_QG_ARTIFACT" --out "$LLMP_QG_DATA/$name" \
      --slots 12 --context 4096 --chunk 4096 --alias "$LLMP_QG_ALIAS" -- \
      bash -c 'exec python3 "$0" --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$here/../m35-glm-4-7-flash/contamination12.py" --ids "$LLMP_QG_DATA/ids2/ids.i32" \
      --out "$LLMP_QG_DATA/$name/contamination12.json" ;;
  chat)
    name="${1:?NAME}" repo="$(cd "$here/../../.." && pwd)"
    exec python3 "$f1/native.py" serve --runtime "$repo/build/spark-native/src/runtime/llmp-runtime" \
      --store "$LLMP_QG_DATA/store" --artifact "$LLMP_QG_ARTIFACT" --out "$LLMP_QG_DATA/$name" \
      --slots 1 --context 16384 --chunk 4096 --alias "$LLMP_QG_ALIAS" -- \
      python3 -I -B "$here/../m35-glm-4-7-flash/chat_smoke.py" ;;
  swap)
    exec "$f1/swap.sh" "$LLMP_QG_DATA/${1:?NAME}" "$LLMP_QG_ARTIFACT" \
      c159ad66b16edfe5acbe73eb1129656373824ce34ff5ffc2b5f7c9d8681efa25 ;;
  variance)
    phase="${1:?PHASE}"
    exec python3 -I -B "$f1/variance.py" --all-pairs --json "$out/variance-$phase.json" \
      "$out/reference-$phase.jsonl" "$out/reference-$phase-b8.jsonl" \
      "$out/reference-$phase-b64.jsonl" "$out/reference-$phase-b2048.jsonl" \
      "$out/reference-$phase-faoff.jsonl" ;;
  bounds)
    python3 -I -B - "$out" "$here" "$QUANT" << 'PY'
import json, math, pathlib, sys
out, here = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
targets = {"short": 1023, "depth": 9215}
for phase, expected in targets.items():
    target = here / f"bounds-{sys.argv[3]}-{phase}.json"
    if target.exists():
        raise SystemExit(f"{target} exists: bounds are never rewritten")
    v = json.loads((out / f"variance-{phase}.json").read_text())
    pairs = v["pairs"]
    assert len(pairs) == 20 and all(p["targets"] == expected for p in pairs)
    hard = max(len(p["hard"]) for p in pairs)
    mean = max(p["mean_abs_nll_diff"] for p in pairs)
    ppl = max(abs(p["ppl_delta_pct"]) for p in pairs)
    bounds = {
        "expected_targets": expected,
        "near_tie": 0.5,
        "max_hard_mismatches": max(1, 3 * hard),
        "max_abs_ppl_delta_pct": max(2.0, round(2 * ppl, 4)),
        "max_mean_abs_nll_diff": math.ceil(mean * 1.25 * 1000) / 1000,
    }
    note = (f"GLM-F5 {sys.argv[3]} Q-gate, phase {phase}, from llama.cpp's self-variance before any native run "
            f"(prereg.json's rule over the 20 ordered pairs of its five geometries): worst hard "
            f"mismatches {hard}, worst mean |dNLL| {mean:.5f}, worst |PPL change| {ppl:.4f}%.")
    target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                                 indent=1) + "\n")
    print(target.name, bounds)
PY
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
