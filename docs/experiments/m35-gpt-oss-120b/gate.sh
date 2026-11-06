#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# gpt-oss-120b's Q-gate step 2 (README.md) through F1's scripts
# (../m35-qwen38-27b/qgate.sh, variance.py) with this family's inputs
# (env.sh), on spark-b under `spark-job --gpu`. Dumps and reports go to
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
#   gate.sh final                         the bounds' and runtime's SHA-256, fresh native dumps,
#                                         compare both phases
#   gate.sh speed|batch|long ENGINE NAME  F1's job.sh/bench.py (native or llama) into
#                                         $LLMP_QG_DATA/NAME: speed at 8K and 32K (3 repeats),
#                                         C1-C12, or one 131,000-ID prompt at the trained context
#   gate.sh swap NAME                     F1's swap.sh against M3's Gemma 3 4B QAT
#   gate.sh contamination NAME            contamination.py against llmp-runtime at 4 slots
#   gate.sh variance-vllm PHASE           every ordered pair of vLLM's three geometries
#   gate.sh bounds-vllm                   bounds-vllm-{short,depth}.json by prereg-vllm.json's rule
#   gate.sh regate                        the re-gate: bounds' and runtime's hashes first, fresh
#                                         native dumps (512-row chunks), compared with vLLM
#   gate.sh bounds-forward PHASE          bounds-forward-PHASE.json by prereg-forward.json's rule
#                                         (the exact forward's bf16 and q8 variants against its fp32)
#   gate.sh forward-gate PHASE            hashes first, then native (LLMP_QG_ARTIFACT, 512-row
#                                         chunks) against the exact forward's fp32 dump
#   gate.sh regate-hf                     the same over LLMP_QG_ARTIFACT (the safetensors
#                                         artifact, prereg-vllm-hf.json)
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
  speed|batch|long)
    engine="${1:?ENGINE}" name="${2:?NAME}"
    shift 2  # further arguments go to bench.py (e.g. --cells 4,12)
    ids="$LLMP_QG_DATA/ids2/ids.i32"
    case "$mode/$engine" in
      speed/native) exec "$f1/job.sh" native "$LLMP_QG_DATA/$name" "$LLMP_QG_ARTIFACT" 1 40960 -- \
                      speed --depths 8192,32768 --repeats 3 --ids "$ids" "$@" ;;
      speed/llama) exec "$f1/job.sh" llama "$LLMP_QG_DATA/$name" 1 40960 -- \
                     speed --depths 8192,32768 --repeats 3 --ids "$ids" ;;
      batch/native) exec "$f1/job.sh" native "$LLMP_QG_DATA/$name" "$LLMP_QG_ARTIFACT" 12 4096 -- \
                      batch --ids "$ids" "$@" ;;
      batch/llama) exec "$f1/job.sh" llama "$LLMP_QG_DATA/$name" 12 18432 -- batch --ids "$ids" "$@" ;;
      long/native) exec "$f1/job.sh" native "$LLMP_QG_DATA/$name" "$LLMP_QG_ARTIFACT" 1 131072 -- \
                     long --length 131000 --gen 16 --ids "$ids" "$@" ;;
      long/llama) exec "$f1/job.sh" llama "$LLMP_QG_DATA/$name" 1 131072 -- \
                    long --length 131000 --gen 16 --ids "$ids" ;;
      *) echo "unknown engine $engine" >&2; exit 2 ;;
    esac ;;
  contamination)
    name="${1:?NAME}" repo="$(cd "$here/../../.." && pwd)"
    exec python3 "$f1/native.py" serve --runtime "$repo/build/spark-native/src/runtime/llmp-runtime" \
      --store "$LLMP_QG_DATA/store" --artifact "$LLMP_QG_ARTIFACT" --out "$LLMP_QG_DATA/$name" \
      --slots 4 --context 4096 --chunk 4096 --alias "$LLMP_QG_ALIAS" -- \
      bash -c 'exec python3 "$0" --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$here/contamination.py" --ids "$LLMP_QG_DATA/ids2/ids.i32" \
      --out "$LLMP_QG_DATA/$name/contamination.json" ;;
  swap)
    exec "$f1/swap.sh" "$LLMP_QG_DATA/${1:?NAME}" "$LLMP_QG_ARTIFACT" \
      e6174d3acddbc922af86df7be0b3171b98dbf4d65cd317caf721c75f857ff70b ;;
  variance)
    phase="${1:?PHASE}"
    exec python3 -I -B "$f1/variance.py" --all-pairs --json "$out/variance-$phase.json" \
      "$out/reference-$phase.jsonl" "$out/reference-$phase-b8.jsonl" \
      "$out/reference-$phase-b64.jsonl" "$out/reference-$phase-b2048.jsonl" \
      "$out/reference-$phase-faoff.jsonl" ;;
  variance-vllm)
    phase="${1:?PHASE}"
    exec python3 -I -B "$f1/variance.py" --all-pairs --json "$out/variance-vllm-$phase.json" \
      "$out/vllm-$phase.jsonl" "$out/vllm-$phase-b512.jsonl" "$out/vllm-$phase-b2048.jsonl" ;;
  bounds-vllm)
    python3 -I -B - "$out" "$here" << 'PY'
import json, math, pathlib, sys
out, here = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
for phase, expected in {"short": 1023, "depth": 9215}.items():
    target = here / f"bounds-vllm-{phase}.json"
    if target.exists():
        raise SystemExit(f"{target} exists: bounds are never rewritten")
    pairs = json.loads((out / f"variance-vllm-{phase}.json").read_text())["pairs"]
    assert len(pairs) == 6 and all(p["targets"] == expected for p in pairs)
    hard = max(len(p["hard"]) for p in pairs)
    mean = max(p["mean_abs_nll_diff"] for p in pairs)
    ppl = max(abs(p["ppl_delta_pct"]) for p in pairs)
    bounds = {"expected_targets": expected, "near_tie": 0.5,
              "max_hard_mismatches": max(1, 3 * hard),
              "max_abs_ppl_delta_pct": max(2.0, round(2 * ppl, 4)),
              "max_mean_abs_nll_diff": math.ceil(mean * 1.25 * 1000) / 1000}
    note = (f"F4 re-gate against vLLM, phase {phase}, from vLLM's self-variance (prereg-vllm.json's "
            f"rule over the 6 ordered pairs of its three geometries), written before the re-gate's "
            f"native scoring: worst hard {hard}, worst mean |dNLL| {mean:.5f}, worst |PPL change| "
            f"{ppl:.4f}%.")
    target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                                 indent=1) + "\n")
    print(target.name, bounds)
PY
    ;;
  bounds-forward)
    # prereg-forward.json's rule: the reference forward's bf16 and q8 dumps
    # against its fp32 dump, per phase (refuses to overwrite).
    # FWD_WEIGHTS=ggufw (G1, prereg-g1-ggufw.json): the GGUF-weights forward's
    # dumps (PHASE-ggufw-VARIANT.jsonl) into bounds-forward-ggufw-PHASE.json.
    phase="${1:?PHASE}"
    python3 -I -B - "$LLMP_QG_DATA/ref" "$here" "$phase" "$here/../../../tools/reference" \
      "${FWD_WEIGHTS:-}" << 'PY'
import json, math, pathlib, sys
ref, here, phase = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, sys.argv[4])
weights = sys.argv[5]
import logits
target = here / (f"bounds-forward-{weights}-{phase}.json" if weights else f"bounds-forward-{phase}.json")
if target.exists():
    raise SystemExit(f"{target} exists: bounds are never rewritten")
expected = {"short": 1023, "depth": 9215}[phase]
name = f"{phase}-{weights}" if weights else phase
fp32 = logits.Dump(str(ref / f"{name}-fp32.jsonl"))
rows = {}
for v in ("bf16", "q8"):
    r = logits.compare(logits.Dump(str(ref / f"{name}-{v}.jsonl")), fp32, 0.5)
    assert r["targets"] == expected
    rows[v] = {"hard": r["hard_mismatches"], "mean": r["mean_abs_nll_diff"],
               "ppl": r["ppl_delta_pct"], "near": r["near_tie_mismatches"]}
    print(v, rows[v])
hard = max(x["hard"] for x in rows.values())
mean = max(x["mean"] for x in rows.values())
ppl = max(abs(x["ppl"]) for x in rows.values())
bounds = {"expected_targets": expected, "near_tie": 0.5, "max_hard_mismatches": max(1, 3 * hard),
          "max_abs_ppl_delta_pct": max(2.0, round(2 * ppl, 4)),
          "max_mean_abs_nll_diff": math.ceil(mean * 1.25 * 1000) / 1000}
note = (f"{'G1 GGUF-weights' if weights else 'F4 same-weights'} gate against the exact FP32 forward "
        f"(tools/reference/gpt_oss_forward.py{' --gguf' if weights else ''}), "
        f"phase {phase}, by {'prereg-g1-ggufw.json' if weights else 'prereg-forward.json'}'s rule from the forward's own bf16 and q8 variants "
        f"against its fp32 variant, written before native is scored under it: "
        + "; ".join(f"{v} hard {x['hard']}, mean |dNLL| {x['mean']:.5f}, PPL {x['ppl']:+.4f}%"
                    for v, x in rows.items()))
target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                             indent=1) + "\n")
print(target.name, bounds)
PY
    ;;
  forward-gate)
    # prereg-forward.json's gate: the bounds' and runtime's hashes first, a
    # fresh native dump (512-row chunks) of LLMP_QG_ARTIFACT, compared with
    # the forward's fp32 dump. FWD_TAG names the dump (-fwd-hf default).
    phase="${1:?PHASE}" tag="${FWD_TAG:--fwd-hf}"
    echo "artifact $LLMP_QG_ARTIFACT"
    sha256sum "$here/bounds-forward-$phase.json" \
      "$here/../../../build/spark-native/src/runtime/llmp-runtime" "$LLMP_QG_DATA/ref/$phase-fp32.jsonl"
    "$f1/qgate.sh" native "$out" "$phase" 512 "$tag"
    status=0
    python3 -I -B "$here/../../../tools/reference/logits.py" compare \
      --candidate "$out/native-$phase$tag.jsonl" --reference "$LLMP_QG_DATA/ref/$phase-fp32.jsonl" \
      --bounds "$here/bounds-forward-$phase.json" --report "$out/compare-forward-$phase$tag.json" \
      --json > /dev/null || status=$?
    python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),r['hard_mismatches'],r['near_tie_mismatches'])" "$out/compare-forward-$phase$tag.json" "$phase"
    exit $status ;;
  regate|regate-hf)
    # regate-hf: the same bounds over native on the safetensors artifact
    # (prereg-vllm-hf.json; LLMP_QG_ARTIFACT names it).
    tag=-regate
    if [ "$mode" = regate-hf ]; then
      tag=-regate-hf
      echo "artifact $LLMP_QG_ARTIFACT"
    fi
    sha256sum "$here/bounds-vllm-short.json" "$here/bounds-vllm-depth.json" \
      "$here/../../../build/spark-native/src/runtime/llmp-runtime"
    status=0
    for p in short depth; do
      "$f1/qgate.sh" native "$out" "$p" 512 "$tag"
      python3 -I -B "$here/../../../tools/reference/logits.py" compare \
        --candidate "$out/native-$p$tag.jsonl" --reference "$out/vllm-$p.jsonl" \
        --bounds "$here/bounds-vllm-$p.json" --report "$out/compare-vllm-$p$tag.json" \
        --json > /dev/null || status=$?
      python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),r['hard_mismatches'],r['near_tie_mismatches'])" "$out/compare-vllm-$p$tag.json" "$p"
    done
    exit $status ;;
  bounds)
    python3 -I -B - "$out" "$here" << 'PY'
import json, math, pathlib, sys
out, here = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
targets = {"short": 1023, "depth": 9215}
for phase, expected in targets.items():
    target = here / f"bounds-{phase}.json"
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
    note = (f"F4 Q-gate step 2, phase {phase}, from llama.cpp's self-variance before any native run "
            f"(prereg.json's rule over the 20 ordered pairs of its five geometries): worst hard "
            f"mismatches {hard}, worst mean |dNLL| {mean:.5f}, worst |PPL change| {ppl:.4f}%.")
    target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                                 indent=1) + "\n")
    print(target.name, bounds)
PY
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
