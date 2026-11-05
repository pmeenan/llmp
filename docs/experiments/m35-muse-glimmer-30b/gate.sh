#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Muse Glimmer 30B's Q-gate step 2 (README.md) through F1's scripts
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
#   gate.sh compare-all [TAG]             a native dump (default -final) against all five reference
#                                         geometries, each with the phase's bounds
#   gate.sh final                         the bounds' and runtime's SHA-256, fresh native dumps,
#                                         compare both phases
#   gate.sh speed|batch|long ENGINE NAME  F1's job.sh/bench.py (native or llama) into
#                                         $LLMP_QG_DATA/NAME: speed at 8K and 32K (3 repeats),
#                                         C1-C12, or one 131,000-ID prompt at the trained context
#   gate.sh swap NAME                     F1's swap.sh against M3's Gemma 3 4B QAT
#   gate.sh contamination NAME            contamination.py against llmp-runtime at 4 slots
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
  compare-all)
    # prereg.json's governing rule: a native dump against EVERY reference geometry
    # (compare-all.sh-style: all five must pass). TAG names the native dump (-final default).
    tag="${1:--final}"
    status=0
    for p in short depth; do
      for g in "" -b8 -b64 -b2048 -faoff; do
        bounds="$here/bounds-$p.json"
        python3 -I -B "$here/../../../tools/reference/logits.py" compare \
          --candidate "$out/native-$p$tag.jsonl" --reference "$out/reference-$p$g.jsonl" \
          --bounds "$bounds" --report "$out/compare-$p$tag-vs${g:--512}.json" --json > /dev/null || status=$?
        python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],sys.argv[3],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),r['hard_mismatches'],r['near_tie_mismatches'])" "$out/compare-$p$tag-vs${g:--512}.json" "$p" "${g:--512}"
      done
    done
    exit $status ;;
  final) exec "$f1/qgate.sh" final "$out" ;;
  speed|batch|long)
    engine="${1:?ENGINE}" name="${2:?NAME}"
    shift 2  # further arguments go to bench.py (e.g. --cells 4,12)
    ids="$LLMP_QG_DATA/ids2/ids.i32"
    case "$mode/$engine" in
      speed/native) exec "$f1/job.sh" native "$LLMP_QG_DATA/$name" "$LLMP_QG_ARTIFACT" 1 40960 -- \
                      speed --depths "${F3_DEPTHS:-8192,32768}" --repeats 5 --ids "$ids" "$@" ;;
      speed/llama) exec "$f1/job.sh" llama "$LLMP_QG_DATA/$name" 1 40960 -- \
                     speed --depths "${F3_DEPTHS:-8192,32768}" --repeats 5 --ids "$ids" ;;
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
  tokenize)
    # llmp-runtime's tokenizer against transformers' IDs on the chat fixtures' texts (F1's
    # tokenize_native.py) and against llama.cpp's on the corpus (tokenize_corpus.py).
    name="${1:?NAME}" repo="$(cd "$here/../../.." && pwd)"
    mkdir -p "$LLMP_QG_DATA/$name"
    exec python3 "$f1/native.py" serve --runtime "$repo/build/spark-native/src/runtime/llmp-runtime" \
      --store "$LLMP_QG_DATA/store" --artifact "$LLMP_QG_ARTIFACT" --out "$LLMP_QG_DATA/$name/run" \
      --slots 1 --context 4096 --chunk 512 --alias "$LLMP_QG_ALIAS" -- \
      bash -c 'st=0; python3 "$0" --fixture "$1" --out "$3/fixture-gguf.json" || st=$?; \
               python3 "$0" --fixture "$2" --out "$3/fixture-checkpoint.json" || st=$?; \
               python3 "$4" --corpus "$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt" \
                 --ids "$5" --out "$3/corpus.json" || st=$?; exit $st' \
      "$f1/tokenize_native.py" "$repo/tests/unit/data/chat/muse-glimmer-gguf.json" \
      "$repo/tests/unit/data/chat/muse-glimmer.json" "$LLMP_QG_DATA/$name" \
      "$here/tokenize_corpus.py" "$LLMP_QG_DATA/ids2/ids.i32" ;;
  swap)
    exec "$f1/swap.sh" "$LLMP_QG_DATA/${1:?NAME}" "$LLMP_QG_ARTIFACT" \
      e6174d3acddbc922af86df7be0b3171b98dbf4d65cd317caf721c75f857ff70b ;;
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
    note = (f"F3 Q-gate step 2, phase {phase}, from llama.cpp's self-variance before any native run "
            f"(prereg.json's rule over the 20 ordered pairs of its five geometries): worst hard "
            f"mismatches {hard}, worst mean |dNLL| {mean:.5f}, worst |PPL change| {ppl:.4f}%.")
    target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                                 indent=1) + "\n")
    print(target.name, bounds)
PY
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
