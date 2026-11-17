#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# F9a's Q-gate (README.md) for Phi-3.5-mini and Command-R 7B Q8_0 through F1's scripts
# (../m35-qwen38-27b/), with each family's inputs (env.sh; F9A_MODEL=phi|cmdr; F9A_ARTIFACT the
# artifact), on a Spark. Dumps and reports go to $LLMP_QG_DATA/qg (outside Git).
#   gate.sh import                        llmp import of the staged GGUF into $LLMP_QG_DATA/store
#   gate.sh ids                           corpus -> ids1/ids.i32 (F1 run.sh prepare; needs F9A_BIN, F9A_IDS)
#   gate.sh prompts                       prompts-{short,depth}.json (1,024 and $F9A_DEPTH IDs)
#   gate.sh reference PHASE [TAG ARGS...] llamacpp_logits (default 512-row batches, flash attention on)
#   gate.sh variance PHASE                every ordered pair of the five reference geometries
#   gate.sh bounds                        bounds-{short,depth}.json by prereg.json's rule (refuses to overwrite)
#   gate.sh native PHASE [CHUNK [TAG]]    llmp-runtime's dump (F9A_CTX: context)
#   gate.sh compareall PHASE TAG          a native dump against all five reference geometries
#   gate.sh speed|batch ENGINE NAME       F1's job.sh/bench.py (native or llama)
#   gate.sh contamination NAME            F5's contamination.py against llmp-runtime at 4 slots
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$here/env.sh"
f1="$here/../m35-qwen38-27b"
f5="$here/../m35-glm-4-7-flash"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
build="${F9A_BUILD:-spark-native}"
out="$LLMP_QG_DATA/qg"
mode="${1:?mode}"
shift
mkdir -p "$out"
case "$mode" in
  import)
    mkdir -m 700 -p "$LLMP_QG_DATA/store"
    "$repo/build/$build/src/cli/llmp" import "$LLMP_QG_MODELS/$LLMP_QG_MODEL_FILE" --store "$LLMP_QG_DATA/store" ;;
  ids)
    "$f1/run.sh" prepare "${F9A_IDS:?F9A_IDS out dir (must not exist)}" "${F9A_BIN:?F9A_BIN collect_reference dir}" 12000 ;;
  prompts)
    python3 -I -B - "$LLMP_QG_DATA/ids1/ids.i32" "$out" "$F9A_DEPTH" << 'EOF2'
import json, struct, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
out = pathlib.Path(sys.argv[2])
for name, count in (("short", 1024), ("depth", int(sys.argv[3]))):
    (out / f"ids-{name}.json").write_text(json.dumps({name: ids[:count]}))
EOF2
    for p in short depth; do
      python3 -I -B "$ref/logits.py" prompts --ids-json "$out/ids-$p.json" --out "$out/prompts-$p.json" \
        --source "m3-reference-corpus.txt (55381941...), the GGUF's tokenizer via llama.cpp v0.6.0, no BOS, first IDs"
    done
    sha256sum "$out"/prompts-*.json ;;
  reference|native)
    phase="${1:?PHASE}"; shift
    # LongRoPE's table follows the context on both engines (llama.cpp: n_ctx_seq above the original
    # context): the short phase's reference n_ctx is 1,024, so native serves it at 4,096.
    [[ "$mode/$phase/$F9A_MODEL" == native/short/phi ]] && export LLMP_QG_CONTEXT=4096
    exec "$f1/qgate.sh" "$mode" "$out" "$phase" "$@" ;;
  compareall)
    phase="${1:?PHASE}" tag="${2-}"
    status=0
    for g in "" -b8 -b64 -b2048 -faoff; do
      python3 -I -B "$ref/logits.py" compare \
        --candidate "$out/native-$phase$tag.jsonl" --reference "$out/reference-$phase$g.jsonl" \
        --bounds "$here/bounds-$phase-$F9A_MODEL.json" --report "$out/compare-$phase$tag-vs${g:--512}.json" \
        --json > /dev/null || status=$?
      python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],sys.argv[3],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),r['hard_mismatches'],r['near_tie_mismatches'])" "$out/compare-$phase$tag-vs${g:--512}.json" "$phase" "vs${g:--512}"
    done
    exit $status ;;
  variance)
    phase="${1:?PHASE}"
    exec python3 -I -B "$f1/variance.py" --all-pairs --json "$out/variance-$phase.json" \
      "$out/reference-$phase.jsonl" "$out/reference-$phase-b8.jsonl" \
      "$out/reference-$phase-b64.jsonl" "$out/reference-$phase-b2048.jsonl" \
      "$out/reference-$phase-faoff.jsonl" ;;
  bounds)
    python3 -I -B - "$out" "$here" "$F9A_MODEL" "$F9A_DEPTH" << 'EOF2'
import json, math, pathlib, sys
out, here, model, depth = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
targets = {"short": 1023, "depth": depth - 1}
for phase, expected in targets.items():
    target = here / f"bounds-{phase}-{model}.json"
    if target.exists():
        raise SystemExit(f"{target} exists: bounds are never rewritten")
    v = json.loads((out / f"variance-{phase}.json").read_text())
    pairs = v["pairs"]
    assert len(pairs) == 20 and all(p["targets"] == expected for p in pairs)
    hard = max(len(p["hard"]) for p in pairs)
    mean = max(p["mean_abs_nll_diff"] for p in pairs)
    ppl = max(abs(p["ppl_delta_pct"]) for p in pairs)
    bounds = {"expected_targets": expected, "near_tie": 0.5, "max_hard_mismatches": max(1, 3 * hard),
              "max_abs_ppl_delta_pct": max(2.0, round(2 * ppl, 4)),
              "max_mean_abs_nll_diff": math.ceil(mean * 1.25 * 1000) / 1000}
    note = (f"F9a Q-gate, {model} Q8_0, phase {phase}, from llama.cpp's self-variance before any native run "
            f"(prereg.json's rule over the 20 ordered pairs): worst hard {hard}, mean |dNLL| {mean:.5f}, "
            f"|PPL change| {ppl:.4f}%.")
    target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds}, indent=1) + "\n")
    print(target.name, bounds)
EOF2
    ;;
  speed|batch)
    engine="${1:?ENGINE}" name="${2:?NAME}"
    shift 2
    ids="$LLMP_QG_DATA/ids1/ids.i32"
    ctx="${F9A_CTX:-16384}"
    case "$mode/$engine" in
      speed/native) exec "$f1/job.sh" native "$LLMP_QG_DATA/$name" "$LLMP_QG_ARTIFACT" 1 "$ctx" -- \
                      speed --depths "${F9A_DEPTHS:-8192}" --repeats "${F9A_REPEATS:-3}" --warmup --gen-long 512 --ids "$ids" "$@" ;;
      speed/llama) exec "$f1/job.sh" llama "$LLMP_QG_DATA/$name" 1 "$ctx" -- \
                     speed --depths "${F9A_DEPTHS:-8192}" --repeats "${F9A_REPEATS:-3}" --warmup --gen-long 512 --ids "$ids" ;;
      batch/native) exec "$f1/job.sh" native "$LLMP_QG_DATA/$name" "$LLMP_QG_ARTIFACT" 4 4096 -- \
                      batch --ids "$ids" "$@" ;;
      batch/llama) exec "$f1/job.sh" llama "$LLMP_QG_DATA/$name" 4 6144 -- batch --ids "$ids" "$@" ;;
      *) echo "unknown engine $engine" >&2; exit 2 ;;
    esac ;;
  contamination)
    name="${1:?NAME}"
    exec python3 "$f1/native.py" serve --runtime "$repo/build/$build/src/runtime/llmp-runtime" \
      --store "$LLMP_QG_DATA/store" --artifact "$LLMP_QG_ARTIFACT" --out "$LLMP_QG_DATA/$name" \
      --slots 4 --context 4096 --chunk 4096 --alias "$LLMP_QG_ALIAS" -- \
      bash -c 'exec python3 "$0" --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$f5/contamination.py" --ids "$LLMP_QG_DATA/ids1/ids.i32" \
      --out "$LLMP_QG_DATA/$name/contamination.json" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
