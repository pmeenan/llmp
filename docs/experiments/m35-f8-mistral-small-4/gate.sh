#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Mistral Small 4's Q-gate (README.md) through F1's scripts (../m35-qwen38-27b/)
# and F5's helpers (../m35-glm-4-7-flash/), with this family's inputs (env.sh;
# F8_QUANT picks the GGUF, F8_REFVAR a metadata arm, F8_ARTIFACT the artifact), on a
# Spark under spark-job. Dumps and reports go to $LLMP_QG_DATA/qg-QUANT[-REFVAR]
# (outside Git); the prompts are shared (one tokenizer).
#
#   gate.sh metaarm VAR KEY=f32:V...      gguf-QUANT-VAR: shard 1's metadata rewritten
#                                         (gguf_meta.py), shards 2-3 hard-linked
#   gate.sh prompts                       prompts-{short,depth,long}.json (1,024, 8,192
#                                         and 9,216 IDs) from ids1 (run.sh prepare)
#   gate.sh reference PHASE [TAG ARGS...] llamacpp_logits (512-row batches, flash on)
#   gate.sh variance PHASE                every ordered pair of the five geometries
#   gate.sh bounds                        bounds-{short,depth}.json by prereg.json's rule
#   gate.sh import                        llmp import of the staged GGUF into the store
#   gate.sh smoke ARTIFACT                one chat turn ("Paris"; F8_RUNTIME: another runtime command)
#   gate.sh native PHASE [CHUNK [TAG]]    llmp-runtime's dump
#   gate.sh compareall PHASE TAG          a native dump against all five geometries
#   gate.sh compare PHASE TAG BOUNDS REF  a native dump against one dump
#   gate.sh speed|batch ENGINE NAME       F1's job.sh (native or llama)
#   gate.sh contamination NAME            F5's contamination.py at 4 slots
#   gate.sh exl3ref BPW PHASE CHUNK [fold] ExLlamaV3 v1.6.6 on the archived EXL3 (BPW 2, 3 or 4),
#                                         CHUNK-token cached forwards (0: one uncached forward);
#                                         fold: --yarn-mscale-fold (section 2's arithmetic) ->
#                                         qg-exl3-BPW/exl3-PHASE-cCHUNK[-fold].jsonl
#   gate.sh exl3native BPW PHASE ARTIFACT  llmp-runtime's dump of the EXL3 artifact (512-row chunks)
#   gate.sh exl3bounds BPW PHASE          bounds-PHASE-exl3-BPW.json (prereg-exl3.json's rule)
#   gate.sh exl3compare BPW PHASE         the native dump against the four fold-arm geometries
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$here/env.sh"
f1="$here/../m35-qwen38-27b"
f5="$here/../m35-glm-4-7-flash"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
quant="${F8_QUANT:-MXFP4_MOE}"
out="$LLMP_QG_DATA/qg-$quant${F8_REFVAR:+-$F8_REFVAR}${LLMP_QG_IMAGE_KEY:+-$LLMP_QG_IMAGE_KEY}"
mode="${1:?mode}"
shift
mkdir -p "$out"
case "$mode" in
  metaarm)
    var="${1:?VAR}"; shift
    dir="$LLMP_QG_DATA/gguf-$quant-$var"
    mkdir -p "$dir"
    python3 -I -B "$here/gguf_meta.py" "$LLMP_QG_STAGED/$LLMP_QG_MODEL_FILE" "$dir/$LLMP_QG_MODEL_FILE" "$@"
    for f in "$LLMP_QG_STAGED"/*-0000[23]-of-00003.gguf; do ln -f "$f" "$dir/"; done
    sha256sum "$dir/$LLMP_QG_MODEL_FILE" ;;
  prompts)
    mkdir -p "$LLMP_QG_DATA/prompts"
    python3 -I -B - "$LLMP_QG_DATA/ids1/ids.i32" "$LLMP_QG_DATA/prompts" << 'PY'
import json, struct, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
out = pathlib.Path(sys.argv[2])
for name, count in (("short", 1024), ("depth", 8192), ("long", 9216)):
    (out / f"ids-{name}.json").write_text(json.dumps({name: ids[:count]}))
PY
    for p in short depth long; do
      python3 -I -B "$ref/logits.py" prompts --ids-json "$LLMP_QG_DATA/prompts/ids-$p.json" \
        --out "$LLMP_QG_DATA/prompts/prompts-$p.json" \
        --source "m3-reference-corpus.txt (55381941...), GGUF tokenizer via llama.cpp v0.6.0, no BOS, first IDs"
    done
    sha256sum "$LLMP_QG_DATA"/prompts/prompts-*.json ;;
  import)
    mkdir -m 700 -p "$LLMP_QG_STORE"
    "$repo/build/spark-native/src/cli/llmp" import "${F8_SRC:-$LLMP_QG_MODELS}" --store "$LLMP_QG_STORE" ;;
  smoke)
    artifact="${1:?ARTIFACT}"
    python3 "$f1/native.py" serve --runtime "${F8_RUNTIME:-$repo/build/spark-native/src/runtime/llmp-runtime}" \
      --store "$LLMP_QG_STORE" --artifact "$artifact" --out "$out/smoke-${artifact:0:8}" \
      --slots 1 --context 4096 --alias mistral4 -- \
      python3 -I -B -c '
import json, os, sys, urllib.request
body = {"model": "mistral4", "max_tokens": 48, "temperature": 0,
        "messages": [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]}
req = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
reply = json.loads(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=1800).read())
text = reply["choices"][0]["message"].get("content") or ""
print(json.dumps(reply["choices"][0]), reply.get("usage"))
sys.exit(0 if "Paris" in text else 1)' ;;
  reference|native)
    phase="${1:?PHASE}"; shift
    cp -n "$LLMP_QG_DATA/prompts/prompts-$phase.json" "$out/" 2> /dev/null || true
    exec "$f1/qgate.sh" "$mode" "$out" "$phase" "$@" ;;
  variance)
    phase="${1:?PHASE}"
    exec python3 -I -B "$f1/variance.py" --all-pairs --json "$out/variance-$phase.json" \
      "$out/reference-$phase.jsonl" "$out/reference-$phase-b8.jsonl" \
      "$out/reference-$phase-b64.jsonl" "$out/reference-$phase-b2048.jsonl" \
      "$out/reference-$phase-faoff.jsonl" ;;
  bounds)
    suffix="${1:-}"
    python3 -I -B - "$out" "$here" "$suffix" "$quant${F8_REFVAR:+-$F8_REFVAR}" << 'PY'
import json, math, pathlib, sys
out, here, suffix, arm = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4]
for phase, expected in {"short": 1023, "depth": 8191}.items():
    target = here / f"bounds-{phase}{suffix}.json"
    if target.exists():
        raise SystemExit(f"{target} exists: bounds are never rewritten")
    pairs = json.loads((out / f"variance-{phase}.json").read_text())["pairs"]
    assert len(pairs) == 20 and all(p["targets"] == expected for p in pairs)
    hard = max(len(p["hard"]) for p in pairs)
    mean = max(p["mean_abs_nll_diff"] for p in pairs)
    ppl = max(abs(p["ppl_delta_pct"]) for p in pairs)
    bounds = {"expected_targets": expected, "near_tie": 0.5, "max_hard_mismatches": max(1, 3 * hard),
              "max_abs_ppl_delta_pct": max(2.0, round(2 * ppl, 4)),
              "max_mean_abs_nll_diff": math.ceil(mean * 1.25 * 1000) / 1000}
    note = (f"F8 Q-gate, Mistral Small 4 {arm}, phase {phase}, from llama.cpp's self-variance before any "
            f"native run (prereg.json's rule over the 20 ordered pairs of its five geometries): worst "
            f"hard mismatches {hard}, worst mean |dNLL| {mean:.5f}, worst |PPL change| {ppl:.4f}%.")
    target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                                 indent=1) + "\n")
    print(target.name, bounds)
PY
    ;;
  compareall)
    phase="${1:?PHASE}" tag="${2-}" bsuffix="${3-}"
    status=0
    for g in "" -b8 -b64 -b2048 -faoff; do
      python3 -I -B "$ref/logits.py" compare \
        --candidate "$out/native-$phase$tag.jsonl" --reference "$out/reference-$phase$g.jsonl" \
        --bounds "$here/bounds-$phase$bsuffix.json" --report "$out/compare-$phase$tag-vs${g:--512}.json" \
        --json > /dev/null || status=$?
      python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],sys.argv[3],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),r['hard_mismatches'],r['near_tie_mismatches'])" "$out/compare-$phase$tag-vs${g:--512}.json" "$phase" "vs${g:--512}"
    done
    exit $status ;;
  compare)
    phase="${1:?PHASE}" tag="${2?TAG}" bounds="${3:?BOUNDS}" reference="${4:?REF}"
    name="$(basename "$reference" .jsonl)"
    python3 -I -B "$ref/logits.py" compare --candidate "$out/native-$phase$tag.jsonl" \
      --reference "$reference" --bounds "$here/$bounds" \
      --report "$out/compare-$phase$tag-vs-$name.json" --json > /dev/null && status=0 || status=$?
    python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),r['hard_mismatches'],r['near_tie_mismatches'])" "$out/compare-$phase$tag-vs-$name.json" "$name"
    exit $status ;;
  speed|batch)
    engine="${1:?ENGINE}" name="${2:?NAME}"
    shift 2
    ids="$LLMP_QG_DATA/ids2/ids.i32"
    case "$mode/$engine" in
      speed/native) exec "$f1/job.sh" native "$LLMP_QG_DATA/$name" "$LLMP_QG_ARTIFACT" 1 "${F8_CTX:-16384}" -- \
                      speed --depths "${F8_DEPTHS:-8192}" --repeats "${F8_REPEATS:-3}" --warmup --gen-long 512 --ids "$ids" "$@" ;;
      speed/llama) exec "$f1/job.sh" llama "$LLMP_QG_DATA/$name" 1 "${F8_CTX:-16384}" -- \
                     speed --depths "${F8_DEPTHS:-8192}" --repeats "${F8_REPEATS:-3}" --warmup --gen-long 512 --ids "$ids" ;;
      batch/native) exec "$f1/job.sh" native "$LLMP_QG_DATA/$name" "$LLMP_QG_ARTIFACT" 4 4096 -- \
                      batch --cells 1,2,4 --ids "$ids" "$@" ;;
      batch/llama) exec "$f1/job.sh" llama "$LLMP_QG_DATA/$name" 4 6144 -- batch --cells 1,2,4 --ids "$ids" "$@" ;;
      *) echo "unknown engine $engine" >&2; exit 2 ;;
    esac ;;
  contamination)
    name="${1:?NAME}"
    exec python3 "$f1/native.py" serve --runtime "$repo/build/spark-native/src/runtime/llmp-runtime" \
      --store "$LLMP_QG_STORE" --artifact "$LLMP_QG_ARTIFACT" --out "$LLMP_QG_DATA/$name" \
      --slots 4 --context 4096 --chunk 4096 --alias "$LLMP_QG_ALIAS" -- \
      bash -c 'exec python3 "$0" --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$f5/contamination.py" --ids "$LLMP_QG_DATA/ids2/ids.i32" \
      --out "$LLMP_QG_DATA/$name/contamination.json" ;;
  exl3ref|exl3native)
    bpw="${1:?BPW}" phase="${2:?PHASE}"
    case "$bpw" in
      2) rev=2a11afcd95023bbe7e840cfe9978e85d6526c6d1 ;;
      3) rev=0c2fc726b6be9359236c75eed71eda97ddc2a156 ;;
      4) rev=1aabb209e7961258acea420e9e62b45c5bb80351 ;;
      *) echo "bpw 2, 3 or 4" >&2; exit 2 ;;
    esac
    ckpt="turboderp/Mistral-Small-4-119B-2603-exl3@$rev"
    xo="$LLMP_QG_DATA/qg-exl3-$bpw"
    mkdir -p "$xo"
    cp -n "$LLMP_QG_DATA/prompts/prompts-$phase.json" "$xo/" 2> /dev/null || true
    if [[ "$mode" == exl3ref ]]; then
      chunk="${3:?CHUNK}" fold="${4:-}"
      image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['exl3']['image_id'])" "$ref/images/images.json")
      sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
        -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
        -v "$xo:/out" -v "$ref:/llmp:ro" -v "/mnt/llm/checkpoints/hf/$ckpt:/ckpt:ro" "$image" \
        python3 -I -B /llmp/logits_exl3.py --model /ckpt --prompts "/out/prompts-$phase.json" \
        --checkpoint "$ckpt" --image "llmp-exl3-reference:20261103@$image" --chunk "$chunk" \
        ${fold:+--yarn-mscale-fold} --out "/out/exl3-$phase-c$chunk${fold:+-fold}.jsonl"
      sha256sum "$xo/exl3-$phase-c$chunk${fold:+-fold}.jsonl"
    else
      export LLMP_QG_ARTIFACT="${3:?ARTIFACT}" LLMP_QG_CONTEXT=10240
      exec "$f1/qgate.sh" native "$xo" "$phase" 512
    fi ;;
  exl3bounds)
    # The governing ExLlamaV3 arm (prereg-addendum-20261116.json): stock (plain scale), or
    # F8_X3ARM=fold for the mscale^2 fold arm.
    bpw="${1:?BPW}" phase="${2:?PHASE}" xo="$LLMP_QG_DATA/qg-exl3-${1:?}" arm="${F8_X3ARM:+-$F8_X3ARM}"
    python3 -I -B "$f1/variance.py" --all-pairs --json "$xo/variance-$phase$arm.json" \
      "$xo/exl3-$phase-c0$arm.jsonl" "$xo/exl3-$phase-c512$arm.jsonl" \
      "$xo/exl3-$phase-c64$arm.jsonl" "$xo/exl3-$phase-c8$arm.jsonl"
    python3 -I -B - "$xo" "$here" "$bpw" "$phase" "$arm" << 'PY'
import json, math, pathlib, sys
xo, here, bpw, phase, arm = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
target = here / f"bounds-{phase}-exl3-{bpw}{arm}.json"
if target.exists():
    raise SystemExit(f"{target} exists: bounds are never rewritten")
pairs = json.loads((xo / f"variance-{phase}{arm}.json").read_text())["pairs"]
expected = {"short": 1023, "depth": 8191}[phase]
assert len(pairs) == 12 and all(p["targets"] == expected for p in pairs)
hard = max(len(p["hard"]) for p in pairs)
mean = max(p["mean_abs_nll_diff"] for p in pairs)
ppl = max(abs(p["ppl_delta_pct"]) for p in pairs)
bounds = {"expected_targets": expected, "near_tie": 0.5,
          "max_hard_mismatches": max(1, math.ceil(1.25 * hard)),
          "max_abs_ppl_delta_pct": max(1.0, round(1.25 * ppl, 4)),
          "max_mean_abs_nll_diff": math.ceil(mean * 1.25 * 1000) / 1000}
note = (f"F8 EXL3 {bpw}-bit gate, phase {phase}, from ExLlamaV3 v1.6.6's {arm[1:] or 'stock'} arm over "
        f"its four geometries (prereg-exl3.json, prereg-addendum-20261116.json): worst hard {hard}, mean |dNLL| {mean:.5f}, |PPL change| {ppl:.4f}%.")
target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                             indent=1) + "\n")
print(target.name, bounds)
PY
    ;;
  exl3compare)
    bpw="${1:?BPW}" phase="${2:?PHASE}" xo="$LLMP_QG_DATA/qg-exl3-${1:?}" arm="${F8_X3ARM:+-$F8_X3ARM}"
    status=0
    for c in 0 512 64 8; do
      python3 -I -B "$ref/logits.py" compare --candidate "$xo/native-$phase.jsonl" \
        --reference "$xo/exl3-$phase-c$c$arm.jsonl" --bounds "$here/bounds-$phase-exl3-$bpw$arm.json" \
        --report "$xo/compare-$phase-vs-c$c.json" --json > /dev/null || status=$?
      python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),r['hard_mismatches'],r['near_tie_mismatches'])" "$xo/compare-$phase-vs-c$c.json" "$phase-vs-c$c"
    done
    exit $status ;;
  exl3speed)
    # ExLlamaV3's own generator (m35-d2f2-moe-experts/exl3_speed.py): DEPTH-token prompts,
    # GEN tokens, CONC concurrent jobs, 3 repeats, F16 K/V, stock (plain) arithmetic.
    bpw="${1:?BPW}" depth="${2:?DEPTH}" conc="${3:?CONC}" name="${4:?NAME}"
    case "$bpw" in
      2) rev=2a11afcd95023bbe7e840cfe9978e85d6526c6d1 ;;
      3) rev=0c2fc726b6be9359236c75eed71eda97ddc2a156 ;;
      4) rev=1aabb209e7961258acea420e9e62b45c5bb80351 ;;
      *) echo "bpw 2, 3 or 4" >&2; exit 2 ;;
    esac
    so="$LLMP_QG_DATA/$name"; mkdir -p "$so"
    image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['exl3']['image_id'])" "$ref/images/images.json")
    python3 -I -B "$here/dropcache.py" "/mnt/llm/checkpoints/hf/turboderp/Mistral-Small-4-119B-2603-exl3@$rev" || true
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$so:/out" -v "$repo/docs/experiments/m35-d2f2-moe-experts:/exp:ro" -v "$LLMP_QG_DATA/ids2:/ids:ro" \
      -v "/mnt/llm/checkpoints/hf/turboderp/Mistral-Small-4-119B-2603-exl3@$rev:/ckpt:ro" "$image" \
      python3 -I -B /exp/exl3_speed.py --model /ckpt --ids /ids/ids.i32 --out "/out/speed-$depth-c$conc.json" \
      --depth "$depth" --gen "${F8_GEN:-128}" --repeats "${F8_REPEATS:-3}" --concurrency "$conc"
    tail -c 1200 "$so/speed-$depth-c$conc.json"; echo ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
