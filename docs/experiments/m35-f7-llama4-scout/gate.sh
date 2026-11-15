#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Llama 4 Scout's Q-gate (README.md) through F1's scripts (../m35-qwen38-27b/)
# and F5's helpers (../m35-glm-4-7-flash/), with this family's inputs
# (env.sh; F7_QUANT picks the GGUF, F7_ARTIFACT its artifact), on a Spark
# under `spark-job --gpu`. Dumps and reports go to $LLMP_QG_DATA/qg-QUANT
# (outside Git); the prompts are shared (one tokenizer).
#
#   gate.sh prompts                       prompts-{short,depth}.json from ids1 (run.sh prepare)
#   gate.sh reference PHASE [TAG ARGS...] llamacpp_logits (default 512-row batches, flash
#                                         attention on; TAG: a variant geometry)
#   gate.sh variance PHASE                every ordered pair of the five reference geometries
#   gate.sh bounds                        bounds-{short,depth}.json by prereg.json's rule
#                                         (Q8_0's; refuses to overwrite)
#   gate.sh native PHASE [CHUNK [TAG]]    llmp-runtime's dump
#   gate.sh compareall PHASE TAG          a native dump against all five reference geometries
#   gate.sh compare PHASE TAG BOUNDS REF  a native dump against one reference dump
#   gate.sh hf                            transformers on the BF16 safetensors (short) ->
#                                         $LLMP_QG_DATA/qg-hf/reference-short-bf16.jsonl
#                                         (F7_HF_DTYPE float32, F7_HF_TAG f32: its FP32 dump)
#   gate.sh hfbounds                      bounds-short-hf.json from those two dumps
#                                         (F7_HF_CKPT: another transformers checkpoint)
#   gate.sh boundsquant QUANT NAME        bounds-short-NAME.json from QUANT's own five geometries
#   gate.sh qualitybounds QUANT NAME TRUTH  bounds-short-NAME.json: QUANT's geometries vs TRUTH
#   gate.sh speed|batch ENGINE NAME       F1's job.sh/bench.py (native or llama) into
#                                         $LLMP_QG_DATA/NAME
#   gate.sh contamination NAME            F5's contamination.py against llmp-runtime at 4 slots
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$here/env.sh"
f1="$here/../m35-qwen38-27b"
f5="$here/../m35-glm-4-7-flash"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
quant="${F7_QUANT:-UD-Q4_K_XL}"
out="$LLMP_QG_DATA/qg-$quant"
mode="${1:?mode}"
shift
mkdir -p "$out"
case "$mode" in
  import)
    mkdir -m 700 -p "$LLMP_QG_DATA/store"
    "$repo/build/spark-native/src/cli/llmp" import "${F7_SRC:-$LLMP_QG_MODELS}" --store "$LLMP_QG_DATA/store" ;;
  smoke)
    artifact="${1:?ARTIFACT}"
    python3 "$f1/native.py" serve --runtime "$repo/build/spark-native/src/runtime/llmp-runtime" \
      --store "$LLMP_QG_DATA/store" --artifact "$artifact" --out "$out/smoke-${artifact:0:8}" \
      --slots 1 --context 4096 --alias scout -- \
      python3 -I -B -c '
import json, os, sys, urllib.request
body = {"model": "scout", "max_tokens": 32, "temperature": 0,
        "messages": [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]}
req = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
reply = json.loads(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=1800).read())
text = reply["choices"][0]["message"]["content"]
print(json.dumps(reply["choices"][0]), reply.get("usage"))
sys.exit(0 if "Paris" in text else 1)' ;;
  vllm)
    # vLLM on the staged NVFP4 at one max-num-batched-tokens (TAG BATCHED): short and depth -> reference-PHASE-nvfp4-TAG.jsonl
    tag="${1:?TAG}" batched="${2:?BATCHED}"
    nv="$HOME/.local/share/llmp/models/nvidia/Llama-4-Scout-17B-16E-Instruct-NVFP4@9417590c"
    img() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]])" "$ref/images/images.json" "$1" "$2"; }
    vname="llmp-f7-vllm-$$"
    port=18953
    trap 'sudo -n docker logs "$vname" > "$out/vllm-server-$tag.log" 2>&1 || true; sudo -n docker rm -f "$vname" > /dev/null 2>&1 || true' EXIT
    for p in short depth; do cp -n "$LLMP_QG_DATA/prompts/prompts-$p.json" "$out/" 2> /dev/null || true; done
    sudo -n docker run -d --name "$vname" --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=16g --tmpfs /root:rw,exec,size=8g --network host --gpus all --shm-size 8g \
      -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
      -v "$out:/out" -v "$ref:/llmp:ro" -v "$nv:/ckpt:ro" --entrypoint vllm "$(img vllm image_id)" \
      serve /ckpt --served-model-name scout --host 127.0.0.1 --port "$port" --kv-cache-dtype auto \
      --no-enable-prefix-caching --generation-config vllm --max-model-len 10240 \
      --gpu-memory-utilization "${F7_VLLM_UTIL:-0.8}" --max-num-seqs 1 --max-logprobs 20 \
      --logprobs-mode raw_logprobs --max-num-batched-tokens "$batched" --enforce-eager > /dev/null
    probe="import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:$port/v1/models',timeout=5).status == 200 else 1)"
    ready=0
    for _ in $(seq 360); do
      sudo -n docker exec "$vname" python3 -c "$probe" > /dev/null 2>&1 && { ready=1; break; }
      [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$vname")" == true ]] || { echo "vLLM exited" >&2; sudo -n docker logs "$vname" 2>&1 | tail -40 >&2; exit 1; }
      sleep 5
    done
    [[ $ready == 1 ]] || { echo "vLLM not ready" >&2; exit 1; }
    for p in short depth; do
      sudo -n docker exec "$vname" python3 -I -B /llmp/logits.py openai --base "http://127.0.0.1:$port" \
        --model scout --prompts "/out/prompts-$p.json" --top-k 20 --engine vllm \
        --engine-pin "$(img vllm source_pin)" --checkpoint nvidia/Llama-4-Scout-17B-16E-Instruct-NVFP4@9417590c \
        --image "$(img vllm image_id)" --server-args "vllm serve /ckpt --max-num-batched-tokens $batched" \
        --out "/out/reference-$p-nvfp4-$tag.jsonl"
      sha256sum "$out/reference-$p-nvfp4-$tag.jsonl"
    done ;;
  prompts)
    "$f1/qgate.sh" prompts "$LLMP_QG_DATA/prompts"
    ;;
  reference|native)
    phase="${1:?PHASE}"; shift
    cp -n "$LLMP_QG_DATA/prompts/prompts-$phase.json" "$out/" 2> /dev/null || true
    exec "$f1/qgate.sh" "$mode" "$out" "$phase" "$@" ;;
  compareall)
    phase="${1:?PHASE}" tag="${2-}"
    status=0
    for g in "" -b8 -b64 -b2048 -faoff; do
      python3 -I -B "$ref/logits.py" compare \
        --candidate "$out/native-$phase$tag.jsonl" --reference "$out/reference-$phase$g.jsonl" \
        --bounds "$here/bounds-$phase.json" --report "$out/compare-$phase$tag-vs${g:--512}.json" \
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
  hf)
    bf16="${F7_HF_CKPT:-google/gemma-4-E4B-it@ee0ef6023621cff504d758262d4e04895a5af4a2}"
    hf_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['hf']['image_id'])" "$ref/images/images.json")
    hf_out="$LLMP_QG_DATA/qg-hf"
    mkdir -p "$hf_out"
    cp -n "$LLMP_QG_DATA/prompts/prompts-short.json" "$hf_out/" 2> /dev/null || true
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$hf_out:/out" -v "$ref:/llmp:ro" -v "/mnt/llm/checkpoints/hf/$bf16:/ckpt:ro" "$hf_image" \
      python3 -I -B /llmp/logits_hf.py --model /ckpt --prompts /out/prompts-short.json \
      --dtype "${F7_HF_DTYPE:-bfloat16}" --attn "${F7_HF_ATTN:-default}" --checkpoint "$bf16" \
      --image "llmp-hf-reference:20261103@$hf_image" \
      --out "/out/reference-short-${F7_HF_TAG:-bf16}.jsonl"
    sha256sum "$hf_out/reference-short-${F7_HF_TAG:-bf16}.jsonl" ;;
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
    note = (f"F7 Q-gate, Llama 4 Scout UD-Q4_K_XL, phase {phase}, from llama.cpp's self-variance before any "
            f"native run (prereg.json's rule over the 20 ordered pairs of its five geometries): worst "
            f"hard mismatches {hard}, worst mean |dNLL| {mean:.5f}, worst |PPL change| {ppl:.4f}%.")
    target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                                 indent=1) + "\n")
    print(target.name, bounds)
PY
    ;;
  boundsquant)
    # bounds-short-NAME.json from QUANT's own five short geometries (prereg-e2b.json).
    q="${1:?QUANT}" name="${2:?NAME}" qd="$LLMP_QG_DATA/qg-$1"
    python3 -I -B "$f1/variance.py" --all-pairs --json "$qd/variance-short.json" \
      "$qd/reference-short.jsonl" "$qd/reference-short-b8.jsonl" "$qd/reference-short-b64.jsonl" \
      "$qd/reference-short-b2048.jsonl" "$qd/reference-short-faoff.jsonl"
    python3 -I -B - "$qd" "$here" "$name" << 'PY'
import json, math, pathlib, sys
qd, here, name = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
target = here / f"bounds-short-{name}.json"
if target.exists():
    raise SystemExit(f"{target} exists: bounds are never rewritten")
pairs = json.loads((qd / "variance-short.json").read_text())["pairs"]
assert len(pairs) == 20 and all(p["targets"] == 1023 for p in pairs)
hard = max(len(p["hard"]) for p in pairs)
mean = max(p["mean_abs_nll_diff"] for p in pairs)
ppl = max(abs(p["ppl_delta_pct"]) for p in pairs)
bounds = {"expected_targets": 1023, "near_tie": 0.5, "max_hard_mismatches": max(1, 3 * hard),
          "max_abs_ppl_delta_pct": max(2.0, round(2 * ppl, 4)),
          "max_mean_abs_nll_diff": math.ceil(mean * 1.25 * 1000) / 1000}
note = (f"F7 {name} short gate (prereg-e2b.json), from its own llama.cpp spread before the governing "
        f"native run: worst hard {hard}, mean |dNLL| {mean:.5f}, |PPL change| {ppl:.4f}%.")
target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                             indent=1) + "\n")
print(target.name, bounds)
PY
    ;;
  hfbounds)
    # bounds-short-hf.json from transformers' own BF16-vs-FP32 pair (prereg.json's
    # safetensors rule), before any native safetensors run.
    hf_out="$LLMP_QG_DATA/qg-hf"
    python3 -I -B "$f1/variance.py" --all-pairs --json "$hf_out/variance-short-hf.json" \
      "$hf_out/reference-short-bf16.jsonl" "$hf_out/reference-short-f32.jsonl"
    python3 -I -B - "$hf_out" "$here" << 'PY'
import json, math, pathlib, sys
out, here = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
target = here / "bounds-short-hf.json"
if target.exists():
    raise SystemExit(f"{target} exists: bounds are never rewritten")
pairs = json.loads((out / "variance-short-hf.json").read_text())["pairs"]
assert len(pairs) == 2 and all(p["targets"] == 1023 for p in pairs)
hard = max(len(p["hard"]) for p in pairs)
mean = max(p["mean_abs_nll_diff"] for p in pairs)
ppl = max(abs(p["ppl_delta_pct"]) for p in pairs)
bounds = {"expected_targets": 1023, "near_tie": 0.5, "max_hard_mismatches": max(1, 3 * hard),
          "max_abs_ppl_delta_pct": max(2.0, round(2 * ppl, 4)),
          "max_mean_abs_nll_diff": math.ceil(mean * 1.25 * 1000) / 1000}
note = (f"F7 safetensors gate, Llama 4 Scout, short, from transformers' BF16-vs-FP32 pair "
        f"before any native safetensors run (prereg.json): hard {hard}, mean |dNLL| {mean:.5f}, "
        f"|PPL change| {ppl:.4f}%.")
target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                             indent=1) + "\n")
print(target.name, bounds)
PY
    ;;
  q4kmbounds)
    # bounds-short-q4km-quality.json (prereg-q4km-quality.json): llama.cpp's five Q4_K_M
    # geometries against the transformers BF16 truth.
    truth="$LLMP_QG_DATA/qg-hf/reference-short-bf16.jsonl"
    q4="$LLMP_QG_DATA/qg-Q4_K_M"
    for g in "" -b8 -b64 -b2048 -faoff; do
      python3 -I -B "$ref/logits.py" compare --candidate "$q4/reference-short$g.jsonl" \
        --reference "$truth" --bounds "$here/bounds-short-hf.json" \
        --report "$q4/truth-reference-short${g:--512}.json" --json > /dev/null || true
    done
    python3 -I -B - "$q4" "$here" << 'PY'
import json, math, pathlib, sys
q4, here = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
target = here / "bounds-short-q4km-quality.json"
if target.exists():
    raise SystemExit(f"{target} exists: bounds are never rewritten")
rows = [json.loads((q4 / f"truth-reference-short{g}.json").read_text())["result"]
        for g in ("-512", "-b8", "-b64", "-b2048", "-faoff")]
assert all(r["targets"] == 1023 for r in rows)
def bound(values):
    return max(values) + (max(values) - min(values))
mean = bound([r["mean_abs_nll_diff"] for r in rows])
hard = bound([r["hard_mismatches"] for r in rows])
ppl = bound([abs(r["ppl_delta_pct"]) for r in rows])
bounds = {"expected_targets": 1023, "near_tie": 0.5, "max_hard_mismatches": int(math.ceil(hard)),
          "max_abs_ppl_delta_pct": round(ppl, 4),
          "max_mean_abs_nll_diff": math.ceil(mean * 1000) / 1000}
note = ("F7 Q4_K_M quality gate (prereg-q4km-quality.json): llama.cpp's five geometries against "
        "the transformers BF16 truth, max + spread: " +
        ", ".join(f"{r['mean_abs_nll_diff']:.4f}/{r['hard_mismatches']}/{r['ppl_delta_pct']:.3f}%" for r in rows))
target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                             indent=1) + "\n")
print(target.name, bounds)
PY
    ;;
  qualitybounds)
    # bounds-short-NAME.json (prereg-q2kxl.json): QUANT's five llama.cpp geometries against
    # TRUTH (a transformers dump), max + spread per statistic (prereg-q4km-quality.json's rule).
    q="${1:?QUANT}" name="${2:?NAME}" truth="${3:?TRUTH}" qd="$LLMP_QG_DATA/qg-$1"
    for g in "" -b8 -b64 -b2048 -faoff; do
      python3 -I -B "$ref/logits.py" compare --candidate "$qd/reference-short$g.jsonl" \
        --reference "$truth" --bounds "$here/bounds-short-hf.json" \
        --report "$qd/truth-reference-short${g:--512}.json" --json > /dev/null || true
    done
    python3 -I -B - "$qd" "$here" "$name" << 'PY'
import json, math, pathlib, sys
qd, here, name = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
target = here / f"bounds-short-{name}.json"
if target.exists():
    raise SystemExit(f"{target} exists: bounds are never rewritten")
rows = [json.loads((qd / f"truth-reference-short{g}.json").read_text())["result"]
        for g in ("-512", "-b8", "-b64", "-b2048", "-faoff")]
assert all(r["targets"] == 1023 for r in rows)
def bound(values):
    return max(values) + (max(values) - min(values))
mean = bound([r["mean_abs_nll_diff"] for r in rows])
hard = bound([r["hard_mismatches"] for r in rows])
ppl = bound([abs(r["ppl_delta_pct"]) for r in rows])
bounds = {"expected_targets": 1023, "near_tie": 0.5, "max_hard_mismatches": int(math.ceil(hard)),
          "max_abs_ppl_delta_pct": round(ppl, 4),
          "max_mean_abs_nll_diff": math.ceil(mean * 1000) / 1000}
note = (f"F7 {name} quality gate: llama.cpp's five geometries against the transformers truth, "
        "max + spread: " +
        ", ".join(f"{r['mean_abs_nll_diff']:.4f}/{r['hard_mismatches']}/{r['ppl_delta_pct']:.3f}%" for r in rows))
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
      speed/native) exec "$f1/job.sh" native "$LLMP_QG_DATA/$name" "$LLMP_QG_ARTIFACT" 1 "${F7_CTX:-16384}" -- \
                      speed --depths "${F7_DEPTHS:-8192}" --repeats "${F7_REPEATS:-3}" --warmup --gen-long 512 --ids "$ids" "$@" ;;
      speed/llama) exec "$f1/job.sh" llama "$LLMP_QG_DATA/$name" 1 "${F7_CTX:-16384}" -- \
                     speed --depths "${F7_DEPTHS:-8192}" --repeats "${F7_REPEATS:-3}" --warmup --gen-long 512 --ids "$ids" ;;
      batch/native) exec "$f1/job.sh" native "$LLMP_QG_DATA/$name" "$LLMP_QG_ARTIFACT" 4 4096 -- \
                      batch --ids "$ids" "$@" ;;
      batch/llama) exec "$f1/job.sh" llama "$LLMP_QG_DATA/$name" 4 6144 -- batch --ids "$ids" "$@" ;;
      *) echo "unknown engine $engine" >&2; exit 2 ;;
    esac ;;
  contamination)
    name="${1:?NAME}"
    exec python3 "$f1/native.py" serve --runtime "$repo/build/spark-native/src/runtime/llmp-runtime" \
      --store "$LLMP_QG_DATA/store" --artifact "$LLMP_QG_ARTIFACT" --out "$LLMP_QG_DATA/$name" \
      --slots 4 --context 4096 --chunk 4096 --alias "$LLMP_QG_ALIAS" -- \
      bash -c 'exec python3 "$0" --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$f5/contamination.py" --ids "$LLMP_QG_DATA/ids2/ids.i32" \
      --out "$LLMP_QG_DATA/$name/contamination.json" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
