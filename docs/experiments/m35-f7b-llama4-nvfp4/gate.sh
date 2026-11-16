#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# F7b's Llama 4 Scout NVFP4 gate (README.md, prereg.json): F11's gate.sh (../m35-f11-llama33-70b/)
# for one format, with F7a's prompts (../m35-f7-llama4-scout/: the GGUF tokenizer's IDs, shared by
# every engine) and this checkpoint. Every mode that loads weights runs under spark-job (--gpu-functional
# --mem for quality, --gpu for timing).
#
#   gate.sh hashes                    the bounds files' and the runtime's SHA-256
#   gate.sh import                    llmp import of the staged checkpoint into $DATA/store
#   gate.sh smoke OUT ARTIFACT        llmp-runtime serves one greedy chat request (a probe)
#   gate.sh vllm OUT TAG BATCHED      vLLM scores short and depth at max-num-batched-tokens BATCHED
#   gate.sh vllm-bounds OUT           vLLM's own spread -> bounds-PHASE-nvfp4.json (refuses to overwrite)
#   gate.sh native OUT ARTIFACT       llmp-runtime, prefill chunk 512, F16 K/V (PHASES="short")
#   gate.sh compare OUT               native against every vLLM geometry, each phase (agreement)
#   gate.sh truth OUT                 the truth arm (prereg.json "verdict" (b)): transformers' Llama 4
#                                     text modules in float32 over the checkpoint's NVFP4 weights
#                                     dequantized to float32 (tools/reference/llama4_nvfp4_forward.sh)
#                                     -> OUT/truth-PHASE-nvfp4.jsonl
#   gate.sh quality OUT [TRUTH]       native and every vLLM dump against the truth: which engine is
#                                     closer, per phase -> OUT/quality-PHASE-nvfp4.json
#   gate.sh verdict OUT               compare, then quality: a phase passes when either does
#   gate.sh vllm-bench OUT SEQS -- BENCH_ARGS...   |   gate.sh native-bench OUT ARTIFACT SLOTS -- BENCH_ARGS...
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
f1="$here/../m35-qwen38-27b"
data="${F7B_DATA:-$HOME/.local/share/llmp/m35-f7b}"
prompts="${F7B_PROMPTS:-$HOME/.local/share/llmp/m35-f7/prompts}"
models="$HOME/.local/share/llmp/models"
runtime="${F7B_RUNTIME:-$repo/build/spark-native/src/runtime/llmp-runtime}"
ckpt=nvidia/Llama-4-Scout-17B-16E-Instruct-NVFP4@9417590c9bc99b359f3ac66d1346ecd54249888e
staged="$models/nvidia/Llama-4-Scout-17B-16E-Instruct-NVFP4@9417590c"
fmt=nvfp4
# The NVIDIA NVFP4 repo ships no chat template: serve with the Llama 4 Scout instruct template embedded in the
# unsloth GGUF (README.md: source and SHA-256), kept outside the repository (Meta's license text, not Apache-2.0).
template="${F7B_TEMPLATE:-$data/chat_template.jinja}"
export F1_EXTRA_TOML="chat_template = \"$template\"${F1_EXTRA_TOML:+\n$F1_EXTRA_TOML}"
img() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]])" "$ref/images/images.json" "$1" "$2"; }
port=18954
vllm_start() {
  local out="$1" tag="$2"; shift 2
  name="llmp-f7b-vllm-$$"
  args=(--served-model-name scout --host 127.0.0.1 --port "$port" --kv-cache-dtype auto
    --no-enable-prefix-caching --generation-config vllm "$@")
  trap 'sudo -n docker logs "$name" > "$out/vllm-server-$tag.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
  sudo -n docker run -d --name "$name" --read-only --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,exec,size=16g --tmpfs /root:rw,exec,size=8g --network host --gpus all --shm-size 8g \
    -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
    -v "$out:/out" -v "$ref:/llmp:ro" -v "$staged:/ckpt:ro" --entrypoint vllm "$(img vllm image_id)" \
    serve /ckpt "${args[@]}" > /dev/null
  local probe="import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:$port/v1/models',timeout=5).status == 200 else 1)"
  for _ in $(seq 240); do
    sudo -n docker exec "$name" python3 -c "$probe" > /dev/null 2>&1 && return 0
    [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$name")" == true ]] || { echo "vLLM exited" >&2; sudo -n docker logs "$name" 2>&1 | tail -30 >&2; return 1; }
    sleep 5
  done
  echo "vLLM not ready in 20 min" >&2; return 1
}
mode="${1:?mode}"; out="${2:-}"
[[ -z "$out" || "$mode" == import ]] || mkdir -m 700 -p "$out"
[[ -z "$out" ]] || for p in short depth; do cp -n "$prompts/prompts-$p.json" "$out/" 2> /dev/null || true; done
case "$mode" in
  hashes) sha256sum "$here"/bounds-*.json "$runtime" ;;
  import)
    mkdir -m 700 -p "$data/store"
    "$repo/build/spark-native/src/cli/llmp" import "$staged" --store "$data/store" ;;
  smoke)
    artifact="${3:?ARTIFACT}"
    python3 "$f1/native.py" serve --runtime "$runtime" --store "$data/store" --artifact "$artifact" \
      --out "$out/smoke-${artifact:0:8}" --slots 1 --context 4096 --alias scout -- \
      python3 -I -B -c '
import json, os, sys, urllib.error, urllib.request
body = {"model": "scout", "max_tokens": 32, "temperature": 0,
        "messages": [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]}
req = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
try:
    reply = json.loads(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=1800).read())
except urllib.error.HTTPError as e:
    sys.exit(f"HTTP {e.code}: {e.read()[:2000]!r}")
text = reply["choices"][0]["message"]["content"]
print(json.dumps(reply["choices"][0]), reply.get("usage"))
sys.exit(0 if "Paris" in text else 1)' ;;
  vllm)
    tag="${3:?TAG}" batched="${4:?BATCHED}"
    vllm_start "$out" "$fmt-$tag" --max-model-len 10240 --gpu-memory-utilization "${F7B_VLLM_UTIL:-0.7}" \
      --max-num-seqs 1 --max-logprobs 20 --logprobs-mode raw_logprobs \
      --max-num-batched-tokens "$batched" --enforce-eager
    for p in short depth; do
      sudo -n docker exec "$name" python3 -I -B /llmp/logits.py openai --base "http://127.0.0.1:$port" \
        --model scout --prompts "/out/prompts-$p.json" --top-k 20 --engine vllm \
        --engine-pin "$(img vllm source_pin)" --checkpoint "$ckpt" \
        --image "$(img vllm image_id)" --server-args "vllm serve /ckpt ${args[*]}" \
        --out "/out/reference-$p-$fmt-$tag.jsonl"
      sha256sum "$out/reference-$p-$fmt-$tag.jsonl"
    done ;;
  vllm-bounds)
    python3 -I -B - "$out" "$here" "$fmt" << 'PY'
import itertools, json, math, pathlib, sys
out, here, fmt = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(here / "../../../tools/reference"))
import logits
for phase, targets in (("short", 1023), ("depth", 9215)):
    target = here / f"bounds-{phase}-{fmt}.json"
    if target.exists():
        raise SystemExit(f"{target} exists: bounds are never rewritten")
    dumps = sorted(out.glob(f"reference-{phase}-{fmt}-*.jsonl"))
    assert len(dumps) >= 3, dumps
    rows = []
    for a, b in itertools.permutations(dumps, 2):
        r = logits.compare(logits.Dump(str(a)), logits.Dump(str(b)), 0.5)
        assert r["targets"] == targets
        rows.append((a.name, b.name, r["hard_mismatches"], r["mean_abs_nll_diff"], abs(r["ppl_delta_pct"])))
    hard = max(r[2] for r in rows); mean = max(r[3] for r in rows); ppl = max(r[4] for r in rows)
    bounds = {"expected_targets": targets, "near_tie": 0.5,
              "max_hard_mismatches": max(1, math.ceil(hard * 1.25)),
              "max_abs_ppl_delta_pct": max(1.0, round(ppl * 1.25, 4)),
              "max_mean_abs_nll_diff": math.ceil(mean * 1.25 * 1000) / 1000}
    note = (f"F7b {fmt} {phase} phase, from vLLM's own spread over {len(dumps)} geometries "
            f"({len(rows)} ordered pairs) before any native run of this format (prereg.json): worst hard "
            f"{hard}, worst mean |dNLL| {mean:.5f}, worst |PPL change| {ppl:.4f}%.")
    target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                                 indent=1) + "\n")
    print(phase, bounds, rows)
PY
    ;;
  native)
    artifact="${3:?ARTIFACT}"
    for p in ${PHASES:-short depth}; do
      python3 "$f1/native.py" serve --runtime "$runtime" --store "$data/store" --artifact "$artifact" \
        --out "$out/native-$p-$fmt-run" --slots 1 --context 10240 --chunk "${CHUNK:-512}" --alias scout -- \
        bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
        "$ref/logits.py" --prompts "$out/prompts-$p.json" --top-k 20 --engine llmpalooza \
        --engine-pin "llmp-runtime $(sha256sum "$runtime" | cut -c1-64)" \
        --checkpoint "$ckpt" --out "$out/native-$p-$fmt.jsonl"
      sha256sum "$out/native-$p-$fmt.jsonl"
    done ;;
  compare)
    status=0
    for p in short depth; do
      for r in "$out"/reference-$p-$fmt-*.jsonl; do
        python3 -I -B "$ref/logits.py" compare --candidate "$out/native-$p-$fmt.jsonl" --reference "$r" \
          --bounds "$here/bounds-$p-$fmt.json" --report "${r%.jsonl}.compare.json" --json > /dev/null || status=$?
        python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),r['hard_mismatches'],r['near_tie_mismatches'])" "${r%.jsonl}.compare.json" "$(basename "$r")"
      done
    done
    exit $status ;;
  truth)
    "$ref/llama4_nvfp4_forward.sh" "$staged" "$ckpt" "$out" truth \
      "short-$fmt=$out/prompts-short.json" "depth-$fmt=$out/prompts-depth.json"
    sha256sum "$out/truth-short-$fmt.jsonl" "$out/truth-depth-$fmt.jsonl" ;;
  quality)
    truth="${3:-truth}"
    python3 -I -B - "$out" "$here" "$fmt" "$truth" "${PHASES:-short depth}" << 'PY'
import json, pathlib, sys
out, here, fmt, tname = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4]
sys.path.insert(0, str(here / "../../../tools/reference"))
import logits
status = 0
for phase in sys.argv[5].split():
    truth = logits.Dump(str(out / f"{tname}-{phase}-{fmt}.jsonl"))
    def against(path):
        r = logits.compare(logits.Dump(str(path)), truth, 0.5)
        return {"mean": r["mean_abs_nll_diff"], "ppl": abs(r["ppl_delta_pct"]), "hard": r["hard_mismatches"],
                "near": r["near_tie_mismatches"], "targets": r["targets"]}
    native = against(out / f"native-{phase}-{fmt}.jsonl")
    refs = {p.name: against(p) for p in sorted(out.glob(f"reference-{phase}-{fmt}-*.jsonl"))}
    assert len(refs) >= 3, refs
    closer = (native["mean"] <= min(r["mean"] for r in refs.values())
              and native["ppl"] <= max(r["ppl"] for r in refs.values())
              and native["hard"] <= max(r["hard"] for r in refs.values()))
    status |= 0 if closer else 1
    report = {"phase": phase, "format": fmt, "truth": tname, "native": native, "vllm": refs,
              "native_closer_to_truth": closer}
    (out / f"quality-{phase}-{fmt}{'' if tname == 'truth' else '-' + tname}.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report))
sys.exit(status)
PY
    ;;
  verdict)
    "$0" compare "$out" || true
    "$0" quality "$out" || true
    python3 -I -B - "$out" "$fmt" << 'PY'
import json, pathlib, sys
out, fmt = pathlib.Path(sys.argv[1]), sys.argv[2]
ok = True
for phase in ("short", "depth"):
    agree = [json.loads(p.read_text())["pass"] for p in sorted(out.glob(f"reference-{phase}-{fmt}-*.compare.json"))]
    closer = json.loads((out / f"quality-{phase}-{fmt}.json").read_text())["native_closer_to_truth"]
    passed = (len(agree) >= 3 and all(agree)) or closer
    ok &= passed
    print(f"{fmt} {phase}: agreement {sum(agree)}/{len(agree)}, closer to truth {closer} -> {'PASS' if passed else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
    ;;
  vllm-bench)
    seqs="${3:?SEQS}"; shift 3; [[ "${1:-}" == -- ]] && shift
    LLMP_MEM_BEFORE_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo); export LLMP_MEM_BEFORE_KB
    vllm_start "$out" "bench" --max-model-len 16384 --gpu-memory-utilization 0.6 --max-num-seqs "$seqs"
    python3 "$f1/bench.py" "$@" --model scout --api llmp --base "http://127.0.0.1:$port" --out "$out/bench.json" ;;
  native-bench)
    artifact="${3:?ARTIFACT}" slots="${4:?SLOTS}"; shift 4; [[ "${1:-}" == -- ]] && shift
    LLMP_MEM_BEFORE_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo); export LLMP_MEM_BEFORE_KB
    python3 "$f1/native.py" serve --runtime "$runtime" --store "$data/store" --artifact "$artifact" \
      --out "$out/run" --slots "$slots" --context 16384 --chunk 0 --alias scout -- \
      bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$f1/bench.py" "$@" \
      --model scout --out "$out/bench.json" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
