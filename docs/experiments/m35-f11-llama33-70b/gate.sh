#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# F11's Llama 3.3 70B gate (README.md) with R0's tooling (tools/reference/logits.py) and
# F1's harnesses (../m35-qwen38-27b/native.py, bench.py). Every mode that loads weights runs
# under `spark-job --gpu`. FMT is one of
#   awq   casperhansen/llama-3.3-70b-instruct-awq (AWQ GEMM 4-bit g128, zero points)
#   gptq  shuyuej/Llama-3.3-70B-Instruct-GPTQ (GPTQ 4-bit g128, sym, desc_act: act-order)
#   ct    RedHatAI/Llama-3.3-70B-Instruct-quantized.w4a16 (compressed-tensors pack-quantized
#         4-bit g128, sym, actorder group: act-order)
# vLLM v0.33.0 (the pinned llmp-vllm-reference) refuses both act-order formats (vLLM #54809,
# 2026-09-08), so their reference is the last vLLM build on these hosts from before that
# change, the image Mia's launcher pins (VLLM=old below; docs/experiments/fast-swap/baselines.md).
#
#   gate.sh hashes                    the bounds files' and the runtime's SHA-256 (a job's first step)
#   gate.sh prompts OUT               the corpus through the checkpoints' tokenizer (transformers in
#                                     the vLLM image): BOS then the text's IDs -> OUT/ids.i32,
#                                     OUT/prompts-short.json (1,024 IDs), OUT/prompts-depth.json (9,216)
#                                     (PROMPTS_FROM=gptq: that checkpoint's tokenizer, the same
#                                     tokenizer.json; default awq)
#   gate.sh import FMT                llmp import of the staged checkpoint into $DATA/store
#   gate.sh plans OUT ARTIFACT        one ~2K-token prefill's plan as the runtime reports it
#                                     (`chat --debug-plans`) -> OUT/plans-ID.log
#   gate.sh smoke OUT ARTIFACT        llmp-runtime serves one greedy chat request (a probe)
#   gate.sh vllm OUT FMT TAG BATCHED  vLLM scores short and depth at max-num-batched-tokens BATCHED
#                                     -> OUT/reference-PHASE-FMT-TAG.jsonl
#   gate.sh vllm-bounds OUT FMT       vLLM's own spread over its geometries -> bounds-PHASE-FMT.json
#                                     (prereg.json; refuses to overwrite)
#   gate.sh native OUT FMT ARTIFACT   llmp-runtime, prefill chunk 512, F16 K/V, both phases
#                                     (CHUNK=N: prefill chunk N; 16 runs every linear as a
#                                     decode product, F11-2b; PHASES="short": one phase, also
#                                     for quality)
#                                     -> OUT/native-PHASE-FMT.jsonl
#   gate.sh compare OUT FMT           native against every reference geometry, each phase (agreement)
#   gate.sh truth OUT FMT             the truth arm: transformers' Llama modules in float32 over the
#                                     checkpoint's dequantized weights (tools/reference/
#                                     llama_quant_forward.sh) -> OUT/truth-PHASE-FMT.jsonl; with
#                                     ROPE_F64=1, RoPE in float64 -> OUT/truth64-PHASE-FMT.jsonl
#   gate.sh quality OUT FMT [TRUTH]   native and every vLLM dump against the truth (prereg.json
#                                     "quality.truth_rule"): which engine is closer, per phase
#   gate.sh verdict OUT FMT           compare, then quality: passes when either does (prereg.json)
#   gate.sh vllm-bench OUT FMT SEQS -- BENCH_ARGS...
#   gate.sh native-bench OUT ARTIFACT SLOTS -- BENCH_ARGS...
#                                     bench.py against either engine on loopback (vLLM: max-num-seqs
#                                     SEQS, F16 K/V, CUDA graphs, no prefix cache; native: its
#                                     production defaults, F16 K/V, SLOTS slots)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
f1="$here/../m35-qwen38-27b"
data="${F11_DATA:-$HOME/.local/share/llmp/m35-f11}"
models="$HOME/.local/share/llmp/models"
runtime="${F11_RUNTIME:-$repo/build/spark-native/src/runtime/llmp-runtime}"
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
corpus_sha=55381941fdb19f99a88c5170f25d7cbc3e091d7d839a8776ac491a593c978ceb
old_image=sha256:fc120ece0a38  # vllm/vllm-openai:qwen38-flash-next, vLLM 0.1.dev20073+g8e685d198
old_pin="vLLM 0.1.dev20073+g8e685d198 (vllm/vllm-openai:qwen38-flash-next, local build 2026-08-26, before vLLM #54809)"
img() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]])" "$ref/images/images.json" "$1" "$2"; }
checkpoint() {
  case "$1" in
    awq) echo casperhansen/llama-3.3-70b-instruct-awq@64d255621f40b42adaf6d1f32a47e1d4534c0f14 ;;
    gptq) echo shuyuej/Llama-3.3-70B-Instruct-GPTQ@3a7f7f7d46e362291821aaefb0a38b632f1190a8 ;;
    ct) echo RedHatAI/Llama-3.3-70B-Instruct-quantized.w4a16@da23851b92f5ea8023d6c70f790feb8e05269812 ;;
    nvfp4) echo nvidia/Llama-3.3-70B-Instruct-NVFP4@f792b707002f2c613e0729c6b37bbcedc4efa94e ;;  # F7c: speed only
    *) echo "unknown format $1" >&2; return 2 ;;
  esac
}
staged() { local c; c=$(checkpoint "$1"); echo "$models/${c%@*}@$(cut -c1-8 <<< "${c#*@}")"; }
# The reference image per format: VLLM=old forces the pre-#54809 build for AWQ too (a
# cross-version control); the act-order formats always use it.
vllm_image() { if [[ "$1" != awq || "${VLLM:-}" == old ]]; then echo "$old_image"; else img vllm image_id; fi; }
vllm_pin() { if [[ "$1" != awq || "${VLLM:-}" == old ]]; then echo "$old_pin"; else img vllm source_pin; fi; }
port=18951
# vLLM on loopback in its image, the staged checkpoint read-only; extra arguments follow.
vllm_start() {
  local fmt="$1" out="$2" tag="$3"; shift 3
  name="llmp-f11-vllm-$$"
  args=(--served-model-name llama33 --host 127.0.0.1 --port "$port" --kv-cache-dtype auto
    --no-enable-prefix-caching --generation-config vllm "$@")
  trap 'sudo -n docker logs "$name" > "$out/vllm-server-$tag.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
  sudo -n docker run -d --name "$name" --read-only --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,exec,size=16g --tmpfs /root:rw,exec,size=8g --network host --gpus all --shm-size 8g \
    -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
    -v "$out:/out" -v "$ref:/llmp:ro" -v "$(staged "$fmt"):/ckpt:ro" --entrypoint vllm "$(vllm_image "$fmt")" \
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
case "$mode" in
  hashes) sha256sum "$here"/bounds-*.json "$runtime" ;;
  prompts)
    echo "$corpus_sha  $corpus" | sha256sum --check --quiet
    sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=1g \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
      -v "$out:/out" -v "$corpus:/corpus.txt:ro" -v "$(staged "${PROMPTS_FROM:-awq}"):/ckpt:ro" "$(img vllm image_id)" \
      python3 -I -B -c '
import json, struct, transformers
tok = transformers.AutoTokenizer.from_pretrained("/ckpt")
ids = [tok.bos_token_id] + tok.encode(open("/corpus.txt", encoding="utf-8").read(), add_special_tokens=False)
open("/out/ids.i32", "wb").write(struct.pack(f"<{len(ids)}i", *ids))
for name, count in (("short", 1024), ("depth", 9216)):
    json.dump({name: ids[:count]}, open(f"/out/ids-{name}.json", "w"))
print(len(ids), "IDs; transformers", transformers.__version__)'
    for p in short depth; do
      python3 -I -B "$ref/logits.py" prompts --ids-json "$out/ids-$p.json" --out "$out/prompts-$p.json" \
        --source "m3-reference-corpus.txt (55381941...), Llama 3.3 tokenizer.json (6b9e4e7f...) via transformers in llmp-vllm-reference:20261103, BOS 128000 then the text's IDs, first IDs"
    done
    sha256sum "$out"/ids.i32 "$out"/prompts-*.json ;;
  import)
    fmt="${2:?FMT}"
    mkdir -m 700 -p "$data/store"
    "${F11_LLMP:-$repo/build/spark-native/src/cli/llmp}" import "$(staged "$fmt")" --store "$data/store" ;;
  plans)
    artifact="${3:?ARTIFACT}" dir="$out/plans-${artifact:0:8}"
    mkdir -m 700 -p "$dir"
    printf 'schema_version = 2\n[storage]\ndata_dir = "%s/data"\ninstalled = "%s/store"\n[models.llama33]\nartifact = "%s"\ncontext = 8192\nprefill_chunk = 512\nmax_slots = 1\nkv_cache_encoding = "f16"\n' \
      "$dir" "$data" "$artifact" > "$dir/node.toml"
    head -c 8000 "$corpus" > "$dir/prompt.txt"
    status=0
    "$runtime" --config "$dir/node.toml" --anchor "$dir/enrollment" chat --debug-plans --plain \
      --max-tokens 4 --turn llama33 "$(cat "$dir/prompt.txt")" > "$dir/chat.out" 2> "$dir/chat.log" || status=$?
    rm -rf "$dir/data"
    grep -o "llmp\.[a-z_.0-9]*\|decoder [a-z_.0-9]*" "$dir/chat.log" | sort | uniq -c | sort -rn | head -40
    exit $status ;;
  smoke)
    artifact="${3:?ARTIFACT}"
    python3 "$f1/native.py" serve --runtime "$runtime" --store "$data/store" --artifact "$artifact" \
      --out "$out/smoke-${artifact:0:8}" --slots 1 --context 4096 --alias llama33 -- \
      python3 -I -B -c '
import json, os, sys, urllib.request
body = {"model": "llama33", "max_tokens": 32, "temperature": 0,
        "messages": [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]}
req = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
reply = json.loads(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=900).read())
text = reply["choices"][0]["message"]["content"]
print(json.dumps(reply["choices"][0]), reply.get("usage"))
sys.exit(0 if "Paris" in text else 1)' ;;
  vllm)
    fmt="${3:?FMT}" tag="${4:?TAG}" batched="${5:?BATCHED}"
    vllm_start "$fmt" "$out" "$fmt-$tag" --max-model-len 10240 --gpu-memory-utilization 0.6 \
      --max-num-seqs 1 --max-logprobs 20 --logprobs-mode raw_logprobs \
      --max-num-batched-tokens "$batched" --enforce-eager
    for p in short depth; do
      sudo -n docker exec "$name" python3 -I -B /llmp/logits.py openai --base "http://127.0.0.1:$port" \
        --model llama33 --prompts "/out/prompts-$p.json" --top-k 20 --engine vllm \
        --engine-pin "$(vllm_pin "$fmt")" --checkpoint "$(checkpoint "$fmt")" \
        --image "$(vllm_image "$fmt")" --server-args "vllm serve /ckpt ${args[*]}" \
        --out "/out/reference-$p-$fmt-$tag.jsonl"
      sha256sum "$out/reference-$p-$fmt-$tag.jsonl"
    done ;;
  vllm-bounds)
    fmt="${3:?FMT}"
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
    note = (f"F11 {fmt} {phase} phase, from vLLM's own spread over {len(dumps)} geometries "
            f"({len(rows)} ordered pairs) before any native run of this format (prereg.json): worst hard "
            f"{hard}, worst mean |dNLL| {mean:.5f}, worst |PPL change| {ppl:.4f}%.")
    target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                                 indent=1) + "\n")
    print(phase, bounds, rows)
PY
    ;;
  native)
    fmt="${3:?FMT}" artifact="${4:?ARTIFACT}"
    for p in ${PHASES:-short depth}; do
      python3 "$f1/native.py" serve --runtime "$runtime" --store "$data/store" --artifact "$artifact" \
        --out "$out/native-$p-$fmt-run" --slots 1 --context 10240 --chunk "${CHUNK:-512}" --alias llama33 -- \
        bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
        "$ref/logits.py" --prompts "$out/prompts-$p.json" --top-k 20 --engine llmpalooza \
        --engine-pin "llmp-runtime $(sha256sum "$runtime" | cut -c1-64)" \
        --checkpoint "$(checkpoint "$fmt")" --out "$out/native-$p-$fmt.jsonl"
      sha256sum "$out/native-$p-$fmt.jsonl"
    done ;;
  compare)
    fmt="${3:?FMT}" status=0
    for p in short depth; do
      for r in "$out"/reference-$p-$fmt-*.jsonl; do
        python3 -I -B "$ref/logits.py" compare --candidate "$out/native-$p-$fmt.jsonl" --reference "$r" \
          --bounds "$here/bounds-$p-$fmt.json" --report "${r%.jsonl}.compare.json" --json > /dev/null || status=$?
        python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),r['hard_mismatches'],r['near_tie_mismatches'])" "${r%.jsonl}.compare.json" "$(basename "$r")"
      done
    done
    exit $status ;;
  truth)
    fmt="${3:?FMT}" name="truth${ROPE_F64:+64}"
    "$ref/llama_quant_forward.sh" "$(staged "$fmt")" "$(checkpoint "$fmt")" "$out" "$name" \
      "short-$fmt=$out/prompts-short.json" "depth-$fmt=$out/prompts-depth.json"
    sha256sum "$out/$name-short-$fmt.jsonl" "$out/$name-depth-$fmt.jsonl" ;;
  quality)
    fmt="${3:?FMT}" truth="${4:-truth}"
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
    fmt="${3:?FMT}"
    "$0" compare "$out" "$fmt" || true
    "$0" quality "$out" "$fmt" || true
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
    fmt="${3:?FMT}" seqs="${4:?SEQS}"; shift 4; [[ "${1:-}" == -- ]] && shift
    LLMP_MEM_BEFORE_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo); export LLMP_MEM_BEFORE_KB
    vllm_start "$fmt" "$out" "bench" --max-model-len 16384 --gpu-memory-utilization 0.6 --max-num-seqs "$seqs"
    python3 "$f1/bench.py" "$@" --model llama33 --api llmp --base "http://127.0.0.1:$port" --out "$out/bench.json" ;;
  native-bench)
    artifact="${3:?ARTIFACT}" slots="${4:?SLOTS}"; shift 4; [[ "${1:-}" == -- ]] && shift
    LLMP_MEM_BEFORE_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo); export LLMP_MEM_BEFORE_KB
    python3 "$f1/native.py" serve --runtime "$runtime" --store "$data/store" --artifact "$artifact" \
      --out "$out/run" --slots "$slots" --context 16384 --chunk 0 --alias llama33 -- \
      bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$f1/bench.py" "$@" \
      --model llama33 --out "$out/bench.json" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
