#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# NB-Lightning: Nemotron 3.5 Lightning 30B-A3B NVFP4 bring-up, Q-gate, 4-slot
# contamination check, and speed gate against vLLM v0.33.0.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
f1="$here/../m35-qwen38-27b"
data="${NB_LIGHT_DATA:-$HOME/.local/share/llmp/m35-nb-light}"
models="$HOME/.local/share/llmp/models"
runtime="${NB_LIGHT_RUNTIME:-$repo/build/spark-native/src/runtime/llmp-runtime}"
llmp_bin="${NB_LIGHT_LLMP:-$repo/build/spark-native/src/cli/llmp}"
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
corpus_sha=55381941fdb19f99a88c5170f25d7cbc3e091d7d839a8776ac491a593c978ceb
ckpt_rev="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4@bee7596271d1495f6992ae224aefde4410e816b8"
staged_dir="$models/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4@bee75962"
archive_dir="/mnt/llm/checkpoints/hf/$ckpt_rev"

ckpt_dir() {
  if [[ -f "$staged_dir/config.json" ]]; then
    echo "$staged_dir"
  else
    echo "$archive_dir"
  fi
}

img() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]])" "$ref/images/images.json" "$1" "$2"; }
vllm_image() { img vllm image_id; }
vllm_pin() { img vllm source_pin; }
port=18963

vllm_start() {
  vllm_out="$1"
  vllm_tag="$2"
  shift 2
  name="llmp-nb-light-vllm-$$"
  args=(--served-model-name nemotron-light --host 127.0.0.1 --port "$port" --kv-cache-dtype "${KV_CACHE_DTYPE:-auto}"
    --no-enable-prefix-caching --generation-config vllm --trust-remote-code "$@")
  trap 'sudo -n docker logs "$name" > "$vllm_out/vllm-server-$vllm_tag.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
  sudo -n docker run -d --name "$name" --read-only --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,exec,size=16g --tmpfs /root:rw,exec,size=8g --network host --gpus all --shm-size 8g \
    -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
    -v "$vllm_out:/out" -v "$ref:/llmp:ro" -v "$(ckpt_dir):/ckpt:ro" --entrypoint vllm "$(vllm_image)" \
    serve /ckpt "${args[@]}" > /dev/null
  local probe="import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:$port/v1/models',timeout=5).status == 200 else 1)"
  for _ in $(seq 360); do
    sudo -n docker exec "$name" python3 -c "$probe" > /dev/null 2>&1 && return 0
    [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$name")" == true ]] || { echo "vLLM exited" >&2; sudo -n docker logs "$name" 2>&1 | tail -50 >&2; return 1; }
    sleep 5
  done
  echo "vLLM not ready in 30 min" >&2; return 1
}

mode="${1:?mode}"; out="${2:-}"
[[ -z "$out" || "$mode" == import ]] || mkdir -m 700 -p "$out"

case "$mode" in
  hashes)
    sha256sum "$runtime" "$llmp_bin" "$here"/prereg.json "$here"/bounds-*.json 2>/dev/null || sha256sum "$runtime" "$llmp_bin" "$here"/prereg.json ;;
  prompts)
    echo "$corpus_sha  $corpus" | sha256sum --check --quiet
    sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=1g \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
      -v "$out:/out" -v "$corpus:/corpus.txt:ro" -v "$(ckpt_dir):/ckpt:ro" "$(vllm_image)" \
      python3 -I -B -c '
import json, struct, transformers
tok = transformers.AutoTokenizer.from_pretrained("/ckpt", trust_remote_code=True)
bos = tok.bos_token_id if tok.bos_token_id is not None else 1
ids = [bos] + tok.encode(open("/corpus.txt", encoding="utf-8").read(), add_special_tokens=False)
open("/out/ids.i32", "wb").write(struct.pack(f"<{len(ids)}i", *ids))
for name, count in (("short", 1024), ("depth", 9216)):
    json.dump({name: ids[:count]}, open(f"/out/ids-{name}.json", "w"))
print(len(ids), "IDs; bos=", bos, "; transformers", transformers.__version__)'
    for p in short depth; do
      python3 -I -B "$ref/logits.py" prompts --ids-json "$out/ids-$p.json" --out "$out/prompts-$p.json" \
        --source "m3-reference-corpus.txt (55381941...), Nemotron 3.5 Lightning tokenizer.json via transformers in llmp-vllm-reference:20261103, BOS 1 then corpus IDs"
    done
    sha256sum "$out"/ids.i32 "$out"/prompts-*.json ;;
  import)
    mkdir -m 700 -p "$data/store"
    "$llmp_bin" import "$(ckpt_dir)" --store "$data/store" ;;
  plans)
    artifact="${3:?ARTIFACT}" dir="$out/plans-${artifact:0:8}"
    mkdir -m 700 -p "$dir"
    printf 'schema_version = 2\n[storage]\ndata_dir = "%s/data"\ninstalled = "%s/store"\n[models.nemotron-light]\nartifact = "%s"\ncontext = 8192\nprefill_chunk = 512\nmax_slots = 1\nkv_cache_encoding = "f16"\n' \
      "$dir" "$data" "$artifact" > "$dir/node.toml"
    head -c 8000 "$corpus" > "$dir/prompt.txt"
    status=0
    "$runtime" --config "$dir/node.toml" --anchor "$dir/enrollment" chat --debug-plans --plain \
      --max-tokens 4 --turn nemotron-light "$(cat "$dir/prompt.txt")" > "$dir/chat.out" 2> "$dir/chat.log" || status=$?
    rm -rf "$dir/data"
    grep -o "llmp\.[a-z_.0-9]*\|decoder [a-z_.0-9]*" "$dir/chat.log" | sort | uniq -c | sort -rn | head -40
    exit $status ;;
  smoke)
    artifact="${3:?ARTIFACT}"
    python3 "$f1/native.py" serve --runtime "$runtime" --store "$data/store" --artifact "$artifact" \
      --out "$out/smoke-${artifact:0:8}" --slots 1 --context 4096 --alias nemotron-light -- \
      python3 -I -B -c '
import json, os, sys, urllib.request
body = {"model": "nemotron-light", "max_tokens": 96, "temperature": 0,
        "messages": [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]}
req = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
reply = json.loads(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=900).read())
msg = reply["choices"][0]["message"]
text = (msg.get("content") or "") + (msg.get("reasoning") or "")
print(json.dumps(reply["choices"][0]), reply.get("usage"))
sys.exit(0 if "Paris" in text else 1)' ;;
  vllm)
    tag="${3:?TAG}" batched="${4:?BATCHED}"
    vllm_start "$out" "$tag" --max-model-len 10240 --gpu-memory-utilization 0.85 \
      --max-num-seqs 1 --max-logprobs 20 --logprobs-mode raw_logprobs \
      --max-num-batched-tokens "$batched" --enforce-eager
    for p in ${PHASES:-short depth}; do
      sudo -n docker exec "$name" python3 -I -B /llmp/logits.py openai --base "http://127.0.0.1:$port" \
        --model nemotron-light --prompts "/out/prompts-$p.json" --top-k 20 --engine vllm \
        --engine-pin "$(vllm_pin)" --checkpoint "$ckpt_rev" \
        --image "$(vllm_image)" --server-args "vllm serve /ckpt ${args[*]}" \
        --out "/out/reference-$p-$tag.jsonl"
      sha256sum "$out/reference-$p-$tag.jsonl"
    done ;;
  vllm-bounds)
    python3 -I -B - "$out" "$here" "${BOUNDS_SUFFIX:-}" "${KV_CACHE_DTYPE:-auto}" << 'PY'
import itertools, json, math, pathlib, sys
out, here, suffix, kv_dtype = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4]
sys.path.insert(0, str(here / "../../../tools/reference"))
import logits
for phase, targets in (("short", 1023), ("depth", 9215)):
    target = here / f"bounds-{phase}{suffix}.json"
    if target.exists():
        raise SystemExit(f"{target} exists: bounds are never rewritten")
    dumps = sorted(out.glob(f"reference-{phase}-*.jsonl"))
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
    note = (f"NB-Lightning {phase} phase (--kv-cache-dtype {kv_dtype}), from vLLM v0.33.0's own spread over {len(dumps)} geometries "
            f"({len(rows)} ordered pairs) before any native run: worst hard "
            f"{hard}, worst mean |dNLL| {mean:.5f}, worst |PPL change| {ppl:.4f}%.")
    target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                                 indent=1) + "\n")
    (here / f"bounds-{phase}{suffix}.json.license").write_text(
        "SPDX-FileCopyrightText: 2026 llmpalooza contributors\nSPDX-License-Identifier: Apache-2.0\n"
    )
    print(phase, bounds, rows)
PY
    ;;
  native)
    artifact="${3:?ARTIFACT}"
    for p in ${PHASES:-short depth}; do
      python3 "$f1/native.py" serve --runtime "$runtime" --store "$data/store" --artifact "$artifact" \
        --out "$out/native-$p-run" --slots 1 --context 10240 --chunk "${CHUNK:-512}" --alias nemotron-light -- \
        bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
        "$ref/logits.py" --prompts "$out/prompts-$p.json" --top-k 20 --engine llmpalooza \
        --engine-pin "llmp-runtime $(sha256sum "$runtime" | cut -c1-64)" \
        --checkpoint "$ckpt_rev" --out "$out/native-$p.jsonl"
      sha256sum "$out/native-$p.jsonl"
    done ;;
  compare)
    status=0
    for p in short depth; do
      for r in "$out"/reference-$p-*.jsonl; do
        python3 -I -B "$ref/logits.py" compare --candidate "$out/native-$p.jsonl" --reference "$r" \
          --bounds "$here/bounds-$p${BOUNDS_SUFFIX:-}.json" --report "${r%.jsonl}.compare.json" --json > /dev/null || status=$?
        python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),r['hard_mismatches'],r['near_tie_mismatches'])" "${r%.jsonl}.compare.json" "$(basename "$r")"
      done
    done
    exit $status ;;
  contam)
    artifact="${3:?ARTIFACT}"
    python3 "$f1/native.py" serve --runtime "$runtime" --store "$data/store" --artifact "$artifact" \
      --out "$out/contam-run" --slots 4 --context 4096 --chunk 512 --alias nemotron-light -- \
      python3 -I -B - "$out/contam.json" << 'PY'
import concurrent.futures, json, os, sys, urllib.request
base = os.environ["LLMP_BASE"]
out_path = sys.argv[1]
prompts = [
    "Explain how TCP congestion control works in three short paragraphs.",
    "List five prime numbers greater than 100 and prove each is prime.",
    "Write a short story about a lighthouse keeper during a winter storm.",
    "Describe the lifecycle of a star from nebula to white dwarf.",
]
def run_one(prompt):
    body = {"model": "nemotron-light", "max_tokens": 64, "temperature": 0,
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=900).read())
    msg = r["choices"][0]["message"]
    return {"content": msg.get("content") or "", "reasoning": msg.get("reasoning") or ""}
solo = [run_one(p) for p in prompts]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    batched = list(ex.map(run_one, prompts))
matches = [s == b and (len(s["content"]) + len(s["reasoning"]) > 0) for s, b in zip(solo, batched)]
res = {"matches": matches, "all_exact": all(matches), "solo": solo, "batched": batched}
open(out_path, "w").write(json.dumps(res, indent=2) + "\n")
print("4-slot contamination exact matches:", matches)
sys.exit(0 if all(matches) else 1)
PY
    ;;
  vllm-bench)
    seqs="${3:?SEQS}"; shift 3; [[ "${1:-}" == -- ]] && shift
    LLMP_MEM_BEFORE_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo); export LLMP_MEM_BEFORE_KB
    vllm_start "$out" "bench-s$seqs" --max-model-len 16384 --gpu-memory-utilization 0.85 --max-num-seqs "$seqs"
    python3 "$f1/bench.py" "$@" --model nemotron-light --api llmp --base "http://127.0.0.1:$port" --out "$out/bench.json" ;;
  native-bench)
    artifact="${3:?ARTIFACT}" slots="${4:?SLOTS}"; shift 4; [[ "${1:-}" == -- ]] && shift
    LLMP_MEM_BEFORE_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo); export LLMP_MEM_BEFORE_KB
    python3 "$f1/native.py" serve --runtime "$runtime" --store "$data/store" --artifact "$artifact" \
      --out "$out/run" --slots "$slots" --context 16384 --chunk 0 --alias nemotron-light -- \
      bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$f1/bench.py" "$@" \
      --model nemotron-light --out "$out/bench.json" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
