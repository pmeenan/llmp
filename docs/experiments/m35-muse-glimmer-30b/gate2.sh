#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# The rule-11 short teacher-forced gates (README.md section 9) on the ModelOpt NVFP4 checkpoint
# (against vLLM) and the EXL3 checkpoint (against ExLlamaV3), with R0's tooling and
# prompts-short.json (gate.sh prompts). Under `spark-job --gpu`.
#
#   gate2.sh bounds                         the bounds files' SHA-256 (a job's first step)
#   gate2.sh vllm OUT TAG BATCHED           vLLM on the NVFP4 checkpoint, max-num-batched-tokens
#                                           BATCHED -> OUT/reference-short-nvfp4TAG.jsonl
#   gate2.sh vllm-bounds OUT                vLLM's own spread over its geometries -> bounds-short-nvfp4.json
#                                           (prereg.json "rule11"; refuses to overwrite)
#   gate2.sh exl3 OUT                       ExLlamaV3 on the EXL3 checkpoint -> reference-short-exl3.jsonl
#   gate2.sh exl3-speed OUT                 ExLlamaV3's own generator, 8K prompt, 128 tokens -> OUT/exl3-speed.json
#   gate2.sh native OUT NAME ARTIFACT       llmp-runtime, prefill chunk 512, F16 K/V -> native-short-NAME.jsonl
#   gate2.sh compare OUT NAME BOUNDS TAG... native-short-NAME.jsonl against reference-short-NAME<TAG>.jsonl
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
source "$here/env.sh"
data="$LLMP_QG_DATA"
archive=/mnt/llm/checkpoints/hf
nvfp4=nvidia/Muse-Glimmer-30B-NVFP4@47818374517751c48c55cde2621594926b1888b6
exl3=turboderp/Muse-Glimmer-30B-exl3@cbe266d6c3be4476bf7f47ae7cf8402d990a2bdc
img() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]])" "$ref/images/images.json" "$1" "$2"; }
mode="${1:?mode}"; out="${2:-}"
case "$mode" in
  bounds) sha256sum "$here"/bounds-short-*.json ;;
  vllm)
    # kv-cache-dtype bfloat16: vLLM "auto" follows a checkpoint's FP8 KV declaration, so an explicit
    # BF16 cache is the matched one (F2).
    tag="${3:-}" batched="${4:-8192}"
    vllm_image=$(img vllm image_id) vllm_pin=$(img vllm source_pin)
    port=18741 name="llmp-f3-vllm-$$"
    args=(--served-model-name muse-nvfp4 --host 127.0.0.1 --port "$port" --max-model-len 4096
      --gpu-memory-utilization "${F3_VLLM_UTIL:-0.55}" --max-num-seqs 1 --max-logprobs 20
      --logprobs-mode raw_logprobs --no-enable-prefix-caching --generation-config vllm
      --kv-cache-dtype bfloat16 --max-num-batched-tokens "$batched"
      --limit-mm-per-prompt '{"image":0,"video":0}')
    trap 'sudo -n docker logs "$name" > "$out/vllm-server$tag.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
    sudo -n docker run -d --name "$name" --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=16g --tmpfs /root:rw,exec,size=8g --network none --gpus all --shm-size 8g \
      -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e PYTHONDONTWRITEBYTECODE=1 \
      -v "$out:/out" -v "$ref:/llmp:ro" -v "$archive/$nvfp4:/ckpt:ro" "$vllm_image" \
      vllm serve /ckpt "${args[@]}"
    probe="import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:$port/v1/models',timeout=5).status == 200 else 1)"
    for _ in $(seq 110); do
      sudo -n docker exec "$name" python3 -c "$probe" > /dev/null 2>&1 && break
      [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$name")" == true ]] || { echo "vLLM exited" >&2; exit 1; }
      sleep 5
    done
    sudo -n docker exec "$name" python3 -I -B /llmp/logits.py openai --base "http://127.0.0.1:$port" \
      --model muse-nvfp4 --prompts /out/prompts-short.json --top-k 20 --engine vllm \
      --engine-pin "$vllm_pin" --checkpoint "$nvfp4" --image "llmp-vllm-reference:20261103@$vllm_image" \
      --server-args "vllm serve /ckpt ${args[*]}" --out "/out/reference-short-nvfp4$tag.jsonl"
    sha256sum "$out/reference-short-nvfp4$tag.jsonl" ;;
  vllm-bounds)
    python3 -I -B - "$out" "$here" "$here/../m35-qwen38-27b" << 'PY'
import itertools, json, math, pathlib, subprocess, sys
out, here, f1 = (pathlib.Path(a) for a in sys.argv[1:4])
target = here / "bounds-short-nvfp4.json"
if target.exists():
    raise SystemExit(f"{target} exists: bounds are never rewritten")
dumps = sorted(out.glob("reference-short-nvfp4*.jsonl"))
assert len(dumps) >= 3, dumps
sys.path.insert(0, str(here / "../../../tools/reference"))
import logits
rows = []
for a, b in itertools.permutations(dumps, 2):
    r = logits.compare(logits.Dump(str(a)), logits.Dump(str(b)), 0.5)
    assert r["targets"] == 1023
    rows.append((a.name, b.name, r["hard_mismatches"], r["mean_abs_nll_diff"], abs(r["ppl_delta_pct"])))
hard = max(r[2] for r in rows); mean = max(r[3] for r in rows); ppl = max(r[4] for r in rows)
bounds = {"expected_targets": 1023, "near_tie": 0.5, "max_hard_mismatches": max(1, math.ceil(hard * 1.25)),
          "max_abs_ppl_delta_pct": max(1.0, round(ppl * 1.25, 4)),
          "max_mean_abs_nll_diff": math.ceil(mean * 1.25 * 1000) / 1000}
note = (f"F3 rule 11, NVFP4 short phase, from vLLM's own spread over {len(dumps)} geometries "
        f"({len(rows)} ordered pairs) before any native NVFP4 run (prereg.json rule11): worst hard "
        f"{hard}, worst mean |dNLL| {mean:.5f}, worst |PPL change| {ppl:.4f}%.")
target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds}, indent=1) + "\n")
print(bounds, rows)
PY
    ;;
  exl3)
    exl3_image=$(img exl3 image_id)
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$out:/out" -v "$ref:/llmp:ro" -v "$archive/$exl3:/ckpt:ro" "$exl3_image" \
      python3 -I -B /llmp/logits_exl3.py --model /ckpt --prompts /out/prompts-short.json \
      --checkpoint "$exl3" --image "llmp-exl3-reference:20261103@$exl3_image" \
      --out /out/reference-short-exl3.jsonl
    sha256sum "$out/reference-short-exl3.jsonl" ;;
  exl3-speed)
    exl3_image=$(img exl3 image_id)
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$out:/out" -v "$here:/exp:ro" -v "$data/ids2:/ids:ro" -v "$archive/$exl3:/ckpt:ro" "$exl3_image" \
      python3 -I -B /exp/exl3_speed.py --model /ckpt --ids /ids/ids.i32 --out /out/exl3-speed.json \
      --depth 8192 --gen 128 --repeats 3
    sha256sum "$out/exl3-speed.json" ;;
  native)
    name="${3:?NAME}" artifact="${4:?ARTIFACT}"
    python3 "$here/../m35-qwen38-27b/native.py" serve --runtime "$repo/build/spark-native/src/runtime/llmp-runtime" \
      --store "${F3_STORE:-$data/store}" --artifact "$artifact" --out "$out/native-short-$name-run" --slots 1 \
      --context 10240 --chunk 512 --alias "$LLMP_QG_ALIAS" -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$out/prompts-short.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$repo/build/spark-native/src/runtime/llmp-runtime" | cut -c1-64)" \
      --checkpoint "$name" --out "$out/native-short-$name.jsonl"
    sha256sum "$out/native-short-$name.jsonl" ;;
  compare)
    name="${3:?NAME}" bounds="${4:?BOUNDS}"; shift 4
    status=0
    for tag in "${@:-}"; do
      python3 -I -B "$ref/logits.py" compare --candidate "$out/native-short-$name.jsonl" \
        --reference "$out/reference-short-$name$tag.jsonl" --bounds "$here/$bounds" \
        --report "$out/compare-short-$name$tag.json" || status=$?
    done
    exit $status ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
