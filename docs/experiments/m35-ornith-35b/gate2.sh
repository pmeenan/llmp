#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# The rule-11 short teacher-forced gates (README.md section 8) on the BF16 and the
# ModelOpt NVFP4 checkpoints, with R0's tooling and prompts-short.json (qgate.sh prompts).
# Under `spark-job --gpu`.
#
#   gate2.sh bounds                        the bounds files' SHA-256 (a job's first step)
#   gate2.sh hf     OUT                    transformers BF16 on the BF16 checkpoint -> reference-short-bf16.jsonl
#   gate2.sh vllm   OUT                    vLLM on the NVFP4 checkpoint            -> reference-short-nvfp4.jsonl
#   gate2.sh native OUT NAME ARTIFACT      llmp-runtime, prefill chunk 512, F16 K/V -> native-short-NAME.jsonl
#   gate2.sh qcompare OUT NAME             native-short-NAME.jsonl against the BF16 truth (reference-short-bf16.jsonl) with bounds-short-nvfp4-quality.json
#   gate2.sh compare OUT NAME              native-short-NAME.jsonl against reference-short-NAME.jsonl
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
data="$HOME/.local/share/llmp/m35-f2"
archive=/mnt/llm/checkpoints/hf
bf16=ornith-ai/Ornith-1.5-35B-A3B@10fbf86fed7ecee4a061f8b499a618f46001cac1
nvfp4=ornith-ai/Ornith-1.5-35B-A3B-NVFP4@94e431d9cc47fa1986a7a1a4e9a80f7f118b03aa
hf_image=$(python3 -c "import json,sys;d=json.load(open(sys.argv[1]))['hf'];print(d['image_id'])" "$ref/images/images.json")
vllm_image=$(python3 -c "import json,sys;d=json.load(open(sys.argv[1]))['vllm'];print(d['image_id'])" "$ref/images/images.json")
vllm_pin=$(python3 -c "import json,sys;d=json.load(open(sys.argv[1]))['vllm'];print(d['source_pin'])" "$ref/images/images.json")
mode="${1:?mode}"; out="${2:-}"
case "$mode" in
  bounds) sha256sum "$here"/bounds-short-*.json "$here"/prereg-nvfp4-quality.json ;;
  hf)
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$out:/out" -v "$ref:/llmp:ro" -v "$archive/$bf16:/ckpt:ro" "$hf_image" \
      python3 -I -B /llmp/logits_hf.py --model /ckpt --prompts /out/prompts-short.json \
      --dtype bfloat16 --attn default --checkpoint "$bf16" --image "llmp-hf-reference:20261103@$hf_image" \
      --out /out/reference-short-bf16.jsonl
    sha256sum "$out/reference-short-bf16.jsonl" ;;
  vllm)
    # F2_VLLM_BATCHED: the server's max-num-batched-tokens (its prefill chunk), F2_VLLM_TAG the
    # dump's name suffix. kv-cache-dtype bfloat16: vLLM "auto" follows the checkpoint's FP8 KV declaration (kv_cache_dtype fp8_e4m3 in its log), so an explicit BF16 cache is the matched one.
    port=18731 name="llmp-f2-vllm-$$" tag="${F2_VLLM_TAG:-}"
    args=(--served-model-name ornith-nvfp4 --host 127.0.0.1 --port "$port" --max-model-len 4096
      --gpu-memory-utilization "${F2_VLLM_UTIL:-0.55}" --max-num-seqs 1 --max-logprobs 20
      --logprobs-mode raw_logprobs --no-enable-prefix-caching --generation-config vllm
      --kv-cache-dtype bfloat16 --max-num-batched-tokens "${F2_VLLM_BATCHED:-8192}"
      --limit-mm-per-prompt '{"image":0,"video":0}')
    trap 'sudo -n docker logs "$name" > "$out/vllm-server.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
    sudo -n docker run -d --name "$name" --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=16g --tmpfs /root:rw,exec,size=8g --network none --gpus all --shm-size 8g \
      -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e PYTHONDONTWRITEBYTECODE=1 \
      -v "$out:/out" -v "$ref:/llmp:ro" -v "$archive/$nvfp4:/ckpt:ro" "$vllm_image" \
      vllm serve /ckpt "${args[@]}"
    probe="import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:$port/v1/models',timeout=5).status == 200 else 1)"
    for _ in $(seq 120); do
      sudo -n docker exec "$name" python3 -c "$probe" > /dev/null 2>&1 && break
      [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$name")" == true ]] || { echo "vLLM exited" >&2; exit 1; }
      sleep 5
    done
    sudo -n docker exec "$name" python3 -I -B /llmp/logits.py openai --base "http://127.0.0.1:$port" \
      --model ornith-nvfp4 --prompts /out/prompts-short.json --top-k 20 --engine vllm \
      --engine-pin "$vllm_pin" --checkpoint "$nvfp4" --image "llmp-vllm-reference:20261103@$vllm_image" \
      --server-args "vllm serve /ckpt ${args[*]}" --out "/out/reference-short-nvfp4$tag.jsonl"
    sha256sum "$out/reference-short-nvfp4$tag.jsonl" ;;
  native)
    name="${3:?NAME}" artifact="${4:?ARTIFACT}"
    python3 "$here/native.py" serve --runtime "$repo/build/spark-native/src/runtime/llmp-runtime" \
      --store "$data/store" --artifact "$artifact" --out "$out/native-short-$name-run" --slots 1 \
      --context 10240 --chunk 512 -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$out/prompts-short.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$repo/build/spark-native/src/runtime/llmp-runtime" | cut -c1-64)" \
      --checkpoint "$name" --out "$out/native-short-$name.jsonl"
    sha256sum "$out/native-short-$name.jsonl" ;;
  compare)
    # NAME, optional BOUNDS file name (default bounds-short-NAME.json), then the reference tags
    # (each reference-short-NAME<tag>.jsonl; default: the one untagged dump); all must pass.
    name="${3:?NAME}" bounds="${4:-bounds-short-$3.json}"; shift 4 2> /dev/null || shift $#
    status=0
    for tag in "${@:-}"; do
      python3 -I -B "$ref/logits.py" compare --candidate "$out/native-short-$name.jsonl" \
        --reference "$out/reference-short-$name$tag.jsonl" --bounds "$here/$bounds" \
        --report "$out/compare-short-$name$tag.json" || status=$?
    done
    exit $status ;;
  qcompare)
    name="${3:?NAME}"
    python3 -I -B "$ref/logits.py" compare --candidate "$out/native-short-$name.jsonl" \
      --reference "$out/reference-short-bf16.jsonl" --bounds "$here/bounds-short-nvfp4-quality.json" \
      --report "$out/compare-short-$name-vs-bf16.json" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
