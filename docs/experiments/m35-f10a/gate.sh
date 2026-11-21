#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# F10a/F11c quality gates (F17's gate.sh plus truth-eager): the Qwen3.5/3.6 family and Qwen3.8-27B's other formats,
# each against its same-format reference with R0's dumps
# (tools/reference/logits.py). Run on a Spark under spark-job
# (--gpu-functional --mem PEAK; docs/workflow-reference.md).
#
#   gate.sh prompts   OUT                   prompts-short.json (first 1,024 IDs), prompts-depth.json (9,216)
#   gate.sh ref       KEY OUT PHASE [TAG [ARGS...]]
#                                           the key's reference dump, reference-KEY-PHASE[-TAG].jsonl;
#                                           ARGS go to its driver (a geometry variant)
#   gate.sh native    KEY OUT PHASE [CHUNK] native-KEY-PHASE[-cCHUNK].jsonl (default chunk 512, F16 K/V)
#   gate.sh truth     KEY OUT PHASE         the BF16 truth's dump (transformers), truth-REPO-PHASE.jsonl
#   gate.sh compare   KEY OUT PHASE CAND REF BOUNDS
#                                           logits.py compare of two dumps (names without .jsonl)
#
# KEY (keys.sh): its checkpoint, artifact and reference engine. IDs: the
# Q-gate corpus IDs of m35-qwen38-27b (llama.cpp v0.6.0's tokenization of
# m3-reference-corpus.txt with the Qwen3.8-27B GGUF, f9b22d93...), shared by
# every checkpoint here (the same 248,044-entry vocabulary and merges; README).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
data="${LLMP_F17_DATA:-$HOME/.local/share/llmp/m35-f17}"
store="${LLMP_F17_STORE:-$HOME/.local/share/llmp/artifacts}"
archive=/mnt/llm/checkpoints/hf
runtime="${F17_RUNTIME:-$repo/build/spark-native/src/runtime/llmp-runtime}"
image() { python3 -c "import json,sys;d=json.load(open(sys.argv[1]))[sys.argv[2]];print(d[sys.argv[3]])" \
  "$ref/images/images.json" "$1" "$2"; }
docker_common=(--rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" -e HOME=/tmp
  -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g)

mode="${1:?mode}"
case "$mode" in
  prompts)
    out="${2:?OUT}"; mkdir -p "$out"
    python3 -I -B - "$data/ids/ids.i32" "$out" << 'EOF'
import json, struct, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
out = pathlib.Path(sys.argv[2])
for name, count in (("short", 1024), ("depth", 9216)):
    (out / f"ids-{name}.json").write_text(json.dumps({name: ids[:count]}))
EOF
    for p in short depth; do
      python3 -I -B "$ref/logits.py" prompts --ids-json "$out/ids-$p.json" --out "$out/prompts-$p.json" \
        --source "m3-reference-corpus.txt (55381941...), Qwen3.8-27B GGUF tokenizer via llama.cpp v0.6.0 (ids f9b22d93...), no BOS, first IDs"
    done
    sha256sum "$out"/prompts-*.json ;;
  ref)
    key="${2:?KEY}" out="${3:?OUT}" phase="${4:?PHASE}"; shift 4
    # shellcheck source=keys.sh
    source "$here/keys.sh" "$key"
    tag="${1:-}"; [[ $# -gt 0 ]] && shift
    dump="reference-$key-$phase${tag:+-$tag}.jsonl"
    ckdir="$(ckpt_dir)"
    case "$engine" in
      tensorfold)
        tf_tag=llmp-tensorfold:cb2ebf0-m35-reference
        tf_id=$(sudo -n docker image inspect -f '{{.Id}}' "$tf_tag")
        sudo -n docker run "${docker_common[@]}" -v "$out:/out" -v "$ref:/llmp:ro" -v "$ckdir:/ckpt:ro" \
          --entrypoint python3 "$tf_id" -I -B /llmp/logits_tensorfold.py --model /ckpt --family "$tf_family" \
          --prompts "/out/prompts-$phase.json" --checkpoint "$ckpt" --image "$tf_tag@$tf_id" \
          --out "/out/$dump" "$@" ;;
      exl3)
        sudo -n docker run "${docker_common[@]}" -v "$out:/out" -v "$ref:/llmp:ro" -v "$ckdir:/ckpt:ro" \
          "$(image exl3 image_id)" python3 -I -B /llmp/logits_exl3.py --model /ckpt \
          --prompts "/out/prompts-$phase.json" --checkpoint "$ckpt" \
          --image "$(image exl3 tag)@$(image exl3 image_id)" --out "/out/$dump" "$@" ;;
      llamacpp)
        dumper=(--n-batch 512 --n-ubatch 512 --flash-attn on)
        [[ $# -gt 0 ]] && dumper=("$@")
        sudo -n docker run "${docker_common[@]}" -v "$out:/out" -v "$ref:/llmp:ro" -v "$ckdir:/ckpt:ro" \
          "$(image llamacpp image_id)" python3 -I -B /llmp/logits.py llamacpp \
          --binary /opt/llmp-reference/llamacpp_logits --model "/ckpt/$model_file" \
          --prompts "/out/prompts-$phase.json" --top-k 20 --engine-pin "$(image llamacpp source_pin)" \
          --checkpoint "$ckpt" --image "$(image llamacpp tag)@$(image llamacpp image_id)" \
          --out "/out/$dump" -- "${dumper[@]}" ;;
      vllm)
        # One request at a time, its prefill in BATCHED-token pieces (the geometry knob,
        # default 8192), BF16 K/V (auto would follow a checkpoint's FP8 KV declaration).
        batched="${1:-8192}"
        port=18741 name="llmp-f17-vllm-$$"
        args=(--served-model-name "$key" --host 127.0.0.1 --port "$port" --max-model-len 10240
          --gpu-memory-utilization "${F17_VLLM_UTIL:-0.6}" --max-num-seqs 1 --max-logprobs 20
          --logprobs-mode raw_logprobs --no-enable-prefix-caching --generation-config vllm
          --kv-cache-dtype bfloat16 --max-num-batched-tokens "$batched"
          --limit-mm-per-prompt '{"image":0,"video":0}' ${vllm_extra:-})
        trap 'sudo -n docker logs "$name" > "$out/vllm-$key-$phase${tag:+-$tag}.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
        sudo -n docker run -d --name "$name" --read-only --user "$(id -u):$(id -g)" \
          --tmpfs /tmp:rw,exec,size=16g --tmpfs /root:rw,exec,size=8g --network none --gpus all --shm-size 8g \
          -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e PYTHONDONTWRITEBYTECODE=1 \
          -v "$out:/out" -v "$ref:/llmp:ro" -v "$ckdir:/ckpt:ro" "$(image vllm image_id)" \
          vllm serve /ckpt "${args[@]}"
        probe="import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:$port/v1/models',timeout=5).status == 200 else 1)"
        for _ in $(seq 180); do
          sudo -n docker exec "$name" python3 -c "$probe" > /dev/null 2>&1 && break
          [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$name")" == true ]] || { echo "vLLM exited" >&2; exit 1; }
          sleep 5
        done
        sudo -n docker exec "$name" python3 -I -B /llmp/logits.py openai --base "http://127.0.0.1:$port" \
          --model "$key" --prompts "/out/prompts-$phase.json" --top-k 20 --engine vllm \
          --engine-pin "$(image vllm source_pin)" --checkpoint "$ckpt" \
          --image "$(image vllm tag)@$(image vllm image_id)" \
          --server-args "vllm serve /ckpt ${args[*]}" --out "/out/$dump" ;;
      *) echo "unknown engine $engine" >&2; exit 2 ;;
    esac
    sha256sum "$out/$dump" ;;
  truth)
    # The BF16 source model in transformers (prereg.json "truth_regate"): truth-KEYTRUTH-PHASE.jsonl,
    # named by the truth's repository (shared by every key of that model).
    key="${2:?KEY}" out="${3:?OUT}" phase="${4:?PHASE}"
    source "$here/keys.sh" "$key"
    name="truth-$(basename "${truth%@*}")-$phase.jsonl"
    sudo -n docker run "${docker_common[@]}" -v "$out:/out" -v "$ref:/llmp:ro" -v "$archive/$truth:/ckpt:ro" \
      "$(image hf image_id)" python3 -I -B /llmp/logits_hf.py --model /ckpt --prompts "/out/prompts-$phase.json" \
      --dtype bfloat16 --attn default --checkpoint "$truth" --image "$(image hf tag)@$(image hf image_id)" \
      --out "/out/$name"
    sha256sum "$out/$name" ;;
  truth-eager)
    # The truth's own variance: the same BF16 model with attn_implementation=eager (truth-REPO-PHASE-eager.jsonl).
    key="${2:?KEY}" out="${3:?OUT}" phase="${4:?PHASE}"
    source "$here/keys.sh" "$key"
    name="truth-$(basename "${truth%@*}")-$phase-eager.jsonl"
    sudo -n docker run "${docker_common[@]}" -v "$out:/out" -v "$ref:/llmp:ro" -v "$archive/$truth:/ckpt:ro" \
      "$(image hf image_id)" python3 -I -B /llmp/logits_hf.py --model /ckpt --prompts "/out/prompts-$phase.json" \
      --dtype bfloat16 --attn eager --checkpoint "$truth" --image "$(image hf tag)@$(image hf image_id)" \
      --out "/out/$name"
    sha256sum "$out/$name" ;;
  native)
    key="${2:?KEY}" out="${3:?OUT}" phase="${4:?PHASE}" chunk="${5:-512}"
    source "$here/keys.sh" "$key"
    suffix=""; [[ "$chunk" == 512 ]] || suffix="-c$chunk"
    python3 "$repo/docs/experiments/m35-qwen38-27b/native.py" serve --runtime "$runtime" \
      --store "$store" --artifact "$artifact" --out "$out/native-$key-$phase$suffix-run" --slots 1 \
      --context 10240 --chunk "$chunk" --alias "$key" -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$out/prompts-$phase.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$runtime" | cut -c1-64)" \
      --checkpoint "$ckpt" --out "$out/native-$key-$phase$suffix.jsonl"
    sha256sum "$out/native-$key-$phase$suffix.jsonl" ;;
  compare)
    key="${2:?KEY}" out="${3:?OUT}" phase="${4:?PHASE}" cand="${5:?CAND}" refd="${6:?REF}" bounds="${7:?BOUNDS}"
    python3 -I -B "$ref/logits.py" compare --candidate "$out/$cand.jsonl" --reference "$out/$refd.jsonl" \
      --bounds "$bounds" --report "$out/compare-$cand-vs-$refd.json" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
