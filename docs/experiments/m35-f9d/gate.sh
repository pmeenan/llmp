#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# M3.5 F9d quality, contamination, and speed gate for Gemma 2 27B-it and Gemma 3 27B-it (BF16 safetensors).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
q27="$repo/docs/experiments/m35-qwen38-27b"
f5="$repo/docs/experiments/m35-glm-4-7-flash"
d2f2="$repo/docs/experiments/m35-d2f2-moe-experts"

data="${LLMP_F9D_DATA:-$HOME/.local/share/llmp/m35-f9d}"
store="${LLMP_F9D_STORE:-$data/store}"
models_root="${LLMP_F9D_MODELS:-$HOME/.local/share/llmp/models}"
corpus="${LLMP_F9D_CORPUS:-$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt}"
runtime="${LLMP_F9D_RUNTIME:-$repo/build/spark-native/src/runtime/llmp-runtime}"
out="$data/qg"
export F1_PORT="${F1_PORT:-18937}"

image() {
  python3 -c "import json,sys;d=json.load(open(sys.argv[1]))[sys.argv[2]];print(d[sys.argv[3]])" \
    "$ref/images/images.json" "$1" "$2"
}

docker_common=(
  --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)"
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g
)

model_meta() {
  case "$1" in
    g2)
      M_KEY="g2"
      M_CKPT="google/gemma-2-27b-it@aaf20e6b9f4c0fcf043f6fb2a2068419086d77b0"
      M_DIR="$models_root/google/gemma-2-27b-it@aaf20e6b"
      M_DEPTH=8191
      M_CTX=8192
      M_SPEED_DEPTH=7680
      M_SPEED_CTX=8192
      M_VLLM_EXTRA=""
      M_ART="${F9D_G2_ARTIFACT:-}"
      ;;
    g3)
      M_KEY="g3"
      M_CKPT="google/gemma-3-27b-it@005ad3404e59d6023443cb575daa05336842228a"
      M_DIR="$models_root/google/gemma-3-27b-it@005ad340"
      M_DEPTH=9216
      M_CTX=10240
      M_SPEED_DEPTH=8192
      M_SPEED_CTX=16384
      M_VLLM_EXTRA="--limit-mm-per-prompt {\"image\":0,\"video\":0}"
      M_ART="${F9D_G3_ARTIFACT:-}"
      ;;
    *) echo "unknown model key: $1 (expected g2 or g3)" >&2; exit 2 ;;
  esac
}

drop_cache() {
  python3 -I - "$@" << 'EOF'
import os, sys
for root in sys.argv[1:]:
    if not os.path.exists(root):
        continue
    for d, _, files in os.walk(root):
        for f in files:
            try:
                fd = os.open(os.path.join(d, f), os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)
            except OSError:
                pass
EOF
}

mode="${1:?mode}"
shift
mkdir -p "$out"

case "$mode" in
  prompts)
    m="${1:?MODEL (g2|g3)}"
    model_meta "$m"
    hf_img="$(image hf image_id)"
    corpus_real="$(readlink -f "$corpus")"
    sudo -n docker run "${docker_common[@]}" -v "$out:/out" -v "$ref:/llmp:ro" \
      -v "$M_DIR:/ckpt:ro" -v "$corpus_real:/corpus/m3-reference-corpus.txt:ro" "$hf_img" \
      python3 -I -B /llmp/logits_hf.py --tokenize --ensure-bos --model /ckpt \
      --text-file "/corpus/m3-reference-corpus.txt" --id "$m" \
      --out "/out/prompts-$m-all.json"
    python3 -I -B - "$out/prompts-$m-all.json" "$out" "$m" "$M_DEPTH" << 'EOF'
import json, pathlib, struct, sys
all_doc = json.loads(pathlib.Path(sys.argv[1]).read_text())
ids = all_doc["documents"][0]["ids"]
out = pathlib.Path(sys.argv[2])
m = sys.argv[3]
depth = int(sys.argv[4])
assert len(ids) >= depth, f"only {len(ids)} ids, need {depth}"
(out / f"ids-{m}.i32").write_bytes(struct.pack(f"<{len(ids)}i", *ids))
(out / f"ids-{m}-short.json").write_text(json.dumps({"short": ids[:1024]}))
(out / f"ids-{m}-depth.json").write_text(json.dumps({"depth": ids[:depth]}))
EOF
    for p in short depth; do
      python3 -I -B "$ref/logits.py" prompts --ids-json "$out/ids-$m-$p.json" \
        --out "$out/prompts-$m-$p.json" \
        --source "m3-reference-corpus.txt (55381941...), $M_CKPT tokenizer via transformers (--ensure-bos), first IDs"
    done
    sha256sum "$out/prompts-$m-short.json" "$out/prompts-$m-depth.json" "$out/ids-$m.i32"
    ;;

  truth)
    m="${1:?MODEL}" phase="${2:?PHASE}" attn="${3:?ATTN (sdpa|eager)}"
    model_meta "$m"
    hf_img="$(image hf image_id)"
    hf_tag="$(image hf tag)"
    dump="truth-$m-$phase-$attn.jsonl"
    sudo -n docker run "${docker_common[@]}" -v "$out:/out" -v "$ref:/llmp:ro" \
      -v "$M_DIR:/ckpt:ro" "$hf_img" \
      python3 -I -B /llmp/logits_hf.py --model /ckpt --prompts "/out/prompts-$m-$phase.json" \
      --dtype bfloat16 --attn "$attn" --checkpoint "$M_CKPT" \
      --image "$hf_tag@$hf_img" --out "/out/$dump"
    sha256sum "$out/$dump"
    ;;

  vllm-ref)
    m="${1:?MODEL}" phase="${2:?PHASE}" batched="${3:?BATCHED}"
    model_meta "$m"
    vllm_img="$(image vllm image_id)"
    vllm_tag="$(image vllm tag)"
    vllm_pin="$(image vllm source_pin)"
    dump="ref-vllm-$m-$phase-b$batched.jsonl"
    port=18741
    name="llmp-f9d-vllm-$$"
    extra=()
    if [[ "$m" == "g3" ]]; then
      extra=(--limit-mm-per-prompt '{"image":0,"video":0}')
    fi
    args=(--served-model-name "$m" --host 127.0.0.1 --port "$port" --max-model-len "$M_CTX"
      --dtype bfloat16 --kv-cache-dtype bfloat16 --enforce-eager
      --gpu-memory-utilization "${F9D_VLLM_UTIL:-0.65}" --max-num-seqs 1 --max-logprobs 20
      --logprobs-mode raw_logprobs --no-enable-prefix-caching --generation-config vllm
      --max-num-batched-tokens "$batched" "${extra[@]}")
    trap 'sudo -n docker logs "$name" > "$out/vllm-$m-$phase-b$batched.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
    sudo -n docker run -d --name "$name" --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=16g --tmpfs /root:rw,exec,size=8g --network none --gpus all --shm-size 8g \
      -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e PYTHONDONTWRITEBYTECODE=1 \
      -v "$out:/out" -v "$ref:/llmp:ro" -v "$M_DIR:/ckpt:ro" "$vllm_img" \
      vllm serve /ckpt "${args[@]}"
    probe="import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:$port/v1/models',timeout=5).status == 200 else 1)"
    for _ in $(seq 180); do
      sudo -n docker exec "$name" python3 -c "$probe" > /dev/null 2>&1 && break
      [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$name")" == true ]] || {
        sudo -n docker logs "$name" >&2 || true
        echo "vLLM exited" >&2
        exit 1
      }
      sleep 5
    done
    sudo -n docker exec "$name" python3 -I -B /llmp/logits.py openai --base "http://127.0.0.1:$port" \
      --model "$m" --prompts "/out/prompts-$m-$phase.json" --top-k 20 --engine vllm \
      --engine-pin "$vllm_pin" --checkpoint "$M_CKPT" \
      --image "$vllm_tag@$vllm_img" \
      --server-args "vllm serve /ckpt ${args[*]}" --out "/out/$dump"
    sha256sum "$out/$dump"
    ;;

  bounds)
    m="${1:?MODEL}" phase="${2:?PHASE}"
    target="$here/bounds-$m-$phase.json"
    if [[ -f "$target" ]]; then
      echo "$target already exists: bounds are never rewritten" >&2
      exit 1
    fi
    if [[ -f "$out/ref-vllm-$m-$phase-b512.jsonl" && -f "$out/ref-vllm-$m-$phase-b1024.jsonl" && -f "$out/ref-vllm-$m-$phase-b2048.jsonl" ]]; then
      python3 -I -B "$d2f2/truth_spread_bounds.py" --logits "$ref" \
        --truth "$out/truth-$m-$phase-sdpa.jsonl" \
        --eager "$out/truth-$m-$phase-eager.jsonl" \
        --out "$target" --label "F9d $m $phase" \
        "$out/ref-vllm-$m-$phase-b512.jsonl" \
        "$out/ref-vllm-$m-$phase-b1024.jsonl" \
        "$out/ref-vllm-$m-$phase-b2048.jsonl"
    else
      python3 -I -B - "$ref" "$out/truth-$m-$phase-eager.jsonl" "$out/truth-$m-$phase-sdpa.jsonl" "$target" "$m" "$phase" << 'EOF'
import json, math, pathlib, sys
sys.path.insert(0, sys.argv[1])
import logits
r = logits.compare(logits.Dump(sys.argv[2]), logits.Dump(sys.argv[3]), 0.5)
hard = r["hard_mismatches"]
mean = r["mean_abs_nll_diff"]
ppl = abs(r["ppl_delta_pct"])
bounds = {
    "expected_targets": r["targets"],
    "near_tie": 0.5,
    "max_hard_mismatches": max(1, 3 * hard),
    "max_abs_ppl_delta_pct": max(1.0, round(2.0 * ppl, 4)),
    "max_mean_abs_nll_diff": max(0.02, math.ceil(1.25 * mean * 1000) / 1000),
}
note = (f"F9d {sys.argv[5]} {sys.argv[6]} bounds from transformers eager vs sdpa spread "
        f"(mean |dNLL| {mean:.5f}, hard {hard}, |PPL| {ppl:.4f}%).")
target = pathlib.Path(sys.argv[4])
target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds}, indent=1) + "\n")
pathlib.Path(f"{target}.license").write_text(
    "SPDX-FileCopyrightText: 2026 llmpalooza contributors\nSPDX-License-Identifier: Apache-2.0\n")
print(target.name, bounds)
EOF
    fi
    sha256sum "$target"
    ;;

  native)
    m="${1:?MODEL}" phase="${2:?PHASE}" chunk="${3:-512}"
    model_meta "$m"
    [[ -n "$M_ART" ]] || { echo "F9D_${m^^}_ARTIFACT must be set" >&2; exit 2; }
    suffix=""
    [[ "$chunk" == "512" ]] || suffix="-c$chunk"
    run_dir="$out/native-$m-$phase$suffix-run"
    rm -rf "$run_dir"
    python3 "$q27/native.py" serve --runtime "$runtime" --store "$store" --artifact "$M_ART" \
      --out "$run_dir" --slots 1 --context "$M_CTX" --chunk "$chunk" --alias "$m" -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$out/prompts-$m-$phase.json" --top-k 20 --max-tokens 1 \
      --engine llmpalooza --engine-pin "llmp-runtime $(sha256sum "$runtime" | cut -c1-64)" \
      --checkpoint "$M_CKPT" --out "$out/native-$m-$phase$suffix.jsonl"
    sha256sum "$out/native-$m-$phase$suffix.jsonl"
    ;;

  compare)
    m="${1:?MODEL}" phase="${2:?PHASE}" chunk="${3:-512}"
    suffix=""
    [[ "$chunk" == "512" ]] || suffix="-c$chunk"
    python3 -I -B "$ref/logits.py" compare \
      --candidate "$out/native-$m-$phase$suffix.jsonl" \
      --reference "$out/truth-$m-$phase-sdpa.jsonl" \
      --bounds "$here/bounds-$m-$phase.json" \
      --report "$out/compare-$m-$phase$suffix.json"
    ;;

  contamination)
    m="${1:?MODEL}"
    model_meta "$m"
    [[ -n "$M_ART" ]] || { echo "F9D_${m^^}_ARTIFACT must be set" >&2; exit 2; }
    run_dir="$out/contam-$m"
    rm -rf "$run_dir"
    python3 "$q27/native.py" serve --runtime "$runtime" --store "$store" --artifact "$M_ART" \
      --out "$run_dir" --slots 4 --context 4096 --chunk 0 --alias "$m" -- \
      bash -c 'exec python3 "$0" --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$f5/contamination.py" --ids "$out/ids-$m.i32" --out "$out/contamination-$m.json"
    ;;

  speed-arm)
    arm="${1:?ARM (native|vllm)}" m="${2:?MODEL (g2|g3)}" tag="${3:?TAG (e.g. a1)}"
    model_meta "$m"
    sdir="$data/speed-$m-$arm-$tag"
    rm -rf "$sdir"
    mkdir -p "$data"
    drop_cache "$store/$M_ART" "$M_DIR"
    grep -E '^(MemFree|Cached):' /proc/meminfo > "$sdir.meminfo-before.txt"
    if [[ "$arm" == "native" ]]; then
      [[ -n "$M_ART" ]] || { echo "F9D_${m^^}_ARTIFACT must be set" >&2; exit 2; }
      LLMP_MEM_BEFORE_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo) \
      exec python3 "$q27/native.py" serve --runtime "$runtime" --store "$store" --artifact "$M_ART" \
        --out "$sdir" --slots 4 --context "$M_SPEED_CTX" --chunk 0 --alias "$m" -- \
        bash -c 'python3 "$0" speed --depths "$1" --gen 128 --gen-long 512 --repeats 3 --warmup --ids "$2" --api llmp --base "$LLMP_BASE" --model "$3" --out "$4/bench-speed.json" && exec python3 "$0" batch --cells 1,2,4 --prompt 1024 --gen 128 --ids "$2" --api llmp --base "$LLMP_BASE" --model "$3" --out "$4/bench-batch.json"' \
        "$q27/bench.py" "$M_SPEED_DEPTH" "$out/ids-$m.i32" "$m" "$sdir"
    elif [[ "$arm" == "vllm" ]]; then
      mkdir -p "$sdir"
      vllm_img="$(image vllm image_id)"
      port=18752
      name="llmp-f9d-vllm-speed-$$"
      extra=()
      if [[ "$m" == "g3" ]]; then
        extra=(--limit-mm-per-prompt '{"image":0,"video":0}')
      fi
      trap 'sudo -n docker logs "$name" > "$sdir/server.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
      sudo -n docker run -d --name "$name" --read-only --user "$(id -u):$(id -g)" \
        --tmpfs /tmp:rw,exec,size=16g --tmpfs /root:rw,exec,size=8g --network host --gpus all --shm-size 8g \
        -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e PYTHONDONTWRITEBYTECODE=1 -v "$M_DIR:/ckpt:ro" \
        "$vllm_img" vllm serve /ckpt --served-model-name "$m" --host 127.0.0.1 --port "$port" \
        --max-model-len "$M_SPEED_CTX" --dtype bfloat16 --kv-cache-dtype bfloat16 \
        --gpu-memory-utilization "${F9D_VLLM_UTIL:-0.65}" --max-num-seqs 4 \
        --no-enable-prefix-caching --generation-config vllm "${extra[@]}"
      for _ in $(seq 360); do
        curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null && break
        [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$name" 2> /dev/null)" == true ]] || {
          sudo -n docker logs "$name" >&2 || true
          echo "vLLM exited" >&2
          exit 1
        }
        sleep 5
      done
      python3 "$q27/bench.py" speed --depths "$M_SPEED_DEPTH" --gen 128 --gen-long 512 --repeats 3 --warmup \
        --ids "$out/ids-$m.i32" --model "$m" --api llmp --base "http://127.0.0.1:$port" --out "$sdir/bench-speed.json"
      python3 "$q27/bench.py" batch --cells 1,2,4 --prompt 1024 --gen 128 \
        --ids "$out/ids-$m.i32" --model "$m" --api llmp --base "http://127.0.0.1:$port" --out "$sdir/bench-batch.json"
    else
      echo "unknown arm: $arm" >&2
      exit 2
    fi
    ;;

  *)
    echo "unknown mode: $mode" >&2
    exit 2
    ;;
esac
