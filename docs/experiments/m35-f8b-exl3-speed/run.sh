#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# F8b's per-op diff of Mistral Small 4 EXL3 against ExLlamaV3 v1.6.6 (README.md), one mode per
# job step on spark-b. Data lives in $D (outside Git). BPW is 2, 3 or 4.
#
#   run.sh exl3-prof BPW DEPTH GEN CHUNK      ExLlamaV3 under torch.profiler (exl3_prefill.py);
#                                             writes $D/ids/ids.i32 from the corpus on first use
#   run.sh nsys-prefill RUNTIME BPW DEPTH TAG native under nsys, 1 request, 1 token: prefill census
#   run.sh nsys-decode RUNTIME BPW DEPTH TAG  native under nsys, 1 request, 33 tokens
#   run.sh ids MODEL                          MODEL's own tokenizer's IDs of the corpus -> $D/ids-MODEL
#   run.sh speed RUNTIME MODEL DEPTH CHUNK REPEATS OUT  C1 prefill (and 128-token decode) at
#                                             CHUNK prefill rows (0: default), the store's page
#                                             cache dropped first; MODEL m2/m3/m4 (Mistral 4
#                                             2.03/3.03/4.03), g41/g254 (Gemma 4 26B-A4B EXL3)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
exp="$here/.."
D="$HOME/.local/share/llmp/m35-f8b"
store="$HOME/.local/share/llmp/artifacts"
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
exl3_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['exl3']['image_id'])" "$repo/tools/reference/images/images.json")
ckpt() {
  case "$1" in
    2) echo /mnt/llm/checkpoints/hf/turboderp/Mistral-Small-4-119B-2603-exl3@2a11afcd95023bbe7e840cfe9978e85d6526c6d1 ;;
    3) echo /mnt/llm/checkpoints/hf/turboderp/Mistral-Small-4-119B-2603-exl3@0c2fc726b6be9359236c75eed71eda97ddc2a156 ;;
    4) echo /mnt/llm/checkpoints/hf/turboderp/Mistral-Small-4-119B-2603-exl3@1aabb209e7961258acea420e9e62b45c5bb80351 ;;
    *) echo "bpw 2, 3 or 4" >&2; exit 2 ;;
  esac
}
artifact() {
  case "$1" in
    2) echo c69363808aaee0202d1483bf47f35440e1abd50bff0fa40ed28ddfb3ae5fcc9c ;;
    3) echo 40f14dee2157cbb9c13715a5f804380d2197d9e715fe3b0338a4fdaba0adf82a ;;
    4) echo b322f5150775538ddd9b4a356b294830195b5f4cdf41344f2450cfaf0b1a6e93 ;;
  esac
}
model_ckpt() {
  case "$1" in
    m2|m3|m4) ckpt "${1#m}" ;;
    g41) echo /mnt/llm/checkpoints/hf/turboderp/gemma-4-26B-A4B-it-exl3@7102602329b793263e5490c7a575d5364e6052cb ;;
    g254) echo /mnt/llm/checkpoints/hf/turboderp/gemma-4-26B-A4B-it-exl3@5b468457d26d607826eade1abd086dc9119000f2 ;;
  esac
}
model_artifact() {
  case "$1" in
    m2|m3|m4) artifact "${1#m}" ;;
    g41) echo 02f3dbc73236115bd195f6e5e993c8f6f73cf2bbd98191b87ad65e00306f5feb ;;
    g254) echo ccb6dc6571fa4a7811bc964a0f3ebfc28355d17a0d6a09de3d62aba23e5de734 ;;
  esac
}
mode="${1:?mode}"; shift
mkdir -p "$D/out" "$D/ids"
case "$mode" in
  exl3-prof)
    bpw=$1 depth=$2 gen=$3 chunk=$4
    o="$D/out/exl3-prof-$bpw-$depth-g$gen-c$chunk"; mkdir -p "$o"
    python3 -I -B "$exp/m35-f8-mistral-small-4/dropcache.py" "$(ckpt "$bpw")" || true
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$o:/out" -v "$here:/e:ro" -v "$corpus:/corpus.txt:ro" -v "$(ckpt "$bpw"):/ckpt:ro" "$exl3_image" \
      python3 -I -B /e/exl3_prefill.py --model /ckpt --corpus /corpus.txt --out /out \
      --depth "$depth" --gen "$gen" --chunk "$chunk"
    [[ -s "$D/ids/ids.i32" ]] || cp "$o/ids.i32" "$D/ids/ids.i32" ;;
  nsys-prefill|nsys-decode)
    rt=$1 bpw=$2 depth=$3 tag=$4
    gen=1; [[ "$mode" == nsys-decode ]] && gen=33
    o="$D/out/$mode-$bpw-$depth-$tag"; rm -rf "$o"; mkdir -p "$o"
    python3 -I -B "$exp/m35-f8-mistral-small-4/dropcache.py" "$store/$(artifact "$bpw")" || true
    NSYS_REAL="$rt" NSYS_OUT="$o/trace" python3 "$exp/m35-qwen38-27b/native.py" serve \
      --runtime "$exp/m35-d2f1-recon-prefill/nsys_wrap.sh" --store "$store" --artifact "$(artifact "$bpw")" \
      --out "$o/run" --slots 1 --context 16384 --chunk "${CHUNK:-0}" --alias mistral4 -- \
      python3 "$exp/m35-d2f2-moe-experts/nsys_client.py" --ids "$D/ids/ids.i32" --depth "$depth" --gen "$gen" --out "$o/client.json"
    python3 "$exp/m35-d2f2b-moe-prefill/prefill_census.py" "$o/trace.nsys-rep" --top 25 ;;
  ids)
    m=$1; o="$D/ids-$m"; mkdir -p "$o"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --shm-size 8g \
      -v "$o:/out" -v "$here:/e:ro" -v "$corpus:/corpus.txt:ro" -v "$(model_ckpt "$m"):/ckpt:ro" "$exl3_image" \
      python3 -I -B /e/exl3_prefill.py --model /ckpt --corpus /corpus.txt --out /out --tokenize-only ;;
  speed)
    rt=$1 m=$2 depth=$3 chunk=$4 repeats=$5 out=$6
    ids="$D/ids-$m/ids.i32"; [[ "$m" == m* ]] && ids="$D/ids/ids.i32"
    rm -rf "$out"; mkdir -p "$(dirname "$out")"
    python3 -I -B "$exp/m35-f8-mistral-small-4/dropcache.py" "$store/$(model_artifact "$m")" || true
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$rt" --store "$store" \
      --artifact "$(model_artifact "$m")" --out "$out" --slots 1 --context $((depth + 1024)) \
      --chunk "$chunk" --alias "$m" -- \
      bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$exp/m35-qwen38-27b/bench.py" \
      speed --depths "$depth" --repeats "$repeats" --warmup --ids "$ids" --model "$m" --out "$out/bench.json"
    python3 -c "import json,sys;r=json.load(open(sys.argv[1]));print(json.dumps(r.get('results',r))[:600])" "$out/bench.json" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
