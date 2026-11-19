#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# D2f-2c's EXL3 MoE decode measurements against ExLlamaV3 v1.6.6 (README.md), one mode per job
# step on a Spark. Slice data lives in $D (outside Git); artifacts are the shared store's.
# MODEL: m2/m3/m4 (Mistral Small 4 EXL3 2.03/3.03/4.03), g41/g254 (Gemma 4 26B-A4B EXL3
# 4.10/2.54). ARM: `new` (this tree's spark-native build) or `main` ($D2F2C_MAIN, a refbuild's
# build directory). Helpers are D2f-1e's (census, ExLlamaV3 graphs-off nsys), D2f-2's
# (exl3_speed.py) and F1's (native.py, bench.py).
#
#   run.sh ids MODEL                     ExLlamaV3's tokenizer's IDs of the corpus -> $D/ids-FAMILY
#   run.sh drop MODEL                    POSIX_FADV_DONTNEED on the artifact (RE-057)
#   run.sh batch ARM MODEL CELLS REPEATS NAME   bench.py batch (C1/C2/C4 decode after 1,024)
#   run.sh ab MODEL CELLS REPS TAG       REPS alternated main/new pairs of `batch` (arm order
#                                        flipping each pair), $D/out/ab-TAG-MODEL-ARM-REP; the
#                                        server's graph line kept beside each
#   run.sh abdepth MODEL DEPTH REPS TAG  REPS alternated main/new pairs of bench.py speed (C1 prefill
#                                        of DEPTH, then 128 decoded tokens), $D/out/abd-TAG-MODEL-ARM-REP
#   run.sh exl3-speed MODEL DEPTH CONC   ExLlamaV3's generator, CONC jobs, 3 repeats
#   run.sh nsys-c ARM MODEL DEPTH CONC   native under nsys, CONC requests, census (last 24 steps)
#   run.sh exl3-ops MODEL DEPTH CONC     ExLlamaV3's per-module CUDA-event census with its graphs and
#                                        a torch.profiler kernel table (D2f-1e's exl3_ops.py --profile;
#                                        nsys drops its decode kernels on the GB10)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
exp="$here/.."
d2f2="$exp/m35-d2f2-moe-experts"
d2f1e="$exp/m35-d2f1e"
D="$HOME/.local/share/llmp/d2f2c"
store="$HOME/.local/share/llmp/artifacts"
NEW="$repo/build/spark-native"
archive=/mnt/llm/checkpoints/hf
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
exl3_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['exl3']['image_id'])" "$repo/tools/reference/images/images.json")
rt() { case "$1" in new) echo "$NEW/src/runtime/llmp-runtime" ;; main) echo "${D2F2C_MAIN:?D2F2C_MAIN}/src/runtime/llmp-runtime" ;; *) exit 2 ;; esac; }
# The staged copy (~/.local/share/llmp/models, rule 14) where there is one, else the archive.
ckpt() {
  local a; a=$(ckpt_archive "$1"); local rev=${a##*/}
  local staged="$HOME/.local/share/llmp/models/turboderp/${rev%@*}@$(cut -c1-8 <<< "${rev#*@}")"
  if [[ -f "$staged/llmp-archive.json" ]]; then echo "$staged"; else echo "$a"; fi
}
ckpt_archive() {
  case "$1" in
    m2) echo "$archive/turboderp/Mistral-Small-4-119B-2603-exl3@2a11afcd95023bbe7e840cfe9978e85d6526c6d1" ;;
    m3) echo "$archive/turboderp/Mistral-Small-4-119B-2603-exl3@0c2fc726b6be9359236c75eed71eda97ddc2a156" ;;
    m4) echo "$archive/turboderp/Mistral-Small-4-119B-2603-exl3@1aabb209e7961258acea420e9e62b45c5bb80351" ;;
    g41) echo "$archive/turboderp/gemma-4-26B-A4B-it-exl3@7102602329b793263e5490c7a575d5364e6052cb" ;;
    g254) echo "$archive/turboderp/gemma-4-26B-A4B-it-exl3@5b468457d26d607826eade1abd086dc9119000f2" ;;
    *) exit 2 ;;
  esac
}
artifact() {
  case "$1" in
    m2) echo c69363808aaee0202d1483bf47f35440e1abd50bff0fa40ed28ddfb3ae5fcc9c ;;
    m3) echo 40f14dee2157cbb9c13715a5f804380d2197d9e715fe3b0338a4fdaba0adf82a ;;
    m4) echo b322f5150775538ddd9b4a356b294830195b5f4cdf41344f2450cfaf0b1a6e93 ;;
    g41) echo 02f3dbc73236115bd195f6e5e993c8f6f73cf2bbd98191b87ad65e00306f5feb ;;
    g254) echo ccb6dc6571fa4a7811bc964a0f3ebfc28355d17a0d6a09de3d62aba23e5de734 ;;
    *) exit 2 ;;
  esac
}
family() { case "$1" in m*) echo mistral ;; g*) echo gemma ;; esac; }
ids() { echo "$D/ids-$(family "$1")"; }
mode="${1:?mode}"; shift
mkdir -p "$D/out"
case "$mode" in
  ids)
    m=$1; o="$(ids "$m")"; mkdir -p "$o"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --shm-size 8g \
      -v "$o:/out" -v "$exp/m35-f8b-exl3-speed:/e:ro" -v "$corpus:/corpus.txt:ro" -v "$(ckpt "$m"):/ckpt:ro" "$exl3_image" \
      python3 -I -B /e/exl3_prefill.py --model /ckpt --corpus /corpus.txt --out /out --tokenize-only
    sha256sum "$o/ids.i32" ;;
  drop)
    m=$1; grep -E "MemFree|^Cached" /proc/meminfo | tr -s ' ' | paste -sd' '
    find -H "$store/$(artifact "$m")" -type f -print0 | python3 -I -c "
import os, sys
for p in sys.stdin.buffer.read().split(b'\\0'):
    if p:
        fd = os.open(p, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)"
    grep -E "MemFree|^Cached" /proc/meminfo | tr -s ' ' | paste -sd' ' ;;
  batch)
    arm=$1 m=$2 cells=$3 repeats=$4 name=$5
    "$0" drop "$m"
    LLMP_QG_STORE="$store" LLMP_QG_ALIAS="$m" F1_RUNTIME="$(rt "$arm")" F1_CHUNK=0 \
      "$exp/m35-qwen38-27b/job.sh" native "$D/out/$name" "$(artifact "$m")" 4 8192 -- \
      batch --cells "$cells" --prompt 1024 --repeats "$repeats" --warmup --gen 128 --ids "$(ids "$m")/ids.i32"
    rm -rf "$D/out/$name/data" ;;
  ab)
    m=$1 cells=$2 reps=$3 tag=$4
    for rep in $(seq "$reps"); do
      order="main new"; (( rep % 2 == 0 )) && order="new main"
      for arm in $order; do
        n="ab-$tag-$m-$arm-$rep"
        "$0" batch "$arm" "$m" "$cells" 1 "$n" || echo "$n: run failed"
        { grep -hE 'graphs' "$D/out/$n"/*.log 2>/dev/null || true; } | tail -2 > "$D/out/$n/graphs.txt"
        python3 -c "import json,sys;r=json.load(open(sys.argv[1]));print(sys.argv[2], json.dumps(r.get('results',r))[:400])" "$D/out/$n/bench.json" "$n" || true
      done
    done ;;
  abdepth)
    m=$1 depth=$2 reps=$3 tag=$4
    for rep in $(seq "$reps"); do
      order="main new"; (( rep % 2 == 0 )) && order="new main"
      for arm in $order; do
        n="abd-$tag-$m-$arm-$rep"
        "$0" drop "$m"
        LLMP_QG_STORE="$store" LLMP_QG_ALIAS="$m" F1_RUNTIME="$(rt "$arm")" F1_CHUNK=0 \
          "$exp/m35-qwen38-27b/job.sh" native "$D/out/$n" "$(artifact "$m")" 1 $((depth + 1024)) -- \
          speed --depths "$depth" --repeats 1 --warmup --gen 128 --ids "$(ids "$m")/ids.i32" || echo "$n: run failed"
        rm -rf "$D/out/$n/data"
        python3 -c "import json,sys;r=json.load(open(sys.argv[1]));print(sys.argv[2], json.dumps(r.get('result',r))[:300])" "$D/out/$n/bench.json" "$n" || true
      done
    done ;;
  exl3-speed)
    m=$1 depth=$2 conc=$3
    o="$D/out/exl3-$m"; mkdir -p "$o"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$o:/out" -v "$d2f2:/exp:ro" -v "$(ids "$m"):/ids:ro" -v "$(ckpt "$m"):/ckpt:ro" "$exl3_image" \
      python3 -I -B /exp/exl3_speed.py --model /ckpt --ids /ids/ids.i32 --out "/out/speed-$depth-c$conc${TAG:+-$TAG}.json" \
      --depth "$depth" --gen "${GEN:-128}" --repeats "${REPEATS:-3}" --concurrency "$conc"
    tail -c 1500 "$o/speed-$depth-c$conc${TAG:+-$TAG}.json"; echo ;;
  nsys-c)
    arm=$1 m=$2 depth=$3 conc=$4
    out="$D/out/nsys-$m-$arm-$depth-c$conc${TAG:+-$TAG}"; rm -rf "$out"; mkdir -p "$out"
    "$0" drop "$m"
    NSYS_REAL="$(rt "$arm")" NSYS_OUT="$out/trace" python3 "$exp/m35-qwen38-27b/native.py" serve \
      --runtime "$exp/m35-d2f1-recon-prefill/nsys_wrap.sh" --store "$store" --artifact "$(artifact "$m")" \
      --out "$out/run" --slots 4 --context 8192 --chunk 0 --alias "$m" -- \
      python3 "$d2f1e/nsys_client_c.py" --ids "$(ids "$m")/ids.i32" --depth "$depth" --gen 40 --conc "$conc" --out "$out/client.json"
    rm -rf "$out/run"
    python3 "$d2f1e/census.py" "$out/trace.nsys-rep" --last 24 --top 60 | tee "$out/census.txt"
    rm -f "$out/trace.nsys-rep" ;;
  exl3-ops)
    m=$1 depth=$2 conc=$3
    o="$D/out/exl3-ops-$m"; mkdir -p "$o"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$o:/out" -v "$d2f1e:/e:ro" -v "$(ids "$m"):/ids:ro" -v "$(ckpt "$m"):/ckpt:ro" "$exl3_image" \
      python3 -I -B /e/exl3_ops.py --model /ckpt --ids /ids/ids.i32 --out "/out/ops-$depth-c$conc.json" \
      --depth "$depth" --gen 40 --steps 24 --concurrency "$conc" --profile > "$o/ops-$depth-c$conc.log" 2>&1
    rm -f "$o/ops-$depth-c$conc.trace.json"
    grep -v -E "^\[|^W1" "$o/ops-$depth-c$conc.log" | tail -n 90 | cut -c1-260 ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
