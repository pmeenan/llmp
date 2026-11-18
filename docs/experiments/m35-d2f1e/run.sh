#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# D2f-1e's measurements on a Spark (prereg.json; D2f-1d's run.sh plus batched nsys censuses), one mode per job step. Slice data lives in
# $D (outside Git). ARM is `new` (this tree's spark-native build) or `main` (the refbuild of
# main, $MAIN); MODEL is `muse` (Muse Glimmer 30B EXL3 4.0 bpw mul1, dense), `g31` (Gemma 4 31B
# EXL3 3.0 bpw mcg, dense), `g41` (Gemma 4 26B-A4B EXL3 4.10 bpw mcg, MoE) or `q05` (Qwen2.5
# 0.5B Instruct EXL3 4.0 bpw mcg, the pinned-profile fixture). The helpers are
# D2f-2's (../m35-d2f2-moe-experts) and F1's (../m35-qwen38-27b).
#
#   run.sh import MODEL                       llmp import of the archive into $D/MODEL/store
# g4e is Gemma 4 E4B Q8_0 GGUF's shared-store artifact (v1 name gemma4-e4b-q8_0; the other
# owner-root sliding-window model of the prereg's "others" check).
# mnv is Muse Glimmer 30B NVFP4's published artifact (2eae57bb, main's importer) in the shared store,
# mnvn this tree's import of it beside it (the norm-widening check, then deleted).
#   run.sh import-shared MODEL                this tree's import into the shared store (AGENTS.md rule 14);
#                                             MODELn then names it (store and IDs linked, its artifact.id)
#   run.sh ids MODEL                          the runtime tokenizer's IDs of the corpus
#   run.sh plans ARM MODEL                    one 6K-token turn with --debug-plans (census)
#   run.sh speed ARM MODEL DEPTHS REPEATS NAME        bench.py speed (C1 prefill + decode)
#   run.sh batch ARM MODEL CELLS REPEATS NAME         bench.py batch (C1/C2/C4 decode)
#   run.sh chunked ARM MODEL CHUNK DEPTHS REPEATS NAME  bench.py speed at a fixed prefill chunk
#   run.sh exl3-speed MODEL DEPTH CONC                ExLlamaV3 v1.6.6's generator, CONC jobs
#   run.sh nsys ARM MODEL DEPTH                       native under nsys, 1 request, 32 tokens
#   run.sh nsys-exl3 MODEL DEPTH                      ExLlamaV3 under nsys, 32 tokens
#   run.sh nsys-c ARM MODEL DEPTH CONC                native under nsys, CONC concurrent requests, census
#   run.sh nsys-exl3-c MODEL DEPTH CONC [eager]      ExLlamaV3 under nsys, CONC jobs, census; eager = EXL3_GRAPHS=0
#                                                     (its graph sites launch the same kernels uncaptured: on the
#                                                     GB10 nsys drops every graph-node kernel record)
#   run.sh exl3-ops MODEL DEPTH CONC [profile]       ExLlamaV3 per-module CUDA-event census (exl3_ops.py), CONC jobs
#   run.sh drop MODEL                                 POSIX_FADV_DONTNEED on its store and checkpoint (RE-057)
#   run.sh screen [ROWS]                              llmp_exl3_decode_screen on the three models' shapes
# Quality (prereg.json "quality"; dumps in $D/MODEL/q):
#   run.sh q-prompts MODEL                    prompts-short.json: the first 1,024 runtime-tokenizer IDs
#   run.sh q-ref MODEL                        ExLlamaV3's teacher-forced scores (logits_exl3.py)
#   run.sh q-native ARM MODEL CHUNK           llmp-runtime at CHUNK-row steps, compared with q-ref
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
exp="$here/.."
d2f2="$exp/m35-d2f2-moe-experts"
D="$HOME/.local/share/llmp/d2f1e"
NEW="$repo/build/spark-native"
MAIN="${D2F1E_MAIN:-}"
archive=/mnt/llm/checkpoints/hf
ref="$repo/tools/reference"
exl3_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['exl3']['image_id'])" "$ref/images/images.json")
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
rt() { case "$1" in new) echo "$NEW/src/runtime/llmp-runtime" ;; main) echo "${MAIN:?D2F1E_MAIN}/src/runtime/llmp-runtime" ;; *) exit 2 ;; esac; }
ckpt() {
  case "$1" in
    muse) echo "$archive/turboderp/Muse-Glimmer-30B-exl3@cbe266d6c3be4476bf7f47ae7cf8402d990a2bdc" ;;
    g31n) ckpt g31 ;;
    g4e) echo "$archive/unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3" ;;
    mnv | mnvn) echo "$archive/nvidia/Muse-Glimmer-30B-NVFP4@47818374517751c48c55cde2621594926b1888b6" ;;
    g31) echo "$archive/turboderp/gemma-4-31b-it-exl3@d27c062bce9ded8a4468524d987826a048c98a91" ;;
    g41) echo "$archive/turboderp/gemma-4-26B-A4B-it-exl3@7102602329b793263e5490c7a575d5364e6052cb" ;;
    q05) echo "$archive/blockblockblock/Qwen2.5-0.5B-Instruct-exl3-4.0bpw@7009334dc77ad71f6a98d942d6df3ec64017f565" ;;
    *) exit 2 ;;
  esac
}
# POLICY (optional): the target's whole planner policy for this run, through the runtime's paid
# diagnostic tuple (LLMP_DIAGNOSTIC_TARGET_POLICY; F1_RUNTIME_ENV reaches every native.py run).
if [ -n "${POLICY:-}" ]; then
  export F1_RUNTIME_ENV="LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES=auto,LLMP_DIAGNOSTIC_NODE_CAP_BYTES=119185342464,LLMP_DIAGNOSTIC_TARGET_POLICY=$(printf "$POLICY")"$'\n'
fi
model_env() {
  export LLMP_QG_DATA="$D/$1" LLMP_QG_ALIAS="$1" LLMP_QG_ARTIFACT="$(cat "$D/$1/artifact.id")"
  export LLMP_QG_IDS="$D/$1/ids/ids.i32"
}
mode="${1:?mode}"; shift
case "$mode" in
  sha) sha256sum "$here/prereg.json" "$(rt new)" "$(rt main)" 2> /dev/null || true ;;
  import)
    m=$1; mkdir -p "$D/$m"
    "$NEW/src/cli/llmp" import "$(ckpt "$m")" --store "$D/$m/store" 2>&1 | tee "$D/$m/import.log"
    grep -oE '[0-9a-f]{64}' "$D/$m/import.log" | tail -1 | tee "$D/$m/artifact.id" ;;
  import-shared)
    m=$1; n="$D/${m}n"; shared="$HOME/.local/share/llmp/artifacts"; mkdir -p "$n"
    "$NEW/src/cli/llmp" import "$(ckpt "$m")" --store "$shared" 2>&1 | tee "$n/import.log"
    grep -oE '[0-9a-f]{64}' "$n/import.log" | tail -1 | tee "$n/artifact.id"
    mkdir -p "$D/$m/q"; ln -sfn "$shared" "$n/store"; ln -sfn "$D/$m/ids" "$n/ids"; ln -sfn "$D/$m/q" "$n/q" ;;
  ids)
    m=$1; model_env "$m"
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$(rt new)" --store "$D/$m/store" \
      --artifact "$LLMP_QG_ARTIFACT" --out "$D/$m/ids-run" --slots 1 --context 32768 --chunk 0 --alias "$m" -- \
      python3 "$exp/m35-d2f1-recon-prefill/tokenize_ids.py" --corpus "$corpus" --chars 100000 --out "$D/$m/ids/ids.i32"
    sha256sum "$D/$m/ids/ids.i32"; wc -c "$D/$m/ids/ids.i32" ;;
  plans)
    arm=$1 m=$2; model_env "$m"
    out="$D/out/plans-$m-$arm"; rm -rf "$out"; mkdir -p "$out"
    cat > "$out/node.toml" << TOML
schema_version = 2
[storage]
data_dir = "$out/data"
installed = "$D/$m/store"
[models.$m]
artifact = "$LLMP_QG_ARTIFACT"
context = 16384
max_slots = 1
TOML
    head -c 24000 "$corpus" > "$out/prompt.txt"
    "$(rt "$arm")" --config "$out/node.toml" --anchor "$out/enrollment" \
      chat --debug-plans --plain --max-tokens 8 --turn "$m" "$(cat "$out/prompt.txt")" \
      > "$out/chat.out" 2> "$out/chat.log" || rc=$?
    rm -rf "$out/data"; tail -c 600 "$out/chat.out"; echo; tail -n 2 "$out/chat.log"
    { grep -o -E "(exl3|llmp|ggml|fused)\.[a-z0-9_.]+" "$out/chat.log" || true; } | sort | uniq -c | sort -rn | head -50
    exit "${rc:-0}" ;;
  speed)
    arm=$1 m=$2 depths=$3 repeats=$4 name=$5; model_env "$m"
    F1_RUNTIME="$(rt "$arm")" F1_CHUNK=0 exec "$exp/m35-qwen38-27b/job.sh" native "$D/out/$name" "$LLMP_QG_ARTIFACT" 1 12288 -- \
      speed --depths "$depths" --repeats "$repeats" --warmup --gen 64 --ids "$LLMP_QG_IDS" ;;
  chunked)
    arm=$1 m=$2 chunk=$3 depths=$4 repeats=$5 name=$6; model_env "$m"
    F1_RUNTIME="$(rt "$arm")" F1_CHUNK="$chunk" exec "$exp/m35-qwen38-27b/job.sh" native "$D/out/$name" "$LLMP_QG_ARTIFACT" 1 12288 -- \
      speed --depths "$depths" --repeats "$repeats" --warmup --gen 16 --ids "$LLMP_QG_IDS" ;;
  batch)
    arm=$1 m=$2 cells=$3 repeats=$4 name=$5; model_env "$m"
    F1_RUNTIME="$(rt "$arm")" F1_CHUNK=0 exec "$exp/m35-qwen38-27b/job.sh" native "$D/out/$name" "$LLMP_QG_ARTIFACT" 4 8192 -- \
      batch --cells "$cells" --prompt 1024 --repeats "$repeats" --warmup --gen 128 --ids "$LLMP_QG_IDS" ;;
  exl3-speed)
    m=$1 depth=$2 conc=$3; model_env "$m"
    o="$D/out/exl3-$m"; mkdir -p "$o"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$o:/out" -v "$d2f2:/exp:ro" -v "$D/$m/ids:/ids:ro" -v "$(ckpt "$m"):/ckpt:ro" "$exl3_image" \
      python3 -I -B /exp/exl3_speed.py --model /ckpt --ids /ids/ids.i32 --out "/out/speed-$depth-c$conc.json" \
      --depth "$depth" --gen "${GEN:-128}" --repeats 3 --concurrency "$conc"
    cat "$o/speed-$depth-c$conc.json" | tail -c 1500; echo ;;
  nsys)
    arm=$1 m=$2 depth=$3; model_env "$m"
    out="$D/out/nsys-$m-$arm-$depth"; rm -rf "$out"; mkdir -p "$out"
    NSYS_REAL="$(rt "$arm")" NSYS_OUT="$out/trace" python3 "$exp/m35-qwen38-27b/native.py" serve \
      --runtime "$exp/m35-d2f1-recon-prefill/nsys_wrap.sh" --store "$D/$m/store" --artifact "$LLMP_QG_ARTIFACT" \
      --out "$out/run" --slots 1 --context 12288 --chunk 0 --alias "$m" -- \
      python3 "$d2f2/nsys_client.py" --ids "$LLMP_QG_IDS" --depth "$depth" --gen 33 --out "$out/client.json"
    python3 "$d2f2/decode_census.py" "$out/trace.nsys-rep" --steps 32 --top 40 ;;
  nsys-exl3)
    m=$1 depth=$2; model_env "$m"
    out="$D/out/nsys-$m-exl3-$depth"; rm -rf "$out"; mkdir -p "$out"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$out:/out" -v "$d2f2:/exp:ro" -v "$D/$m/ids:/ids:ro" -v "$(ckpt "$m"):/ckpt:ro" \
      "$exl3_image" nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=true \
      -o /out/trace python3 -I -B /exp/exl3_speed.py --model /ckpt --ids /ids/ids.i32 \
      --out /out/exl3-speed.json --depth "$depth" --gen 33 --repeats 0 --concurrency 1
    # The image's Nsight Systems (2026.3) is newer than the host's: export inside it.
    sudo -n docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp --tmpfs /tmp \
      -v "$out:/out" "$exl3_image" nsys export --force-overwrite true --type sqlite --output /out/trace.sqlite /out/trace.nsys-rep > /dev/null
    python3 "$d2f2/decode_census.py" "$out/trace.nsys-rep" --steps 32 --top 40 ;;
  nsys-c)
    arm=$1 m=$2 depth=$3 conc=$4; model_env "$m"
    out="$D/out/nsys-$m-$arm-$depth-c$conc${TAG:+-$TAG}"; rm -rf "$out"; mkdir -p "$out"
    NSYS_REAL="$(rt "$arm")" NSYS_OUT="$out/trace" python3 "$exp/m35-qwen38-27b/native.py" serve \
      --runtime "$exp/m35-d2f1-recon-prefill/nsys_wrap.sh" --store "$D/$m/store" --artifact "$LLMP_QG_ARTIFACT" \
      --out "$out/run" --slots 4 --context 8192 --chunk 0 --alias "$m" -- \
      python3 "$here/nsys_client_c.py" --ids "$LLMP_QG_IDS" --depth "$depth" --gen 40 --conc "$conc" --out "$out/client.json"
    rm -rf "$out/run"
    python3 "$here/census.py" "$out/trace.nsys-rep" --last 24 --top 60 | tee "$out/census.txt"
    rm -f "$out/trace.nsys-rep" ;;
  nsys-exl3-c)
    m=$1 depth=$2 conc=$3 eager=${4:-}; model_env "$m"
    out="$D/out/nsys-$m-exl3-$depth-c$conc${eager:+-eager}"; rm -rf "$out"; mkdir -p "$out"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 ${eager:+-e EXL3_GRAPHS=0} --network none --gpus all --shm-size 8g \
      -v "$out:/out" -v "$d2f2:/exp:ro" -v "$here:/e:ro" -v "$D/$m/ids:/ids:ro" -v "$(ckpt "$m"):/ckpt:ro" \
      "$exl3_image" nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=true \
      --flush-on-cudaprofilerstop=true --cuda-flush-interval=100 --cuda-event-trace=false -o /out/trace python3 -I -B /e/exl3_nsys.py /exp/exl3_speed.py --model /ckpt --ids /ids/ids.i32 \
      --out /out/exl3-speed.json --depth "$depth" --gen 40 --repeats 1 --concurrency "$conc"
    sudo -n docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp --tmpfs /tmp \
      -v "$out:/out" "$exl3_image" nsys export --force-overwrite true --type sqlite --output /out/trace.sqlite /out/trace.nsys-rep > /dev/null
    python3 "$here/census.py" "$out/trace.nsys-rep" --last 24 --top 60 | tee "$out/census.txt"
    rm -f "$out/trace.nsys-rep" ;;
  exl3-ops)
    m=$1 depth=$2 conc=$3 profile=${4:-}; model_env "$m"
    o="$D/out/exl3-ops-$m"; mkdir -p "$o"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$o:/out" -v "$here:/e:ro" -v "$D/$m/ids:/ids:ro" -v "$(ckpt "$m"):/ckpt:ro" "$exl3_image" \
      python3 -I -B /e/exl3_ops.py --model /ckpt --ids /ids/ids.i32 --out "/out/ops-$depth-c$conc.json" \
      --depth "$depth" --gen 40 --steps 24 --concurrency "$conc" ${profile:+--profile} 2>&1 | tee "$o/ops-$depth-c$conc.log" ;;
  drop)
    m=$1; grep -E "MemFree|^Cached" /proc/meminfo | tr -s ' ' | paste -sd' '
    find -H "$D/$m/store/$(cat "$D/$m/artifact.id")" "$(ckpt "$m")/" -type f -print0 | python3 -I -c "
import os, sys
for p in sys.stdin.buffer.read().split(b'\\0'):
    if p:
        fd = os.open(p, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)"
    grep -E "MemFree|^Cached" /proc/meminfo | tr -s ' ' | paste -sd' ' ;;
  screen)
    "$NEW/benchmarks/llmp_exl3_decode_screen" --rows "${1:-1,2,4}" \
      mul1:4:6656:4096:f32 mul1:4:6656:256:f32 mul1:4:4096:6656:f32 mul1:4:6656:19968:f32 \
      mul1:4:19968:6656:f32 mul1:6:6656:202112:f32 mcg:3:5376:8192:f32 mcg:3:5376:4096:f32 \
      mcg:3:8192:5376:f32 mcg:3:5376:21504:f32 mcg:3:21504:5376:f32 mcg:3:5376:16384:f32 \
      mcg:3:16384:5376:f32 mcg:6:5376:262144:f32 mcg:4:2816:4096:f32 mcg:4:2816:2048:f32 \
      mcg:4:4096:2816:f32 mcg:6:2816:262144:f32 ;;
  q-prompts)
    m=$1; model_env "$m"; q="$D/$m/q"; mkdir -p "$q"
    python3 -I -B -c "import json,struct,sys,pathlib;r=pathlib.Path(sys.argv[1]).read_bytes();i=list(struct.unpack(f'<{len(r)//4}i',r));pathlib.Path(sys.argv[2]).write_text(json.dumps({'short':i[:1024]}))" "$LLMP_QG_IDS" "$q/ids-short.json"
    python3 -I -B "$ref/logits.py" prompts --ids-json "$q/ids-short.json" --out "$q/prompts-short.json" \
      --source "m3-reference-corpus.txt (55381941...), the runtime's tokenizer of the EXL3 checkpoint, no BOS, first 1,024 IDs"
    sha256sum "$q/prompts-short.json" ;;
  q-ref)
    m=$1; q="$D/$m/q"; c="$(ckpt "$m")"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$q:/out" -v "$ref:/llmp:ro" -v "$c:/ckpt:ro" "$exl3_image" \
      python3 -I -B /llmp/logits_exl3.py --model /ckpt --prompts /out/prompts-short.json \
      --checkpoint "$(basename "$(dirname "$c")")/$(basename "$c")" \
      --image "llmp-exl3-reference:20261103@$exl3_image" --out /out/reference-short-exl3.jsonl
    sha256sum "$q/reference-short-exl3.jsonl" ;;
  q-native)
    arm=$1 m=$2 chunk=$3; model_env "$m"; q="$D/$m/q"; tag="$arm-c$chunk"; c="$(ckpt "$m")"
    sha256sum "$here/prereg.json"
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$(rt "$arm")" --store "$D/$m/store" \
      --artifact "$LLMP_QG_ARTIFACT" --out "$q/native-short-$tag-run" --slots 1 --context 4096 \
      --chunk "$chunk" --alias "$m" -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$q/prompts-short.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$(rt "$arm")" | cut -c1-64)" \
      --checkpoint "$(basename "$(dirname "$c")")/$(basename "$c")" --out "$q/native-short-$tag.jsonl"
    rm -rf "$q/native-short-$tag-run"
    python3 -I -B "$ref/logits.py" compare --candidate "$q/native-short-$tag.jsonl" \
      --reference "$q/reference-short-exl3.jsonl" --bounds "$exp/m35-muse-glimmer-30b/bounds-short.json" \
      --report "$q/compare-short-$tag.json" || true
    python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],'pass' if d['pass'] else 'FAIL','targets',r['targets'],'ppl%',round(r['ppl_delta_pct'],4),'mean|dNLL|',round(r['mean_abs_nll_diff'],5),'hard',r['hard_mismatches'],'near',r['near_tie_mismatches'])" "$q/compare-short-$tag.json" "$m $tag" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
