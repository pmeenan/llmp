#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# D2f-2d's measurements on spark (the default prompt chunk), one mode per job step. Slice data
# lives in $D (outside Git). ARM is `new` (this tree's spark-native build) or `main` (the refbuild
# of main 22bc161d). MODEL is g41 / g254 (Gemma 4 26B-A4B EXL3 4.10 / 2.54 bpw, imported here)
# or a published v1 name (gemma26, gemma31, gemma3, gemma2, qwen38-gguf, llama32-1b-q8_0, ...),
# served from the published v1 store.
#
#   run.sh ids MODEL                         the runtime tokenizer's IDs of the corpus -> $D/ids/MODEL.i32
#   run.sh settings ARM                      llmp-runtime settings --json over every model, defaults
#                                            and context 32,768 -> $D/out/settings-ARM-{default,32k,g41}.json
#   run.sh dropcache MODEL                   MemFree/Cached, then POSIX_FADV_DONTNEED over its store (RE-057)
#   run.sh speed ARM MODEL CONTEXT DEPTHS REPEATS NAME   bench.py speed: C1 prefill + decode
#                                            (CHUNK=N prefill rows, 0 or unset: the model's default)
#   run.sh batch ARM MODEL CONTEXT CELLS PROMPT REPEATS NAME   bench.py batch: concurrent prompts
#                                            (C-way time to the last first token, decode; default chunk)
#
# Quality (prereg.json "quality"): D2f-2's turn-format truth-spread check, its committed bounds
# (../m35-d2f2-moe-experts/bounds-MODEL-truthspread-turn-text.json) unchanged, D2f-2b's recipe
# (../m35-d2f2b-moe-prefill/run.sh q-*); dumps in $D/q:
#   run.sh q-prompts | q-docs | q-turn-prompts       the turn-format prompts (q-docs reads $D/ids/g254-100k.i32)
#   run.sh q-hf                                      transformers BF16 sdpa truth (Q_PHASE=-turn)
#   run.sh q-native ARM MODEL CONTEXT CHUNK TAG      llmp-runtime (CHUNK 0: the default) -> native-MODEL-TAG-turn.jsonl
#   run.sh q-text                                    every *-turn.jsonl cut to its text rows
#   run.sh q-tcompare MODEL TAG                      native-MODEL-TAG-turn-text against the truth
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
exp="$here/.."
D="$HOME/.local/share/llmp/d2f2d"
NEW="$repo/build/spark-native"
BASE="$(cd "$repo" && python3 tools/refbuild path 22bc161d | tail -n 1 || true)"  # the `main` arm
V1="${LLMP_TEST_V1_STORE:-$HOME/.local/share/llmp/artifacts}"
archive=/mnt/llm/checkpoints/hf
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
d2="$exp/m35-d2f2-moe-experts"
ref="$repo/tools/reference"
rt() { case "$1" in new) echo "$NEW/src/runtime/llmp-runtime" ;; main) echo "$BASE/src/runtime/llmp-runtime" ;; *) exit 2 ;; esac; }
# The staged copy (rule 14) where there is one, else the archive.
ckpt() {
  local a; a=$(ckpt_archive "$1"); local rev=${a##*/}
  local staged="$HOME/.local/share/llmp/models/turboderp/${rev%@*}@$(cut -c1-8 <<< "${rev#*@}")"
  if [[ -f "$staged/llmp-archive.json" ]]; then echo "$staged"; else echo "$a"; fi
}
exl3_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['exl3']['image_id'])" "$ref/images/images.json")
ckpt_archive() {
  case "$1" in
    g254) echo "$archive/turboderp/gemma-4-26B-A4B-it-exl3@5b468457d26d607826eade1abd086dc9119000f2" ;;
    g41) echo "$archive/turboderp/gemma-4-26B-A4B-it-exl3@7102602329b793263e5490c7a575d5364e6052cb" ;;
    *) exit 2 ;;
  esac
}
v1id() { python3 -I -c "import json,sys;d=json.load(open(sys.argv[1]));n={v:k for k,v in d['names'].items()};print(d['artifacts'][n[sys.argv[2]]])" "$repo/tests/unit/data/v1_frozen/v1-ids.json" "$1"; }
# g41/g254 are the shared store's artifacts (D2f-2c's ids; one copy per model, no private store).
store() { echo "$V1"; }
artifact() { case "$1" in g41) echo 02f3dbc73236115bd195f6e5e993c8f6f73cf2bbd98191b87ad65e00306f5feb ;; g254) echo ccb6dc6571fa4a7811bc964a0f3ebfc28355d17a0d6a09de3d62aba23e5de734 ;; *) v1id "$1" ;; esac; }
# Gemma 4 (EXL3 and GGUF) shares one tokenizer: g41's IDs.
idsof() { case "$1" in g41|g254|gemma26|gemma31) echo "$D/ids/g41-160k.i32" ;; *) echo "$D/ids/$1.i32" ;; esac; }
model_env() {
  mkdir -p "$D/data/$1"; ln -sfn "$(store "$1")" "$D/data/$1/store"
  export LLMP_QG_DATA="$D/data/$1" LLMP_QG_ALIAS="$1" LLMP_QG_ARTIFACT="$(artifact "$1")"
  export LLMP_QG_IDS="$(idsof "$1")"
}
# The quality prompt set: the turn-format short prompts (default) or QSET=long (one long document).
qprompts=prompts-short-turn.json qsfx=-turn
[[ "${QSET:-}" == long ]] && { qprompts=prompts-long.json qsfx=-long; }
mode="${1:?mode}"; shift
case "$mode" in
  sha) sha256sum "$here/prereg.json" "$(rt new)" "$(rt main)" 2> /dev/null || true ;;
  ids)
    # CHARS=100000 NAME=g254-100k: D2f-2's IDs (q-docs reads them); default 80,000 characters.
    # CTX: the serving context (gemma2 stops at 8,192). PIECES (gemma2: 3): the corpus's first
    # PIECES x CHARS characters tokenized as PIECES consecutive requests of CHARS characters each,
    # their IDs concatenated, where one request would not fit the context.
    m=$1 n="${NAME:-$1}"; model_env "$m"; mkdir -p "$D/ids"; rm -rf "$D/out/ids-run-$n"
    pieces="${PIECES:-1}"; [[ "$m" == gemma2 ]] && pieces="${PIECES:-3}"
    chars="${CHARS:-80000}" parts="$D/out/ids-parts-$n"; rm -rf "$parts"; mkdir -p "$parts"
    python3 -I -c "
import sys
text = open(sys.argv[1], encoding='utf-8').read()
chars, pieces = int(sys.argv[2]), int(sys.argv[3])
for i in range(pieces):
    open(f'{sys.argv[4]}/p{i}.txt', 'w', encoding='utf-8').write(text[i * chars:(i + 1) * chars])
" "$corpus" "$chars" "$pieces" "$parts"
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$(rt main)" --store "$(store "$m")" \
      --artifact "$LLMP_QG_ARTIFACT" --out "$D/out/ids-run-$n" --slots 1 --context "${CTX:-32768}" --chunk 0 --alias "$m" -- \
      bash -c 'for ((i = 0; i < $2; i++)); do python3 "$0" --corpus "$1/p$i.txt" --chars 99999999 --out "$1/p$i.i32" || exit 1; done' \
      "$exp/m35-d2f1-recon-prefill/tokenize_ids.py" "$parts" "$pieces"
    for ((i = 0; i < pieces; i++)); do cat "$parts/p$i.i32"; done > "$D/ids/$n.i32"
    rm -rf "$D/out/ids-run-$n/data" "$parts"; sha256sum "$D/ids/$n.i32"; wc -c "$D/ids/$n.i32" ;;
  settings)
    # One artifact serves one model: the defaults and context 32,768 are two configurations.
    arm=$1 out="$D/out/settings-$arm"; rm -rf "$out"; mkdir -p "$out"
    for variant in default 32k; do
      {
        printf 'schema_version = 2\n[storage]\ndata_dir = "%s"\ninstalled = "%s"\n' "$out/data" "$V1"
        for n in gemma2 gemma3 gemma26 gemma31 qwen38-gguf qwen38-27b-q4_k_m llama32-1b-q8_0 \
          llama32-1b-q4_k_m qwen2-fp16 qwen2-exl3-4.0 muse-glimmer-30b-q4_k_m ornith-1.5-35b-a3b-q4_k_m \
          glm-4.7-flash-q8_0; do
          # Gemma 2 and Qwen2 FP16 stop at 8,192 (their defaults): not in the 32,768 variant.
          [[ "$variant" == 32k && ( "$n" == gemma2 || "$n" == qwen2-fp16 ) ]] && continue
          printf '[models."%s"]\nartifact = "%s"\n' "$n" "$(v1id "$n")"
          [[ "$variant" == default ]] || printf 'context = 32768\n'
        done
      } > "$out/node-$variant.toml"
      "$(rt "$arm")" --config "$out/node-$variant.toml" settings --json > "$D/out/settings-$arm-$variant.json" \
        2> "$out/err.log" || { tail -n 5 "$out/err.log"; exit 1; }
      rm -rf "$out/data"; sha256sum "$D/out/settings-$arm-$variant.json"
    done
    # g41 (its own store) at its defaults.
    printf 'schema_version = 2\n[storage]\ndata_dir = "%s"\ninstalled = "%s"\n[models.g41]\nartifact = "%s"\n' \
      "$out/data" "$V1" "$(artifact g41)" > "$out/g41.toml"
    "$(rt "$arm")" --config "$out/g41.toml" settings --json > "$D/out/settings-$arm-g41.json" 2>> "$out/err.log"
    rm -rf "$out/data" ;;
  dropcache)
    # RE-057: drop the store's page cache before a timed server start; MemFree/Cached first.
    m=$1; grep -E "^(MemFree|Cached):" /proc/meminfo | tr -s ' ' | tr '\n' ' '; echo
    dir="$V1/$(artifact "$m")"
    python3 -I -c "
import os,sys
for root,_,files in os.walk(sys.argv[1]):
    for f in files:
        fd=os.open(os.path.join(root,f),os.O_RDONLY)
        try: os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
        finally: os.close(fd)
" "$dir"
    grep -E "^(MemFree|Cached):" /proc/meminfo | tr -s ' ' | tr '\n' ' '; echo ;;
  speed)
    arm=$1 m=$2 context=$3 depths=$4 repeats=$5 name=$6; model_env "$m"
    "$here/run.sh" dropcache "$m"
    F1_RUNTIME="$(rt "$arm")" F1_CHUNK="${CHUNK:-0}" "$exp/m35-qwen38-27b/job.sh" native "$D/out/$name" \
      "$LLMP_QG_ARTIFACT" 1 "$context" -- speed --depths "$depths" --repeats "$repeats" --warmup --gen 64 \
      --ids "$LLMP_QG_IDS"
    rm -rf "$D/out/$name/data" ;;
  batch)
    arm=$1 m=$2 context=$3 cells=$4 prompt=$5 repeats=$6 name=$7; model_env "$m"
    "$here/run.sh" dropcache "$m"
    F1_RUNTIME="$(rt "$arm")" F1_CHUNK="${CHUNK:-0}" "$exp/m35-qwen38-27b/job.sh" native "$D/out/$name" \
      "$LLMP_QG_ARTIFACT" 4 "$context" -- batch --cells "$cells" --prompt "$prompt" --repeats "$repeats" \
      --warmup --gen "${GEN:-64}" --ids "$LLMP_QG_IDS"
    rm -rf "$D/out/$name/data" ;;
  exl3-speed)
    # ExLlamaV3 v1.6.6's generator at DEPTH tokens (D2f-2's exl3_speed.py, 3 repeats, 64 generated).
    m=$1 depth=$2; o="$D/out/exl3-$m"; mkdir -p "$o"; mkdir -p "$D/ids-exl3/$m"; ln -sf "$(idsof "$m")" "$D/ids-exl3/$m/ids.i32"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$o:/out" -v "$d2:/exp:ro" -v "$D/ids-exl3/$m:/ids:ro" -v "$(dirname "$(readlink -f "$(idsof "$m")")"):/idsreal:ro" \
      -v "$(ckpt "$m"):/ckpt:ro" "$exl3_image" \
      python3 -I -B /exp/exl3_speed.py --model /ckpt --ids "/idsreal/$(basename "$(readlink -f "$(idsof "$m")")")" \
      --out "/out/speed-$depth.json" --depth "$depth" --gen 64 --repeats 3 --concurrency 1 ;;
  nsys-prefill)
    # The prefill's census: one --gen 1 request, the last kernel burst is its prefill.
    arm=$1 m=$2 depth=$3; model_env "$m"
    out="$D/out/nsys-prefill-$m-$arm-$depth"; rm -rf "$out"; mkdir -p "$out"
    "$here/run.sh" dropcache "$m"
    NSYS_REAL="$(rt "$arm")" NSYS_OUT="$out/trace" python3 "$exp/m35-qwen38-27b/native.py" serve \
      --runtime "$exp/m35-d2f1-recon-prefill/nsys_wrap.sh" --store "$(store "$m")" --artifact "$LLMP_QG_ARTIFACT" \
      --out "$out/run" --slots 1 --context 40960 --chunk "${CHUNK:-0}" --alias "$m" -- \
      python3 "$d2/nsys_client.py" --ids "$LLMP_QG_IDS" --depth "$depth" --gen 1 --out "$out/client.json"
    python3 "$exp/m35-d2f2b-moe-prefill/prefill_census.py" "$out/trace.nsys-rep" --top "${TOP:-25}" | tee "$out/census.txt"
    rm -rf "$out/run" "$out/trace.nsys-rep" "$out/trace.sqlite" ;;
  exl3-prefill-ops)
    # ExLlamaV3's prefill per module (CUDA events) and a torch.profiler kernel table: exl3_prefill_ops.py.
    m=$1 depth=$2; o="$D/out/exl3-prefill-$m"; mkdir -p "$o"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$o:/out" -v "$here:/e:ro" -v "$(dirname "$(readlink -f "$(idsof "$m")")"):/idsreal:ro" \
      -v "$(ckpt "$m"):/ckpt:ro" "$exl3_image" \
      python3 -I -B /e/exl3_prefill_ops.py --model /ckpt --ids "/idsreal/$(basename "$(readlink -f "$(idsof "$m")")")" \
      --out "/out/ops-$depth.json" --depth "$depth" --chunk "${CHUNK:-2048}" > "$o/ops-$depth.log" 2>&1
    rm -f "$o"/*.trace.json; grep -v -E "^\[|^W1" "$o/ops-$depth.log" | tail -n 80 | cut -c1-240 ;;
  q-long-prompts)
    # One long document, the scoring that exercises chunks of thousands of rows: <bos> (2) then
    # 4,607 runtime-tokenized corpus IDs at offset 3,000 (4,608 IDs: a 4,096-row chunk and a 512 rest).
    python3 -I -c "
import array,json,sys
ids=array.array('i'); ids.frombytes(open(sys.argv[1],'rb').read())
d=[{'id':'corpus-3000-long','ids':[2]+list(ids[3000:3000+4607])}]
assert len(d[0]['ids'])==4608, len(ids)
json.dump({'format':'llmp-logit-prompts/1','source':'m3-reference-corpus.txt, llmp-runtime Gemma 4 tokenizer (g41-160k ids), <bos> then 4,607 IDs at offset 3,000','documents':d},open(sys.argv[2],'w'))
" "$D/ids/g41-160k.i32" "$D/q/prompts-long.json"
    sha256sum "$D/q/prompts-long.json" ;;
  q-exl3)
    # ExLlamaV3 v1.6.6 on the EXL3 files at CHUNK-token cached forwards (0: one uncached forward).
    m=$1 chunk=$2
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$D/q:/out" -v "$ref:/llmp:ro" -v "$(ckpt "$m"):/ckpt:ro" "$exl3_image" \
      python3 -I -B /llmp/logits_exl3.py --model /ckpt --prompts "/out/$qprompts" \
      --checkpoint "$(basename "$(dirname "$(ckpt "$m")")")/$(basename "$(ckpt "$m")")" \
      --image "llmp-exl3-reference:20261103@$exl3_image" --chunk "$chunk" --out "/out/exl3-$m-c$chunk$qsfx.jsonl"
    sha256sum "$D/q/exl3-$m-c$chunk$qsfx.jsonl" ;;
  q-lbounds)
    # The long cell's bounds, D3b's rule on ExLlamaV3's own geometries against the truth
    # (prereg-addendum3.json): written once, before any native run.
    m=$1; shift
    python3 -I -B "$here/long_bounds.py" --ref "$ref" --truth "$D/q/truth-sdpa-long.jsonl" \
      --out "$here/bounds-$m-long.json" "$@" ;;
  q-lcompare)
    m=$1 tag=$2
    python3 -I -B "$ref/logits.py" compare --candidate "$D/q/native-$m-$tag-long.jsonl" \
      --reference "$D/q/truth-sdpa-long.jsonl" --bounds "$here/bounds-$m-long.json" \
      --report "$D/q/lcompare-$m-$tag-long-truth.json" ;;
  q-prompts)
    mkdir -p "$D/q"; cp "$HOME/.local/share/llmp/m35-f16/prompts/prompts-short.json" "$D/q/"
    sha256sum "$D/q/prompts-short.json" ;;
  q-docs)
    python3 -I -c "
import array,json,sys
ids=array.array('i'); ids.frombytes(open(sys.argv[1],'rb').read())
docs=[{'id':f'corpus-{o}','ids':[2]+list(ids[o:o+1023])} for o in (2048,6144,10240,14336)]
assert all(len(d['ids'])==1024 for d in docs), len(ids)
json.dump({'format':'llmp-logit-prompts/1','source':'m3-reference-corpus.txt, llmp-runtime Gemma 4 tokenizer (D2f-2 ids g254), <bos> then 1,023 IDs at four offsets','documents':docs},open(sys.argv[2],'w'))
" "$D/ids/g254-100k.i32" "$D/q/prompts-short-docs.json"
    sha256sum "$D/q/prompts-short-docs.json" ;;
  q-turn-prompts)
    bf16=google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52
    hf_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['hf']['image_id'])" "$ref/images/images.json")
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --shm-size 8g \
      -v "$D/q:/out" -v "$d2:/exp:ro" -v "$archive/$bf16:/ckpt:ro" "$hf_image" \
      python3 -I -B /exp/turn_prompts.py --tokenizer /ckpt --short /out/prompts-short.json \
      --docs /out/prompts-short-docs.json --out /out/prompts-short-turn.json
    sha256sum "$D/q/prompts-short-turn.json" ;;
  q-hf)
    bf16=google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52
    hf_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['hf']['image_id'])" "$ref/images/images.json")
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$D/q:/out" -v "$ref:/llmp:ro" -v "$archive/$bf16:/ckpt:ro" "$hf_image" \
      python3 -I -B /llmp/logits_hf.py --model /ckpt --prompts "/out/$qprompts" \
      --dtype bfloat16 --attn sdpa --checkpoint "$bf16" \
      --image "llmp-hf-reference:20261103@$hf_image" --out "/out/truth-sdpa$qsfx.jsonl"
    sha256sum "$D/q/truth-sdpa$qsfx.jsonl" ;;
  q-native)
    arm=$1 m=$2 context=$3 chunk=$4 tag=$5; model_env "$m"
    rm -rf "$D/q/native-$m-$tag$qsfx-run" "$D/q/native-$m-$tag$qsfx.jsonl"
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$(rt "$arm")" --store "$(store "$m")" \
      --artifact "$LLMP_QG_ARTIFACT" --out "$D/q/native-$m-$tag$qsfx-run" --slots 1 --context "$context" \
      --chunk "$chunk" --alias "$m" -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$D/q/$qprompts" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$(rt "$arm")" | cut -c1-64)" \
      --checkpoint "$m" --out "$D/q/native-$m-$tag$qsfx.jsonl"
    grep -h "prefill_chunk" "$D/q/native-$m-$tag$qsfx-run"/*.log 2> /dev/null | tail -n 1 || true
    rm -rf "$D/q/native-$m-$tag$qsfx-run/data"; sha256sum "$D/q/native-$m-$tag$qsfx.jsonl" ;;
  q-text)
    python3 -I -B "$d2/turn_rows.py" --prompts "$D/q/prompts-short-turn.json" "$D"/q/*-turn.jsonl ;;
  q-tcompare)
    m=$1 tag=$2
    sha256sum "$d2/bounds-$m-truthspread-turn-text.json"
    python3 -I -B "$ref/logits.py" compare --candidate "$D/q/native-$m-$tag-turn-text.jsonl" \
      --reference "$D/q/truth-sdpa-turn-text.jsonl" --bounds "$d2/bounds-$m-truthspread-turn-text.json" \
      --report "$D/q/tcompare-$m-$tag-turn-text-truth.json" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
