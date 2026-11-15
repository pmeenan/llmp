#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# D2f-2's measurements on spark (prereg.json), one mode per job step. Slice data lives in
# $D (outside Git). ARM is `new` (this tree's spark-native build) or `base` (D2f-2a's: main
# 5412e77d plus D2f-2a, no routed-experts fusion); MODEL is `muse` (Muse Glimmer 30B EXL3 4.0 bpw), `g254` / `g41` (Gemma 4
# 26B-A4B EXL3 2.54 / 4.1 bpw).
#
#   run.sh import MODEL                       llmp import of the archive into $D/MODEL/store
#   run.sh ids MODEL                          the runtime tokenizer's IDs of the corpus
#   run.sh plans ARM MODEL                    one 6K-token turn with --debug-plans (census)
#   run.sh speed ARM MODEL DEPTHS REPEATS NAME        bench.py speed (C1 prefill + decode)
#   run.sh batch ARM MODEL CELLS REPEATS NAME         bench.py batch (C1/C2/C4 decode)
#   run.sh exl3-speed MODEL DEPTH CONC                ExLlamaV3 v1.6.6's generator, CONC jobs
#   run.sh nsys ARM MODEL DEPTH                       native under nsys, 1 request, 32 tokens
#   run.sh nsys-exl3 MODEL DEPTH                      ExLlamaV3 under nsys, 32 tokens
#
# The rule-11 short quality gate (prereg.json "quality"; dumps in $D/q, outside Git; Q_PHASE=-bos
# selects the <bos>-first prompts and their own files, prereg.json "quality_bos"):
#   run.sh q-prompts                          prompts-short.json (F16's Gemma 4 prompts; one tokenizer)
#   run.sh q-hf ATTN                          transformers BF16 on google/gemma-4-26B-A4B-it -> truth-ATTN.jsonl
#   run.sh q-exl3 MODEL CHUNK                 ExLlamaV3 v1.6.6 on the EXL3 files, CHUNK-token cached
#                                             forwards (0: one uncached forward) -> exl3-MODEL-cCHUNK.jsonl
#   run.sh q-bounds MODEL                     bounds-MODEL.json by prereg.json's rule (refuses to overwrite)
#   run.sh q-native ARM MODEL CHUNK TAG       llmp-runtime at CHUNK-row prefill -> native-MODEL-TAG.jsonl
#   run.sh q-compare MODEL TAG                native-MODEL-TAG against the truth (governing) and ExLlamaV3
# prereg.json "quality_docs" (Q_PHASE=-docs: four more corpus documents, <bos> first) and
# "quality_matched" (every phase):
#   run.sh q-docs                             prompts-short-docs.json from g254's runtime IDs of the corpus
#   run.sh q-mbounds MODEL                    bounds-MODEL-matchedPHASE.json: ExLlamaV3's pairwise spread
#   run.sh q-matched MODEL TAG GEOMETRY       native-MODEL-TAG against exl3-MODEL-cGEOMETRY (governing)
# prereg.json "quality_phase1_truth_spread" (the first phase only, Q_PHASE unset):
#   run.sh q-tbounds MODEL                    bounds-MODEL-truthspread.json from the truth's own spread
#   run.sh q-tcompare MODEL TAG               native-MODEL-TAG against the truth under those (governing)
# prereg.json "quality_turn_format" (Q_PHASE=-turn to dump, Q_PHASE=-turn-text to bound and compare):
#   run.sh q-turn-prompts                     prompts-short-turn.json: <bos>, GEMMA4_TURN, then each text
#   run.sh q-text                             every *-turn.jsonl dump cut to its text rows -> *-turn-text.jsonl
#   (q-hf sdpa|eager, q-exl3, q-native with Q_PHASE=-turn; q-tbounds, q-tcompare, q-mbounds, q-matched
#   with Q_PHASE=-turn-text)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
exp="$here/.."
D="$HOME/.local/share/llmp/d2f2"
NEW="$repo/build/spark-native"
BASE="$HOME/src/llmp-wt/d2f2a/build/spark-native"  # D2f-2a: main (90f613b1 from quality_turn_format) + D2f-2a
archive=/mnt/llm/checkpoints/hf
ref="$repo/tools/reference"
exl3_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['exl3']['image_id'])" "$ref/images/images.json")
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
rt() { case "$1" in new) echo "$NEW/src/runtime/llmp-runtime" ;; base) echo "$BASE/src/runtime/llmp-runtime" ;; *) exit 2 ;; esac; }
ckpt() {
  case "$1" in
    muse) echo "$archive/turboderp/Muse-Glimmer-30B-exl3@cbe266d6c3be4476bf7f47ae7cf8402d990a2bdc" ;;
    g254) echo "$archive/turboderp/gemma-4-26B-A4B-it-exl3@5b468457d26d607826eade1abd086dc9119000f2" ;;
    g41) echo "$archive/turboderp/gemma-4-26B-A4B-it-exl3@7102602329b793263e5490c7a575d5364e6052cb" ;;
    *) exit 2 ;;
  esac
}
model_env() {
  export LLMP_QG_DATA="$D/$1" LLMP_QG_ALIAS="$1" LLMP_QG_ARTIFACT="$(cat "$D/$1/artifact.id")"
  export LLMP_QG_IDS="$D/$1/ids/ids.i32"
}
mode="${1:?mode}"; shift
qp="${Q_PHASE:-}"  # "" (the first phase, no <bos>) or -bos (prereg.json "quality_bos")
case "$mode" in
  sha) sha256sum "$here/prereg.json" "$here"/bounds-*.json "$(rt new)" "$(rt base)" 2> /dev/null || true ;;
  import)
    m=$1; mkdir -p "$D/$m"
    "$NEW/src/cli/llmp" import "$(ckpt "$m")" --store "$D/$m/store" 2>&1 | tee "$D/$m/import.log"
    grep -oE '[0-9a-f]{64}' "$D/$m/import.log" | tail -1 | tee "$D/$m/artifact.id" ;;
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
  batch)
    arm=$1 m=$2 cells=$3 repeats=$4 name=$5; model_env "$m"
    F1_RUNTIME="$(rt "$arm")" F1_CHUNK=0 exec "$exp/m35-qwen38-27b/job.sh" native "$D/out/$name" "$LLMP_QG_ARTIFACT" 4 8192 -- \
      batch --cells "$cells" --prompt 1024 --repeats "$repeats" --warmup --gen 128 --ids "$LLMP_QG_IDS" ;;
  exl3-speed)
    m=$1 depth=$2 conc=$3; model_env "$m"
    o="$D/out/exl3-$m"; mkdir -p "$o"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$o:/out" -v "$here:/exp:ro" -v "$D/$m/ids:/ids:ro" -v "$(ckpt "$m"):/ckpt:ro" "$exl3_image" \
      python3 -I -B /exp/exl3_speed.py --model /ckpt --ids /ids/ids.i32 --out "/out/speed-$depth-c$conc.json" \
      --depth "$depth" --gen 128 --repeats 3 --concurrency "$conc" ;;
  nsys)
    arm=$1 m=$2 depth=$3; model_env "$m"
    out="$D/out/nsys-$m-$arm-$depth"; rm -rf "$out"; mkdir -p "$out"
    NSYS_REAL="$(rt "$arm")" NSYS_OUT="$out/trace" python3 "$exp/m35-qwen38-27b/native.py" serve \
      --runtime "$exp/m35-d2f1-recon-prefill/nsys_wrap.sh" --store "$D/$m/store" --artifact "$LLMP_QG_ARTIFACT" \
      --out "$out/run" --slots 1 --context 12288 --chunk 0 --alias "$m" -- \
      python3 "$here/nsys_client.py" --ids "$LLMP_QG_IDS" --depth "$depth" --gen 33 --out "$out/client.json"
    python3 "$here/decode_census.py" "$out/trace.nsys-rep" --steps 32 ;;
  nsys-exl3)
    m=$1 depth=$2; model_env "$m"
    out="$D/out/nsys-$m-exl3-$depth"; rm -rf "$out"; mkdir -p "$out"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$out:/out" -v "$here:/exp:ro" -v "$D/$m/ids:/ids:ro" -v "$(ckpt "$m"):/ckpt:ro" \
      "$exl3_image" nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true \
      -o /out/trace python3 -I -B /exp/exl3_speed.py --model /ckpt --ids /ids/ids.i32 \
      --out /out/exl3-speed.json --depth "$depth" --gen 33 --repeats 0 --concurrency 1
    python3 "$here/decode_census.py" "$out/trace.nsys-rep" --steps 32 ;;
  q-prompts)
    mkdir -p "$D/q"; cp "$HOME/.local/share/llmp/m35-f16/prompts/prompts-short.json" "$D/q/"
    # -bos: Gemma's <bos> (2) first, then the first 1,023 of the same IDs (prereg.json "quality_bos").
    python3 -I -c "import json,sys;p=json.load(open(sys.argv[1]));d=p['documents'][0];d['ids']=[2]+d['ids'][:1023];p['source']=str(p.get('source',''))+' (D2f-2: <bos> first, 1,023 IDs after)';json.dump(p,open(sys.argv[2],'w'))" "$D/q/prompts-short.json" "$D/q/prompts-short-bos.json"
    sha256sum "$D/q/prompts-short.json" "$D/q/prompts-short-bos.json" ;;
  q-hf)
    attn=$1 bf16=google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52
    hf_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['hf']['image_id'])" "$ref/images/images.json")
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$D/q:/out" -v "$ref:/llmp:ro" -v "$archive/$bf16:/ckpt:ro" "$hf_image" \
      python3 -I -B /llmp/logits_hf.py --model /ckpt --prompts /out/prompts-short$qp.json \
      --dtype bfloat16 --attn "$attn" --checkpoint "$bf16" \
      --image "llmp-hf-reference:20261103@$hf_image" --out "/out/truth-$attn$qp.jsonl"
    sha256sum "$D/q/truth-$attn$qp.jsonl" ;;
  q-exl3)
    m=$1 chunk=$2
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$D/q:/out" -v "$ref:/llmp:ro" -v "$(ckpt "$m"):/ckpt:ro" "$exl3_image" \
      python3 -I -B /llmp/logits_exl3.py --model /ckpt --prompts /out/prompts-short$qp.json \
      --checkpoint "$(basename "$(dirname "$(ckpt "$m")")")/$(basename "$(ckpt "$m")")" \
      --image "llmp-exl3-reference:20261103@$exl3_image" --chunk "$chunk" --out "/out/exl3-$m-c$chunk$qp.jsonl"
    sha256sum "$D/q/exl3-$m-c$chunk$qp.jsonl" ;;
  q-docs)
    # Four 1,024-ID documents: <bos> (2), then 1,023 runtime-tokenized corpus IDs at
    # offsets 2,048, 6,144, 10,240 and 14,336 (prereg.json "quality_docs").
    python3 -I -c "
import array,json,sys
ids=array.array('i'); ids.frombytes(open(sys.argv[1],'rb').read())
docs=[{'id':f'corpus-{o}','ids':[2]+list(ids[o:o+1023])} for o in (2048,6144,10240,14336)]
assert all(len(d['ids'])==1024 for d in docs), len(ids)
json.dump({'format':'llmp-logit-prompts/1','source':'m3-reference-corpus.txt, llmp-runtime Gemma 4 tokenizer (D2f-2 ids g254), <bos> then 1,023 IDs at four offsets','documents':docs},open(sys.argv[2],'w'))
" "$D/g254/ids/ids.i32" "$D/q/prompts-short-docs.json"
    sha256sum "$D/q/prompts-short-docs.json" ;;
  q-mbounds)
    m=$1
    python3 -I -B "$here/matched_bounds.py" --logits "$ref" --out "$here/bounds-$m-matched$qp.json" \
      "$D/q/exl3-$m"-c{0,512,64,8}"$qp".jsonl ;;
  q-matched)
    m=$1 tag=$2 geometry=$3
    sha256sum "$here/bounds-$m-matched$qp.json"
    python3 -I -B "$ref/logits.py" compare --candidate "$D/q/native-$m-$tag$qp.jsonl" \
      --reference "$D/q/exl3-$m-c$geometry$qp.jsonl" --bounds "$here/bounds-$m-matched$qp.json" \
      --report "$D/q/matched-$m-$tag$qp.json" ;;
  q-tbounds)
    m=$1; case "$qp" in ""|-turn-text) ;; *) echo "q-tbounds: the first phase or -turn-text" >&2; exit 2 ;; esac
    python3 -I -B "$here/truth_spread_bounds.py" --logits "$ref" --truth "$D/q/truth-sdpa$qp.jsonl" \
      --eager "$D/q/truth-eager$qp.jsonl" --out "$here/bounds-$m-truthspread$qp.json" \
      --label="${qp:-first-phase}" "$D/q/exl3-$m"-c{0,512,64,8}"$qp".jsonl ;;
  q-tcompare)
    m=$1 tag=$2; case "$qp" in ""|-turn-text) ;; *) echo "q-tcompare: the first phase or -turn-text" >&2; exit 2 ;; esac
    sha256sum "$here/bounds-$m-truthspread$qp.json"
    python3 -I -B "$ref/logits.py" compare --candidate "$D/q/native-$m-$tag$qp.jsonl" \
      --reference "$D/q/truth-sdpa$qp.jsonl" --bounds "$here/bounds-$m-truthspread$qp.json" \
      --report "$D/q/tcompare-$m-$tag$qp-truth.json" ;;
  q-turn-prompts)
    bf16=google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52
    hf_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['hf']['image_id'])" "$ref/images/images.json")
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --shm-size 8g \
      -v "$D/q:/out" -v "$here:/exp:ro" -v "$archive/$bf16:/ckpt:ro" "$hf_image" \
      python3 -I -B /exp/turn_prompts.py --tokenizer /ckpt --short /out/prompts-short.json \
      --docs /out/prompts-short-docs.json --out /out/prompts-short-turn.json
    sha256sum "$D/q/prompts-short-turn.json" ;;
  q-text)
    python3 -I -B "$here/turn_rows.py" --prompts "$D/q/prompts-short-turn.json" "$D"/q/*-turn.jsonl ;;
  q-bounds)
    m=$1
    python3 -I -B "$here/quality_bounds.py" --logits "$ref" --truth "$D/q/truth-sdpa$qp.jsonl" \
      --out "$here/bounds-$m$qp.json" "$D/q/exl3-$m"-c{0,512,64,8}"$qp".jsonl ;;
  q-native)
    arm=$1 m=$2 chunk=$3 tag=$4; model_env "$m"
    rm -rf "$D/q/native-$m-$tag$qp-run" "$D/q/native-$m-$tag$qp.jsonl"
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$(rt "$arm")" --store "$D/$m/store" \
      --artifact "$LLMP_QG_ARTIFACT" --out "$D/q/native-$m-$tag$qp-run" --slots 1 --context 4096 \
      --chunk "$chunk" --alias "$m" -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$D/q/prompts-short$qp.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$(rt "$arm")" | cut -c1-64)" \
      --checkpoint "$m" --out "$D/q/native-$m-$tag$qp.jsonl"
    sha256sum "$D/q/native-$m-$tag$qp.jsonl" ;;
  q-compare)
    m=$1 tag=$2 status=0
    sha256sum "$here/bounds-$m$qp.json"
    python3 -I -B "$ref/logits.py" compare --candidate "$D/q/native-$m-$tag$qp.jsonl" \
      --reference "$D/q/truth-sdpa$qp.jsonl" --bounds "$here/bounds-$m$qp.json" \
      --report "$D/q/compare-$m-$tag$qp-truth.json" || status=$?
    # Native against ExLlamaV3 directly: reported, not governing (agreement, rule 11).
    python3 -I -B "$ref/logits.py" compare --candidate "$D/q/native-$m-$tag$qp.jsonl" \
      --reference "$D/q/exl3-$m-c0$qp.jsonl" --bounds "$here/bounds-$m$qp.json" \
      --report "$D/q/compare-$m-$tag$qp-exl3.json" > /dev/null || true
    python3 -c "import json,sys;r=json.load(open(sys.argv[1]))['result'];print('vs exl3', {k:r[k] for k in ('hard_mismatches','mean_abs_nll_diff','ppl_delta_pct')})" "$D/q/compare-$m-$tag$qp-exl3.json"
    exit $status ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
