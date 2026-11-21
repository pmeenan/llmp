#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# G4-31's measurements on spark (prereg.json), one mode per job step; D2f-2's run.sh with Gemma 4 31B
# EXL3. Slice data lives in $D (outside Git). ARM is `main` ($G431_MAIN: the refbuild of main 4fdb2bc7,
# tools/refbuild path 4fdb2bc7). MODEL is q20, q25, q30 (mul1 2.0 / 2.5 / 3.0 bpw), m30 (mcg 3.0) or q40
# (mul1 4.0) of turboderp/gemma-4-31b-it-exl3. Artifacts go to the shared store.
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
# The rule-11 short quality gate (prereg.json "quality"; dumps in $QD, outside Git; Q_PHASE=-bos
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
#   run.sh q-docs                             prompts-short-docs.json from the runtime IDs of the corpus
#   run.sh q-mbounds MODEL                    bounds-MODEL-matchedPHASE.json: ExLlamaV3's pairwise spread
#   run.sh q-matched MODEL TAG GEOMETRY       native-MODEL-TAG against exl3-MODEL-cGEOMETRY (governing)
# prereg.json "quality_phase1_truth_spread" (the first phase only, Q_PHASE unset):
#   run.sh q-tbounds MODEL                    bounds-MODEL-truthspread.json from the truth's own spread
#   run.sh q-tcompare MODEL TAG               native-MODEL-TAG against the truth under those (governing)
# prereg.json "quality_turn_format" (Q_PHASE=-turn to dump, Q_PHASE=-turn-text to bound and compare):
#   run.sh q-turn-prompts                     prompts-short-turn.json: <bos>, GEMMA4_TURN, then each text
#   run.sh q-text                             every *-turn.jsonl dump cut to its text rows -> *-turn-text.jsonl
# prereg-fresh.json (held-out rows): Q_DIR=$HOME/.local/share/llmp/g431/qf, QT=-fresh, then the same q-* modes:
#   run.sh q-fresh-prompts                    prompts-short-docs.json (five fresh <bos> documents) and prompts-short-turn.json in $Q_DIR
#   (q-hf sdpa|eager, q-exl3, q-native with Q_PHASE=-turn; q-tbounds, q-tcompare, q-mbounds, q-matched
#   with Q_PHASE=-turn-text)
# prereg-large.json (20 documents; main a402bbb2 via G431_MAIN): Q_DIR=$HOME/.local/share/llmp/g431/ql, QT=-large, Q_PHASE=-turn to dump,
# -turn-text to bound and compare (q-tbounds adds --truth-additive when QT=-large):
#   run.sh ids-large MODEL                    ids-large.i32: the runtime's IDs of the corpus' first 180,000 characters
#   run.sh q-large-prompts                    prompts-short-docs.json (20 documents at offsets 21,504 + 1,024 k) and prompts-short-turn.json in $Q_DIR
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
exp="$here/.."
D="$HOME/.local/share/llmp/g431"
store="$HOME/.local/share/llmp/artifacts"
QD="${Q_DIR:-$D/q}"  # the quality dumps' directory; the fresh-rows gate uses $D/qf and QT=-fresh (prereg-fresh.json)
archive=/mnt/llm/checkpoints/hf
ref="$repo/tools/reference"
exl3_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['exl3']['image_id'])" "$ref/images/images.json")
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
rt() { echo "${G431_MAIN:?G431_MAIN}/src/runtime/llmp-runtime"; }
cli() { echo "${G431_MAIN:?G431_MAIN}/src/cli/llmp"; }
ckpt() {
  local rev
  case "$1" in
    q20) rev=37c1d76c7d1a43592f97078478948447e1f98cea ;;
    q25) rev=d72250d4ee4c0f348a788287dbba332be43931b7 ;;
    q30) rev=5b4652179c3b1ffc88d108e9181151f94f0bbb46 ;;
    m30) rev=d27c062bce9ded8a4468524d987826a048c98a91 ;;
    q40) rev=13e18523c7f3114b020544e4e5639e56c71d0c3a ;;
    *) exit 2 ;;
  esac
  # the staged copy (rule 14), else the archive
  local staged="$HOME/.local/share/llmp/models/turboderp/gemma-4-31b-it-exl3@${rev:0:8}"
  if [[ -f "$staged/llmp-archive.json" ]]; then echo "$staged"; else echo "$archive/turboderp/gemma-4-31b-it-exl3@$rev"; fi
}
model_env() {
  export LLMP_QG_STORE="$store" LLMP_QG_DATA="$D/$1" LLMP_QG_ALIAS="$1" LLMP_QG_ARTIFACT="$(cat "$D/$1/artifact.id")"
  export LLMP_QG_IDS="$D/ids/ids.i32"
}
mode="${1:?mode}"; shift
qp="${Q_PHASE:-}"  # "" (the first phase, no <bos>) or -bos (prereg.json "quality_bos")
case "$mode" in
  sha) sha256sum "$here/prereg.json" "$here"/bounds-*.json "$(rt main)" "$(cli)" 2> /dev/null || true ;;
  import)
    m=$1; mkdir -p "$D/$m" "$D/ids"
    "$(cli)" import "$(ckpt "$m")" --store "$store" 2>&1 | tee "$D/$m/import.log"
    grep -oE '[0-9a-f]{64}' "$D/$m/import.log" | tail -1 | tee "$D/$m/artifact.id" ;;
  ids)
    mkdir -p "$D/ids"
    m=$1; model_env "$m"
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$(rt main)" --store "$store" \
      --artifact "$LLMP_QG_ARTIFACT" --out "$D/$m/ids-run" --slots 1 --context 32768 --chunk 0 --alias "$m" -- \
      python3 "$exp/m35-d2f1-recon-prefill/tokenize_ids.py" --corpus "$corpus" --chars 100000 --out "$D/ids/ids.i32"
    sha256sum "$D/ids/ids.i32"; wc -c "$D/ids/ids.i32" ;;
  ids-large)
    mkdir -p "$D/ids"
    m=$1; model_env "$m"
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$(rt main)" --store "$store" \
      --artifact "$LLMP_QG_ARTIFACT" --out "$D/$m/ids-large-run" --slots 1 --context 65536 --chunk 0 --alias "$m" -- \
      python3 "$exp/m35-d2f1-recon-prefill/tokenize_ids.py" --corpus "$corpus" --chars 180000 --out "$D/ids/ids-large.i32"
    python3 -I -c "
import array,sys
a=array.array('i'); a.frombytes(open(sys.argv[1],'rb').read())
b=array.array('i'); b.frombytes(open(sys.argv[2],'rb').read())
assert len(b) >= 42984 and list(a[:27900]) == list(b[:27900]), (len(a), len(b))
print('ids-large', len(b), 'IDs; first 27,900 equal ids.i32')" "$D/ids/ids.i32" "$D/ids/ids-large.i32"
    sha256sum "$D/ids/ids-large.i32" ;;
  drop)
    # RE-057: drop the artifact's page cache before a timed server start; MemFree/Cached first.
    m=$1; model_env "$m"
    grep -E "MemFree|^Cached" /proc/meminfo | tr -s ' ' | paste -sd' '
    find -H "$store/$LLMP_QG_ARTIFACT" -type f -print0 | python3 -I -c "
import os, sys
for p in sys.stdin.buffer.read().split(b'\\0'):
    if p:
        fd = os.open(p, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)"
    grep -E "MemFree|^Cached" /proc/meminfo | tr -s ' ' | paste -sd' ' ;;
  plans)
    arm=$1 m=$2; model_env "$m"
    out="$D/out/plans-$m-$arm"; rm -rf "$out"; mkdir -p "$out"
    cat > "$out/node.toml" << TOML
schema_version = 2
[storage]
data_dir = "$out/data"
installed = "$store"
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
    arm=$1 m=$2 depths=$3 repeats=$4 name=$5; model_env "$m"; "$0" drop "$m"
    F1_RUNTIME="$(rt "$arm")" F1_CHUNK=0 exec "$exp/m35-qwen38-27b/job.sh" native "$D/out/$name" "$LLMP_QG_ARTIFACT" 1 12288 -- \
      speed --depths "$depths" --repeats "$repeats" --warmup --gen 64 --ids "$LLMP_QG_IDS" ;;
  batch)
    arm=$1 m=$2 cells=$3 repeats=$4 name=$5; model_env "$m"; "$0" drop "$m"
    F1_RUNTIME="$(rt "$arm")" F1_CHUNK=0 exec "$exp/m35-qwen38-27b/job.sh" native "$D/out/$name" "$LLMP_QG_ARTIFACT" 4 8192 -- \
      batch --cells "$cells" --prompt 1024 --repeats "$repeats" --warmup --gen 128 --ids "$LLMP_QG_IDS" ;;
  exl3-speed)
    m=$1 depth=$2 conc=$3; model_env "$m"
    o="$D/out/exl3-$m"; mkdir -p "$o"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$o:/out" -v "$here:/exp:ro" -v "$D/ids:/ids:ro" -v "$(ckpt "$m"):/ckpt:ro" "$exl3_image" \
      python3 -I -B /exp/exl3_speed.py --model /ckpt --ids /ids/ids.i32 --out "/out/speed-$depth-c$conc.json" \
      --depth "$depth" --gen "${GEN:-128}" --repeats 3 --concurrency "$conc" ;;
  nsys)
    arm=$1 m=$2 depth=$3; model_env "$m"
    out="$D/out/nsys-$m-$arm-$depth"; rm -rf "$out"; mkdir -p "$out"
    NSYS_REAL="$(rt "$arm")" NSYS_OUT="$out/trace" python3 "$exp/m35-qwen38-27b/native.py" serve \
      --runtime "$exp/m35-d2f1-recon-prefill/nsys_wrap.sh" --store "$store" --artifact "$LLMP_QG_ARTIFACT" \
      --out "$out/run" --slots 1 --context 12288 --chunk 0 --alias "$m" -- \
      python3 "$here/nsys_client.py" --ids "$LLMP_QG_IDS" --depth "$depth" --gen 33 --out "$out/client.json"
    python3 "$here/decode_census.py" "$out/trace.nsys-rep" --steps 32 ;;
  nsys-exl3)
    m=$1 depth=$2; model_env "$m"
    out="$D/out/nsys-$m-exl3-$depth"; rm -rf "$out"; mkdir -p "$out"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$out:/out" -v "$here:/exp:ro" -v "$D/ids:/ids:ro" -v "$(ckpt "$m"):/ckpt:ro" \
      "$exl3_image" nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true \
      -o /out/trace python3 -I -B /exp/exl3_speed.py --model /ckpt --ids /ids/ids.i32 \
      --out /out/exl3-speed.json --depth "$depth" --gen 33 --repeats 0 --concurrency 1
    python3 "$here/decode_census.py" "$out/trace.nsys-rep" --steps 32 ;;
  q-prompts)
    mkdir -p "$QD"; cp "$HOME/.local/share/llmp/m35-f16/prompts/prompts-short.json" "$QD/"
    # -bos: Gemma's <bos> (2) first, then the first 1,023 of the same IDs (prereg.json "quality_bos").
    python3 -I -c "import json,sys;p=json.load(open(sys.argv[1]));d=p['documents'][0];d['ids']=[2]+d['ids'][:1023];p['source']=str(p.get('source',''))+' (D2f-2: <bos> first, 1,023 IDs after)';json.dump(p,open(sys.argv[2],'w'))" "$QD/prompts-short.json" "$QD/prompts-short-bos.json"
    sha256sum "$QD/prompts-short.json" "$QD/prompts-short-bos.json" ;;
  q-hf)
    attn=$1 bf16=google/gemma-4-31B-it@842da3794eaa0b77d5f08bae87a17459d91ff475
    hf_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['hf']['image_id'])" "$ref/images/images.json")
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$QD:/out" -v "$ref:/llmp:ro" -v "$archive/$bf16:/ckpt:ro" "$hf_image" \
      python3 -I -B /llmp/logits_hf.py --model /ckpt --prompts /out/prompts-short$qp.json \
      --dtype bfloat16 --attn "$attn" --checkpoint "$bf16" \
      --image "llmp-hf-reference:20261103@$hf_image" --out "/out/truth-$attn$qp.jsonl"
    sha256sum "$QD/truth-$attn$qp.jsonl" ;;
  q-exl3)
    m=$1 chunk=$2
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$QD:/out" -v "$ref:/llmp:ro" -v "$(ckpt "$m"):/ckpt:ro" "$exl3_image" \
      python3 -I -B /llmp/logits_exl3.py --model /ckpt --prompts /out/prompts-short$qp.json \
      --checkpoint "$(basename "$(dirname "$(ckpt "$m")")")/$(basename "$(ckpt "$m")")" \
      --image "llmp-exl3-reference:20261103@$exl3_image" --chunk "$chunk" --out "/out/exl3-$m-c$chunk$qp.jsonl"
    sha256sum "$QD/exl3-$m-c$chunk$qp.jsonl" ;;
  q-docs)
    # Four 1,024-ID documents: <bos> (2), then 1,023 runtime-tokenized corpus IDs at
    # offsets 2,048, 6,144, 10,240 and 14,336 (prereg.json "quality_docs").
    python3 -I -c "
import array,json,sys
ids=array.array('i'); ids.frombytes(open(sys.argv[1],'rb').read())
docs=[{'id':f'corpus-{o}','ids':[2]+list(ids[o:o+1023])} for o in (2048,6144,10240,14336)]
assert all(len(d['ids'])==1024 for d in docs), len(ids)
json.dump({'format':'llmp-logit-prompts/1','source':'m3-reference-corpus.txt, llmp-runtime Gemma 4 tokenizer (G4-31 ids), <bos> then 1,023 IDs at four offsets','documents':docs},open(sys.argv[2],'w'))
" "$D/ids/ids.i32" "$QD/prompts-short-docs.json"
    sha256sum "$QD/prompts-short-docs.json" ;;
  q-mbounds)
    m=$1
    python3 -I -B "$here/matched_bounds.py" --logits "$ref" --out "$here/bounds-$m-matched$qp.json" \
      "$QD/exl3-$m"-c{0,512,64,8}"$qp".jsonl ;;
  q-matched)
    m=$1 tag=$2 geometry=$3
    sha256sum "$here/bounds-$m-matched$qp.json"
    python3 -I -B "$ref/logits.py" compare --candidate "$QD/native-$m-$tag$qp.jsonl" \
      --reference "$QD/exl3-$m-c$geometry$qp.jsonl" --bounds "$here/bounds-$m-matched$qp.json" \
      --report "$QD/matched-$m-$tag$qp.json" ;;
  q-tbounds)
    m=$1; case "$qp" in ""|-turn-text) ;; *) echo "q-tbounds: the first phase or -turn-text" >&2; exit 2 ;; esac
    python3 -I -B "$here/truth_spread_bounds.py" --logits "$ref" --truth "$QD/truth-sdpa$qp.jsonl" \
      --eager "$QD/truth-eager$qp.jsonl" --out "$here/bounds-$m-truthspread$qp${QT:-}.json" \
      --label="${qp:-first-phase}" ${QT:+$([[ $QT == -large ]] && echo --truth-additive)} "$QD/exl3-$m"-c{0,512,64,8}"$qp".jsonl ;;
  q-tcompare)
    m=$1 tag=$2; case "$qp" in ""|-turn-text) ;; *) echo "q-tcompare: the first phase or -turn-text" >&2; exit 2 ;; esac
    sha256sum "$here/bounds-$m-truthspread$qp${QT:-}.json"
    python3 -I -B "$ref/logits.py" compare --candidate "$QD/native-$m-$tag$qp.jsonl" \
      --reference "$QD/truth-sdpa$qp.jsonl" --bounds "$here/bounds-$m-truthspread$qp${QT:-}.json" \
      --report "$QD/tcompare-$m-$tag$qp-truth.json" ;;
  q-turn-prompts)
    bf16=google/gemma-4-31B-it@842da3794eaa0b77d5f08bae87a17459d91ff475
    hf_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['hf']['image_id'])" "$ref/images/images.json")
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --shm-size 8g \
      -v "$QD:/out" -v "$here:/exp:ro" -v "$archive/$bf16:/ckpt:ro" "$hf_image" \
      python3 -I -B /exp/turn_prompts.py --tokenizer /ckpt --short /out/prompts-short.json \
      --docs /out/prompts-short-docs.json --out /out/prompts-short-turn.json
    sha256sum "$QD/prompts-short-turn.json" ;;
  q-fresh-prompts)
    # Five 1,024-ID documents: <bos> (2), then 1,023 runtime-tokenized corpus IDs at offsets 4,096, 8,192,
    # 12,288, 16,384 and 20,480: disjoint from the first gate's 0 (F16), 2,048, 6,144, 10,240 and 14,336.
    mkdir -p "$QD"
    python3 -I -c "
import array,json,sys
ids=array.array('i'); ids.frombytes(open(sys.argv[1],'rb').read())
docs=[{'id':f'corpus-{o}','ids':[2]+list(ids[o:o+1023])} for o in (4096,8192,12288,16384,20480)]
assert all(len(d['ids'])==1024 for d in docs), len(ids)
json.dump({'format':'llmp-logit-prompts/1','source':'m3-reference-corpus.txt, llmp-runtime Gemma 4 tokenizer (G4-31 ids), <bos> then 1,023 IDs at five fresh offsets','documents':docs},open(sys.argv[2],'w'))
" "$D/ids/ids.i32" "$QD/prompts-short-docs.json"
    bf16=google/gemma-4-31B-it@842da3794eaa0b77d5f08bae87a17459d91ff475
    hf_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['hf']['image_id'])" "$ref/images/images.json")
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --shm-size 8g \
      -v "$QD:/out" -v "$here:/exp:ro" -v "$archive/$bf16:/ckpt:ro" "$hf_image" \
      python3 -I -B /exp/turn_prompts.py --tokenizer /ckpt \
      --docs /out/prompts-short-docs.json --out /out/prompts-short-turn.json
    sha256sum "$QD/prompts-short-docs.json" "$QD/prompts-short-turn.json" ;;
  q-large-prompts)
    # Twenty 1,024-ID documents: <bos> (2), then 1,023 runtime-tokenized corpus IDs at offsets 21,504 + 1,024 k
    # (prereg-large.json); the earlier gates' documents end at ID 21,503.
    mkdir -p "$QD"
    python3 -I -c "
import array,json,sys
ids=array.array('i'); ids.frombytes(open(sys.argv[1],'rb').read())
docs=[{'id':f'corpus-{o}','ids':[2]+list(ids[o:o+1023])} for o in range(21504, 21504 + 20 * 1024, 1024)]
assert len(docs) == 20 and all(len(d['ids'])==1024 for d in docs), len(ids)
json.dump({'format':'llmp-logit-prompts/1','source':'m3-reference-corpus.txt, llmp-runtime Gemma 4 tokenizer (ids-large), <bos> then 1,023 IDs at twenty offsets from 21,504','documents':docs},open(sys.argv[2],'w'))
" "$D/ids/ids-large.i32" "$QD/prompts-short-docs.json"
    bf16=google/gemma-4-31B-it@842da3794eaa0b77d5f08bae87a17459d91ff475
    hf_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['hf']['image_id'])" "$ref/images/images.json")
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --shm-size 8g \
      -v "$QD:/out" -v "$here:/exp:ro" -v "$archive/$bf16:/ckpt:ro" "$hf_image" \
      python3 -I -B /exp/turn_prompts.py --tokenizer /ckpt \
      --docs /out/prompts-short-docs.json --out /out/prompts-short-turn.json
    sha256sum "$QD/prompts-short-docs.json" "$QD/prompts-short-turn.json" ;;
  q-text)
    python3 -I -B "$here/turn_rows.py" --prompts "$QD/prompts-short-turn.json" "$QD"/*-turn.jsonl ;;
  q-bounds)
    m=$1
    python3 -I -B "$here/quality_bounds.py" --logits "$ref" --truth "$QD/truth-sdpa$qp.jsonl" \
      --out "$here/bounds-$m$qp.json" "$QD/exl3-$m"-c{0,512,64,8}"$qp".jsonl ;;
  q-native)
    arm=$1 m=$2 chunk=$3 tag=$4; model_env "$m"
    rm -rf "$QD/native-$m-$tag$qp-run" "$QD/native-$m-$tag$qp.jsonl"
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$(rt "$arm")" --store "$store" \
      --artifact "$LLMP_QG_ARTIFACT" --out "$QD/native-$m-$tag$qp-run" --slots 1 --context 4096 \
      --chunk "$chunk" --alias "$m" -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$QD/prompts-short$qp.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$(rt "$arm")" | cut -c1-64)" \
      --checkpoint "$m" --out "$QD/native-$m-$tag$qp.jsonl"
    sha256sum "$QD/native-$m-$tag$qp.jsonl" ;;
  q-compare)
    m=$1 tag=$2 status=0
    sha256sum "$here/bounds-$m$qp.json"
    python3 -I -B "$ref/logits.py" compare --candidate "$QD/native-$m-$tag$qp.jsonl" \
      --reference "$QD/truth-sdpa$qp.jsonl" --bounds "$here/bounds-$m$qp.json" \
      --report "$QD/compare-$m-$tag$qp-truth.json" || status=$?
    # Native against ExLlamaV3 directly: reported, not governing (agreement, rule 11).
    python3 -I -B "$ref/logits.py" compare --candidate "$QD/native-$m-$tag$qp.jsonl" \
      --reference "$QD/exl3-$m-c0$qp.jsonl" --bounds "$here/bounds-$m$qp.json" \
      --report "$QD/compare-$m-$tag$qp-exl3.json" > /dev/null || true
    python3 -c "import json,sys;r=json.load(open(sys.argv[1]))['result'];print('vs exl3', {k:r[k] for k in ('hard_mismatches','mean_abs_nll_diff','ppl_delta_pct')})" "$QD/compare-$m-$tag$qp-exl3.json"
    exit $status ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
