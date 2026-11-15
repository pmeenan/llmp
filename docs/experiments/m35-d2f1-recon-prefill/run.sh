#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# D2f-1's measurements on spark (prereg.json), one mode per job step. Slice data lives in
# $D (outside Git). ARM is `new` (this tree's spark-native build) or `main` (the refbuild of
# 2e437051); MODEL is `muse` (Muse Glimmer 30B EXL3) or `qwen45` (Qwen2.5 0.5B EXL3 4.5 bpw).
#
#   run.sh sha                       prereg and bounds hashes, both runtimes' hashes
#   run.sh import-muse               llmp import of the Muse EXL3 archive into $D/muse/store
#   run.sh ids-muse                  GGUF-tokenizer IDs (collect_reference prepare, as gate.sh)
#   run.sh prompts-muse              prompts-short.json (qgate.sh prompts)
#   run.sh ids-qwen                  Qwen's IDs from the runtime's tokenizer
#   run.sh speed ARM MODEL DEPTHS REPEATS NAME   bench.py speed through F1's job.sh
#   run.sh exl3-speed MODEL DEPTH    ExLlamaV3 v1.6.6's generator
#   run.sh plans ARM MODEL           one 6K-token turn with --debug-plans (implementations census)
#   run.sh muse-ref                  ExLlamaV3's teacher-forced scores on prompts-short.json
#   run.sh muse-native ARM CHUNK     native dump -> native-short-ARM-cCHUNK.jsonl, then compare
#   run.sh qwen-quality ARM RATE CHUNK   native_screen.py quality at that prefill chunk
#   run.sh qwen-ref RATE             ref_score.py on the d2f1 c512 scores
#   run.sh qwen-compare RATE         qwen_compare.py
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
exp="$here/.."
D="$HOME/.local/share/llmp/d2f1"
NEW="$repo/build/spark-native"
MAIN="$HOME/.cache/llmp/refbuilds/f9a61054c9dcb795/src/build/spark-native"  # 2e437051
archive=/mnt/llm/checkpoints/hf
muse_rev=turboderp/Muse-Glimmer-30B-exl3@cbe266d6c3be4476bf7f47ae7cf8402d990a2bdc
gguf_dir="$archive/meta-models/Muse-Glimmer-30B-GGUF@70bf1b61ac09f91b24d39038091b41c582bc5d7a"
qwen45_ckpt="$archive/blockblockblock/Qwen2.5-0.5B-Instruct-exl3-4.5bpw@030d3a4173c5a3e27e3c27dd7f6ab0fc00636d00"
qwen40_ckpt="$archive/blockblockblock/Qwen2.5-0.5B-Instruct-exl3-4.0bpw@7009334dc77ad71f6a98d942d6df3ec64017f565"
qwen45_art=d772b542199ce99a73dd2162fa68de0103da329ff15e830136e00197dbb68e48
qwen40_art=e931b03cbb89e98cb913ee86d05a72cb32df638e46c5de17cdb485ab7e69cb2e
ref="$repo/tools/reference"
exl3_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['exl3']['image_id'])" "$ref/images/images.json")
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
rt() { case "$1" in new) echo "$NEW/src/runtime/llmp-runtime" ;; main) echo "$MAIN/src/runtime/llmp-runtime" ;; *) exit 2 ;; esac; }
# F1's scripts' inputs (LLMP_QG_*): a data dir with store/, IDs, alias.
model_env() {
  case "$1" in
    muse) export LLMP_QG_DATA="$D/muse" LLMP_QG_ALIAS=muse LLMP_QG_ARTIFACT="$(cat "$D/muse/artifact.id")"
          export LLMP_QG_IDS="$D/muse/ids1/ids.i32" ;;
    qwen45) export LLMP_QG_DATA="$D/qwen" LLMP_QG_ALIAS=qwen25 LLMP_QG_ARTIFACT="$qwen45_art"
            export LLMP_QG_IDS="$D/qwen/ids/ids.i32" ;;
    *) exit 2 ;;
  esac
}
mode="${1:?mode}"; shift
case "$mode" in
  sha) sha256sum "$here/prereg.json" "$exp/m35-muse-glimmer-30b/bounds-short.json" "$(rt new)" "$(rt main)" ;;
  import-muse)
    mkdir -p "$D/muse"
    "$NEW/src/cli/llmp" import "$archive/$muse_rev" --store "$D/muse/store" 2>&1 | tee "$D/muse/import.log"
    # the artifact ID is the last 64-hex token the import printed
    grep -oE '[0-9a-f]{64}' "$D/muse/import.log" | tail -1 | tee "$D/muse/artifact.id"
    ls "$D/muse/store" ;;
  ids-muse)
    # collect_reference prepare in the pinned llama.cpp image, as run.sh prepare (without its
    # .verified marker, which would write into the archive); ids1 = the first 40,000.
    bin="$HOME/.local/share/llmp/m35-f16/bin"
    out="$D/muse/ids1"; [[ ! -e "$out" ]] || { echo "$out exists" >&2; exit 2; }
    mkdir -m 700 -p "$out"
    echo "55381941fdb19f99a88c5170f25d7cbc3e091d7d839a8776ac491a593c978ceb  $corpus" | sha256sum --check --quiet
    echo "4cc57c0f51040a226e5a72cc47b7613f7772950e460a665f7083de89f183f60e  $gguf_dir/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf" | sha256sum --check --quiet
    image=ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f1c2e8d5c8b27d89fef727384d59e23c5b07e369cde5393820e0607db
    sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" --name d2f1-ids \
      --tmpfs /tmp:rw,size=256m --ulimit core=0 --device nvidia.com/gpu=all \
      --mount "type=bind,src=$gguf_dir,dst=/model,readonly" --mount "type=bind,src=$corpus,dst=/corpus.txt,readonly" \
      --mount "type=bind,src=$out,dst=/out" --mount "type=bind,src=$bin,dst=/bin-ref,readonly" \
      --entrypoint /bin-ref/collect_reference "$image" \
      prepare /model/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf /corpus.txt /out/ids.i32 40000 | tee "$out/stdout.txt"
    sha256sum "$out/ids.i32" ;;
  prompts-muse)
    LLMP_QG_DATA="$D/muse" "$exp/m35-qwen38-27b/qgate.sh" prompts "$D/muse/qg" ;;
  ids-qwen)
    mkdir -p "$D/qwen"; ln -sfn "$HOME/.local/share/llmp/artifacts" "$D/qwen/store"
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$(rt new)" --store "$D/qwen/store" \
      --artifact "$qwen45_art" --out "$D/qwen/ids-run" --slots 1 --context 32768 --chunk 0 --alias qwen25 -- \
      python3 "$here/tokenize_ids.py" --corpus "$corpus" --chars 100000 --out "$D/qwen/ids/ids.i32"
    sha256sum "$D/qwen/ids/ids.i32"; wc -c "$D/qwen/ids/ids.i32" ;;
  speed)
    arm=$1 model=$2 depths=$3 repeats=$4 name=$5
    model_env "$model"
    [[ "$model" == qwen45 ]] && ln -sfn "$HOME/.local/share/llmp/artifacts" "$D/qwen/store"
    F1_RUNTIME="$(rt "$arm")" F1_CHUNK=0 exec "$exp/m35-qwen38-27b/job.sh" native "$D/out/$name" "$LLMP_QG_ARTIFACT" 1 12288 -- \
      speed --depths "$depths" --repeats "$repeats" --warmup --gen 32 --ids "$LLMP_QG_IDS" ;;
  exl3-speed)
    model=$1 depth=$2
    model_env "$model"
    case "$model" in muse) ckpt="$archive/$muse_rev" ;; qwen45) ckpt="$qwen45_ckpt" ;; esac
    mkdir -p "$D/out/exl3-$model"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$D/out/exl3-$model:/out" -v "$exp/m35-muse-glimmer-30b:/exp:ro" -v "$(dirname "$LLMP_QG_IDS"):/ids:ro" \
      -v "$ckpt:/ckpt:ro" "$exl3_image" \
      python3 -I -B /exp/exl3_speed.py --model /ckpt --ids /ids/ids.i32 --out "/out/exl3-speed-$depth.json" \
      --depth "$depth" --gen 32 --repeats 3
    sha256sum "$D/out/exl3-$model/exl3-speed-$depth.json" ;;
  plans)
    arm=$1 model=$2
    model_env "$model"
    out="$D/out/plans-$model-$arm-c${PLAN_CHUNK:-1024}"; rm -rf "$out"; mkdir -p "$out"
    [[ "$model" == qwen45 ]] && ln -sfn "$HOME/.local/share/llmp/artifacts" "$D/qwen/store"
    cat > "$out/node.toml" << TOML
schema_version = 2
[storage]
data_dir = "$out/data"
installed = "$D/$([[ $model == muse ]] && echo muse || echo qwen)/store"
[models.$LLMP_QG_ALIAS]
artifact = "$LLMP_QG_ARTIFACT"
context = 16384
prefill_chunk = ${PLAN_CHUNK:-1024}
max_slots = 1
TOML
    head -c 24000 "$corpus" > "$out/prompt.txt"
    "$(rt "$arm")" --config "$out/node.toml" --anchor "$out/enrollment" \
      chat --debug-plans --plain --max-tokens 8 --turn "$LLMP_QG_ALIAS" "$(cat "$out/prompt.txt")" \
      > "$out/chat.out" 2> "$out/chat.log" || true
    rm -rf "$out/data"
    grep -o -E "exl3\.[a-z0-9_.]+" "$out/chat.log" | sort | uniq -c | sort -rn | head -40 ;;
  nsys-native)
    # the d2f1 runtime under nsys serving 1-token requests at 512 and 8192 (nsys_client.py)
    model_env qwen45
    out="$D/out/nsys-qwen45-new"; rm -rf "$out"; mkdir -p "$out"
    NSYS_REAL="$(rt new)" NSYS_OUT="$out/trace" python3 "$exp/m35-qwen38-27b/native.py" serve \
      --runtime "$here/nsys_wrap.sh" --store "$D/qwen/store" --artifact "$qwen45_art" --out "$out/run" \
      --slots 1 --context 12288 --chunk 0 --alias qwen25 -- \
      python3 "$here/nsys_client.py" --ids "$D/qwen/ids/ids.i32" --depths 512,8192 --out "$out/client.json"
    ls -la "$out"
    python3 "$here/nsys_summary.py" "$out/trace.nsys-rep" --last 4 ;;
  nsys-exl3)
    depth=$1
    out="$D/out/nsys-qwen45-exl3-$depth"; rm -rf "$out"; mkdir -p "$out"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$out:/out" -v "$exp/m35-muse-glimmer-30b:/exp:ro" -v "$D/qwen/ids:/ids:ro" -v "$qwen45_ckpt:/ckpt:ro" \
      "$exl3_image" nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true \
      -o /out/trace python3 -I -B /exp/exl3_speed.py --model /ckpt --ids /ids/ids.i32 \
      --out /out/exl3-speed.json --depth "$depth" --gen 1 --repeats 1
    python3 "$here/nsys_summary.py" "$out/trace.nsys-rep" --last 2 ;;
  muse-ref)
    model_env muse
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$D/muse/qg:/out" -v "$ref:/llmp:ro" -v "$archive/$muse_rev:/ckpt:ro" "$exl3_image" \
      python3 -I -B /llmp/logits_exl3.py --model /ckpt --prompts /out/prompts-short.json \
      --checkpoint "$muse_rev" --image "llmp-exl3-reference:20261103@$exl3_image" \
      --out /out/reference-short-exl3.jsonl
    sha256sum "$D/muse/qg/reference-short-exl3.jsonl" ;;
  muse-native)
    arm=$1 chunk=$2
    model_env muse
    out="$D/muse/qg"; tag="$arm-c$chunk"
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$(rt "$arm")" --store "$D/muse/store" \
      --artifact "$LLMP_QG_ARTIFACT" --out "$out/native-short-$tag-run" --slots 1 --context 10240 \
      --chunk "$chunk" --alias muse -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$out/prompts-short.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$(rt "$arm")" | cut -c1-64)" \
      --checkpoint "$muse_rev" --out "$out/native-short-$tag.jsonl"
    sha256sum "$out/native-short-$tag.jsonl"
    python3 -I -B "$ref/logits.py" compare --candidate "$out/native-short-$tag.jsonl" \
      --reference "$out/reference-short-exl3.jsonl" --bounds "$exp/m35-muse-glimmer-30b/bounds-short.json" \
      --report "$out/compare-short-$tag.json" || true
    python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],'pass' if d['pass'] else 'FAIL','targets',r['targets'],'ppl%',round(r['ppl_delta_pct'],4),'mean|dNLL|',round(r['mean_abs_nll_diff'],5),'hard',r['hard_mismatches'],'near',r['near_tie_mismatches'])" "$out/compare-short-$tag.json" "$tag" ;;
  qwen-quality)
    arm=$1 rate=$2 chunk=$3
    L=new; [[ "$arm" == main ]] && L=old; out="$D/out/quality-$rate-$arm$chunk"; rm -rf "$out"; mkdir -p "$out"
    sha256sum "$(rt "$arm")"
    python3 -B "$exp/m35-u7e-qwen2/native_screen.py" quality --heldout --family qwen25 --runtime "$(rt "$arm")" \
      --label "$L" --out "$out" --config-template "$here/configs/exl3-$rate-c$chunk.toml"
    ls "$out/quality" ;;
  qwen-ref)
    rate=$1
    case "$rate" in 40) ckpt="$qwen40_ckpt" ;; 45) ckpt="$qwen45_ckpt" ;; esac
    score="$D/out/quality-$rate-new512/quality/qwen25-quality-new-score.json"
    mkdir -p "$D/out/ref"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --network none --gpus all \
      --user "$(id -u):$(id -g)" --shm-size 4g -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp \
      -v "$exp/m35-d2-exllamav3:/exp:ro" -v "$D/out/ref:/out" -v "$ckpt:/ckpt:ro" \
      -v "$score:/score.json:ro" "$exl3_image" \
      python3 -B /exp/ref_score.py --model /ckpt --score /score.json --out "/out/ref-$rate.json" ;;
  qwen-compare)
    rate=$1
    python3 "$here/qwen_compare.py" "$D/out/ref/ref-$rate.json" \
      "$D/out/quality-$rate-main512/quality/qwen25-quality-old-score.json" \
      "$D/out/quality-$rate-new512/quality/qwen25-quality-new-score.json" \
      "$D/out/quality-$rate-new1024/quality/qwen25-quality-new-score.json" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
