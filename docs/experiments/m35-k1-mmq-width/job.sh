#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# One supervised `spark-job --gpu` job of slice K1 (README.md).
#
#   job.sh micro [mmq_width_bench args...]
#        llmp_mmq_width_bench: GGML's dense MMQ across the step's rows
#   job.sh upstream MODEL UBATCHES [PROMPT]
#        llama-bench in the pinned v0.6.0 image (the same GGML commit as
#        llmpalooza's lock): one PROMPT-ID prefill (default 8,192) per
#        ubatch in UBATCHES (comma list), batch = PROMPT, flash attention
#        on, three repetitions (llama-bench's own)
#   job.sh qgate MODEL OUT CHUNK
#        MODEL's (qwen27 F1, muse F3, gptoss F4) retained Q-gate: its bounds'
#        and the runtime's SHA-256 first; fresh native short and depth dumps
#        (F1's qgate.sh native) at its 512-row default chunk and at CHUNK,
#        compared with its retained llama.cpp reference dumps against its
#        unchanged bounds files (F1: bounds-short.json, bounds-depth-v2.json;
#        F3, F4: bounds-short.json, bounds-depth.json). With K1_QG_ONLY=1
#        only CHUNK; F1_RUNTIME_ENV (native.py) sets the runtime's diagnostic
#        switches and K1_QG_TAG names those dumps (e.g. -up for upstream order)
#   job.sh arms MODEL OUT FIRST [arms.py args...]
#        arms.py's A/B on MODEL (qwen27, muse, gptoss: the Q-gated
#        artifacts and their IDs from slices F1, F3 and F4)
#   job.sh cap OUT
#        prereg-k1.json's cap study on qwen27: the 2 x 4,096 and 8 x 1,024
#        waves joined at LLMP_DIAGNOSTIC_JOINED_PROMPT_ROWS 2048, 4096 and 0
#        and alone, both MMQ arms each (prereg's and runtime's SHA-256 first)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
mode="${1:?mode}"
shift
case "$mode" in
  micro)
    bench="$repo/build/spark-native/benchmarks/llmp_mmq_width_bench"
    sha256sum "$bench"
    exec "$bench" "$@" ;;
  upstream)
    model="${1:?MODEL}" ubatches="${2:?UBATCHES}" prompt="${3:-8192}"
    image=ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f1c2e8d5c8b27d89fef727384d59e23c5b07e369cde5393820e0607db
    echo "image $image"
    sha256sum "$model" | sed 's/^/model /' &
    dir="$(dirname "$model")" file="$(basename "$model")"
    sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,size=1g --mount "type=bind,src=$dir,dst=/model,readonly" \
      --device nvidia.com/gpu=all --env CUDA_DISABLE_PTX_JIT=1 \
      --entrypoint /app/llama-bench "$image" \
      -m "/model/$file" -ngl 99 -fa on -p "$prompt" -n 0 -b "$prompt" -ub "$ubatches" \
      -r 3 -o csv
    wait ;;
  qgate)
    model="${1:?MODEL}" out="${2:?OUT}" chunk="${3:?CHUNK}"
    f1="$here/../m35-qwen38-27b" depth=bounds-depth.json
    case "$model" in
      qwen27) bounds="$f1" src="$HOME/.local/share/llmp/m35-f1/r0q" depth=bounds-depth-v2.json ;;
      muse) source "$here/../m35-muse-glimmer-30b/env.sh"; bounds="$LLMP_QG_BOUNDS" src="$LLMP_QG_DATA/qg" ;;
      gptoss) source "$here/../m35-gpt-oss-120b/env.sh"; bounds="$LLMP_QG_BOUNDS" src="$LLMP_QG_DATA/qg" ;;
      *) echo "unknown model $model" >&2; exit 2 ;;
    esac
    sha256sum "$bounds/bounds-short.json" "$bounds/$depth" "$repo/build/spark-native/src/runtime/llmp-runtime"
    mkdir -p "$out"
    for f in prompts-short.json prompts-depth.json reference-short.jsonl reference-depth.jsonl; do
      ln -sf "$src/$f" "$out/$f"
    done
    status=0
    chunks=(512 "$chunk")
    [[ "${K1_QG_ONLY:-0}" == 1 ]] && chunks=("$chunk")
    tag="${K1_QG_TAG:-}"
    echo "runtime env: ${F1_RUNTIME_ENV:-none}"
    for c in "${chunks[@]}"; do
      for p in short depth; do
        "$f1/qgate.sh" native "$out" "$p" "$c" "-k1-c$c$tag"
        b="$bounds/bounds-$p.json"
        [[ "$p" == depth ]] && b="$bounds/$depth"
        python3 -I -B "$repo/tools/reference/logits.py" compare \
          --candidate "$out/native-$p-k1-c$c$tag.jsonl" --reference "$out/reference-$p.jsonl" \
          --bounds "$b" --report "$out/compare-$p-c$c$tag.json" --json > /dev/null || status=1
        python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),r['hard_mismatches'],r['near_tie_mismatches'])" "$out/compare-$p-c$c$tag.json" "$model $p chunk $c$tag"
      done
    done
    exit $status ;;
  arms)
    model="${1:?MODEL}" out="${2:?OUT}" first="${3:?FIRST}"
    shift 3
    data="$HOME/.local/share/llmp"
    case "$model" in
      qwen27) dir=m35-f1 artifact=9bdf990c405a8b7bbef3fe2074320265a269665161efabdaf90f37cfda8a40e6 ;;
      muse) dir=m35-f3 artifact=322a1546bc814479d2bc870773964c2b773c0154f27ce1c6cbac152be8bc94c5 ;;
      gptoss) dir=m35-f4 artifact=46ce308d643a3e368ca26bdbf2d247c46298f794d901f63330d36879eb85eb7c ;;
      *) echo "unknown model $model" >&2; exit 2 ;;
    esac
    exec python3 "$here/arms.py" --runtime "$repo/build/spark-native/src/runtime/llmp-runtime" \
      --store "$data/$dir/store" --artifact "$artifact" --alias "$model" \
      --ids "$data/$dir/ids1/ids.i32" --out "$out" --first "$first" "$@" ;;
  cap)
    out="${1:?OUT}"
    sha256sum "$here/prereg-k1.json" "$repo/build/spark-native/src/runtime/llmp-runtime"
    status=0
    for comp in 2048 4096 0 alone; do
      if [[ "$comp" == alone ]]; then env=(--env LLMP_DIAGNOSTIC_PROMPTS_ALONE=1)
      else env=(--env LLMP_DIAGNOSTIC_PROMPTS_ALONE=0 --env "LLMP_DIAGNOSTIC_JOINED_PROMPT_ROWS=$comp")
      fi
      for shape in 2x4096 8x1024; do
        cells="${shape%x*}" length="${shape#*x}"
        "$0" arms qwen27 "$out/$comp-$shape" grouped --chunks 4096 --length "$length" \
          --cells "$cells" --slots 8 "${env[@]}" || status=1
      done
    done
    exit $status ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
