#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Slice P1's GGUF golden decisions (clef_gguf_golden.py): llama.cpp v0.6.0's
# own /v1/systemone on a Clef GGUF, flash attention on and off (its
# decision arch prefills as one encoder pass: the batch takes the context), inside the
# pinned llmp-llamacpp-reference image (offline, read-only, the archive
# read-only). Under `spark-job --gpu`:
#
#   clef_gguf_golden.sh REPO@REV FILE OUT   OUT/fa-{on,off}.json, then packed into
#                                           OUT/{clef_gguf_golden.json,provenance.json}
#   clef_gguf_golden.sh REPO@REV FILE OUT VARIANT...
#                                           more of llama.cpp's own axes, each
#                                           OUT/VARIANT.json (flash attention on):
#                                           ub2048 (-b/-ub 2048, the record still
#                                           one batch), cpu (-ngl 0 --no-op-offload),
#                                           host (-ngl 0), nocache (timing only:
#                                           cache_prompt false); then the `variance` step
#                                           (bounds-v3). `-dev none` aborts at
#                                           load (an op no CPU backend takes)
#   clef_gguf_golden.sh REPO@REV FILE OUT np1 np4
#                                           llama.cpp's own batched-vs-solo spread
#                                           (slice J1): the same server alone
#                                           (-np 1) and with -np 4, there each
#                                           request alone and then the J1
#                                           compositions posted concurrently
#                                           (BATCHES, 3 repeats each); then the
#                                           `batched` step (OUT/batched-j1.json)
#   clef_gguf_golden.sh REPO@REV FILE OUT f32 f32np4
#                                           slice G4's F32-accumulating truth on the
#                                           same weights: flash attention off and an
#                                           F32 K/V cache (-fa off -ctk f32 -ctv f32:
#                                           attention as F32 cuBLAS matmuls), -np 1,
#                                           then -np 4 with the J1 compositions; then
#                                           the `f32truth` step (OUT/f32-truth.json,
#                                           against GOLDEN=the arm's clef_gguf_golden.json)
#   FRESH=1 clef_gguf_golden.sh ...         slice DSF-3: the fresh records (clef_gguf_golden.py's
#                                           FRESH_REQUESTS, or with MMPROJ= its FRESH_IMAGE_REQUESTS),
#                                           every request compared, the same compositions
#   MODEL_DIR=DIR SOURCE_FILE=Q clef_gguf_golden.sh REPO@REV FILE OUT f32 f32np4
#                                           slices F35/F38: FILE (and MMPROJ) from the local DIR
#                                           instead of the archive's REPO@REV: the archived GGUF Q
#                                           dequantized exactly to F32 (llama-quantize
#                                           --allow-requantize Q FILE F32, same image), so no
#                                           product quantizes its activations (q8_1); provenance
#                                           names the archived Q; SERVER_FLAGS (e.g.
#                                           '--load-mode dio': a 108 GB F32 file read past the
#                                           page cache, not held twice in a Spark's one memory),
#                                           CTX and NP4_CTX (the -np 1 and -np 4 runs' -c,
#                                           default 16384 and 65536) change only memory, not
#                                           the arithmetic
#   MMPROJ=FILE clef_gguf_golden.sh REPO@REV FILE OUT [VARIANT...]
#                                           slice P1c: the IMAGE_REQUESTS (files of
#                                           docs/experiments/m35-p3b1-tower/inputs,
#                                           mounted read-only, sent as data URLs) with
#                                           the repository's mmproj FILE; the variant
#                                           mmcpu keeps the encoder on the CPU
#                                           (--no-mmproj-offload); `variance` compares
#                                           every request
set -euo pipefail
umask 077
repo="${1:?repo}" file="${2:?file}" out="$(realpath -m "${3:?OUT}")"
shift 3
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ll_id="sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b"
mkdir -p "$out"
inputs="$(cd "$here/../../docs/experiments/m35-p3b1-tower/inputs" && pwd)"
media="" media_client="" media_mount="" compared="0 1 2 3 5" pack_images="" fresh=""
if [ -n "${FRESH:-}" ]; then fresh="--fresh"; compared="0 1 2 3 4 5"; fi
if [ -n "${MMPROJ:-}" ]; then
  media="--mmproj /model/$MMPROJ"
  media_client="--images /inputs"
  media_mount="-v $inputs:/inputs:ro"
  compared="0 1 2 3 4"  # the fresh image records too (five)
  pack_images="--images $inputs"
  # The image set has five requests (0-4): the compositions its native test runs
  # (slice DSF-2; the text set's reach request 5).
  BATCHES="0,1,2,3:3,2,1,0:4,0,1,2:2,1,0,4"
fi
# The compositions slice J1's native test runs (request indices), and two
# that put each compared request beside a peer.
: "${BATCHES:=0,1:1,0:1,2,3,4:4,3,2,1:2,4,1,3:0,4:0,5:5,1,2,3}"
run() {  # NAME LABEL [--no-cache-prompt] [--batched] FLAGS...  (-np 1 -c 16384 unless NP/CTX)
  local name="$1" label="$2" client=""
  shift 2
  if [ "${1:-}" = --no-cache-prompt ]; then client=--no-cache-prompt; shift; fi
  if [ "${1:-}" = --batched ]; then client="--batches $BATCHES --batch-repeats 3"; shift; fi
  sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,exec,size=4g -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --gpus all \
    -v "${MODEL_DIR:-/mnt/llm/checkpoints/hf/$repo}:/model:ro" -v "$here:/gen:ro" -v "$out:/out" $media_mount \
    --entrypoint /bin/sh "$ll_id" -c "
      cd /app && LD_LIBRARY_PATH=/app ./llama serve -m /model/$file $media --host 127.0.0.1 \
        --port 8099 -np ${NP:-1} -c ${CTX:-16384} ${SERVER_FLAGS:-} $* > /out/server-$name.log 2>&1 &
      python3 -I -B /gen/clef_gguf_golden.py --port 8099 --server-pid \$! --label '$label' --out /out/$name.json \
        $client $media_client $fresh
      status=\$?; kill %1; exit \$status"
}
if [ $# -gt 0 ]; then
  ran=()
  for variant in "$@"; do
    rm -f "$out/$variant.json"
    case "$variant" in
      ub2048) run ub2048 "fa on, -b/-ub 2048" -ngl 999 -fa on -b 2048 -ub 2048 ;;
      cpu) run cpu "fa on, CPU compute (-ngl 0 --no-op-offload)" -ngl 0 --no-op-offload -fa on \
        -b 16384 -ub 16384 ;;
      host) run host "fa on, weights in host memory (-ngl 0)" -ngl 0 -fa on -b 16384 -ub 16384 ;;
      nocache) run nocache "fa on, cache_prompt false (timing)" --no-cache-prompt -ngl 999 -fa on \
        -b 16384 -ub 16384 ;;
      mmcpu) run mmcpu "fa on, the encoder on the CPU (--no-mmproj-offload)" -ngl 999 -fa on \
        -b 16384 -ub 16384 --no-mmproj-offload ;;
      np1) run np1 "fa on, -np 1 (J1 solo)" -ngl 999 -fa on -b 16384 -ub 16384 ;;
      np4) NP=4 CTX=65536 run np4 "fa on, -np 4, concurrent compositions (J1 batched)" --batched \
        -ngl 999 -fa on -b 16384 -ub 16384 ;;
      f32) run f32 "fa off, F32 K/V cache (-ctk/-ctv f32), -np 1 (G4 truth)" -ngl 999 -fa off \
        -ctk f32 -ctv f32 -b 16384 -ub 16384 ;;
      f32np4) NP=4 CTX=${NP4_CTX:-65536} run f32np4 "fa off, F32 K/V cache, -np 4, concurrent compositions" \
        --batched -ngl 999 -fa off -ctk f32 -ctv f32 -b 16384 -ub 16384 ;;
      *) echo "unknown variant $variant" >&2; exit 2 ;;
    esac || echo "variant $variant failed: see $out/server-$variant.log"
    [ -s "$out/$variant.json" ] && [ "$variant" != nocache ] && ran+=("$variant")
  done
  [ ${#ran[@]} -gt 0 ] || exit 0  # timing only
  if [ "${ran[*]}" = "np1 np4" ]; then
    python3 -I -B "$here/clef_gguf_golden.py" batched --repo "$repo" --file "$file" --out-dir "$out"
    exit 0
  fi
  if [ "${ran[*]}" = "f32 f32np4" ]; then
    python3 -I -B "$here/clef_gguf_golden.py" f32truth --hf-root /mnt/llm/checkpoints/hf \
      --repo "$repo" --file "${SOURCE_FILE:-$file}" --out-dir "$out" \
      --golden "${GOLDEN:?GOLDEN=the arm clef_gguf_golden.json}" --compared $compared $pack_images $fresh \
      --command "${MODEL_DIR:+MODEL_DIR=... SOURCE_FILE=$SOURCE_FILE }${SERVER_FLAGS:+SERVER_FLAGS='$SERVER_FLAGS' }${CTX:+CTX=$CTX }${NP4_CTX:+NP4_CTX=$NP4_CTX }${FRESH:+FRESH=1 }${MMPROJ:+MMPROJ=$MMPROJ }GOLDEN=... tools/reference/clef_gguf_golden.sh $repo $file OUT f32 f32np4"
    exit 0
  fi
  [ ${#ran[@]} -gt 0 ] || exit 1
  python3 -I -B "$here/clef_gguf_golden.py" variance --repo "$repo" --file "$file" \
    --out-dir "$out" --compared $compared --variants "${ran[@]}"
  exit 0
fi
for fa in on off; do
  run "fa-$fa" "fa $fa" -ngl 999 -fa "$fa" -b 16384 -ub 16384
done
python3 -I -B "$here/clef_gguf_golden.py" pack --hf-root /mnt/llm/checkpoints/hf --repo "$repo" \
  --file "$file" --out-dir "$out" $pack_images $fresh ${MMPROJ:+--mmproj "$MMPROJ"} \
  --command "${MMPROJ:+MMPROJ=$MMPROJ }tools/reference/clef_gguf_golden.sh $repo $file OUT"
