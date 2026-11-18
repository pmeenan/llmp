#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# The llama.cpp side of the Qwen3.8-27B Q-gate (README.md), on a Spark, under
# `spark-job --gpu` for every mode that loads weights.
#
#   run.sh compile OUT_DIR
#       Builds collect_reference.cc with the pinned SDK against the v0.6.0
#       image's captured headers and libraries
#       (docs/experiments/llama-reference-refresh), as that report's helpers were.
#   run.sh prepare OUT_DIR BIN_DIR COUNT
#   run.sh score   OUT_DIR BIN_DIR IDS FIRST CHUNK TOPK
#       Run the helper inside the pinned image, no network, read-only root,
#       the checkpoint and corpus mounted read-only; OUT_DIR must not exist.
#   run.sh bench   OUT_DIR ARGS...
#       The image's own llama-bench / llama-batched-bench, same mounts:
#       ARGS is the tool name and its arguments (the model is /model/MODEL).
#   run.sh server  OUT_DIR PORT ARGS...
#       The image's llama-server on loopback PORT (host network), same mounts.
set -euo pipefail
umask 077
# LLMP_QG_LLAMA_IMAGE: another llama.cpp image by digest (F8 re-measured on v1.0.0).
image="${LLMP_QG_LLAMA_IMAGE:-ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f1c2e8d5c8b27d89fef727384d59e23c5b07e369cde5393820e0607db}"
scratch="$HOME/.local/share/llmp/llama-reference-v060"
sdk="$HOME/.local/share/llmp/sdk/aarch64-c09daba6ac31edee"
# Another family reuses these scripts through the LLMP_QG_* overrides (its
# own experiment directory's env.sh; F4 gpt-oss-120b the first).
models="${LLMP_QG_MODELS:-$HOME/.local/share/llmp/models/ggml-org/Qwen3.8-27B-GGUF@71bc7b62}"
model_file="${LLMP_QG_MODEL_FILE:-Qwen3.8-27B-Q4_K_M.gguf}"
model_sha="${LLMP_QG_MODEL_SHA:-c600de0300ae8a0eb3a6c0b8b5561b8b96f16bd2c863c2a66c42de29d391a747}"
model_size="${LLMP_QG_MODEL_SIZE:-18973870528}"
prefix="${LLMP_QG_PREFIX:-llmp-f1}"
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
corpus_sha=55381941fdb19f99a88c5170f25d7cbc3e091d7d839a8776ac491a593c978ceb
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mode="${1:?mode}" out="${2:?OUT_DIR}"
shift 2

if [[ "$mode" == compile ]]; then
  [[ ! -e "$out" ]] || { echo "$out exists" >&2; exit 2; }
  mkdir -m 700 -p "$out"
  "$sdk/bin/clang++" --version > "$out/compiler.txt"
  "$sdk/bin/clang++" --target=aarch64-linux-gnu -march=armv8-a \
    --gcc-install-dir="$sdk/gcc/aarch64-linux-gnu/lib/gcc/aarch64-linux-gnu/16" \
    -std=c++23 -O2 -Wall -Wextra -Werror -static-libstdc++ -static-libgcc \
    -I"$scratch/headers/include" -I"$scratch/headers/ggml/include" \
    "$here/collect_reference.cc" \
    -L"$scratch/image-closure1/lib" -Wl,-rpath,/app -Wl,--allow-shlib-undefined \
    -lllama -lggml -lggml-base -o "$out/collect_reference"
  sha256sum "$here/collect_reference.cc" "$out/collect_reference" | tee "$out/binaries.sha256"
  exit 0
fi

# Every model mode authenticates its inputs first.
echo "$corpus_sha  $corpus" | sha256sum --check --quiet
size=$(stat -c %s "$models/$model_file")
[[ "$size" == "$model_size" ]] || { echo "model size $size" >&2; exit 2; }
if [[ ! -f "$models/.verified-$model_sha" ]]; then
  echo "$model_sha  $models/$model_file" | sha256sum --check --quiet
  touch "$models/.verified-$model_sha"
fi
sudo -n docker image inspect "$image" > /dev/null

[[ ! -e "$out" ]] || { echo "$out exists" >&2; exit 2; }
mkdir -m 700 -p "$out"
name="$prefix-$(basename "$out")"
common=(run --rm --network none --read-only --user "$(id -u):$(id -g)" --name "$name"
  --tmpfs /tmp:rw,size=256m --ulimit core=0 --device nvidia.com/gpu=all
  --mount "type=bind,src=$models,dst=/model,readonly"
  --mount "type=bind,src=$corpus,dst=/corpus.txt,readonly"
  --mount "type=bind,src=$out,dst=/out")
cleanup() { sudo -n docker rm -f "$name" > /dev/null 2>&1 || true; }
trap cleanup EXIT
{ echo "image=$image"; echo "model=$model_file sha256=$model_sha"; echo "corpus_sha256=$corpus_sha"
  echo "mode=$mode args=$*"; } > "$out/receipt.txt"

case "$mode" in
  prepare)
    bin="$1" count="$2"
    sudo -n docker "${common[@]}" --mount "type=bind,src=$bin,dst=/bin-ref,readonly" \
      --entrypoint /bin-ref/collect_reference "$image" \
      prepare "/model/$model_file" /corpus.txt /out/ids.i32 "$count" | tee "$out/stdout.txt"
    sha256sum "$out/ids.i32" | tee -a "$out/receipt.txt" ;;
  score)
    bin="$1" ids="$2" first="$3" chunk="$4" topk="$5"
    cp "$ids" "$out/ids.i32"
    sudo -n docker "${common[@]}" --mount "type=bind,src=$bin,dst=/bin-ref,readonly" \
      --env LD_LIBRARY_PATH=/app --entrypoint /bin-ref/collect_reference "$image" \
      score "/model/$model_file" /out/ids.i32 /out/run "$first" "$chunk" "$topk" \
      2>&1 | tee "$out/stdout.txt"
    sha256sum "$out/run/scores.jsonl" | tee -a "$out/receipt.txt" ;;
  bench)
    tool="$1"; shift
    sudo -n docker "${common[@]}" --entrypoint "/app/$tool" "$image" "$@" 2>&1 | tee "$out/stdout.txt" ;;
  server)
    port="$1"; shift
    # Host network for the loopback client only; the server binds 127.0.0.1.
    sudo -n docker run --rm --network host --read-only --user "$(id -u):$(id -g)" --name "$name" \
      --tmpfs /tmp:rw,size=256m --ulimit core=0 --device nvidia.com/gpu=all \
      --mount "type=bind,src=$models,dst=/model,readonly" --mount "type=bind,src=$out,dst=/out" \
      --entrypoint /app/llama-server "$image" --host 127.0.0.1 --port "$port" "$@" \
      > "$out/server.log" 2>&1 ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
