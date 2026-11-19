#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# XM8b's end-to-end A/B (prereg.json "speed"), adapted from ../m35-f11-3/run.sh and
# ../m35-d2f2c/run.sh, on one Spark with this tree's spark-native build (new) and the
# main tip's refbuild (main, MAIN_REV). Every timed mode runs under `spark-job --gpu`.
#
#   run.sh ids MODEL              the runtime's own tokenization of the M3 reference corpus
#                                 (echo, max_tokens 0) -> $D/ids-MODEL.i32 (shared job)
#   run.sh batch ARM MODEL NAME   bench.py batch, cells 1,2,4,8 (1,024-token prompts, 128
#                                 tokens, --ignore-eos, 8 slots) -> $D/out/NAME/bench.json
#   run.sh ab MODEL REPS TAG      REPS alternated pairs (main new, new main, ...)
#
# MODEL: awq (Llama 3.3 70B AWQ), gptq (Llama 3.3 70B GPTQ, act-order), mlx (Qwen3.8 Flash
# Next MLX 4-bit). The artifact's page cache and both runtimes' build trees are dropped
# (POSIX_FADV_DONTNEED, RE-057) before every server start, MemFree and Cached logged.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
f1="$here/../m35-qwen38-27b"
D="$HOME/.local/share/llmp/m35-xm8b/e2e"
store="$HOME/.local/share/llmp/artifacts"
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
main_rev="${MAIN_REV:-22bc161d}"
runtime_of() {
  case "$1" in
    new) echo "$repo/build/spark-native/src/runtime/llmp-runtime" ;;
    main) echo "$(python3 "$repo/tools/refbuild" path "$main_rev" | tail -1)/src/runtime/llmp-runtime" ;;
    *) echo "unknown arm $1" >&2; return 2 ;;
  esac
}
artifact_of() {
  case "$1" in
    awq) echo 951cb3a26afa055c2d29374a53ebdc70c3d299a84e4e24676ba4572920189f5a ;;
    gptq) echo b1e4f09504a944d6ce496b5d932ecee2500ba63b401253c7bed2fde07b7e6c07 ;;
    mlx) echo ca7235082cef409929aaef4db3f1418f0d0ca40ba8b9dba5ba2a80afb29c41ed ;;
    *) echo "unknown model $1" >&2; return 2 ;;
  esac
}
toml_of() {  # the MLX artifact's tokenizer and template (its own meta/)
  if [[ "$1" == mlx ]]; then
    local m="$store/$(artifact_of mlx)/meta"
    echo "tokenizer = \"$m/tokenizer.json\"\nchat_template = \"$m/chat_template.jinja\"\n"
  fi
}
drop() {
  python3 -I -B - "$@" << 'PY'
import os, stat, sys
dropped = 0
for root in sys.argv[1:]:
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            try:
                if not stat.S_ISREG(os.lstat(p).st_mode):
                    continue
                fd = os.open(p, os.O_RDONLY | os.O_NONBLOCK)
            except OSError:
                continue
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                dropped += 1
            finally:
                os.close(fd)
mem = {l.split(':')[0]: l.split()[1] for l in open('/proc/meminfo')}
print(f"dropped {dropped} files; MemFree {int(mem['MemFree']) // 1024} MiB, Cached {int(mem['Cached']) // 1024} MiB")
PY
}
mode="${1:?mode}"
shift
mkdir -m 700 -p "$D/out"
case "$mode" in
  ids)
    m="${1:?MODEL}"
    F1_EXTRA_TOML="$(toml_of "$m")" python3 "$f1/native.py" serve --runtime "$(runtime_of main)" \
      --store "$store" --artifact "$(artifact_of "$m")" --out "$D/tok-$m" --slots 1 --context 32768 \
      --chunk 0 --alias xm8b -- python3 -I -B -c '
import json, os, struct, sys, urllib.request
text = open(sys.argv[2], encoding="utf-8").read()[:60000]
body = {"model": "xm8b", "prompt": text, "max_tokens": 0, "echo": True, "logprobs": 0,
        "add_special_tokens": True, "return_tokens_as_token_ids": True}
req = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
r = json.loads(opener.open(req, timeout=600).read())
ids = [int(t.split(":")[1]) for t in r["choices"][0]["logprobs"]["tokens"]]
open(sys.argv[1], "wb").write(struct.pack(f"<{len(ids)}i", *ids))
print(f"{len(ids)} ids")' "$D/ids-$m.i32" "$corpus"
    rm -rf "$D/tok-$m" ;;
  batch)
    arm="${1:?ARM}" m="${2:?MODEL}" name="${3:?NAME}"
    runtime="$(runtime_of "$arm")" artifact="$(artifact_of "$m")" out="$D/out/$name"
    mkdir -m 700 -p "$out"
    drop "$store/$artifact" "$(dirname "$(dirname "$(dirname "$runtime")")")" "$repo/build/spark-native"
    F1_EXTRA_TOML="$(toml_of "$m")" python3 "$f1/native.py" serve --runtime "$runtime" --store "$store" \
      --artifact "$artifact" --out "$out/run" --slots 8 --context 16384 --chunk 0 --alias xm8b -- \
      bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$f1/bench.py" batch \
      --cells 1,2,4,8 --prompt 1024 --gen 128 --ids "$D/ids-$m.i32" --model xm8b \
      --out "$out/bench.json" --ignore-eos
    rm -rf "$out/run/data" ;;
  ab)
    m="${1:?MODEL}" reps="${2:?REPS}" tag="${3:?TAG}"
    for rep in $(seq "$reps"); do
      order="new main"
      (( rep % 2 == 0 )) && order="main new"
      for arm in $order; do
        "$0" batch "$arm" "$m" "$tag-$m-$arm-$rep" || { echo "$tag-$m-$arm-$rep: run failed"; exit 1; }
      done
    done ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
