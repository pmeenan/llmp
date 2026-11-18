#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# F11-2d's end-to-end runs (README.md, prereg.json) on spark-b, over F11's gate
# (../m35-f11-llama33-70b/gate.sh) and its artifacts. Every timed mode runs under
# `spark-job --gpu`; quality under `--gpu-functional`.
#
#   run.sh batch ARM FMT OUT    bench.py batch (1,024-token prompts, 128 tokens, cells 1,2,4,
#                               slots 4) -> OUT/bench.json
#   run.sh speed ARM FMT OUT    bench.py speed (8K prompt, 128 tokens, 3 repeats, one slot)
#   run.sh quality FMT OUT      the new runtime at prefill chunk 16 (every linear a decode
#                               product), both phases, then gate.sh quality against F11's
#                               FP32 truth and vLLM's three geometries (qg)
#   run.sh mlx-ids OUT          OUT/count.i32: the counting IDs for the MLX cells
#   run.sh mlx KIND ARM OUT IDS Qwen3.8 Flash Next MLX 4-bit, KIND batch or speed
#
# ARM is new (this tree's spark-native runtime) or main (the main refbuild, MAIN_REV).
# FMT is awq, gptq or ct. Before every server start the page cache of the artifact and
# both runtimes' build trees is dropped (POSIX_FADV_DONTNEED, RE-057), and MemFree and
# Cached are logged.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
gate="$here/../m35-f11-llama33-70b/gate.sh"
data="$HOME/.local/share/llmp/m35-f11"
qg="$data/qg"
main_rev="${MAIN_REV:-fca24820}"
f1="$repo/docs/experiments/m35-qwen38-27b"
store="$HOME/.local/share/llmp/artifacts"
# MLX_ARTIFACT and MLX_ASSETS override the artifact and its tokenizer/template directory
# (F11-3: the stable ID after D-138 and the artifact's own meta/, the checkpoint not staged).
mlx="${MLX_ARTIFACT:-9d322a6d0479bceb8152a3b4005f46c5bd59f469d6cf52eda24f67dad5887049}"
mq="${MLX_ASSETS:-$HOME/.local/share/llmp/models/Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa80}"
mlx_toml="tokenizer = \"$mq/tokenizer.json\"\nchat_template = \"$mq/chat_template.jinja\"\n"
runtime_of() {
  case "$1" in
    new) echo "$repo/build/spark-native/src/runtime/llmp-runtime" ;;
    main) echo "$(python3 "$repo/tools/refbuild" path "$main_rev" | tail -1)/src/runtime/llmp-runtime" ;;
    *) echo "unknown arm $1" >&2; return 2 ;;
  esac
}
artifact_of() {
  case "$1" in
    awq) echo 0557d273c8277ae4a568cda7e0befd966e56051e9ad91cb0e8d165bd2833054b ;;
    gptq) echo 987138d02a7a845e1671b898b96ae18e4704b29509b462554f16dd536453bce4 ;;
    ct) echo f2e99c29dd1fd4b77fe346f133c5e701ebb117a92c459ae82ed5b2d2a8158567 ;;
    *) echo "unknown format $1" >&2; return 2 ;;
  esac
}
drop() {
  python3 -I -B - "$@" << 'PY'
import os, stat, sys
dropped = 0
for root in sys.argv[1:]:
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            try:  # regular files only: a test's FIFO (RE-081) blocks a plain open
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
case "$mode" in
  batch | speed)
    arm="${2:?ARM}" fmt="${3:?FMT}" out="${4:?OUT}"
    runtime="$(runtime_of "$arm")" artifact="$(artifact_of "$fmt")"
    mkdir -m 700 -p "$out"
    drop "$data/store/$artifact" "$(dirname "$(dirname "$(dirname "$runtime")")")" "$repo/build/spark-native"
    if [[ "$mode" == batch ]]; then
      F11_RUNTIME="$runtime" "$gate" native-bench "$out" "$artifact" 4 -- batch --ids "$qg/ids.i32" \
        --cells 1,2,4 --prompt 1024 --gen 128
    else
      F11_RUNTIME="$runtime" "$gate" native-bench "$out" "$artifact" 1 -- speed --ids "$qg/ids.i32" \
        --depths 8192 --gen 128 --repeats 3
    fi ;;
  quality)
    fmt="${2:?FMT}" out="${3:?OUT}"
    artifact="$(artifact_of "$fmt")"
    mkdir -m 700 -p "$out"
    for f in "$qg"/reference-*-"$fmt"-*.jsonl "$qg"/truth-*-"$fmt".jsonl "$qg"/prompts-*.json; do
      ln -sf "$f" "$out/"
    done
    drop "$data/store/$artifact"
    CHUNK=16 F11_RUNTIME="$(runtime_of new)" "$gate" native "$out" "$fmt" "$artifact"
    "$gate" quality "$out" "$fmt" ;;
  mlx-ids)
    export F1_EXTRA_TOML="$mlx_toml"
    # The counting-sequence ID file of F11-2b's MLX speed cells (its prereg addendum b):
    # the runtime's own tokenization of "1, 2, ..., 4000" (echo, max_tokens 0).
    out="${2:?OUT}"
    mkdir -m 700 -p "$out"
    python3 "$f1/native.py" serve --runtime "$(runtime_of main)" --store "$store" --artifact "$mlx" \
      --out "$out/tok" --slots 1 --context 32768 --chunk 0 --alias qwen -- \
      python3 -I -B -c '
import json, os, struct, sys, urllib.request
text = ", ".join(str(i) for i in range(1, 4001))
body = {"model": "qwen", "prompt": text, "max_tokens": 0, "echo": True, "logprobs": 0,
        "add_special_tokens": False, "return_tokens_as_token_ids": True}
req = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
r = json.loads(opener.open(req, timeout=600).read())
ids = [int(t.split(":")[1]) for t in r["choices"][0]["logprobs"]["tokens"]]
open(sys.argv[1], "wb").write(struct.pack(f"<{len(ids)}i", *ids))
print(f"{len(ids)} ids")' "$out/count.i32" ;;
  mlx)
    # Qwen3.8 Flash Next MLX 4-bit: bench.py batch (cells 1,2,4) or speed (8K) over the
    # counting IDs with --ignore-eos (F11-2b's MLX cells).
    export F1_EXTRA_TOML="$mlx_toml"
    kind="${2:?batch|speed}" arm="${3:?ARM}" out="${4:?OUT}" ids="${5:?IDS}"
    runtime="$(runtime_of "$arm")"
    mkdir -m 700 -p "$out"
    drop "$store/$mlx" "$(dirname "$(dirname "$(dirname "$runtime")")")" "$repo/build/spark-native"
    if [[ "$kind" == batch ]]; then slots=4 args=(batch --cells 1,2,4 --prompt 1024 --gen 128)
    else slots=1 args=(speed --depths 8192 --gen 128 --repeats 3); fi
    python3 "$f1/native.py" serve --runtime "$runtime" --store "$store" --artifact "$mlx" \
      --out "$out/run" --slots "$slots" --context 16384 --chunk 0 --alias qwen -- \
      bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$f1/bench.py" "${args[@]}" \
      --ids "$ids" --model qwen --out "$out/bench.json" --ignore-eos ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
