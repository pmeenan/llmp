#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# The D-gate of the Qwen3.8-27B MTP drafter (README.md), on spark-b under
# `spark-job` (--gpu for every mode that loads weights). The IDs are F1's
# (docs/experiments/m35-qwen38-27b: the GGUF tokenizer's, no BOS). MTP_QUANT
# (Q4_0, Q8_0 or BF16) picks the drafter file of the reference modes.
#
#   mtp.sh compile   OUT        builds mtp_logits.cc with the pinned SDK against the release's
#                               captured headers and libraries (as F1's run.sh compile), the
#                               source copied beside the binary for logits.py's driver_sha256
#   mtp.sh prompts   OUT        prompts-short.json (1,024 IDs) and prompts-depth.json (9,216)
#   mtp.sh reference OUT PHASE BIN [TAG DUMPER_ARGS...]
#                               mtp_logits in the pinned llmp-llamacpp-reference image through
#                               logits.py's llamacpp driver (default 512-row batches, flash
#                               attention on); with TAG, a variant written to
#                               reference-PHASE-TAG.jsonl
#   mtp.sh native    OUT PHASE STORE TARGET DRAFTER [CHUNK [TAG]]
#                               benchmarks/mtp_teacher_forced.cc (llmp_mtp_teacher_forced, this
#                               tree's spark-native build) over the phase's IDs, CHUNK-row
#                               chunks (default 512), wrapped as native-PHASE[-TAG].jsonl
#   mtp.sh llama     OUT SPEC SLOTS CONTEXT -- SPEC_PY_ARGS...
#                               llama-server of the pinned image on loopback (all layers on the
#                               GPU, flash attention, F16 K/V, SLOTS sequences, /metrics), with
#                               SPEC=1 the drafter (-md, --spec-type draft-mtp, three drafts, its
#                               default), then spec.py SPEC_PY_ARGS against it (--base added)
#   mtp.sh compare   OUT CAND REF BOUNDS REPORT
#                               logits.py compare, the bounds file's SHA-256 first
set -euo pipefail
umask 077
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
data="${LLMP_MTP_DATA:-$HOME/.local/share/llmp/m35-f1}"
scratch="$HOME/.local/share/llmp/llama-reference-v060"
sdk="$HOME/.local/share/llmp/sdk/aarch64-c09daba6ac31edee"
models="${LLMP_MTP_MODELS:-$HOME/.local/share/llmp/models/ggml-org/Qwen3.8-27B-GGUF@71bc7b62}"
rev="ggml-org/Qwen3.8-27B-GGUF@71bc7b627595dc8a91039addd9c791ae548d6747"
target_sha=c600de0300ae8a0eb3a6c0b8b5561b8b96f16bd2c863c2a66c42de29d391a747
# The drafter's quantization (MTP_QUANT, default Q4_0): its file and the
# archive manifest's SHA-256.
case "${MTP_QUANT:-Q4_0}" in
  Q4_0) mtp_sha=c5be331f82fb61f5304adfa00ccd60c6743c8ce52255d66fa863446231d49ba4 ;;
  Q8_0) mtp_sha=6447a4e9d29fa6eba89ed508b2127b0803f91bac3ec6cec725fa209f2c3d309d ;;
  BF16) mtp_sha=6131b1d21cbc2c7341132ba02f11035a47e9602fb17b7664556c8cbf88785fdc ;;
  *) echo "unknown MTP_QUANT ${MTP_QUANT}" >&2; exit 2 ;;
esac
mtp_file="mtp-Qwen3.8-27B-${MTP_QUANT:-Q4_0}.gguf"
img() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp'][sys.argv[2]])" \
  "$ref/images/images.json" "$1"; }
mode="${1:?mode}" out="${2:?OUT}"
shift 2
case "$mode" in
  compile)
    [[ ! -e "$out" ]] || { echo "$out exists" >&2; exit 2; }
    mkdir -m 700 -p "$out"
    "$sdk/bin/clang++" --version > "$out/compiler.txt"
    "$sdk/bin/clang++" --target=aarch64-linux-gnu -march=armv8-a \
      --gcc-install-dir="$sdk/gcc/aarch64-linux-gnu/lib/gcc/aarch64-linux-gnu/16" \
      -std=c++23 -O2 -Wall -Wextra -Werror -static-libstdc++ -static-libgcc \
      -I"$scratch/headers/include" -I"$scratch/headers/ggml/include" \
      "$ref/mtp_logits.cc" \
      -L"$scratch/image-closure1/lib" -Wl,-rpath,/app -Wl,--allow-shlib-undefined \
      -lllama -lggml -lggml-base -o "$out/mtp_logits"
    cp "$ref/mtp_logits.cc" "$out/mtp_logits.cc"
    sha256sum "$out/mtp_logits.cc" "$out/mtp_logits" | tee "$out/binaries.sha256" ;;
  prompts)
    mkdir -p "$out"
    python3 -I -B - "$data/ids1/ids.i32" "$out" << 'PY'
import json, struct, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
out = pathlib.Path(sys.argv[2])
for name, count in (("short", 1024), ("depth", 9216)):
    (out / f"ids-{name}.json").write_text(json.dumps({name: ids[:count]}))
PY
    for p in short depth; do
      python3 -I -B "$ref/logits.py" prompts --ids-json "$out/ids-$p.json" --out "$out/prompts-$p.json" \
        --source "m3-reference-corpus.txt (55381941...), GGUF tokenizer via llama.cpp v0.6.0, no BOS, first IDs"
    done
    sha256sum "$out"/prompts-*.json ;;
  reference)
    phase="${1:?PHASE}" bin="${2:?BIN}"
    shift 2
    suffix="" dumper=(--n-batch 512 --flash-attn on)
    if [[ $# -gt 0 ]]; then suffix="-$1"; shift; dumper=("$@"); fi
    for f in "Qwen3.8-27B-Q4_K_M.gguf:$target_sha" "$mtp_file:$mtp_sha"; do
      name="${f%%:*}" sha="${f##*:}"
      if [[ ! -f "$models/.verified-$sha" ]]; then
        echo "$sha  $models/$name" | sha256sum --check --quiet
        touch "$models/.verified-$sha"
      fi
    done
    sha256sum "$bin/mtp_logits" "$bin/mtp_logits.cc"
    image_id=$(img image_id)
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all \
      -v "$out:/out" -v "$ref:/llmp:ro" -v "$models:/ckpt:ro" -v "$bin:/bin-mtp:ro" "$image_id" \
      python3 -I -B /llmp/logits.py llamacpp --binary /bin-mtp/mtp_logits \
      --model /ckpt/Qwen3.8-27B-Q4_K_M.gguf --prompts "/out/prompts-$phase.json" --top-k 20 \
      --engine-pin "$(img source_pin) draft-mtp" \
      --checkpoint "$rev/Qwen3.8-27B-Q4_K_M.gguf+$mtp_file" --image "$(img tag)@$image_id" \
      --out "/out/reference-$phase$suffix.jsonl" -- --mtp "/ckpt/$mtp_file" "${dumper[@]}"
    sha256sum "$out/reference-$phase$suffix.jsonl" ;;
  native)
    phase="${1:?PHASE}" store="${2:?STORE}" target="${3:?TARGET}" drafter="${4:?DRAFTER}"
    chunk="${5:-512}" suffix="${6:+-$6}"
    bin="$repo/build/spark-native/benchmarks/llmp_mtp_teacher_forced"
    sha256sum "$bin" "$repo/benchmarks/mtp_teacher_forced.cc"
    work="$out/native-$phase$suffix-run"
    mkdir -m 700 "$work"
    python3 -I -B - "$out/prompts-$phase.json" "$work/ids.i32" << 'PY'
import json, pathlib, struct, sys
doc = json.loads(pathlib.Path(sys.argv[1]).read_text())["documents"]
assert len(doc) == 1
ids = doc[0]["ids"]
pathlib.Path(sys.argv[2]).write_bytes(struct.pack(f"<{len(ids)}i", *ids))
PY
    "$bin" "$store" "$target" "$drafter" "$work/ids.i32" "$work/rows.jsonl" "$chunk" 20 10240 \
      | tee "$work/settings.json"
    python3 -I -B - "$ref" "$out/prompts-$phase.json" "$work/rows.jsonl" "$work/settings.json" \
      "$out/native-$phase$suffix.jsonl" "$repo/benchmarks/mtp_teacher_forced.cc" \
      "llmp_mtp_teacher_forced $(sha256sum "$bin" | cut -c1-64)" "$rev/$mtp_file" << 'PY'
import json, pathlib, sys
sys.path.insert(0, sys.argv[1])
import logits as lg
prompts, sha = lg.load_prompts(sys.argv[2])
ids = prompts["documents"][0]["ids"]
settings = json.loads(pathlib.Path(sys.argv[4]).read_text().strip().splitlines()[-1])
w = lg.DumpWriter(sys.argv[5], engine="llmpalooza", engine_pin=sys.argv[7], checkpoint=sys.argv[8],
                  image=None, top_k=20, prompts_sha256=sha, settings=settings, drivers=[sys.argv[6]])
try:
    for line in open(sys.argv[3]):
        row = json.loads(line)
        if row["target"] != ids[row["position"]]:
            raise lg.Refused(f"position {row['position']}: another token")
        w.row(0, row["position"], row["target"], row["target_logprob"], [(i, v) for i, v in row["top"]])
finally:
    w.close()
PY
    sha256sum "$out/native-$phase$suffix.jsonl" ;;
  llama)
    spec="${1:?SPEC}" slots="${2:?SLOTS}" context="${3:?CONTEXT}"
    shift 3; [[ "${1:-}" == -- ]] && shift
    mkdir -p "$out"
    port=18938 name="llmp-p2a-$(basename "$out")"
    args=(-m "/model/Qwen3.8-27B-Q4_K_M.gguf" -ngl 999 -fa on -ctk f16 -ctv f16 -c "$context"
          -np "$slots" --metrics --jinja)
    if [[ "$spec" == 1 ]]; then
      args+=(-md "/model/$mtp_file" -ngld 999 --spec-type draft-mtp --spec-draft-n-max 3)
    fi
    echo "llama-server ${args[*]}" | tee "$out/server-args.txt"
    sudo -n docker run --rm --network host --read-only --user "$(id -u):$(id -g)" --name "$name" \
      --tmpfs /tmp:rw,size=256m --ulimit core=0 --device nvidia.com/gpu=all \
      --mount "type=bind,src=$models,dst=/model,readonly" \
      --entrypoint /app/llama-server "$(img image_id)" --host 127.0.0.1 --port "$port" "${args[@]}" \
      > "$out/server.log" 2>&1 &
    server=$!
    trap 'sudo -n docker rm -f "$name" > /dev/null 2>&1 || true; wait $server || true' EXIT
    for _ in $(seq 600); do
      curl -sf "http://127.0.0.1:$port/health" > /dev/null && break
      kill -0 $server 2> /dev/null || { echo "server exited" >&2; tail -20 "$out/server.log"; exit 1; }
      sleep 1
    done
    python3 -I -B "$here/spec.py" "$@" --base "http://127.0.0.1:$port" ;;
  compare)
    cand="${1:?CAND}" reference="${2:?REF}" bounds="${3:?BOUNDS}" report="${4:?REPORT}"
    sha256sum "$bounds"
    python3 -I -B "$ref/logits.py" compare --candidate "$cand" --reference "$reference" \
      --bounds "$bounds" --report "$report" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
