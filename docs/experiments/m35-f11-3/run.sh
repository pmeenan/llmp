#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# F11-3's runs (README.md, prereg.json) on spark-b, over F11's gate
# (../m35-f11-llama33-70b/gate.sh) and F1's harnesses. Timed modes and both nsys
# captures run under `spark-job --gpu`; prep under `--shared`.
#
#   run.sh prep FMT [VARIANT]   import the staged checkpoint into the host's shared store
#                               (records the artifact ID in $data/artifact-FMT); FMT awq, gptq or ct;
#                               with VARIANT, `llmp import --variant VARIANT` (an import A/B,
#                               F11-4), recorded in $data/artifact-FMT-new: the new arm's artifact
#   run.sh ids                  gate.sh prompts into $data/qg (ids.i32)
#   run.sh batch ARM FMT OUT    bench.py batch (1,024-token prompts, 128 tokens, cells 1,2,4,
#                               slots 4) -> OUT/bench.json; ARM new, main or vllm
#   run.sh speed ARM FMT OUT    bench.py speed (8K prompt, 128 tokens, 3 repeats, one slot)
#   run.sh nsys ARM FMT OUT     a C4 batch run (64 tokens) under the host's nsys, CUDA only,
#                               graph nodes traced, exported to OUT/ARM.sqlite for
#                               tools/nsys_steps.py; ARM new, main or vllm (vLLM's image with
#                               the host's nsys mounted read-only, as m35-gpt-oss-120b/nsys.sh)
#
# ARM new is this tree's spark-native runtime, main the refbuild of MAIN_REV. vLLM is
# gate.sh's reference per format (v0.33.0 for AWQ, the pre-#54809 build for the act-order
# formats, RE-072). Before every server start the page cache of the artifact and the
# runtimes' build trees is dropped (POSIX_FADV_DONTNEED, RE-057).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
gate="$here/../m35-f11-llama33-70b/gate.sh"
f1="$here/../m35-qwen38-27b"
data="$HOME/.local/share/llmp/m35-f11"
qg="$data/qg"
models="$HOME/.local/share/llmp/models"
store="$HOME/.local/share/llmp/artifacts"  # one artifact a model and quant a host (rule 14)
main_rev="${MAIN_REV:-d806e2c7}"
nsys_root=/opt/nvidia/nsight-systems/2025.3.2
nsys="$nsys_root/target-linux-sbsa-armv8/nsys"
runtime_of() {
  case "$1" in
    new) echo "$repo/build/spark-native/src/runtime/llmp-runtime" ;;
    main) echo "$(python3 "$repo/tools/refbuild" path "$main_rev" | tail -1)/src/runtime/llmp-runtime" ;;
    *) echo "unknown arm $1" >&2; return 2 ;;
  esac
}
artifact_of() {  # FMT [ARM]: the arm's own import if one is recorded (F11-4), else the format's
  if [[ -n "${2:-}" && -s "$data/artifact-$1-$2" ]]; then cat "$data/artifact-$1-$2"; else cat "$data/artifact-$1"; fi
}
staged() {
  case "$1" in
    awq) echo "$models/casperhansen/llama-3.3-70b-instruct-awq@64d25562" ;;
    gptq) echo "$models/shuyuej/Llama-3.3-70B-Instruct-GPTQ@3a7f7f7d" ;;
    ct) echo "$models/RedHatAI/Llama-3.3-70B-Instruct-quantized.w4a16@da23851b" ;;
    *) echo "unknown format $1" >&2; return 2 ;;
  esac
}
vllm_image() {
  if [[ "$1" == awq ]]; then
    python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['vllm']['image_id'])" "$repo/tools/reference/images/images.json"
  else echo sha256:fc120ece0a38; fi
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
bench_args() {
  case "$1" in
    batch) echo "batch --ids $qg/ids.i32 --cells 1,2,4 --prompt 1024 --gen 128" ;;
    speed) echo "speed --ids $qg/ids.i32 --depths 8192 --gen 128 --repeats 3" ;;
    nsys) echo "batch --ids $qg/ids.i32 --cells 4 --prompt 1024 --gen 64" ;;
  esac
}
mode="${1:?mode}"
case "$mode" in
  prep)
    fmt="${2:?FMT}" variant="${3:-}" suffix="" extra=()
    [[ -n "$variant" ]] && suffix="-new" extra=(--variant "$variant")
    mkdir -m 700 -p "$data"
    log="$data/import-$fmt$suffix.log"
    "$repo/build/spark-native/src/cli/llmp" import "$(staged "$fmt")" --store "$store" "${extra[@]}" 2>&1 | tee "$log"
    grep -oE '[0-9a-f]{64}' "$log" | tail -1 > "$data/artifact-$fmt$suffix"
    echo "artifact $(cat "$data/artifact-$fmt$suffix")" ;;
  ids)
    mkdir -m 700 -p "$qg"
    "$gate" prompts "$qg" ;;
  batch | speed | nsys)
    arm="${2:?ARM}" fmt="${3:?FMT}" out="${4:?OUT}"
    slots=4; [[ "$mode" == speed ]] && slots=1
    read -r -a args <<< "$(bench_args "$mode")"
    mkdir -m 700 -p "$out"
    if [[ "$arm" == vllm ]]; then
      drop "$(staged "$fmt")"
      if [[ "$mode" != nsys ]]; then
        "$gate" vllm-bench "$out" "$fmt" "$slots" -- "${args[@]}"
        exit 0
      fi
      port=18952 name="llmp-f113-vllm-$$"
      trap 'sudo -n docker logs "$name" > "$out/vllm-server.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
      sudo -n docker run -d --name "$name" --read-only --user "$(id -u):$(id -g)" \
        --tmpfs /tmp:rw,exec,size=16g --network host --gpus all --shm-size 8g \
        -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
        -v "$out:/out" -v "$nsys_root:/nsys:ro" -v "$(staged "$fmt"):/ckpt:ro" \
        --entrypoint /nsys/target-linux-sbsa-armv8/nsys "$(vllm_image "$fmt")" \
        profile -t cuda --cuda-graph-trace=node --force-overwrite true -o /out/vllm \
        vllm serve /ckpt --served-model-name llama33 --host 127.0.0.1 --port "$port" \
        --kv-cache-dtype auto --no-enable-prefix-caching --generation-config vllm \
        --max-model-len 16384 --gpu-memory-utilization 0.6 --max-num-seqs 4 > /dev/null
      for _ in $(seq 360); do
        curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null && break
        [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$name")" == true ]] || { sudo -n docker logs "$name" 2>&1 | tail -30 >&2; exit 1; }
        sleep 5
      done
      python3 "$f1/bench.py" "${args[@]}" --model llama33 --api llmp --base "http://127.0.0.1:$port" \
        --out "$out/bench.json"
      sudo -n docker kill --signal=SIGINT "$name" > /dev/null
      for _ in $(seq 600); do [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null)" == true ]] || break; sleep 1; done
      report="$out/vllm"
    else
      runtime="$(runtime_of "$arm")" artifact="$(artifact_of "$fmt" "$arm")"
      drop "$store/$artifact" "$(dirname "$(dirname "$(dirname "$runtime")")")" "$repo/build/spark-native"
      if [[ "$mode" == nsys ]]; then
        wrapper="$out/llmp-runtime-nsys"
        printf '#!/bin/bash\nexec "%s" profile -t cuda --cuda-graph-trace=node --force-overwrite true -o "%s" "%s" "$@"\n' \
          "$nsys" "$out/$arm" "$runtime" > "$wrapper"
        chmod 700 "$wrapper"
        runtime="$wrapper"
      fi
      python3 "$f1/native.py" serve --runtime "$runtime" --store "$store" --artifact "$artifact" \
        --out "$out/run" --slots "$slots" --context 16384 --chunk 0 --alias llama33 -- \
        bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$f1/bench.py" "${args[@]}" \
        --model llama33 --out "$out/bench.json"
      [[ "$mode" == nsys ]] || exit 0
      for _ in $(seq 120); do [[ -s "$out/$arm.nsys-rep" ]] && break; sleep 1; done
      report="$out/$arm"
    fi
    "$nsys" export --type sqlite --force-overwrite true -o "$report.sqlite" "$report.nsys-rep"
    rm -f "$report.nsys-rep" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
