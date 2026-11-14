#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# One supervised `spark-job --gpu` job of slice J3 (README.md, prereg-j3.json).
# Every mode prints the prereg's SHA-256 first (and the binaries' where they run).
#
#   job.sh ids OUT                  J2's speed IDs (the M3 corpus's first 24,576 IDs), OUT/ids.i32
#   job.sh speed MODEL CELL OUT ORDER [ARGS...]
#                                   bench.py batch per arm in ORDER (main,j3 or j3,main) at
#                                   CELL L (context 32,768, 4 slots, 16,384-ID prompts, C1/2/4)
#                                   or W (context 8,192, 8 slots, 1,024-ID prompts, C1/2/4/8)
#                                   or L1 (cell L's C1 only, the rerun of ruling 2)
#                                   or M (context 32,768, 8 slots, mixed.py: C8 of 2K..16K IDs);
#                                   ARGS go to arms.py (e.g. --history-rows 0)
#   job.sh startup MODEL CONTEXT SLOTS OUT   each arm started and stopped (admission)
#   job.sh test REGEX [ENV=V...]    the GPU/models tests matching REGEX, with ENV set
#
# MODEL is gemma26 or gemma31. LLMP_J3_MAIN names main's runtime (default the refbuild of
# f8154cac); LLMP_J3_IDS the IDs (default ~/.local/share/llmp/m35-j3/ids.i32).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
j2="$here/../m35-j2-gemma4-joined"
j3rt="$repo/build/spark-native/src/runtime/llmp-runtime"
mainrt="${LLMP_J3_MAIN:-$(python3 "$repo/tools/refbuild" path f8154cac)/src/runtime/llmp-runtime}"
store="${LLMP_TEST_V1_STORE:-$HOME/.local/share/llmp/artifacts}"
ids="${LLMP_J3_IDS:-$HOME/.local/share/llmp/m35-j3/ids.i32}"
mode="${1:?mode}"
shift
sha256sum "$here/prereg-j3.json" "$here/prereg-j3-v2.json"
model_args() {
  case "$1" in
    gemma26) echo "--artifact a1f1c523b126353f0d186dff0602f91651b05d65118006ed48958ae4f275e9e1 --alias gemma26" ;;
    gemma31) echo "--artifact 090809981d2909085798273e665a0db58351a8e6029b13bc04ced857c9130943 --alias gemma31" ;;
    *) echo "model is gemma26 or gemma31" >&2; exit 2 ;;
  esac
}
case "$mode" in
  ids)
    exec bash "$j2/job.sh" ids "${1:?OUT}" ;;
  speed)
    m="${1:?MODEL}" cell="${2:?CELL}" out="${3:?OUT}" order="${4:?ORDER}"
    shift 4
    case "$cell" in
      L) geometry="--context 32768 --slots 4" bench="--prompt 16384 --gen 64 --cells 1,2,4" ;;
      W) geometry="--context 8192 --slots 8" bench="--prompt 1024 --gen 128 --cells 1,2,4,8" ;;
      M) geometry="--context 32768 --slots 8" ;;
      L1) geometry="--context 32768 --slots 4" bench="--prompt 16384 --gen 64 --cells 1" ;;
      *) echo "cell is L, L1, W or M" >&2; exit 2 ;;
    esac
    case "$cell" in
      M) client="$here/mixed.py" bench="--cells 8 --gen 64" ;;
      *) client="$j2/../m35-qwen38-27b/bench.py" ;;
    esac
    sha256sum "$mainrt" "$j3rt"
    # shellcheck disable=SC2046,SC2086
    exec python3 "$here/arms.py" --main "$mainrt" --j3 "$j3rt" --store "$store" $(model_args "$m") \
      $geometry --out "$out" --arms "$order" "$@" -- \
      bash -c 'if [ "${0##*/}" = mixed.py ]; then exec python3 "$0" --ids "$1" '"$bench"'; fi
        exec python3 "$0" batch --api llmp --base "$LLMP_BASE" --model "$LLMP_MODEL" --ids "$1" '"$bench"' --out "$LLMP_ARM_OUT/bench.json"' \
      "$client" "$ids" ;;
  startup)
    m="${1:?MODEL}" context="${2:?CONTEXT}" slots="${3:?SLOTS}" out="${4:?OUT}"
    sha256sum "$mainrt" "$j3rt"
    # shellcheck disable=SC2046
    exec python3 "$here/arms.py" --main "$mainrt" --j3 "$j3rt" --store "$store" $(model_args "$m") \
      --context "$context" --slots "$slots" --out "$out" --arms main,j3 --startup-only ;;
  test)
    regex="${1:?REGEX}"
    shift
    cd "$repo"
    exec env "$@" ~/.local/bin/mise run test -- spark-native -- -R "$regex" -L 'gpu|models' -V ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
