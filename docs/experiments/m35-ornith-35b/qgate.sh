#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Step 2 of the Q-gate with R0's tooling (tools/reference/logits.py,
# docs/reference-comparisons.md "The Q-gate's logit dumps"), on spark-b under
# `spark-job --gpu`. The IDs are the GGUF tokenizer's (run.sh prepare: the
# reference's own tokenizer), no BOS; phase short = the first 1,024, phase
# depth = the first 9,216, every position scored.
#
#   qgate.sh prompts   OUT          the two prompts files from ids1/ids.i32
#   qgate.sh reference OUT PHASE [TAG DUMPER_ARGS...]
#                                   llamacpp_logits in the pinned reference image (default
#                                   512-row batches, flash attention on); with TAG, a variant
#                                   (other dumper arguments) written to reference-PHASE-TAG.jsonl
#   qgate.sh native    OUT PHASE [CHUNK]
#                                   llmp-runtime (CHUNK-row prefill chunks, default 512, F16 K/V),
#                                   the openai driver; another CHUNK writes native-PHASE-cCHUNK.jsonl
#   qgate.sh compare   OUT PHASE [TAG]
#                                   logits.py compare of native-PHASE[TAG].jsonl against bounds-PHASE.json,
#                                   once for each of the five reference geometries (all must pass)
#   qgate.sh final     OUT          the governing run: the bounds' and runtime's SHA-256 first, then
#                                   fresh native short and depth dumps (native-PHASE-final.jsonl)
#                                   compared with every reference geometry
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
data="$HOME/.local/share/llmp/m35-f2"
models="$HOME/.local/share/llmp/models/ornith-ai/Ornith-1.5-35B-A3B-GGUF@12393612"
ckpt="ornith-ai/Ornith-1.5-35B-A3B-GGUF@12393612fd4f730ff5aadc23e9b8f9648aa49ceb/Ornith-1.5-35B-Q4_K_M.gguf"
artifact="${LLMP_QG_ARTIFACT:-4eb3be32b031e9f338aa94c8484ce8b0f30a7ae1216d05174699f16d804d1efb}"
bounds_dir="$here"
image_id=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['image_id'])" "$ref/images/images.json")
image_tag=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['tag'])" "$ref/images/images.json")
pin=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['source_pin'])" "$ref/images/images.json")
mode="${1:?mode}" out="${2:?OUT}" phase="${3:-}"
shift 3 2> /dev/null || shift $#
mkdir -p "$out"
case "$mode" in
  prompts)
    python3 -I -B - "$data/ids1/ids.i32" "$out" << 'EOF'
import json, struct, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
out = pathlib.Path(sys.argv[2])
for name, count in (("short", 1024), ("depth", 9216)):
    (out / f"ids-{name}.json").write_text(json.dumps({name: ids[:count]}))
EOF
    for p in short depth; do
      python3 -I -B "$ref/logits.py" prompts --ids-json "$out/ids-$p.json" --out "$out/prompts-$p.json" \
        --source "m3-reference-corpus.txt (55381941...), GGUF tokenizer via llama.cpp v0.6.0, no BOS, first IDs"
    done
    sha256sum "$out"/prompts-*.json ;;
  reference)
    suffix="" dumper=(--n-batch 512 --n-ubatch 512 --flash-attn on)
    if [[ $# -gt 0 ]]; then suffix="-$1"; shift; dumper=("$@"); fi
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all \
      -v "$out:/out" -v "$ref:/llmp:ro" -v "$models:/ckpt:ro" "$image_id" \
      python3 -I -B /llmp/logits.py llamacpp --binary /opt/llmp-reference/llamacpp_logits \
      --model /ckpt/Ornith-1.5-35B-Q4_K_M.gguf --prompts "/out/prompts-$phase.json" --top-k 20 \
      --engine-pin "$pin" --checkpoint "$ckpt" --image "$image_tag@$image_id" \
      --out "/out/reference-$phase$suffix.jsonl" -- "${dumper[@]}"
    sha256sum "$out/reference-$phase$suffix.jsonl" ;;
  native)
    chunk="${1:-512}" suffix="${2:-}"
    [[ "$chunk" == 512 || -n "$suffix" ]] || suffix="-c$chunk"
    python3 "$here/native.py" serve --runtime "$repo/build/spark-native/src/runtime/llmp-runtime" \
      --store "$data/store" --artifact "$artifact" --out "$out/native-$phase$suffix-run" --slots 1 \
      --context 10240 --chunk "$chunk" -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$out/prompts-$phase.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$repo/build/spark-native/src/runtime/llmp-runtime" | cut -c1-64)" \
      --checkpoint "$ckpt" --out "$out/native-$phase$suffix.jsonl"
    sha256sum "$out/native-$phase$suffix.jsonl" ;;
  compare)
    # TAG selects a native dump (native-PHASE-TAG.jsonl); every one of the five
    # reference geometries is a comparison, all of which must pass (bounds-PHASE.json).
    tag="${1:-}" status=0
    for g in "" -b8 -b64 -b2048 -fa0; do
      python3 -I -B "$ref/logits.py" compare --candidate "$out/native-$phase$tag.jsonl" \
        --reference "$out/reference-$phase$g.jsonl" --bounds "$bounds_dir/bounds-$phase.json" \
        --report "$out/compare-$phase$tag${g:--b512}.json" --json > /dev/null || status=$?
      python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],sys.argv[3],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),'hard',r['hard_mismatches'],'near',r['near_tie_mismatches'])" "$out/compare-$phase$tag${g:--b512}.json" "$phase$tag" "ref${g:--b512}"
    done
    exit $status ;;
  final)
    sha256sum "$bounds_dir/bounds-short.json" "$bounds_dir/bounds-depth.json" \
      "$repo/build/spark-native/src/runtime/llmp-runtime"
    status=0
    for p in short depth; do
      "$0" native "$out" "$p" 512 -final
      "$0" compare "$out" "$p" -final || status=$?
    done
    exit $status ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
