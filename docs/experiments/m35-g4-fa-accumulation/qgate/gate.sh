#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# G4's pin re-qualification Q-gate (../prereg-pins.json): Gemma 3 4B QAT Q4_0,
# Gemma 4 31B UD-Q4_K_XL and 26B-A4B UD-Q4_K_M (and, amendment 1, Gemma 2 2B Q8_0), short phase (1,024 IDs),
# native (patch 0022's runtime and main's, the control) against llama.cpp's
# five geometries, through F1's scripts (../../m35-qwen38-27b/) and F16's
# bound rule. On a Spark under `spark-job --gpu`; data under
# ~/.local/share/llmp/m35-g4/qg-MODEL (outside Git).
#
#   gate.sh MODEL ids                 run.sh prepare (the GGUF's tokenizer, 4,096 IDs)
#   gate.sh MODEL prompts             prompts-short.json
#   gate.sh MODEL reference           the five reference geometries
#   gate.sh MODEL bounds              bounds-short-MODEL.json (refuses to overwrite)
#   gate.sh MODEL native ARM RUNTIME  native-short-ARM.jsonl
#   gate.sh MODEL compare ARM         against all five geometries; exit 1 on a failure
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../../.." && pwd)"
f1="$repo/docs/experiments/m35-qwen38-27b"
ref="$repo/tools/reference"
model="${1:?MODEL}" mode="${2:?mode}"
shift 2
m="$HOME/.local/share/llmp/models"
case "$model" in
  gemma3) export LLMP_QG_MODELS="$m/ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d0"
          export LLMP_QG_MODEL_FILE=gemma-3-4b-it-qat-Q4_0.gguf
          export LLMP_QG_MODEL_SHA=ee91c3e7a4ab95d8c95672f9fcb58bf236b257e9f217966bcf53a5a6df4ab49a
          export LLMP_QG_MODEL_SIZE=2526080992
          export LLMP_QG_CKPT=ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d0/gemma-3-4b-it-qat-Q4_0.gguf
          artifact=c159ad66b16edfe5acbe73eb1129656373824ce34ff5ffc2b5f7c9d8681efa25 ;;
  gemma31) export LLMP_QG_MODELS="$m/unsloth/gemma-4-31B-it-GGUF@c1ac76e9"
           export LLMP_QG_MODEL_FILE=gemma-4-31B-it-UD-Q4_K_XL.gguf
           export LLMP_QG_MODEL_SHA=9e92cb6236044c6a9870af406029c74a76e0571c157a6f95df724dcc8c7a1575
           export LLMP_QG_MODEL_SIZE=18822970304
           export LLMP_QG_CKPT=unsloth/gemma-4-31B-it-GGUF@c1ac76e9/gemma-4-31B-it-UD-Q4_K_XL.gguf
           artifact=090809981d2909085798273e665a0db58351a8e6029b13bc04ced857c9130943 ;;
  gemma26) export LLMP_QG_MODELS="$m/unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48"
           export LLMP_QG_MODEL_FILE=gemma-4-26B-A4B-it-UD-Q4_K_M.gguf
           export LLMP_QG_MODEL_SHA=f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f
           export LLMP_QG_MODEL_SIZE=16947541728
           export LLMP_QG_CKPT=unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf
           artifact=a1f1c523b126353f0d186dff0602f91651b05d65118006ed48958ae4f275e9e1 ;;
  gemma2) export LLMP_QG_MODELS="$m/bartowski/gemma-2-2b-it-GGUF@855f67ca"
          export LLMP_QG_MODEL_FILE=gemma-2-2b-it-Q8_0.gguf
          export LLMP_QG_MODEL_SHA=2d448a9aab894b8e8e18168cf3f490cb9f65632222f29f93514ac9ecc754debe
          export LLMP_QG_MODEL_SIZE=2784495456
          export LLMP_QG_CKPT=bartowski/gemma-2-2b-it-GGUF@855f67ca/gemma-2-2b-it-Q8_0.gguf
          artifact=151bedf7db2629c33283bfc66fd4c567a1f45492d8bf661758745a4f9928e1de ;;
  *) echo "unknown model $model" >&2; exit 2 ;;
esac
context=10240
[[ "$model" == gemma2 ]] && context=8192  # gemma2 serves at most 8,192
export LLMP_QG_DATA="$HOME/.local/share/llmp/m35-g4"
export LLMP_QG_PREFIX=llmp-g4
export LLMP_QG_ALIAS="$model"
out="$LLMP_QG_DATA/qg-$model"
store="$HOME/.local/share/llmp/u2-v1-artifacts"
geoms=("" -b8 -b64 -b2048 -faoff)
mkdir -p "$out"
case "$mode" in
  ids) "$f1/run.sh" prepare "$out/ids1" "$HOME/.local/share/llmp/m35-f16/bin" 4096 ;;
  prompts)
    LLMP_QG_DATA="$out" "$f1/qgate.sh" prompts "$out" ;;
  reference)
    "$f1/qgate.sh" reference "$out" short
    "$f1/qgate.sh" reference "$out" short b8 --n-batch 8 --n-ubatch 8 --flash-attn on
    "$f1/qgate.sh" reference "$out" short b64 --n-batch 64 --n-ubatch 64 --flash-attn on
    "$f1/qgate.sh" reference "$out" short b2048 --n-batch 2048 --n-ubatch 2048 --flash-attn on
    "$f1/qgate.sh" reference "$out" short faoff --n-batch 512 --n-ubatch 512 --flash-attn off ;;
  bounds)
    target="$here/bounds-short-$model.json"
    [[ ! -e "$target" ]] || { echo "$target exists: bounds are never rewritten" >&2; exit 2; }
    python3 -I -B "$f1/variance.py" --all-pairs --json "$out/variance-short.json" \
      "$out/reference-short.jsonl" "$out/reference-short-b8.jsonl" "$out/reference-short-b64.jsonl" \
      "$out/reference-short-b2048.jsonl" "$out/reference-short-faoff.jsonl"
    python3 -I -B - "$out" "$target" "$model" << 'PY'
import json, math, pathlib, sys
out, target, model = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
pairs = json.loads((out / "variance-short.json").read_text())["pairs"]
assert len(pairs) == 20 and all(p["targets"] == 1023 for p in pairs)
hard = max(len(p["hard"]) for p in pairs)
mean = max(p["mean_abs_nll_diff"] for p in pairs)
ppl = max(abs(p["ppl_delta_pct"]) for p in pairs)
bounds = {"expected_targets": 1023, "near_tie": 0.5, "max_hard_mismatches": max(1, 3 * hard),
          "max_abs_ppl_delta_pct": max(2.0, round(2 * ppl, 4)),
          "max_mean_abs_nll_diff": math.ceil(mean * 1.25 * 1000) / 1000}
note = (f"G4 pin re-qualification ({model}, short), from llama.cpp's own five-geometry spread "
        f"before any native run (F16's rule): worst hard {hard}, mean |dNLL| {mean:.5f}, |PPL change| {ppl:.4f}%.")
target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds}, indent=1) + "\n")
print(target.name, bounds)
PY
    sha256sum "$target" ;;
  native)
    arm="${1:?ARM}" runtime="${2:?RUNTIME}"
    rm -rf "$out/native-short-$arm-run"
    python3 "$f1/native.py" serve --runtime "$runtime" --store "$store" --artifact "$artifact" \
      --out "$out/native-short-$arm-run" --slots 1 --context "$context" --chunk 512 --alias "$model" -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$out/prompts-short.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$runtime" | cut -c1-64)" \
      --checkpoint "$LLMP_QG_CKPT" --out "$out/native-short-$arm.jsonl"
    sha256sum "$out/native-short-$arm.jsonl" ;;
  compare)
    arm="${1:?ARM}" status=0
    for g in "${geoms[@]}"; do
      python3 -I -B "$ref/logits.py" compare --candidate "$out/native-short-$arm.jsonl" \
        --reference "$out/reference-short$g.jsonl" --bounds "$here/bounds-short-$model.json" \
        --report "$out/compare-short-$arm-vs${g:--512}.json" --json > /dev/null || status=1
      python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],sys.argv[3],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),r['hard_mismatches'],r['near_tie_mismatches'])" "$out/compare-short-$arm-vs${g:--512}.json" "$model $arm" "vs${g:--512}"
    done
    exit $status ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
