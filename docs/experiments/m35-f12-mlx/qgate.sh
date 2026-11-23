#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# F12-MLX-38 quality gate & 4-slot contamination check for Qwen3.8-27B-MLX-4bit
# against TensorFold cb2ebf05 (same format) and Qwen/Qwen3.8-27B BF16 truth.
# Run on spark-b under spark-job --gpu-functional --mem 40G.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
q27="$repo/docs/experiments/m35-qwen38-27b"
data="${LLMP_F12_DATA:-$HOME/.local/share/llmp/m35-f12-mlx}"
store="${LLMP_F12_STORE:-$data/store}"
out="$data/q"
runtime="${F12_RUNTIME:-$repo/build/spark-native/src/runtime/llmp-runtime}"
key="q38-27b-mlx"
ckpt="TensorFold/Qwen3.8-27B-MLX-4bit@70ae7fac63274ff2eac54152031433374cb80f2f"
artifact="${F12_ARTIFACT:?F12_ARTIFACT must be set to the imported artifact ID}"
ids_file="${LLMP_F12_IDS:-$HOME/.local/share/llmp/m35-f17/ids/ids.i32}"

mkdir -p "$out"

run_dump() {
  local phase="$1" chunk="$2"
  local suffix=""; [[ "$chunk" == 512 ]] || suffix="-c$chunk"
  echo "=== Native dump: $key $phase chunk=$chunk ==="
  python3 "$q27/native.py" serve --runtime "$runtime" \
    --store "$store" --artifact "$artifact" --out "$out/native-$key-$phase$suffix-run" \
    --slots 1 --context 10240 --chunk "$chunk" --alias "$key" -- \
    bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
    "$ref/logits.py" --prompts "$out/prompts-$phase.json" --top-k 20 --engine llmpalooza \
    --engine-pin "llmp-runtime $(sha256sum "$runtime" | cut -c1-64)" \
    --checkpoint "$ckpt" --out "$out/native-$key-$phase$suffix.jsonl"
  sha256sum "$out/native-$key-$phase$suffix.jsonl"
}

run_dump short 512
run_dump short 64
run_dump depth 512
run_dump depth 64

echo "=== Comparisons vs TensorFold cb2ebf05 (same format) ==="
for phase in short depth; do
  for suffix in "" "-c64"; do
    python3 -I -B "$ref/logits.py" compare \
      --candidate "$out/native-$key-$phase$suffix.jsonl" \
      --reference "$out/reference-$key-$phase.jsonl" \
      --bounds "$here/bounds-$key-$phase-vs-tf.json" \
      --report "$out/compare-native-$key-$phase$suffix-vs-tf.json" || true
  done
done

echo "=== Comparisons vs Qwen/Qwen3.8-27B BF16 truth (sdpa) ==="
for phase in short depth; do
  for suffix in "" "-c64"; do
    python3 -I -B "$ref/logits.py" compare \
      --candidate "$out/native-$key-$phase$suffix.jsonl" \
      --reference "$out/truth-Qwen3.8-27B-$phase.jsonl" \
      --bounds "$here/bounds-$key-$phase-vs-truth.json" \
      --report "$out/compare-native-$key-$phase$suffix-vs-truth.json" || true
  done
done

echo "=== Native chunk-64 vs chunk-512 self-variance ==="
for phase in short depth; do
  python3 -I -B "$repo/docs/experiments/m35-f10a/natvar.py" \
    "$ref" "$out/native-$key-$phase-c64.jsonl" "$out/native-$key-$phase.jsonl" \
    "$out/natvar-$key-$phase.json"
done

echo "=== 4-slot contamination check (solo vs 4-slot wave, 4x256 tokens) ==="
python3 "$q27/native.py" serve --runtime "$runtime" \
  --store "$store" --artifact "$artifact" --out "$out/contam-run" \
  --slots 4 --context 2048 --chunk 512 --alias "$key" -- \
  python3 -I -B - "$ids_file" "$out/contam.json" << 'EOF'
import concurrent.futures, json, os, pathlib, struct, sys, urllib.request

ids_path, out_path = sys.argv[1], sys.argv[2]
base = os.environ["LLMP_BASE"]
model = os.environ["LLMP_MODEL"]
raw = pathlib.Path(ids_path).read_bytes()
all_ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
prompts = [all_ids[i * 256 : (i + 1) * 256] for i in range(4)]

def score(toks):
    body = json.dumps({
        "model": model,
        "prompt": toks,
        "max_tokens": 1,
        "temperature": 0.0,
        "echo": True,
        "logprobs": 5,
    }).encode()
    req = urllib.request.Request(
        f"{base}/v1/completions", data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read())
    lp = d["choices"][0]["logprobs"]["token_logprobs"]
    return [float(x) for x in lp[1:len(toks)]]

solo = [score(p) for p in prompts]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    batched = list(ex.map(score, prompts))

max_diffs = []
for s, b in zip(solo, batched):
    assert len(s) == len(b) == 255, (len(s), len(b))
    max_diffs.append(max(abs(a - c) for a, c in zip(s, b)))

res = {
    "slots": 4,
    "targets_per_slot": 255,
    "max_abs_nll_diff_per_slot": max_diffs,
    "max_abs_nll_diff": max(max_diffs),
    "pass": max(max_diffs) == 0.0,
}
pathlib.Path(out_path).write_text(json.dumps(res, indent=2) + "\n")
print("4-slot contamination:", json.dumps(res))
assert res["pass"], res
EOF
echo "=== Q-gate complete ==="
