#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# F9b's Q-gate and speed gate (README.md) for Bonsai-27B Q1_0 and
# Ternary-Bonsai-27B PQ2_0/Q2_0 through F1's scripts (../m35-qwen38-27b/).
# Sourced inputs from env.sh (F9B_MODEL=bonsai_q1|ternary_pq2|ternary_q2;
# F9B_ARTIFACT the imported artifact ID).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$here/env.sh"
f1="$here/../m35-qwen38-27b"
f5="$here/../m35-glm-4-7-flash"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
build="${F9B_BUILD:-spark-native}"
out="$LLMP_QG_DATA/qg"
mode="${1:?mode}"
shift
mkdir -p "$out"

prism_image_id() {
  python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['prism-cuda']['image_id'])" "$ref/images/images.json"
}

case "$mode" in
  import)
    mkdir -m 700 -p "$LLMP_QG_STORE"
    "$repo/build/$build/src/cli/llmp" import "$LLMP_QG_MODELS/$LLMP_QG_MODEL_FILE" --store "$LLMP_QG_STORE" ;;
  ids)
    # Tokenize m3-reference-corpus.txt using PrismML llama-server /tokenize (no BOS, no special).
    mkdir -p "$LLMP_QG_DATA/ids1"
    img="$(prism_image_id)"
    corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
    port=18944
    cname="llmp-f9b-tok-$F9B_MODEL"
    sudo -n docker rm -f "$cname" >/dev/null 2>&1 || true
    sudo -n docker run -d --rm --network host --read-only --user "$(id -u):$(id -g)" --name "$cname" \
      --tmpfs /tmp:rw,size=256m --gpus all \
      -v "$LLMP_QG_MODELS:/model:ro" "$img" \
      /app/llama-server -m "/model/$LLMP_QG_MODEL_FILE" -ngl 0 --host 127.0.0.1 --port "$port" -c 512 >/dev/null
    trap 'sudo -n docker rm -f "$cname" >/dev/null 2>&1 || true' EXIT
    for _ in $(seq 120); do
      curl -sf "http://127.0.0.1:$port/health" >/dev/null && break
      sleep 1
    done
    python3 -I -B - "$corpus" "$LLMP_QG_DATA/ids1/ids.i32" "http://127.0.0.1:$port/tokenize" << 'EOF2'
import json, pathlib, struct, sys, urllib.request
text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")[:200000]
req = urllib.request.Request(
    sys.argv[3],
    data=json.dumps({"content": text, "add_special": False, "parse_special": False}).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=60) as resp:
    toks = json.loads(resp.read())["tokens"]
assert len(toks) >= 12000, f"only {len(toks)} tokens"
toks = toks[:12000]
pathlib.Path(sys.argv[2]).write_bytes(struct.pack(f"<{len(toks)}i", *toks))
print("wrote", len(toks), "ids, first 8:", toks[:8])
EOF2
    sha256sum "$LLMP_QG_DATA/ids1/ids.i32" ;;
  prompts)
    python3 -I -B - "$LLMP_QG_DATA/ids1/ids.i32" "$out" "$F9B_DEPTH" << 'EOF2'
import json, struct, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
out = pathlib.Path(sys.argv[2])
for name, count in (("short", 1024), ("depth", int(sys.argv[3]))):
    (out / f"ids-{name}.json").write_text(json.dumps({name: ids[:count]}))
EOF2
    for p in short depth; do
      python3 -I -B "$ref/logits.py" prompts --ids-json "$out/ids-$p.json" --out "$out/prompts-$p.json" \
        --source "m3-reference-corpus.txt (55381941...), GGUF tokenizer via PrismML llama.cpp prism-b12128-d7b2896, no BOS, first IDs"
    done
    sha256sum "$out"/prompts-*.json ;;
  reference|native)
    phase="${1:?PHASE}"; shift
    exec "$f1/qgate.sh" "$mode" "$out" "$phase" "$@" ;;
  compareall)
    phase="${1:?PHASE}" tag="${2-}"
    status=0
    for g in "" -b8 -b64 -b2048 -faoff; do
      python3 -I -B "$ref/logits.py" compare \
        --candidate "$out/native-$phase$tag.jsonl" --reference "$out/reference-$phase$g.jsonl" \
        --bounds "$here/bounds-$phase-$F9B_MODEL.json" --report "$out/compare-$phase$tag-vs${g:--512}.json" \
        --json > /dev/null || status=$?
      python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],sys.argv[3],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),r['hard_mismatches'],r['near_tie_mismatches'])" "$out/compare-$phase$tag-vs${g:--512}.json" "$phase" "vs${g:--512}"
    done
    exit $status ;;
  variance)
    phase="${1:?PHASE}"
    exec python3 -I -B "$f1/variance.py" --all-pairs --json "$out/variance-$phase.json" \
      "$out/reference-$phase.jsonl" "$out/reference-$phase-b8.jsonl" \
      "$out/reference-$phase-b64.jsonl" "$out/reference-$phase-b2048.jsonl" \
      "$out/reference-$phase-faoff.jsonl" ;;
  bounds)
    python3 -I -B - "$out" "$here" "$F9B_MODEL" "$F9B_DEPTH" << 'EOF2'
import json, math, pathlib, sys
out, here, model, depth = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
targets = {"short": 1023, "depth": depth - 1}
for phase, expected in targets.items():
    target = here / f"bounds-{phase}-{model}.json"
    if target.exists():
        raise SystemExit(f"{target} exists: bounds are never rewritten")
    v = json.loads((out / f"variance-{phase}.json").read_text())
    pairs = v["pairs"]
    assert len(pairs) == 20 and all(p["targets"] == expected for p in pairs)
    hard = max(len(p["hard"]) for p in pairs)
    mean = max(p["mean_abs_nll_diff"] for p in pairs)
    ppl = max(abs(p["ppl_delta_pct"]) for p in pairs)
    bounds = {"expected_targets": expected, "near_tie": 0.5, "max_hard_mismatches": max(1, 3 * hard),
              "max_abs_ppl_delta_pct": max(2.0, round(2 * ppl, 4)),
              "max_mean_abs_nll_diff": math.ceil(mean * 1.25 * 1000) / 1000}
    note = (f"F9b Q-gate, {model}, phase {phase}, from PrismML llama.cpp self-variance before any native run "
            f"(prereg.json's rule over the 20 ordered pairs): worst hard {hard}, mean |dNLL| {mean:.5f}, "
            f"|PPL change| {ppl:.4f}%.")
    target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds}, indent=1) + "\n")
    (here / f"bounds-{phase}-{model}.json.license").write_text(
        "SPDX-FileCopyrightText: 2026 llmpalooza contributors\nSPDX-License-Identifier: Apache-2.0\n"
    )
    print(target.name, bounds)
EOF2
    ;;
  speed|batch)
    engine="${1:?ENGINE}" name="${2:?NAME}"
    shift 2
    ids="$LLMP_QG_DATA/ids1/ids.i32"
    ctx="${F9B_CTX:-16384}"
    export LLMP_QG_LLAMA_IMAGE="$(prism_image_id)"
    case "$mode/$engine" in
      speed/native) exec "$f1/job.sh" native "$LLMP_QG_DATA/$name" "$LLMP_QG_ARTIFACT" 1 "$ctx" -- \
                      speed --depths "${F9B_DEPTHS:-8192}" --repeats "${F9B_REPEATS:-3}" --warmup --gen-long 512 --ids "$ids" "$@" ;;
      speed/llama) exec "$f1/job.sh" llama "$LLMP_QG_DATA/$name" 1 "$ctx" -- \
                     speed --depths "${F9B_DEPTHS:-8192}" --repeats "${F9B_REPEATS:-3}" --warmup --gen-long 512 --ids "$ids" ;;
      batch/native) exec "$f1/job.sh" native "$LLMP_QG_DATA/$name" "$LLMP_QG_ARTIFACT" 4 4096 -- \
                      batch --cells 1,2,4 --ids "$ids" "$@" ;;
      batch/llama) exec "$f1/job.sh" llama "$LLMP_QG_DATA/$name" 4 6144 -- batch --cells 1,2,4 --ids "$ids" "$@" ;;
      *) echo "unknown engine $engine" >&2; exit 2 ;;
    esac ;;
  contamination)
    name="${1:?NAME}"
    exec python3 "$f1/native.py" serve --runtime "$repo/build/$build/src/runtime/llmp-runtime" \
      --store "$LLMP_QG_STORE" --artifact "$LLMP_QG_ARTIFACT" --out "$LLMP_QG_DATA/$name" \
      --slots 4 --context 4096 --chunk 4096 --alias "$LLMP_QG_ALIAS" -- \
      bash -c 'exec python3 "$0" --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$f5/contamination.py" --ids "$LLMP_QG_DATA/ids1/ids.i32" \
      --out "$LLMP_QG_DATA/$name/contamination.json" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
