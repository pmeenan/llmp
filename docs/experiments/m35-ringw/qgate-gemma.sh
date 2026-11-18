#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# RingW's teacher-forced quality gate (prereg.json "quality", amendment A2), D2f-2d's
# qgate-gemma.sh (../m35-d2f2d-prefill-chunk, parked) extended to Gemma 4 26B-A4B and 31B:
# llama.cpp (tools/reference/images/images.json `llamacpp`) on the same GGUF is the independent
# reference, D3b's method unchanged (bounds from its own spread over five geometries); llmp-runtime
# is scored through the openai driver at chunk 4,096 (prompts past each window ring's cells).
# Raw output stays outside Git, under ~/.local/share/llmp/ringw/qg/MODEL.
#
#   qgate-gemma.sh prompts   MODEL            the corpus through the GGUF's llama-tokenize, first N IDs
#   qgate-gemma.sh reference MODEL GEO        GEO: 512 (governing), b8, b64, b2048, faoff
#   qgate-gemma.sh variance  MODEL            every ordered pair of the geometries
#   qgate-gemma.sh bounds    MODEL            bounds-MODEL.json by D3b's rule (refuses to overwrite)
#   qgate-gemma.sh native    MODEL ARM CHUNK TAG   llmp-runtime (CHUNK 0: the default) -> native-TAG.jsonl
#   qgate-gemma.sh compare   MODEL TAG        native-TAG against reference-512 within bounds-MODEL.json
#
# MODEL: gemma2 (2B Q8_0, context 8,192, 6,144 IDs: chunks 4,096 + 2,048), gemma3 (4B QAT
# Q4_0, context 4,096, 3,584 IDs), gemma26 / gemma31 (the published v1 aliases' GGUFs,
# tools/reference/gemma4_joined_golden.sh; context 8,192, 6,144 IDs).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
mode="${1:?mode}" model="${2:?MODEL}"
shift 2
share="$HOME/.local/share/llmp"
out="$share/ringw/qg/$model"
corpus="$share/m36-baselines/inputs/corpus-1facc957.md"
corpus_sha=55381941fdb19f99a88c5170f25d7cbc3e091d7d839a8776ac491a593c978ceb
archive=/mnt/llm/checkpoints/hf
case "$model" in
  gemma2) ckpt="bartowski/gemma-2-2b-it-GGUF@855f67caed130e1befc571b52bd181be2e858883"
          model_file=gemma-2-2b-it-Q8_0.gguf count=6144 context=8192 ;;
  gemma3) ckpt="ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d065076c47042838c0675c602411b0dd4c"
          model_file=gemma-3-4b-it-qat-Q4_0.gguf count=3584 context=4096 ;;
  gemma26) ckpt="unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841"
           model_file=gemma-4-26B-A4B-it-UD-Q4_K_M.gguf count=6144 context=8192 ;;
  gemma31) ckpt="unsloth/gemma-4-31B-it-GGUF@c1ac76e99d5513b141e8adde7288b85c3f9c32ec"
           model_file=gemma-4-31B-it-UD-Q4_K_XL.gguf count=6144 context=8192 ;;
  *) echo "unknown model $model" >&2; exit 2 ;;
esac
models="$archive/$ckpt"
images="$ref/images/images.json"
image_id=$(python3 -I -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['image_id'])" "$images")
image_tag=$(python3 -I -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['tag'])" "$images")
pin=$(python3 -I -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['source_pin'])" "$images")
mkdir -p "$out"
docker_common=(run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)"
               -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none)
case "$mode" in
  prompts)
    echo "$corpus_sha  $corpus" | sha256sum --check --quiet
    docker "${docker_common[@]}" -v "$out:/out" -v "$models:/ckpt:ro" \
      -v "$corpus:/corpus.md:ro" --entrypoint /app/llama-tokenize "$image_id" \
      -m "/ckpt/$model_file" -f /corpus.md --ids --log-disable > "$out/corpus-ids.txt"
    python3 -I -B - "$out" "$count" << 'EOF'
import ast, json, pathlib, sys
out, count = pathlib.Path(sys.argv[1]), int(sys.argv[2])
ids = ast.literal_eval((out / "corpus-ids.txt").read_text().strip().splitlines()[-1])
print(f"corpus tokens {len(ids)}, first IDs {ids[:4]}")
if ids[0] != 2:  # Gemma's <bos>: the GGUF adds it; the served route scores the IDs as given
    ids = [2] + ids
assert len(ids) >= count
(out / "ids.json").write_text(json.dumps({f"depth{count}": ids[:count]}))
EOF
    python3 -I -B "$ref/logits.py" prompts --ids-json "$out/ids.json" --out "$out/prompts.json" \
      --source "corpus-1facc957.md (the same bytes as m3-reference-corpus.txt), the GGUF's tokenizer via llama.cpp's llama-tokenize (<bos> first), first $count IDs"
    rm -f "$out/corpus-ids.txt"
    sha256sum "$out/prompts.json" ;;
  reference)
    geo="${1:?GEO}"
    case "$geo" in
      512) suffix="" dumper=(--n-batch 512 --n-ubatch 512 --flash-attn on) ;;
      b8) suffix=-b8 dumper=(--n-batch 8 --n-ubatch 8 --flash-attn on) ;;
      b64) suffix=-b64 dumper=(--n-batch 64 --n-ubatch 64 --flash-attn on) ;;
      b2048) suffix=-b2048 dumper=(--n-batch 2048 --n-ubatch 2048 --flash-attn on) ;;
      faoff) suffix=-faoff dumper=(--n-batch 512 --n-ubatch 512 --flash-attn off) ;;
      *) echo "unknown geometry $geo" >&2; exit 2 ;;
    esac
    target="$out/reference$suffix.jsonl"
    [[ ! -e "$target" ]] || { echo "$target exists" >&2; exit 2; }
    docker "${docker_common[@]}" --gpus all \
      -v "$out:/out" -v "$ref:/llmp:ro" -v "$models:/ckpt:ro" "$image_id" \
      python3 -I -B /llmp/logits.py llamacpp --binary /opt/llmp-reference/llamacpp_logits \
      --model "/ckpt/$model_file" --prompts /out/prompts.json --top-k 20 \
      --engine-pin "$pin" --checkpoint "$ckpt/$model_file" --image "$image_tag@$image_id" \
      --out "/out/reference$suffix.jsonl" -- "${dumper[@]}"
    sha256sum "$target" ;;
  variance)
    dumps=()
    for suffix in "" -b8 -b64 -b2048 -faoff; do
      if [[ -f "$out/reference$suffix.jsonl" ]]; then dumps+=("$out/reference$suffix.jsonl")
      else echo "left out: reference$suffix.jsonl (no dump)"; fi
    done
    [[ ${#dumps[@]} -ge 3 ]] || { echo "fewer than three geometries" >&2; exit 2; }
    python3 -I -B "$repo/docs/experiments/m35-qwen38-27b/variance.py" --all-pairs \
      --json "$out/variance.json" "${dumps[@]}" ;;
  bounds)
    python3 -I -B - "$out" "$here" "$model" << 'PY'
import json, math, pathlib, sys
out, here, model = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
prompts = json.loads((out / "prompts.json").read_text())
expected = sum(len(d["ids"]) - 1 for d in prompts["documents"])
target = here / f"bounds-{model}.json"
if target.exists():
    raise SystemExit(f"{target} exists: bounds are never rewritten")
pairs = json.loads((out / "variance.json").read_text())["pairs"]
n = round((1 + math.sqrt(1 + 4 * len(pairs))) / 2)
assert n >= 3 and n * (n - 1) == len(pairs) and all(p["targets"] == expected for p in pairs)
hard = max(len(p["hard"]) for p in pairs)
mean = max(p["mean_abs_nll_diff"] for p in pairs)
ppl = max(abs(p["ppl_delta_pct"]) for p in pairs)
bounds = {"expected_targets": expected, "near_tie": 0.5,
          "max_hard_mismatches": max(1, 3 * hard),
          "max_abs_ppl_delta_pct": max(2.0, round(2 * ppl, 4)),
          "max_mean_abs_nll_diff": math.ceil(mean * 1.25 * 1000) / 1000}
note = (f"RingW quality gate, {model}, from llama.cpp's self-variance before any native run "
        f"(D3b's rule, prereg.json amendment A2, over the {len(pairs)} ordered pairs of its {n} "
        f"geometries): worst hard mismatches {hard}, worst mean |dNLL| {mean:.5f}, worst |PPL "
        f"change| {ppl:.4f}%.")
target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                             indent=1) + "\n")
print(target.name, bounds)
PY
    ;;
  native)
    arm="${1:?ARM}" chunk="${2:?CHUNK}" tag="${3:?TAG}"
    case "$arm" in
      new) rt="$repo/build/spark-native/src/runtime/llmp-runtime" ;;
      main) rt="$(cd "$repo" && python3 tools/refbuild path ade94ac5 | tail -n 1)/src/runtime/llmp-runtime" ;;
      *) exit 2 ;;
    esac
    artifact=$(python3 -I -c "import json,sys;d=json.load(open(sys.argv[1]));n={v:k for k,v in d['names'].items()};print(d['artifacts'][n[sys.argv[2]]])" "$repo/tests/unit/data/v1_frozen/v1-ids.json" "$model")
    run="$out/native-$tag-run"; rm -rf "$run" "$out/native-$tag.jsonl"
    python3 "$repo/docs/experiments/m35-qwen38-27b/native.py" serve --runtime "$rt" \
      --store "${LLMP_TEST_V1_STORE:-$share/artifacts}" --artifact "$artifact" --out "$run" --slots 1 \
      --context "$context" --chunk "$chunk" --alias "$model" -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$out/prompts.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$rt" | cut -c1-64)" --checkpoint "$model" \
      --out "$out/native-$tag.jsonl"
    grep -h "prefill_chunk" "$run"/*.log 2> /dev/null | tail -n 1 || true
    rm -rf "$run/data"; sha256sum "$out/native-$tag.jsonl" ;;
  compare)
    tag="${1:?TAG}"
    sha256sum "$here/bounds-$model.json"
    python3 -I -B "$ref/logits.py" compare --candidate "$out/native-$tag.jsonl" \
      --reference "$out/reference.jsonl" --bounds "$here/bounds-$model.json" \
      --report "$out/compare-$tag.json" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
