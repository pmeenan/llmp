#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# XM7's quality gate for selected-expert Q8_1 activations (prereg-quality.json), on a Spark
# under `spark-job --gpu-functional`: llama.cpp (tools/reference/images/images.json `llamacpp`)
# on the same GGUF is the independent reference, with bounds from its own spread over six
# batch geometries (D3b's rule, as m35-ringw/qgate-gemma.sh); llmp-runtime is scored through
# the openai driver at CHUNK-row prefill chunks (1 to 8: the decode-row products). Each text is
# scored in the model's own turn (RE-056): BOS where the GGUF adds one, the turn wrapper below,
# then 1,024 corpus IDs; only the text's rows count (m35-d2f2-moe-experts/turn_rows.py).
# Raw output stays outside Git, under ~/.local/share/llmp/xm7/qg/MODEL.
#
#   qgate.sh prompts   MODEL              wrapper and corpus through the GGUF's llama-tokenize
#   qgate.sh reference MODEL GEO          GEO: 512 (governing), b1, b4, b8, b64, faoff
#   qgate.sh variance  MODEL              every ordered pair of the geometries (text rows)
#   qgate.sh bounds    MODEL              bounds-MODEL.json by D3b's rule (refuses to overwrite)
#   qgate.sh native    MODEL RT CHUNK TAG llmp-runtime RT at CHUNK-row chunks -> native-TAG
#   qgate.sh compare   MODEL TAG          native-TAG against every geometry within bounds-MODEL.json
#   qgate.sh plans     MODEL RT CHUNK     one CHUNK-row prefill with --debug-plans: routed recipes
#
# MODEL: mistral4 (Mistral Small 4 119B UD-Q4_K_XL as published: llama.cpp then computes
# mscale^2, not Mistral's arithmetic, so it is not a valid reference; README), mistral4-arm (the
# same GGUF with F8's metadata arm, `qgate.sh metaarm mistral4-arm` first), gemma26 (Gemma 4 26B-A4B UD-Q4_K_M),
# ornith (Ornith-1.5-35B-A3B Q4_K_M, qwen35moe).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
mode="${1:?mode}" model="${2:?MODEL}"
shift 2
share="$HOME/.local/share/llmp"
out="$share/xm7/qg/$model"
corpus="$share/corpus/m3-reference-corpus.txt"
corpus_sha=55381941fdb19f99a88c5170f25d7cbc3e091d7d839a8776ac491a593c978ceb
archive=/mnt/llm/checkpoints/hf
user='Write the next part of the project documentation.'
case "$model" in
  mistral4)
    ckpt="unsloth/Mistral-Small-4-119B-2603-GGUF@bd93c721735aa32c035c0f19e738cb3371fd56ff/UD-Q4_K_XL"
    models="$share/models/unsloth/Mistral-Small-4-119B-2603-GGUF@bd93c721/UD-Q4_K_XL"
    model_file=Mistral-Small-4-119B-2603-UD-Q4_K_XL-00001-of-00003.gguf
    artifact=95ca772efc47c6d89cc47cbf97ea010f9d9b9e576c602dcc333edd949efe1918
    bos=1  # the GGUF's chat template: <s>, its model settings, then the user turn
    wrap="[MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS][INST]$user[/INST]" ;;
  mistral4-arm)  # F8's reference arm (m35-f8-mistral-small-4 README 1b): Mistral's arithmetic
    ckpt="unsloth/Mistral-Small-4-119B-2603-GGUF@bd93c721735aa32c035c0f19e738cb3371fd56ff/UD-Q4_K_XL (metadata arm mistral)"
    staged="$share/models/unsloth/Mistral-Small-4-119B-2603-GGUF@bd93c721/UD-Q4_K_XL"
    models="$share/xm7/gguf-UD-Q4_K_XL-mistral"
    model_file=Mistral-Small-4-119B-2603-UD-Q4_K_XL-00001-of-00003.gguf
    artifact=95ca772efc47c6d89cc47cbf97ea010f9d9b9e576c602dcc333edd949efe1918
    bos=1
    wrap="[MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS][INST]$user[/INST]" ;;
  gemma26)
    ckpt="unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841"
    models="$archive/$ckpt"
    model_file=gemma-4-26B-A4B-it-UD-Q4_K_M.gguf
    artifact=8e1aed2b63d8dde0a4ae9a8ccb4c911f702110d648bc7d254c1faf9c8ef905c8
    bos=2  # tools/k1_quality.py GEMMA4_TURN
    wrap=$'<|turn>user\nWrite the next part of the project documentation.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>' ;;
  ornith)
    ckpt="ornith-ai/Ornith-1.5-35B-A3B-GGUF@12393612fd4f730ff5aadc23e9b8f9648aa49ceb"
    models="$share/models/ornith-ai/Ornith-1.5-35B-A3B-GGUF@12393612"
    model_file=Ornith-1.5-35B-Q4_K_M.gguf
    artifact=0c39b91bff172fa311a800b54e0829244e34bca8105facb3c9af9b5566233c2e
    bos=""  # add_bos_token false; the template's generation prompt with thinking off
    wrap=$'<|im_start|>user\nWrite the next part of the project documentation.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n' ;;
  *) echo "unknown model $model" >&2; exit 2 ;;
esac
geos=(512 b1 b4 b8 b64 faoff)
images="$ref/images/images.json"
image_id=$(python3 -I -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['image_id'])" "$images")
image_tag=$(python3 -I -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['tag'])" "$images")
pin=$(python3 -I -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['source_pin'])" "$images")
mkdir -p "$out"
docker_common=(run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)"
               -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none)
tokenize() {  # FILE_IN_OUT FLAGS... -> IDs on stdout
  local f="$1"; shift
  docker "${docker_common[@]}" -v "$out:/out" -v "$models:/ckpt:ro" \
    --entrypoint /app/llama-tokenize "$image_id" -m "/ckpt/$model_file" -f "/out/$f" --ids \
    --no-bos --log-disable "$@" | tail -n 1
}
case "$mode" in
  metaarm)  # mistral4-arm: shard 1 with F8's metadata (prereg-addendum-20261116.json), 2-3 linked
    mkdir -p "$models"
    python3 -I -B "$here/../m35-f8-mistral-small-4/gguf_meta.py" "$staged/$model_file" "$models/$model_file" \
      mistral4.rope.scaling.yarn_log_multiplier=f32:0 mistral4.rope.scaling.attn_factor=f32:0.6733086
    for f in "$staged"/*-0000[23]-of-00003.gguf; do ln -f "$f" "$models/"; done
    sha256sum "$models/$model_file" ;;
  prompts)
    echo "$corpus_sha  $corpus" | sha256sum --check --quiet
    cp "$corpus" "$out/corpus.txt"; printf '%s' "$wrap" > "$out/wrap.txt"
    tokenize corpus.txt --no-parse-special > "$out/corpus-ids.txt"
    tokenize wrap.txt > "$out/wrap-ids.txt"
    python3 -I -B - "$out" "$bos" "$ckpt/$model_file" << 'EOF'
import ast, json, pathlib, sys
out, bos, ckpt = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
text = ast.literal_eval((out / "corpus-ids.txt").read_text().strip())
wrap = ast.literal_eval((out / "wrap-ids.txt").read_text().strip())
head = ([int(bos)] if bos else []) + wrap
assert len(text) >= 3072, len(text)
docs = [{"id": f"turn-{a}", "ids": head + text[a:a + 1024], "text_from": len(head)}
        for a in (0, 2048)]
body = {"format": "llmp-logit-prompts/1",
        "source": f"XM7 turn-format gate: {'BOS, ' if bos else ''}the turn wrapper ({len(wrap)} IDs "
                  f"{wrap}), then corpus IDs [0, 1024) and [2048, 3072) of m3-reference-corpus.txt "
                  f"(55381941...) through {ckpt}'s llama-tokenize; rows from text_from are scored",
        "documents": docs}
(out / "prompts-turn.json").write_text(json.dumps(body) + "\n")
print(len(head), head, [len(d["ids"]) for d in docs])
EOF
    rm -f "$out/corpus.txt" "$out/corpus-ids.txt"
    sha256sum "$out/prompts-turn.json" ;;
  reference)
    geo="${1:?GEO}"
    case "$geo" in
      512) dumper=(--n-batch 512 --n-ubatch 512 --flash-attn on) ;;
      b1) dumper=(--n-batch 1 --n-ubatch 1 --flash-attn on) ;;
      b4) dumper=(--n-batch 4 --n-ubatch 4 --flash-attn on) ;;
      b8) dumper=(--n-batch 8 --n-ubatch 8 --flash-attn on) ;;
      b64) dumper=(--n-batch 64 --n-ubatch 64 --flash-attn on) ;;
      faoff) dumper=(--n-batch 512 --n-ubatch 512 --flash-attn off) ;;
      *) echo "unknown geometry $geo" >&2; exit 2 ;;
    esac
    target="$out/reference-$geo-turn.jsonl"
    [[ ! -e "$target" ]] || { echo "$target exists" >&2; exit 2; }
    docker "${docker_common[@]}" --gpus all \
      -v "$out:/out" -v "$ref:/llmp:ro" -v "$models:/ckpt:ro" "$image_id" \
      python3 -I -B /llmp/logits.py llamacpp --binary /opt/llmp-reference/llamacpp_logits \
      --model "/ckpt/$model_file" --prompts /out/prompts-turn.json --top-k 20 \
      --engine-pin "$pin" --checkpoint "$ckpt/$model_file" --image "$image_tag@$image_id" \
      --out "/out/reference-$geo-turn.jsonl" -- "${dumper[@]}"
    python3 -I -B "$repo/docs/experiments/m35-d2f2-moe-experts/turn_rows.py" \
      --prompts "$out/prompts-turn.json" "$target" ;;
  variance)
    dumps=()
    for geo in "${geos[@]}"; do dumps+=("$out/reference-$geo-turn-text.jsonl"); done
    python3 -I -B "$repo/docs/experiments/m35-qwen38-27b/variance.py" --all-pairs \
      --json "$out/variance.json" "${dumps[@]}" ;;
  bounds)
    python3 -I -B - "$out" "$here" "$model" << 'PY'
import json, math, pathlib, sys
out, here, model = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
prompts = json.loads((out / "prompts-turn.json").read_text())
expected = sum(len(d["ids"]) - d["text_from"] for d in prompts["documents"])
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
note = (f"XM7 selected-expert Q8_1 gate, {model}, turn format, from llama.cpp's self-variance "
        f"before any native run (prereg-quality.json, D3b's rule over the {len(pairs)} ordered "
        f"pairs of its {n} geometries): worst hard mismatches {hard}, worst mean |dNLL| "
        f"{mean:.5f}, worst |PPL change| {ppl:.4f}%.")
target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                             indent=1) + "\n")
print(target.name, bounds)
PY
    ;;
  native)
    rt="${1:?RT}" chunk="${2:?CHUNK}" tag="${3:?TAG}"
    run="$out/native-$tag-run"; rm -rf "$run" "$out/native-$tag-turn.jsonl"
    python3 "$repo/docs/experiments/m35-qwen38-27b/native.py" serve --runtime "$rt" \
      --store "$share/artifacts" --artifact "$artifact" --out "$run" --slots 1 \
      --context 4096 --chunk "$chunk" --alias "$model" -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$out/prompts-turn.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$rt" | cut -c1-64)" --checkpoint "$model" \
      --out "$out/native-$tag-turn.jsonl"
    rm -rf "$run"
    python3 -I -B "$repo/docs/experiments/m35-d2f2-moe-experts/turn_rows.py" \
      --prompts "$out/prompts-turn.json" "$out/native-$tag-turn.jsonl" ;;
  compare)
    tag="${1:?TAG}" status=0
    sha256sum "$here/bounds-$model.json"
    for geo in "${geos[@]}"; do
      python3 -I -B "$ref/logits.py" compare --candidate "$out/native-$tag-turn-text.jsonl" \
        --reference "$out/reference-$geo-turn-text.jsonl" --bounds "$here/bounds-$model.json" \
        --report "$out/compare-$tag-$geo.json" > /dev/null || { [[ "$geo" == 512 ]] && status=1; }
      python3 -I -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],sys.argv[3],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),r['hard_mismatches'],r.get('near_tie_mismatches'))" \
        "$out/compare-$tag-$geo.json" "$tag" "$geo"
    done
    exit "$status" ;;
  plans)
    rt="${1:?RT}" chunk="${2:?CHUNK}" w="$out/plans-$chunk"
    rm -rf "$w"; mkdir -p "$w"
    printf 'schema_version = 2\n[storage]\ndata_dir = "%s"\ninstalled = "%s"\n[models.%s]\nartifact = "%s"\ncontext = 4096\nprefill_chunk = %s\nmax_slots = 1\n' \
      "$w/data" "$share/artifacts" "$model" "$artifact" "$chunk" > "$w/node.toml"
    "$rt" --config "$w/node.toml" --anchor "$w/enrollment" chat --debug-plans --plain \
      --max-tokens 2 --turn "$model" "$(head -c 400 "$corpus")" > "$w/chat.out" 2> "$w/chat.log" || true
    grep -o -E '(llmp\.vecq[a-z_.]*|ggml\.mul_mat_id[a-z_.]*)' "$w/chat.log" | sort | uniq -c || { echo "no routed recipe named"; tail -n 3 "$w/chat.log"; }
    rm -rf "$w/data" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
