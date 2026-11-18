#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# F8b's quality gates (README.md section 6): the fused prefill MoE changes the prefill arithmetic
# of every EXL3 MoE, so the gates F8 and D2f-2 committed run again on this tree, bounds unchanged.
# One mode per spark-job step; raw dumps stay outside Git.
#
# Mistral Small 4 EXL3 (F8's exl3 gate, ../m35-f8-mistral-small-4/gate.sh; data in its
# $LLMP_QG_DATA, ~/.local/share/llmp/m35-f8):
#   quality.sh m-prompts            prompts-{short,depth}.json: the first 1,024 / 8,192 IDs, no BOS,
#                                   of the corpus under the EXL3 checkpoint's tokenizer
#                                   ($D/ids/ids.i32, run.sh exl3-prof)
#   quality.sh m-ref BPW PHASE      ExLlamaV3 v1.6.6 at its four geometries (c0, c512, c64, c8)
#   quality.sh m-gate BPW PHASE     native dump (512-row chunks: the fused MoE), compared under
#                                   F8's committed bounds-PHASE-exl3-BPW.json against every
#                                   geometry; then a second native dump compared row for row
#                                   (reproducible at a fixed composition)
#   quality.sh m-text BPW PHASE     prereg-quality.json's re-gate: text mean NLL and top-1 accuracy
#                                   of ExLlamaV3's four geometries and every native-PHASE*.jsonl
# Gemma 4 26B-A4B EXL3 (D2f-2's turn-format truth-spread gate, ../m35-d2f2-moe-experts; data in $Q):
#   quality.sh g-prep               prompts-short-turn.json by D2f-2's recipe (F16's short prompt,
#                                   four corpus documents under the runtime's Gemma 4 tokenizer)
#   quality.sh g-truth              transformers BF16 sdpa on google/gemma-4-26B-A4B-it -> truth-sdpa-turn.jsonl
#   quality.sh g-gate MODEL CHUNK   native dump at CHUNK prefill rows, cut to text rows, compared
#                                   with D2f-2's committed bounds-MODEL-truthspread-turn-text.json;
#                                   at CHUNK 512 a second dump compared row for row
# Dense EXL3 (no routed experts; the change must leave their plans alone):
#   quality.sh plans RUNTIME TAG ARTIFACT ALIAS   --debug-plans kernel census of one 6K-token turn
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
exp="$here/.."
f8="$exp/m35-f8-mistral-small-4"
d2="$exp/m35-d2f2-moe-experts"
ref="$repo/tools/reference"
D="$HOME/.local/share/llmp/m35-f8b"
Q="$D/q"
store="$HOME/.local/share/llmp/artifacts"
archive=/mnt/llm/checkpoints/hf
runtime="${F8B_RUNTIME:-$repo/build/spark-native/src/runtime/llmp-runtime}"  # g-prep tokenizes only: any build
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
bf16=google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52
same_rows() {  # two dumps, headers aside, byte for byte
  if cmp -s <(tail -n +2 "$1") <(tail -n +2 "$2"); then echo "reproducible: $(basename "$2") = $(basename "$1")"
  else echo "NOT reproducible: $(basename "$2") != $(basename "$1")"; return 1; fi
}
g_artifact() {
  case "$1" in
    g41) echo 02f3dbc73236115bd195f6e5e993c8f6f73cf2bbd98191b87ad65e00306f5feb ;;
    g254) echo ccb6dc6571fa4a7811bc964a0f3ebfc28355d17a0d6a09de3d62aba23e5de734 ;;
    *) exit 2 ;;
  esac
}
mode="${1:?mode}"; shift
case "$mode" in
  m-prompts)
    data="$HOME/.local/share/llmp/m35-f8"; mkdir -p "$data/prompts"
    python3 -I -B - "$D/ids/ids.i32" "$data/prompts" << 'PY'
import json, struct, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
for name, count in (("short", 1024), ("depth", 8192)):
    (pathlib.Path(sys.argv[2]) / f"ids-{name}.json").write_text(json.dumps({name: ids[:count]}))
PY
    for p in short depth; do
      python3 -I -B "$ref/logits.py" prompts --ids-json "$data/prompts/ids-$p.json" \
        --out "$data/prompts/prompts-$p.json" \
        --source "m3-reference-corpus.txt (55381941...), EXL3 checkpoint tokenizer via ExLlamaV3 v1.6.6, no BOS, first IDs"
    done
    sha256sum "$data/prompts"/prompts-*.json ;;
  m-ref)
    bpw="${1:?BPW}" phase="${2:?PHASE}"
    for c in 0 512 64 8; do "$f8/gate.sh" exl3ref "$bpw" "$phase" "$c"; done ;;
  m-gate)
    bpw="${1:?BPW}" phase="${2:?PHASE}" xo="$HOME/.local/share/llmp/m35-f8/qg-exl3-$1"
    case "$bpw" in 2) a=c69363808aaee0202d1483bf47f35440e1abd50bff0fa40ed28ddfb3ae5fcc9c ;;
      4) a=b322f5150775538ddd9b4a356b294830195b5f4cdf41344f2450cfaf0b1a6e93 ;; *) exit 2 ;; esac
    sha256sum "$f8/bounds-$phase-exl3-$bpw.json" "$runtime"
    rm -rf "$xo/native-$phase-run"
    "$f8/gate.sh" exl3native "$bpw" "$phase" "$a"
    status=0
    "$f8/gate.sh" exl3compare "$bpw" "$phase" || status=$?
    cp "$xo/native-$phase.jsonl" "$xo/native-$phase-first.jsonl"
    rm -rf "$xo/native-$phase-run"
    "$f8/gate.sh" exl3native "$bpw" "$phase" "$a"
    same_rows "$xo/native-$phase-first.jsonl" "$xo/native-$phase.jsonl" || status=1
    exit $status ;;
  m-text)
    bpw="${1:?BPW}" phase="${2:?PHASE}" xo="$HOME/.local/share/llmp/m35-f8/qg-exl3-$1"
    python3 -I -B - "$xo" "$phase" << 'PY'
import json, pathlib, sys
xo, phase = pathlib.Path(sys.argv[1]), sys.argv[2]
def stats(f):
    rows = [json.loads(l) for l in f.read_text().splitlines()[1:]]
    return sum(r["nll"] for r in rows) / len(rows), sum(r["argmax"] == r["target"] for r in rows) / len(rows), len(rows)
ref = {c: stats(xo / f"exl3-{phase}-c{c}.jsonl") for c in (0, 512, 64, 8)}
for c, (n, a, k) in ref.items(): print(f"exl3 c{c}: nll {n:.5f} top1 {a:.5f} rows {k}")
nl = [v[0] for v in ref.values()]; ac = [v[1] for v in ref.values()]
nmax = max(nl) + 0.25 * (max(nl) - min(nl)); amin = min(ac) - 0.25 * (max(ac) - min(ac))
print(f"bounds: nll <= {nmax:.5f}, top1 >= {amin:.5f}")
for f in sorted(xo.glob(f"native-{phase}*.jsonl")):
    n, a, k = stats(f)
    print(f"{f.name}: nll {n:.5f} top1 {a:.5f} rows {k} {'pass' if n <= nmax and a >= amin else 'FAIL'}")
PY
    ;;
  g-prep)
    mkdir -p "$Q" "$D/ids-g254"
    cp "$HOME/.local/share/llmp/m35-f16/prompts/prompts-short.json" "$Q/"
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$runtime" --store "$store" \
      --artifact "$(g_artifact g254)" --out "$Q/ids-run" --slots 1 --context 32768 --chunk 0 --alias g254 -- \
      python3 "$exp/m35-d2f1-recon-prefill/tokenize_ids.py" --corpus "$corpus" --chars 100000 --out "$D/ids-g254/ids.i32"
    python3 -I -c "
import array,json,sys
ids=array.array('i'); ids.frombytes(open(sys.argv[1],'rb').read())
docs=[{'id':f'corpus-{o}','ids':[2]+list(ids[o:o+1023])} for o in (2048,6144,10240,14336)]
assert all(len(d['ids'])==1024 for d in docs), len(ids)
json.dump({'format':'llmp-logit-prompts/1','source':'m3-reference-corpus.txt, llmp-runtime Gemma 4 tokenizer (D2f-2 ids g254), <bos> then 1,023 IDs at four offsets','documents':docs},open(sys.argv[2],'w'))
" "$D/ids-g254/ids.i32" "$Q/prompts-short-docs.json"
    hf_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['hf']['image_id'])" "$ref/images/images.json")
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --shm-size 8g \
      -v "$Q:/out" -v "$d2:/exp:ro" -v "$archive/$bf16:/ckpt:ro" "$hf_image" \
      python3 -I -B /exp/turn_prompts.py --tokenizer /ckpt --short /out/prompts-short.json \
      --docs /out/prompts-short-docs.json --out /out/prompts-short-turn.json
    sha256sum "$Q"/prompts-short*.json ;;
  g-truth)
    hf_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['hf']['image_id'])" "$ref/images/images.json")
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$Q:/out" -v "$ref:/llmp:ro" -v "$archive/$bf16:/ckpt:ro" "$hf_image" \
      python3 -I -B /llmp/logits_hf.py --model /ckpt --prompts /out/prompts-short-turn.json \
      --dtype bfloat16 --attn sdpa --checkpoint "$bf16" \
      --image "llmp-hf-reference:20261103@$hf_image" --out /out/truth-sdpa-turn.jsonl
    python3 -I -B "$d2/turn_rows.py" --prompts "$Q/prompts-short-turn.json" "$Q/truth-sdpa-turn.jsonl" ;;
  g-gate)
    m="${1:?MODEL}" chunk="${2:?CHUNK}" status=0
    sha256sum "$d2/bounds-$m-truthspread-turn-text.json" "$runtime"
    runs=(a); [[ "$chunk" == 512 ]] && runs=(a b)
    for r in "${runs[@]}"; do
      t="native-$m-c$chunk$r-turn"
      rm -rf "$Q/$t-run" "$Q/$t.jsonl"
      python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$runtime" --store "$store" \
        --artifact "$(g_artifact "$m")" --out "$Q/$t-run" --slots 1 --context 8192 \
        --chunk "$chunk" --alias "$m" -- \
        bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
        "$ref/logits.py" --prompts "$Q/prompts-short-turn.json" --top-k 20 --engine llmpalooza \
        --engine-pin "llmp-runtime $(sha256sum "$runtime" | cut -c1-64)" \
        --checkpoint "$m" --out "$Q/$t.jsonl"
      python3 -I -B "$d2/turn_rows.py" --prompts "$Q/prompts-short-turn.json" "$Q/$t.jsonl"
    done
    python3 -I -B "$ref/logits.py" compare --candidate "$Q/native-$m-c${chunk}a-turn-text.jsonl" \
      --reference "$Q/truth-sdpa-turn-text.jsonl" --bounds "$d2/bounds-$m-truthspread-turn-text.json" \
      --report "$Q/tcompare-$m-c$chunk.json" --json > /dev/null || status=$?
    python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['mean_abs_nll_diff'],4),r['hard_mismatches'],round(r['ppl_delta_pct'],3))" "$Q/tcompare-$m-c$chunk.json" "$m c$chunk"
    if [[ "$chunk" == 512 ]]; then same_rows "$Q/native-$m-c512a-turn.jsonl" "$Q/native-$m-c512b-turn.jsonl" || status=1; fi
    exit $status ;;
  plans)
    # Dense EXL3 regression check (README section 6): one 6K-token turn with --debug-plans under
    # RUNTIME; the kernel census goes to stdout and $D/plans-ALIAS-TAG/census.txt for a diff.
    rt="${1:?RUNTIME}" tag="${2:?TAG}" artifact="${3:?ARTIFACT}" alias="${4:?ALIAS}"
    out="$D/plans-$alias-$tag"; rm -rf "$out"; mkdir -p "$out"
    cat > "$out/node.toml" << TOML
schema_version = 2
[storage]
data_dir = "$out/data"
installed = "$store"
[models.$alias]
artifact = "$artifact"
context = 16384
max_slots = 1
TOML
    head -c 24000 "$corpus" > "$out/prompt.txt"
    rc=0
    "$rt" --config "$out/node.toml" --anchor "$out/enrollment" \
      chat --debug-plans --plain --max-tokens 8 --turn "$alias" "$(cat "$out/prompt.txt")" \
      > "$out/chat.out" 2> "$out/chat.log" || rc=$?
    rm -rf "$out/data"; tail -c 300 "$out/chat.out"; echo
    { grep -o -E "(exl3|llmp|ggml|fused|cublas|cutlass)\.[a-z0-9_.]+" "$out/chat.log" || true; } | sort | uniq -c | sort -rn > "$out/census.txt"
    cat "$out/census.txt"
    exit "$rc" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
