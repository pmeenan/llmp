#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Packs M6 F56's Mistral Small 4 verify-quality golden (mistral4_verify_golden.sh).

From WORK/ids.txt and WORK/scores.jsonl (ubatch_scores.cc at ubatches 1, 8,
16 and 512) it writes OUT/verify_quality.json:

    {"format": "llmp-mistral4-verify-quality/1",
     "settings": {"rows": 1024, "near_tie": 0.5, "ubatches": [8, 16, 512]},
     "ids": [...],
     "truth": {"lp": [...], "argmax": [...], "margin": [...], "mean_nll"},
     "reference": {"k8": {"mean_abs_dnll", "mean_nll", "argmax_differs", "hard"}, ...}}

truth[t] is llama.cpp's one-row-a-decode row t, predicting ids[t + 1]: the
next ID's log-probability, the argmax and its margin over the runner-up.
reference[kK] is llama.cpp's own K-rows-a-decode against that truth over the
same targets: mean |dNLL|, argmax changes, and hard changes (an argmax change
where the truth's margin exceeds the near tie). mean_nll is each geometry's
mean NLL of the next IDs (M6 F66's quality re-gate). Then provenance.json
(golden.py), naming the archived shards the scores read.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden  # noqa: E402

GOLDEN = "verify_quality.json"
GENERATOR = "tools/reference/mistral4_verify_golden.sh"
CHECKPOINT = "unsloth/Mistral-Small-4-119B-2603-GGUF@bd93c721735aa32c035c0f19e738cb3371fd56ff"
NEAR_TIE = 0.5
UBATCHES = (8, 16, 512)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--variant", default="MXFP4_MOE")
    p.add_argument("--shards", type=int, default=3)
    p.add_argument("--image", required=True)
    p.add_argument("--command", required=True)
    p.add_argument("--hf-root", default="/mnt/llm/checkpoints/hf")
    args = p.parse_args()
    work = Path(args.work)
    v, n = args.variant, args.shards
    shards = [f"{v}/Mistral-Small-4-119B-2603-{v}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]
    ids = [int(x) for x in (work / "ids.txt").read_text().split()]
    rows = {}
    for line in (work / "scores.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows[r["pos"]] = r
    targets = range(len(ids) - 1)
    if sorted(rows) != list(targets) or any(rows[t]["next"] != ids[t + 1] for t in targets):
        raise SystemExit("scores.jsonl does not score every target of ids.txt")
    truth = [rows[t]["k1"] for t in targets]
    margin = [r["argmax_lp"] - r["second_lp"] for r in truth]
    reference = {}
    for k in UBATCHES:
        arm = [rows[t][f"k{k}"] for t in targets]
        differs = [t for t in targets if arm[t]["argmax"] != truth[t]["argmax"]]
        reference[f"k{k}"] = {
            "mean_abs_dnll": round(statistics.mean(abs(a["lp"] - b["lp"]) for a, b in zip(arm, truth)), 6),
            "mean_nll": round(-statistics.mean(a["lp"] for a in arm), 6),
            "argmax_differs": len(differs),
            "hard": sum(1 for t in differs if margin[t] > NEAR_TIE)}
    record = golden.archive_files(args.hf_root, CHECKPOINT, shards)
    sizes = {Path(f["path"]).name: f["size"] for f in record["files"]}
    for name, size in sizes.items():
        if "00001" not in name and (work / "gguf" / name).stat().st_size != size:
            raise SystemExit(f"{name} is not the archived shard's size")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    document = {"format": "llmp-mistral4-verify-quality/1",
                "settings": {"rows": len(ids), "near_tie": NEAR_TIE, "ubatches": list(UBATCHES)},
                "ids": ids,
                "truth": {"lp": [round(r["lp"], 6) for r in truth],
                          "argmax": [r["argmax"] for r in truth],
                          "margin": [round(m, 6) for m in margin],
                          "mean_nll": round(-statistics.mean(r["lp"] for r in truth), 6)},
                "reference": reference}
    (out / GOLDEN).write_text(json.dumps(document, sort_keys=True) + "\n")
    here = Path(__file__).resolve().parent
    golden.write_provenance(
        out, generator=GENERATOR, command=args.command, image=args.image,
        source_pin="llama.cpp v0.6.0 (b11429, d8123504)", checkpoints=[record], outputs=[GOLDEN],
        inputs={"passage": {"source": "m3-reference-corpus.txt (sha256 55381941...), first 6,000 bytes",
                            "sha256": golden.sha256_file(work / "passage.txt")},
                "metadata_arm": "shard 1: mistral4.rope.scaling.yarn_log_multiplier f32 0, "
                                "mistral4.rope.scaling.attn_factor f32 0.6733086 "
                                "(docs/experiments/m35-f8-mistral-small-4, gguf_meta.py)",
                "shard1_rewritten_sha256": golden.sha256_file(work / "gguf" / Path(shards[0]).name),
                "scorer": {"source": "tools/reference/ubatch_scores.cc",
                           "sha256": golden.sha256_file(here / "ubatch_scores.cc")}})
    print(json.dumps(reference))
    return 0


if __name__ == "__main__":
    sys.exit(main())
