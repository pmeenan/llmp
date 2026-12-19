#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Packs M6 F66's Mistral Small 4 verify-quality goldens from chunked references.

The references that score N tokens a forward over a cache: ExLlamaV3 on the
EXL3 exports (mistral4_verify_exl3_golden.sh, logits_exl3.py) and vLLM on the
NVFP4 checkpoint (mistral4_verify_vllm_golden.sh, logits_vllm.py). From
WORK/prompts.json and the engine's dumps WORK/<engine>-c{1,8,16,0}.jsonl
(one, 8 and 16 tokens a cached forward, and the whole sequence in one
forward) it writes OUT/verify_quality.json in F56's schema
(tools/reference/mistral4_verify_golden.py):

    {"format": "llmp-mistral4-verify-quality/1",
     "settings": {"rows": 1024, "near_tie": 0.5, "chunks": [8, 16, 0]},
     "ids": [...],
     "truth": {"lp": [...], "argmax": [...], "margin": [...], "mean_nll"},
     "reference": {"c8": {...}, "c16": {...}, "c0": {...}}}

truth[t] is the one-token-a-forward row predicting ids[t + 1] (log-probability,
argmax, margin over the runner-up); reference[cN] is the engine's own N-token
geometry (c0: all at once) against that truth: mean |dNLL|, argmax
changes, hard changes (where the truth's margin exceeds the near tie), and
mean_nll, its mean NLL of the next IDs (the quality re-gate).
Then provenance.json, naming the archived files the scores read.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden  # noqa: E402
import logits  # noqa: E402

GOLDEN = "verify_quality.json"
NEAR_TIE = 0.5
CHUNKS = (8, 16, 0)
# Per engine: the dumps' prefix, the generator and the scorer it runs.
ENGINES = {
    "exllamav3": ("exl3", "tools/reference/mistral4_verify_exl3_golden.sh", "logits_exl3.py"),
    "vllm": ("vllm", "tools/reference/mistral4_verify_vllm_golden.sh", "logits_vllm.py"),
}


def rows_of(path: Path, ids: list[int], engine: str) -> list[dict]:
    """Row t of a dump: predicting ids[t + 1] (logits.py position t + 1)."""
    dump = logits.Dump(str(path))
    if dump.header.get("engine") != engine:
        raise SystemExit(f"{path} is not {engine}'s dump")
    out = []
    for t in range(len(ids) - 1):
        r = dump.rows.get((0, t + 1))
        if r is None or r["target"] != ids[t + 1] or len(r["top"]) < 2:
            raise SystemExit(f"{path} does not score target {t} with its runner-up")
        out.append({"lp": -r["nll"], "argmax": r["argmax"],
                    "margin": r["top"][0][1] - r["top"][1][1]})
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--engine", required=True, choices=sorted(ENGINES))
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--checkpoint", required=True, help="REPO@40-hex revision")
    p.add_argument("--image", required=True)
    p.add_argument("--command", required=True)
    p.add_argument("--hf-root", default="/mnt/llm/checkpoints/hf")
    args = p.parse_args()
    prefix, generator, scorer = ENGINES[args.engine]
    work = Path(args.work)
    prompts, _ = logits.load_prompts(work / "prompts.json")
    ids = prompts["documents"][0]["ids"]
    truth = rows_of(work / f"{prefix}-c1.jsonl", ids, args.engine)
    reference = {}
    for c in CHUNKS:
        arm = rows_of(work / f"{prefix}-c{c}.jsonl", ids, args.engine)
        differs = [t for t in range(len(arm)) if arm[t]["argmax"] != truth[t]["argmax"]]
        reference[f"c{c}"] = {
            "mean_abs_dnll": round(statistics.mean(abs(a["lp"] - b["lp"]) for a, b in zip(arm, truth)), 6),
            "mean_nll": round(-statistics.mean(a["lp"] for a in arm), 6),
            "argmax_differs": len(differs),
            "hard": sum(1 for t in differs if truth[t]["margin"] > NEAR_TIE)}
    directory = Path(args.hf_root) / args.checkpoint
    manifest = json.loads((directory / golden.MANIFEST).read_text())
    files = [f["path"] for f in manifest["files"]
             if f.get("present") and (f["path"].endswith(".safetensors") or f["path"].endswith(".json"))]
    record = golden.archive_files(args.hf_root, args.checkpoint, files)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    document = {"format": "llmp-mistral4-verify-quality/1",
                "settings": {"rows": len(ids), "near_tie": NEAR_TIE, "chunks": list(CHUNKS)},
                "ids": ids,
                "truth": {"lp": [round(r["lp"], 6) for r in truth],
                          "argmax": [r["argmax"] for r in truth],
                          "margin": [round(r["margin"], 6) for r in truth],
                          "mean_nll": round(-statistics.mean(r["lp"] for r in truth), 6)},
                "reference": reference}
    (out / GOLDEN).write_text(json.dumps(document, sort_keys=True) + "\n")
    here = Path(__file__).resolve().parent
    dumps = {f"{prefix}-c{c}.jsonl": golden.sha256_file(work / f"{prefix}-c{c}.jsonl")
             for c in (1, *CHUNKS)}
    header = logits.Dump(str(work / f"{prefix}-c1.jsonl")).header
    golden.write_provenance(
        out, generator=generator, command=args.command, image=args.image,
        source_pin=header["engine_pin"], checkpoints=[record], outputs=[GOLDEN],
        inputs={"ids": "docs/experiments/m6-f56-mistral4-verify/golden/verify_quality.json ids",
                "dumps_sha256": dumps,
                "scorer": {"source": f"tools/reference/{scorer}",
                           "sha256": golden.sha256_file(here / scorer)}})
    print(json.dumps(reference))
    return 0


if __name__ == "__main__":
    sys.exit(main())
