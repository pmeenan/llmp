#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""DenseDecoderServingGpu's joined-wave reference (docs/experiments/m6-dense-joined-spread).

    dense_joined_golden.py pack --hf-root DIR --run NAME=REPO@REV/FILE=RUN.json...
        --out-dir OUT --image NAME@sha256:... --source-pin PIN --dumper CC --command CMD

Packs ``batch_sensitivity joined``'s results (batch_sensitivity_golden.sh joined OUT
NAME: llama.cpp's own solo-against-joined spread on the test's two prompts, each run
alone and both in one ubatch, then three greedy steps) into OUT/llama1b_joined.json
with ``provenance.json`` (golden.py), copied unchanged to
docs/experiments/m6-dense-joined-spread/golden/. Per model: each sequence's tokens
in both arms and its compared rows (KL(solo || joined), largest |logit difference|),
and the rule's two reference statistics: ``mean_row_kl`` pooled over both sequences'
compared rows and ``max_abs`` their largest.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden  # noqa: E402

GENERATOR = "tools/reference/dense_joined_golden.py"
OUTPUT = "llama1b_joined.json"
PROMPTS = [[2, 818, 5279, 529, 7001, 563, 2], [818, 5279, 529, 7001, 563, 2, 818, 529]]
STEPS = 3


def pack(args) -> int:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    models, settings, checkpoints = {}, None, {}
    for spec in args.run:
        name, rest = spec.split("=", 1)
        at_file, run = rest.rsplit("=", 1)
        repo_at_rev, file = at_file.rsplit("/", 1)
        result = json.loads(Path(run).read_text().strip().splitlines()[-1])
        these = {k: result[k] for k in ("n_ctx", "n_ubatch", "kv_unified", "flash_attn", "steps")}
        if settings not in (None, these):
            raise SystemExit(f"{name}: settings {these} differ from {settings}")
        settings = these
        if [s["prompt"] for s in result["sequences"]] != PROMPTS or result["steps"] != STEPS:
            raise SystemExit(f"{name}: not the test's prompts and steps")
        rows = [r for s in result["sequences"] for r in s["rows"]]
        if not rows:
            raise SystemExit(f"{name}: no compared rows")
        models[name] = {
            "checkpoint": repo_at_rev, "file": file,
            "sequences": [{k: s[k] for k in ("solo_tokens", "joined_tokens", "rows")}
                          for s in result["sequences"]],
            "mean_row_kl": sum(r["kl"] for r in rows) / len(rows),
            "max_abs": max(r["max_abs"] for r in rows),
        }
        checkpoints.setdefault(repo_at_rev, []).append(file)
    document = {"format": "llmp-joined-spread/1", "prompts": PROMPTS, "settings": settings,
                "models": models}
    (out / OUTPUT).write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    golden.write_provenance(
        out, generator=GENERATOR, command=args.command, image=args.image,
        source_pin=args.source_pin,
        checkpoints=[golden.archive_files(args.hf_root, repo, files)
                     for repo, files in checkpoints.items()],
        outputs=[OUTPUT],
        inputs={"protocol": "../prereg.json", "prompts": PROMPTS, "steps": STEPS,
                "dumper": "tools/reference/batch_sensitivity.cc",
                "dumper_sha256": golden.sha256_file(Path(args.dumper))})
    print(json.dumps({n: {"mean_row_kl": m["mean_row_kl"], "max_abs": m["max_abs"]}
                      for n, m in models.items()}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--run", action="append", required=True)
    for flag in ("--hf-root", "--out-dir", "--image", "--source-pin", "--dumper", "--command"):
        p.add_argument(flag, required=True)
    return pack(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
