#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The references' own batched and chunk-geometry variance at every row (I2 v2 bounds).

Measurements behind docs/experiments/m35-i2-hidden-export/bounds-v2.json, on
the same four Clef-Flash prompts as the goldens (their IDs, written by
qwen35_hidden_golden.py hf):

``hf`` (inside ``llmp-hf-reference``, GPU, offline): transformers' text model,
per row ||a - b|| / ||b|| over the 4,096 final-norm values: BF16 solo rerun vs
solo; BF16 with the four prompts batched (right padding, attention mask) vs
solo; BF16 solo and batched vs the float32 model.

``ll`` (host Python, standard library): llama.cpp's ``result_norm`` rows
from two or more runs (``--pair NAME A B``: run A's rows vs run B's, every
row), such as the goldens' flash attention off vs on (``llamacpp_hidden``
outputs) or ``llamacpp_hidden_variance`` at different ubatches. (The Clef
GGUF's arch ``clef`` runs its prefill as an encoder pass, which llama.cpp
requires in one ubatch, so its chunk geometry cannot be varied.)

Each writes a JSON summary: per comparison, every row's statistics (mean,
p50, p90, p99, p99.9, max and the worst rows) over all four documents and
per document. Run through qwen35_hidden_golden.sh variance-hf / variance-ll.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True

BF16_REPO = "Cloudflare/clef-flash@17f0b0ad64efb65d273590632833508766b2aae6"


def read_ids(ids_dir: Path) -> list[list[int]]:
    docs = []
    d = 0
    while (ids_dir / f"doc{d}.i32").exists():
        raw = (ids_dir / f"doc{d}.i32").read_bytes()
        docs.append(list(struct.unpack(f"<{len(raw) // 4}i", raw)))
        d += 1
    return docs


def quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    i = min(len(sorted_values) - 1, max(0, int(round(q * (len(sorted_values) - 1)))))
    return sorted_values[i]


def summary(per_doc: dict[int, list[float]]) -> dict:
    def stats(values: list[float], rows=None) -> dict:
        s = sorted(values)
        out = {"rows": len(values), "mean": sum(values) / len(values), "p50": quantile(s, 0.5),
               "p90": quantile(s, 0.9), "p99": quantile(s, 0.99), "p999": quantile(s, 0.999),
               "max": s[-1]}
        if rows is not None:
            top = sorted(range(len(values)), key=lambda r: -values[r])[:8]
            out["worst"] = [[rows[r][0], rows[r][1], round(values[r], 6)] for r in top]
        return out
    every, where = [], []
    for d, values in per_doc.items():
        every += values
        where += [(d, r) for r in range(len(values))]
    return {"all": stats(every, where),
            "docs": {str(d): stats(v, [(d, r) for r in range(len(v))]) for d, v in per_doc.items()}}


def run_hf(args) -> int:
    import torch
    import transformers
    docs = read_ids(Path(args.ids_dir))
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        Path(args.hf_root) / BF16_REPO, dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    tm = model.model.language_model

    def solo():
        with torch.no_grad():
            return [tm(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
                    .last_hidden_state[0].double().cpu() for ids in docs]

    def batched():
        longest = max(len(i) for i in docs)
        ids = torch.zeros((len(docs), longest), dtype=torch.int64)
        mask = torch.zeros_like(ids)
        for b, doc in enumerate(docs):
            ids[b, :len(doc)] = torch.tensor(doc)
            mask[b, :len(doc)] = 1
        with torch.no_grad():
            h = tm(input_ids=ids.cuda(), attention_mask=mask.cuda(), use_cache=False).last_hidden_state
        return [h[b, :len(doc)].double().cpu() for b, doc in enumerate(docs)]

    def rel(a, b):
        return ((a - b).norm(dim=1) / b.norm(dim=1)).tolist()

    s, s2, bt = solo(), solo(), batched()
    model = model.float()
    tm = model.model.language_model
    f = solo()
    out = {"reference": f"transformers {transformers.__version__}, torch {torch.__version__}",
           "checkpoint": BF16_REPO,
           "bf16_solo_rerun_vs_solo": summary({d: rel(s2[d], s[d]) for d in range(len(docs))}),
           "bf16_batched_vs_solo": summary({d: rel(bt[d], s[d]) for d in range(len(docs))}),
           "bf16_solo_vs_fp32": summary({d: rel(s[d], f[d]) for d in range(len(docs))}),
           "bf16_batched_vs_fp32": summary({d: rel(bt[d], f[d]) for d in range(len(docs))})}
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v["all"] for k, v in out.items() if isinstance(v, dict)}, indent=1))
    return 0


def run_ll(args) -> int:
    docs = read_ids(Path(args.ids_dir))
    n_embd = 4096

    def rows(directory: str, d: int) -> list[list[float]]:
        blob = (Path(directory) / f"doc{d}.f32").read_bytes()
        if len(blob) != len(docs[d]) * n_embd * 4:
            raise SystemExit(f"{directory} doc{d}: not every position")
        return [list(struct.unpack_from(f"<{n_embd}f", blob, r * n_embd * 4)) for r in range(len(docs[d]))]

    def rel(a, b):
        out = []
        for x, y in zip(a, b):
            num = sum((p - q) * (p - q) for p, q in zip(x, y))
            den = sum(q * q for q in y)
            out.append((num / den) ** 0.5)
        return out

    out = {"reference": args.source_pin, "checkpoint": "ggml-org/Clef-Flash-GGUF@4a192915ef971886004b5b13294f2b4c7a7fc39d Clef-Flash-Q4_K_M.gguf",
           "binary_sha256": args.binary_sha256}
    for name, a, b in args.pair:
        out[name] = summary({d: rel(rows(a, d), rows(b, d)) for d in range(len(docs))})
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v["all"] for k, v in out.items() if isinstance(v, dict)}, indent=1))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    h = sub.add_parser("hf")
    h.add_argument("--hf-root", required=True)
    h.add_argument("--ids-dir", required=True)
    h.add_argument("--out", required=True)
    l = sub.add_parser("ll")
    l.add_argument("--ids-dir", required=True)
    l.add_argument("--pair", nargs=3, action="append", required=True, metavar=("NAME", "A", "B"))
    l.add_argument("--source-pin", required=True)
    l.add_argument("--binary-sha256", required=True)
    l.add_argument("--out", required=True)
    args = parser.parse_args()
    return run_hf(args) if args.mode == "hf" else run_ll(args)


if __name__ == "__main__":
    sys.exit(main())
