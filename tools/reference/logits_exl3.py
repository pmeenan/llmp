#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced full-vocabulary logit dump from ExLlamaV3.

The ``exl3`` driver of logits.py (llmp-logits/1), run inside
``llmp-exl3-reference`` offline with the archive mounted read-only:

    logits_exl3.py --model DIR --prompts PROMPTS.json --checkpoint REPO@REV
                   --image IMAGE@DIGEST --out DUMP.jsonl [--top-k 20]

Each document is one ``Model.forward(ids, {"attn_mode": "flash_attn_nc"})``,
the call upstream's own ``eval/ppl.py`` scores with (no cache: attention over
the whole document at once); the logits of every position are widened to
float64 for the log-softmax over the whole vocabulary.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import logits  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--rows", type=int, default=256, help="rows per float64 log-softmax")
    args = parser.parse_args()

    import torch
    from exllamav3 import Config, Model
    from exllamav3.version import __version__ as exl3_version

    torch.manual_seed(0)
    config = Config.from_directory(args.model)
    model = Model.from_config(config)
    model.load(device="cuda:0")
    prompts, prompts_sha = logits.load_prompts(args.prompts)
    writer = logits.DumpWriter(
        args.out, engine="exllamav3", engine_pin=f"exllamav3=={exl3_version}, "
        f"torch=={torch.__version__}", checkpoint=args.checkpoint, image=args.image,
        top_k=args.top_k, prompts_sha256=prompts_sha,
        settings={"attn_mode": "flash_attn_nc", "log_softmax": "float64"},
        drivers=[__file__])
    try:
        with torch.inference_mode():
            for d, doc in enumerate(prompts["documents"]):
                ids = torch.tensor([doc["ids"]], dtype=torch.long)
                out = model.forward(ids, {"attn_mode": "flash_attn_nc"})[0]
                n = ids.shape[1]
                targets_all = ids[0].to(out.device)
                for start in range(0, n - 1, args.rows):
                    end = min(n - 1, start + args.rows)
                    lp = torch.log_softmax(out[start:end].double(), dim=-1)
                    targets = targets_all[start + 1:end + 1]
                    target_lp = lp.gather(1, targets[:, None])[:, 0].tolist()
                    values, indices = lp.topk(args.top_k, dim=-1)
                    values, indices = values.tolist(), indices.tolist()
                    for j in range(end - start):
                        writer.row(d, start + j + 1, int(targets[j]), target_lp[j],
                                   list(zip(indices[j], values[j])))
                del out
    finally:
        writer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
