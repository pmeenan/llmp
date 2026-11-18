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
float64 for the log-softmax over the whole vocabulary. ``--chunk N`` scores
it instead in N-token forwards over a paged cache, as the generator's
prefill calls it (``attn_mode`` ``flash_attn`` with a block table, the
cache's length so far and a recurrent state where the model keeps one): another geometry of the same weights, whose small
chunks run upstream's few-token kernels (GEMV, the fused decode MoE).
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
    parser.add_argument("--chunk", type=int, default=0,
                        help="tokens a cached forward (0: one uncached forward a document)")
    parser.add_argument("--yarn-mscale-fold", action="store_true",
                        help="multiply every attention module's sm_scale by the DeepSeek-family "
                        "YaRN fold (1 + 0.1 mscale_all_dim ln factor)^2 of the checkpoint's "
                        "rope_parameters, as transformers and llama.cpp scale Mistral Small 4 "
                        "(ExLlamaV3's mistral4 architecture keeps the plain 1/sqrt(qk_head_dim))")
    args = parser.parse_args()

    import torch
    from exllamav3 import Cache, Config, Model
    from exllamav3.constants import PAGE_SIZE
    from exllamav3.version import __version__ as exl3_version

    torch.manual_seed(0)
    prompts, prompts_sha = logits.load_prompts(args.prompts)
    longest = max(len(doc["ids"]) for doc in prompts["documents"])
    pages = (longest + PAGE_SIZE - 1) // PAGE_SIZE
    config = Config.from_directory(args.model)
    model = Model.from_config(config)
    settings_extra = {}
    if args.yarn_mscale_fold:
        import json
        import math
        cfg = json.loads((pathlib.Path(args.model) / "config.json").read_text())
        rope = cfg.get("text_config", cfg).get("rope_parameters") or cfg.get("text_config", cfg).get(
            "rope_scaling")
        fold = (0.1 * float(rope["mscale_all_dim"]) * math.log(float(rope["factor"])) + 1.0) ** 2
        patched = 0
        stack = [model]
        while stack:
            module = stack.pop()
            if hasattr(module, "sm_scale") and module.sm_scale is not None:
                module.sm_scale = module.sm_scale * fold
                patched += 1
            stack.extend(getattr(module, "modules", None) or [])
        if patched == 0:
            raise SystemExit("--yarn-mscale-fold: no module carries sm_scale")
        settings_extra = {"yarn_mscale_fold": fold, "patched_modules": patched}
    cache = Cache(model, max_num_tokens=pages * PAGE_SIZE) if args.chunk > 0 else None
    model.load(device="cuda:0")
    mode = {"attn_mode": "flash_attn", "chunk": args.chunk} if args.chunk > 0 else {
        "attn_mode": "flash_attn_nc"}
    writer = logits.DumpWriter(
        args.out, engine="exllamav3", engine_pin=f"exllamav3=={exl3_version}, "
        f"torch=={torch.__version__}", checkpoint=args.checkpoint, image=args.image,
        top_k=args.top_k, prompts_sha256=prompts_sha,
        settings={**mode, "log_softmax": "float64", **settings_extra},
        drivers=[__file__])
    try:
        with torch.inference_mode():
            for d, doc in enumerate(prompts["documents"]):
                ids = torch.tensor([doc["ids"]], dtype=torch.long)
                if cache is None:
                    out = model.forward(ids, {"attn_mode": "flash_attn_nc"})[0]
                else:
                    table = torch.arange(pages, dtype=torch.int32, device="cuda:0")[None]
                    # A fresh recurrent state a document where the model keeps one (Gemma 4's
                    # sliding-window rings), as the generator's new_recurrent_state().
                    state = cache.get_new_state() if model.get_recurrent_layers() else None
                    parts = []
                    for s in range(0, ids.shape[1], args.chunk):
                        params = {"attn_mode": "flash_attn", "block_table": table, "cache": cache,
                                  "cache_seqlens": torch.tensor([s], dtype=torch.int32),
                                  "recurrent_states": [state] if state is not None else None}
                        parts.append(model.forward(ids[:, s:s + args.chunk], params)[0])
                    if state is not None:
                        state.free()
                    out = torch.cat(parts, dim=0)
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
