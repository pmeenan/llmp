#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced logit dump from vLLM at a fixed number of rows a forward.

A driver of logits.py (llmp-logits/1), run inside ``llmp-vllm-reference``
offline with the checkpoint mounted read-only:

    logits_vllm.py --model DIR --prompts PROMPTS.json --checkpoint REPO@REV
                   --image IMAGE@DIGEST --chunk N --out DUMP.jsonl [--top-k 2]

Each document is one request whose ``prompt_logprobs`` score every position
(vLLM's raw log-softmax over the full vocabulary). ``--chunk N`` caps the
scheduler at N tokens a forward (``max_num_batched_tokens``, chunked prefill,
one sequence, no prefix cache), so the prompt runs N rows a forward over the
paged cache of the rows before: N = 1 is one row a forward over the cached
history (a decode's geometry), larger N vLLM's own batch geometries; 0 runs
the whole document in one forward. Settings that would change the
arithmetic stay vLLM's defaults (CUDA graphs and compilation included).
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
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--chunk", type=int, required=True,
                        help="tokens a forward (0: a whole document in one forward)")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.68)
    args = parser.parse_args()

    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    prompts, prompts_sha = logits.load_prompts(args.prompts)
    longest = max(len(doc["ids"]) for doc in prompts["documents"])
    context = 1 << (longest + 1).bit_length()
    batched = args.chunk if args.chunk > 0 else context
    engine = {"max_model_len": context, "max_num_seqs": 1, "max_num_batched_tokens": batched,
              "enable_chunked_prefill": True, "enable_prefix_caching": False,
              "dtype": "bfloat16", "gpu_memory_utilization": args.gpu_memory_utilization,
              "limit_mm_per_prompt": {"image": 0}, "seed": 0}
    llm = LLM(model=args.model, **engine)
    params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=args.top_k,
                            detokenize=False)
    writer = logits.DumpWriter(
        args.out, engine="vllm", engine_pin=f"vllm=={vllm.__version__}, torch=={torch.__version__}",
        checkpoint=args.checkpoint, image=args.image, top_k=args.top_k, prompts_sha256=prompts_sha,
        settings={"chunk": args.chunk, **{k: v for k, v in engine.items() if k != "seed"}},
        drivers=[__file__])
    try:
        for d, doc in enumerate(prompts["documents"]):
            ids = doc["ids"]
            out = llm.generate([TokensPrompt(prompt_token_ids=ids)], params, use_tqdm=False)[0]
            rows = out.prompt_logprobs
            if rows is None or len(rows) != len(ids) or rows[0] is not None:
                raise SystemExit(f"document {d}: vLLM returned no prompt log-probabilities")
            for p in range(1, len(ids)):
                row = rows[p]
                target = ids[p]
                if target not in row:
                    raise SystemExit(f"document {d} position {p}: the target is not scored")
                top = [(int(i), float(lp.logprob)) for i, lp in row.items()]
                writer.row(d, p, target, float(row[target].logprob), top)
    finally:
        writer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
