#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced full-vocabulary logit dump from Hugging Face transformers.

The ``hf`` driver of logits.py (llmp-logits/1), run inside
``llmp-hf-reference`` offline with the archive mounted read-only:

    logits_hf.py --model DIR [--gguf FILE] --prompts PROMPTS.json --checkpoint REPO@REV[/FILE]
                 --image IMAGE@DIGEST --out DUMP.jsonl [--top-k 20] [--dtype bfloat16]
                 [--device cuda] [--attn sdpa] [--trust-remote-code]
    logits_hf.py --tokenize --model DIR [--gguf FILE] --text-file TEXT --id NAME --out PROMPTS.json

Each document is one forward pass over all its IDs from an empty cache; the
logits of every position are widened to float64 for the log-softmax over the
whole vocabulary. ``--gguf`` loads a GGUF through transformers' own GGUF
reader (it dequantizes; use it for an unquantized GGUF such as F16, where the
weights are the checkpoint's).
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import logits  # noqa: E402


def load(args):
    import torch
    import transformers
    kwargs = {"local_files_only": True, "trust_remote_code": args.trust_remote_code}
    if args.gguf:
        kwargs["gguf_file"] = args.gguf
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, **kwargs)
    if args.tokenize:
        return tokenizer, None
    if args.attn != "default":
        kwargs["attn_implementation"] = args.attn
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=getattr(torch, args.dtype), **kwargs)
    return tokenizer, model.to(args.device).eval()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--gguf")
    parser.add_argument("--tokenize", action="store_true")
    parser.add_argument("--text-file")
    parser.add_argument("--id", default="doc0")
    parser.add_argument("--prompts")
    parser.add_argument("--checkpoint")
    parser.add_argument("--image")
    parser.add_argument("--out", required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--attn", default="sdpa", help="or 'default': transformers' own choice")
    parser.add_argument("--rows", type=int, default=256, help="rows per float64 log-softmax")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--ensure-bos", action="store_true",
                        help="--tokenize: start with the tokenizer's BOS when it has one")
    args = parser.parse_args()

    import torch
    import transformers
    torch.manual_seed(0)
    tokenizer, model = load(args)
    if args.tokenize:
        text = pathlib.Path(args.text_file).read_text()
        ids = tokenizer(text, add_special_tokens=True)["input_ids"]
        bos = tokenizer.bos_token_id
        if args.ensure_bos and bos is not None and (not ids or ids[0] != bos):
            ids = [bos] + ids  # a tokenizer that leaves BOS to the chat template (Gemma)
        logits.write_prompts(args.out, [(args.id, ids)],
                             f"{pathlib.Path(args.text_file).name} tokenized by transformers "
                             f"{transformers.__version__} from {args.model}"
                             + (f" ({args.gguf})" if args.gguf else "")
                             + (", BOS ensured" if args.ensure_bos else ""))
        return 0

    prompts, prompts_sha = logits.load_prompts(args.prompts)
    writer = logits.DumpWriter(
        args.out, engine="transformers", engine_pin=f"transformers=={transformers.__version__}, "
        f"torch=={torch.__version__}", checkpoint=args.checkpoint, image=args.image,
        top_k=args.top_k, prompts_sha256=prompts_sha,
        settings={"dtype": args.dtype, "device": args.device, "attn": args.attn,
                  "gguf": args.gguf, "log_softmax": "float64",
                  "model_class": type(model).__name__,
                  "attn_effective": getattr(model.config, "_attn_implementation", None)},
        drivers=[__file__])
    try:
        with torch.no_grad():
            for d, doc in enumerate(prompts["documents"]):
                ids = torch.tensor([doc["ids"]], dtype=torch.long, device=args.device)
                out = model(input_ids=ids, use_cache=False).logits[0]
                n = ids.shape[1]
                for start in range(0, n - 1, args.rows):
                    end = min(n - 1, start + args.rows)
                    lp = torch.log_softmax(out[start:end].double(), dim=-1)
                    targets = ids[0, start + 1:end + 1]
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
