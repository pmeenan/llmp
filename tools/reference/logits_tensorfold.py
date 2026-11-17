# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced full-vocabulary logit dump from TensorFold's Qwen3.5 families.

The ``tensorfold`` driver of logits.py (llmp-logits/1), run inside a
``llmp-tensorfold`` image offline with the archive mounted read-only:

    logits_tensorfold.py --model DIR --family qwen3_5|qwen3_5_moe
                         --prompts PROMPTS.json --checkpoint REPO@REV
                         --image IMAGE@DIGEST --out DUMP.jsonl
                         [--top-k 20] [--chunk 512] [--context 12288]

TensorFold has no prompt-logprob route, so this drives its own engine in
process, as the U3 Qwen27 source adapter did (m35-u3-quality, fa3fed79):
the engine loads the checkpoint (MLX affine, EXL3 or NVFP4: its own loader
chooses), each document is prefilled through the family's
``prefill_chunk(w, tokens, state, every=True)`` in ``--chunk``-row pieces
(the engine's own prompt path, BF16 prompt arithmetic, BF16 K/V), and the
head's logits of every row (``forward._mm(rows, w.head)``) are widened to
float64 for the log-softmax over the whole vocabulary. ``--chunk`` is the
geometry knob for the reference's self-variance.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import logits  # noqa: E402


def load_engine(family: str, model: pathlib.Path, context: int):
    if family == "qwen3_5":
        from tensorfold.families.qwen3_5.cuda.engine import Qwen27Engine
        engine = Qwen27Engine(model, None, streams=1, tp=1, context=context, context_explicit=True,
                              vision=False, max_rows=16)
        return engine, getattr(engine, "room", None)
    from tensorfold.families.qwen3_5_moe.cuda.engine import Qwen36Engine
    engine = Qwen36Engine(model, depth=0, context=context, context_explicit=True, streams=1)
    return engine, getattr(engine, "room", None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, type=pathlib.Path)
    parser.add_argument("--family", required=True, choices=["qwen3_5", "qwen3_5_moe"])
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--chunk", type=int, default=512, help="prompt rows a prefill_chunk call")
    parser.add_argument("--context", type=int, default=12288)
    parser.add_argument("--rows", type=int, default=256, help="rows per float64 log-softmax")
    args = parser.parse_args()

    import torch
    import tensorfold
    from tensorfold.cuda import prompt_precision
    from tensorfold.families.qwen3_5.cuda.forward import State, _mm
    from tensorfold.families.qwen3_5.cuda.prefill import prefill_chunk

    prompt_precision.set_fp8(False)
    if prompt_precision.fp8():
        raise logits.Refused("TensorFold prompt precision is not BF16")
    torch.manual_seed(0)
    prompts, prompts_sha = logits.load_prompts(args.prompts)
    longest = max(len(doc["ids"]) for doc in prompts["documents"])
    if longest > args.context:
        raise logits.Refused(f"a document of {longest} IDs exceeds --context {args.context}")
    engine, room = load_engine(args.family, args.model, args.context)
    w = engine.w
    vocab = w.config.vocab
    writer = logits.DumpWriter(
        args.out, engine="tensorfold",
        engine_pin=f"tensorfold=={getattr(tensorfold, '__version__', '?')}, torch=={torch.__version__}",
        checkpoint=args.checkpoint, image=args.image, top_k=args.top_k, prompts_sha256=prompts_sha,
        settings={"family": args.family, "chunk": args.chunk, "prompt_precision": "bf16",
                  "context": args.context, "log_softmax": "float64"},
        drivers=[__file__])
    try:
        with torch.inference_mode():
            for d, doc in enumerate(prompts["documents"]):
                ids = doc["ids"]
                n = len(ids)
                st = State(w)
                st.limit = engine.context_window
                if room is not None:
                    st.room = room
                targets_all = torch.tensor(ids, dtype=torch.long, device=w.norm.device)
                # rows [0, n-1) predict ids[1:]; the last row predicts nothing
                for a in range(0, n - 1, args.chunk):
                    b = min(n - 1, a + args.chunk)
                    tokens = torch.tensor(ids[a:b], dtype=torch.int32, device=w.norm.device)
                    hidden, _ = prefill_chunk(w, tokens, st, every=True)
                    if hidden is None or hidden.shape[0] != b - a or st.pos != b:
                        raise logits.Refused("TensorFold prefill row/state contract changed")
                    for lo in range(0, b - a, args.rows):
                        hi = min(b - a, lo + args.rows)
                        out = _mm(hidden[lo:hi].contiguous(), w.head)
                        if out.ndim != 2 or out.shape[1] < vocab or not torch.isfinite(out).all():
                            raise logits.Refused("TensorFold head returned invalid logits")
                        lp = torch.log_softmax(out[:, :vocab].double(), dim=-1)
                        targets = targets_all[a + lo + 1:a + hi + 1]
                        target_lp = lp.gather(1, targets[:, None])[:, 0].tolist()
                        values, indices = lp.topk(args.top_k, dim=-1)
                        values, indices = values.tolist(), indices.tolist()
                        for j in range(hi - lo):
                            writer.row(d, a + lo + j + 1, int(targets[j]), target_lp[j],
                                       list(zip(indices[j], values[j])))
                        del out, lp
                    del hidden, tokens
                del st
    finally:
        writer.close()
        close = getattr(engine, "close", None)
        if close is not None:
            close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
