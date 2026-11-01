# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Pinned TensorFold MLX 4-Bit Teacher32 or fixed-prefix frontier diagnostic.

Runs TensorFold (ed78d6fc) on Qwen3.8 Flash-Next MLX 4-bit (groups of 32).
Generates 32-row Teacher32 heads or 1-row frontier head under same conditioning.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import tensorfold
from tensorfold.cuda import prompt_precision
from tensorfold.families.qwen4_exp.cuda import decode
from tensorfold.families.qwen4_exp.cuda.engine import FlashNextEngine


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--histories", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixed-prefix-rows", type=int, choices=[0, 29], default=0,
                        help="append exactly 29 retained history IDs and observe only its prefill frontier")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    manifest = json.loads(Path("/reference/tf-source.json").read_text())
    if manifest["commit"] != "ed78d6fc204d89d90b045bf033d6551e7714f3a1":
        raise RuntimeError("reference commit differs")
    package = Path("/reference/package")
    if not Path(tensorfold.__file__).is_relative_to(package):
        raise RuntimeError("old dependency package imported")

    prompt = json.loads(args.inputs.read_text())["decode"][0]["prompt_token_ids"]
    histories = json.loads(args.histories.read_text())
    history = histories["plain"] if isinstance(histories, dict) else histories

    if len(prompt) != 1536 or len(history) != 32:
        raise RuntimeError("reference work differs: expected 1536 prompt and 32 history")

    if os.environ.get("TENSORFOLD_PREFILL_ROWS") != "512":
        raise RuntimeError("reference prefill envelope differs")

    prompt_precision.set_fp8(False)
    engine = FlashNextEngine(args.model, depth=3, confidence=0.0,
                             draft_vocab="default", max_len=2048,
                             context_explicit=True, graphs=True, kv_dtype="bf16",
                             streams=1)

    try:
        if engine.context_window != 2048 or engine.max_len != 2052 or engine.prefill_rows != 512:
            raise RuntimeError("MLX diagnostic admitted policy differs")

        serial_initialized_here = engine.serial is None
        if serial_initialized_here:
            engine.serial = engine.e.twin()
        serial = engine.serial
        if serial.graphs is not None:
            raise RuntimeError("public serial teacher unexpectedly captured")

        allocation_before_teacher = torch.cuda.memory_allocated()
        actual_prompt = prompt + history[:args.fixed_prefix_rows]
        suffix_forward_calls = 0
        heads = []
        original_sample = serial.sample

        def capture_frontier(logits, positions, sampling, **kwargs):
            heads.append(logits[:1].float().cpu().numpy().copy())
            return original_sample(logits, positions, sampling, **kwargs)

        serial.sample = capture_frontier
        try:
            decode.prefill(serial, actual_prompt, None, mtp=False)
        finally:
            serial.sample = original_sample

        for token in ([] if args.fixed_prefix_rows else history[:-1]):
            suffix_forward_calls += 1
            logits = serial.forward([token])
            heads.append(logits[:1].float().cpu().numpy().copy())
            decode.commit(serial.w, serial.st, serial.buf, 1, 1)

        data = np.concatenate(heads, axis=0)
        expected_rows = 1 if args.fixed_prefix_rows else 32
        if data.shape != (expected_rows, 248320) or not np.isfinite(data).all():
            raise RuntimeError("incomplete/nonfinite diagnostic teacher heads: shape=" + str(data.shape))

        filename = "mlx-frontier-head.f32" if args.fixed_prefix_rows else "mlx-teacher32-heads.f32"
        path = args.out / filename
        data.astype("<f4").tofile(path)
        torch.cuda.synchronize()

        binding = dict(module=tensorfold.__file__, version=tensorfold.__version__,
                       torch=torch.__version__, cuda=torch.version.cuda,
                       context=engine.context_window, cache_slots=engine.max_len,
                       prefill_rows=engine.prefill_rows,
                       allocated_before_teacher=allocation_before_teacher,
                       allocated_after_teacher=torch.cuda.memory_allocated(),
                       peak_allocated=torch.cuda.max_memory_allocated(),
                       kv_dtype=engine.kv_dtype, depth=engine.depth,
                       confidence=engine.confidence,
                       actual_draft_vocab=len(engine.w.draft_ids))

        (args.out / ("diagnostic-frontier.json" if args.fixed_prefix_rows else "diagnostic-teacher32.json")).write_text(json.dumps(dict(
            scope=("fixed-prefix29 MLX prompt frontier" if args.fixed_prefix_rows else "same-conditioned MLX-prompt Teacher32"),
            binding=binding, teacher_history=history, fixed_prefix_rows=args.fixed_prefix_rows,
            prompt_rows=len(actual_prompt),
            suffix_forward_calls=suffix_forward_calls, heads_sha256=sha(path),
            heads_file=filename), indent=2) + "\n")
    finally:
        engine.shutdown()
        engine.close()
        torch.cuda.synchronize()

    del engine
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    print("TENSORFOLD_MLX_DIAGNOSTIC_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
