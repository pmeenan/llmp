# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen-Image-2.1 BF16 in diffusers, batched: the comparator of slice IMGB.

Runs inside the image-reference container (../image-reference/Dockerfile) on a
Spark, as ../fast-swap/image_baseline.py does. Cells as image_bench.py's: CxN
is one pipeline call of C prompts (image_bench.py's PROMPTS) with
num_images_per_prompt N, the way diffusers batches; its images/s is C·N over
the call's wall time, which is also every image's latency.

    diffusers_batch.py MODEL OUT.json SIZE STEPS CELLS [REPEATS]
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from image_bench import PROMPTS  # noqa: E402


def main():
    model, out = Path(sys.argv[1]), Path(sys.argv[2])
    width, height = map(int, sys.argv[3].split("x"))
    steps = int(sys.argv[4])
    cells = [tuple(map(int, c.split("x"))) for c in sys.argv[5].split(",")]
    repeats = int(sys.argv[6]) if len(sys.argv) > 6 else 2
    import torch
    from diffusers import QwenImage21Pipeline
    pipe = QwenImage21Pipeline.from_pretrained(str(model), torch_dtype=torch.bfloat16,
                                               local_files_only=True, use_safetensors=True)
    pipe.to("cuda")
    report = {"torch": torch.__version__, "device": torch.cuda.get_device_name(),
              "size": sys.argv[3], "steps": steps, "cells": []}
    for concurrency, n in cells:
        passes = []
        for _ in range(1 + repeats):
            torch.cuda.synchronize()
            start = time.time()
            result = pipe(prompt=PROMPTS[:concurrency], width=width, height=height,
                          output_resolution=width, num_inference_steps=steps,
                          true_cfg_scale=1.0, use_kv_cache=True, num_images_per_prompt=n,
                          generator=torch.Generator("cuda").manual_seed(42))
            torch.cuda.synchronize()
            wall = time.time() - start
            assert len(result.images) == concurrency * n
            passes.append({"wall_s": wall, "images_s": concurrency * n / wall})
        report["cells"].append({"cell": f"{concurrency}x{n}", "passes": passes})
        print(json.dumps(report["cells"][-1]), flush=True)
    report["cuda_max_allocated_bytes"] = torch.cuda.max_memory_allocated()
    out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
