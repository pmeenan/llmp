# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

"""Warm ColQwen query-only ABBA on spark-b, run from the project root under --gpu.

Set LLMP_COLQWEN_ARTIFACT and LLMP_RETRIEVAL_PROJECTIONS as for RetrievalGpuTest.
Both arms include tokenization through normalized host rows, excluding JSON.
"""

import os
from pathlib import Path
import statistics
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parity_gate import BlockSample, evaluate_cell


def read(worker, prefix):
    for line in worker.stdout:
        if line.startswith(prefix):
            return line.removeprefix(prefix).strip()
        print(line.rstrip(), flush=True)
    raise RuntimeError(f"worker stopped before {prefix}: {worker.wait()}")


def arm(worker):
    worker.stdin.write("run\n")
    worker.stdin.flush()
    return float(read(worker, "SECONDS "))


def main():
    reference = ["docker", "run", "--rm", "-i", "--gpus", "all",
                 "-e", "NVIDIA_TF32_OVERRIDE=0", "-e", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0",
                 "-e", "LLMP_QUERY_ABBA=1", "-v", "/mnt/llm/checkpoints/hf:/hf:ro",
                 "-v", f"{Path(__file__).resolve().parent}:/ref:ro",
                 "llmp-hf-reference:20261207", "python", "/ref/multimodal_embeddings.py"]
    native = ["build/spark-local/tests/unit/embedding_retrieval_gpu_test"]
    opts = dict(stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    with subprocess.Popen(native, env=dict(os.environ, LLMP_QUERY_ABBA="1"), **opts) as a:
        read(a, "READY")
        with subprocess.Popen(reference, **opts) as b:
            read(b, "READY")
            for worker in (a, b):
                arm(worker)
            blocks = []
            for _ in range(3):
                a1, b1, b2, a2 = arm(a), arm(b), arm(b), arm(a)
                blocks.append(BlockSample((a1, a2), (b1, b2)))
                print(blocks[-1], flush=True)
            for worker in (a, b):
                worker.communicate("stop\n")
                if worker.returncode:
                    raise RuntimeError(f"worker failed: {worker.returncode}")
    result = evaluate_cell(name="ColQwen query", phase="prefill", metric="latency",
                           blocks=blocks, reference="transformers", equiv_bound=0.01)
    print(result)
    print("median speedup", statistics.median(result.block_ratios))


if __name__ == "__main__":
    main()
