# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

"""Warm retrieval ABBA on spark-b, run from the project root under --gpu.

Set LLMP_COLQWEN_ARTIFACT and LLMP_RETRIEVAL_PROJECTIONS as for RetrievalGpuTest.
Default ColQwen query arms include tokenization through normalized host rows.
Set LLMP_SIGLIP_ABBA=text or vision for encoder-only measurements from prepared
host inputs to normalized host rows. These exclude tokenization and image decode.
Set LLMP_DOCUMENT_ABBA=1 for ColQwen from a decoded page to normalized host rows.
Set LLMP_RETRIEVAL_HTTP_PORT to measure the live HTTP endpoint including JSON
and image decode against Transformers with its processor and an in-memory PIL page.
See docs/model-support.md for the required artifact and reference paths.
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
    tower = os.getenv("LLMP_SIGLIP_ABBA")
    if tower and tower not in ("text", "vision"):
        raise ValueError("expected text or vision")
    flag = f"LLMP_SIGLIP_ABBA={tower}" if tower else "LLMP_QUERY_ABBA=1"
    case = "SiglipDualEncoder" if tower else "ColQwenQuery"
    name = f"SigLIP {tower} encoder" if tower else "ColQwen query"
    if os.getenv("LLMP_DOCUMENT_ABBA"):
        flag, case, name = "LLMP_DOCUMENT_ABBA=1", "ColQwenDocument", "ColQwen document"
    reference = ["docker", "run", "--rm", "-i", "--gpus", "all",
                 "-e", "NVIDIA_TF32_OVERRIDE=0", "-e", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0",
                 "-e", flag, "-v", "/mnt/llm/checkpoints/hf:/hf:ro",
                 "-v", f"{Path(__file__).resolve().parent}:/ref:ro",
                 "llmp-hf-reference:20261207", "python", "/ref/multimodal_embeddings.py"]
    native = ["build/spark-local/tests/unit/embedding_retrieval_gpu_test",
              f"--gtest_filter=RetrievalGpuTest.{case}"]
    if port := os.getenv("LLMP_RETRIEVAL_HTTP_PORT"):
        model = "siglip" if tower else "colqwen"
        side = "document" if tower == "vision" or os.getenv("LLMP_DOCUMENT_ABBA") else "query"
        native = [sys.executable, str(Path(__file__).with_name("retrieval_http.py")), model,
                  os.environ["LLMP_RETRIEVAL_PROJECTIONS"], os.environ["LLMP_RETRIEVAL_TRUTH"],
                  "--port", port, "--time", side]
        name += " HTTP"
        reference[4:4] = ["-e", "LLMP_REFERENCE_INTAKE=1"]
    opts = dict(stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    key, value = flag.split("=", 1)
    with subprocess.Popen(native, env={**os.environ, key: value}, **opts) as a:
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
    result = evaluate_cell(name=name, phase="prefill", metric="latency",
                           blocks=blocks, reference="transformers", equiv_bound=0.01)
    print(result)
    print("median speedup", statistics.median(result.block_ratios))


if __name__ == "__main__":
    main()
