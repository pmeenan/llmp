#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Golden dequantized weights from AutoAWQ and MLX, on real archived tensors.

  - AWQ (GEMM, 4-bit, group 128, zero points): AutoAWQ 0.2.9's own
    ``awq/utils/packing_utils.py:dequantize_gemm`` on a real module of
    casperhansen/llama-3.3-70b-instruct-awq, loaded by file path from the
    source archive baked into the image (never installed).
  - MLX affine (4-bit and 8-bit, group 64): ``mlx.core.dequantize`` (MLX
    0.32.4, CPU) on real modules of TensorFold's MLX 4-bit Qwen checkpoints.

Scales (and MLX biases) are widened exactly to F32 before the upstream
function runs, so its arithmetic is not rounded to F16/BF16 and the comparison
with our F32 decode is arithmetic-exact; this is the only change to the call.
The golden holds 64 consecutive output features from the middle of each
module as F32 rows (out x in), kept as the SHA-256 of their bytes plus 16 sampled values (decode_golden_json.py).

GPTQ (shuyuej) and the RedHatAI compressed-tensors checkpoint have no case:
they use desc_act / actorder=group (non-static g_idx), which our importer
refuses. The static compressed-tensors checkpoints (Gemma 4 QAT W4A16) are
compared by ct_decode_golden.py.

Run only through ``quant_decode_golden.sh`` (the pinned quant image, no
network, archive read-only).
"""

import argparse
import importlib.util
import json
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import golden  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import decode_golden_json  # noqa: E402

OUTPUT = "affine_decode.json"
ROWS = 64

AWQ_REPO = "casperhansen/llama-3.3-70b-instruct-awq@64d255621f40b42adaf6d1f32a47e1d4534c0f14"
MLX27_REPO = "TensorFold/Qwen3.8-27B-MLX-4bit@70ae7fac63274ff2eac54152031433374cb80f2f"
MLX35_REPO = "TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP@81169a9bc511a27c1b4eedb77a2cd98ced431847"

# kind, name, repo, shard, module, bits, group
CASES = [
    ("awq", "awq_q_proj", AWQ_REPO, "model-00001-of-00009.safetensors",
     "model.layers.0.self_attn.q_proj", 4, 128),
    ("awq", "awq_down_proj", AWQ_REPO, "model-00001-of-00009.safetensors",
     "model.layers.0.mlp.down_proj", 4, 128),
    ("mlx", "mlx_4bit_g64", MLX27_REPO, "model-00001-of-00003.safetensors",
     "language_model.model.layers.0.mlp.down_proj", 4, 64),
    ("mlx", "mlx_8bit_g64", MLX35_REPO, "model-00001-of-00004.safetensors",
     "language_model.model.layers.0.mlp.gate", 8, 64),
]

DTYPES = {"I32": np.int32, "U32": np.uint32, "F16": np.float16, "F32": np.float32}


def read_tensor(path, name):
    """(numpy array or uint16 words for BF16, dtype string) from a safetensors file."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        entry = header[name]
        begin, end = entry["data_offsets"]
        f.seek(8 + n + begin)
        raw = f.read(end - begin)
    dtype = entry["dtype"]
    if dtype == "BF16":
        arr = np.frombuffer(raw, dtype=np.uint16).reshape(entry["shape"])
    else:
        arr = np.frombuffer(raw, dtype=DTYPES[dtype]).reshape(entry["shape"])
    return arr.copy(), dtype


def bf16_to_f32(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def load_awq_packing():
    path = Path("/opt/quant/autoawq-0.2.9/awq/utils/packing_utils.py")
    spec = importlib.util.spec_from_file_location("awq_packing_utils", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--command", required=True)
    parser.add_argument("--hf-root", required=True)
    args = parser.parse_args()

    import mlx.core as mx

    packing = load_awq_packing()
    tensors, cases, files = {}, [], {}
    for kind, name, repo, shard, module, bits, group in CASES:
        path = Path(args.hf_root) / repo / shard
        if kind == "awq":
            qw, _ = read_tensor(path, module + ".qweight")
            qz, _ = read_tensor(path, module + ".qzeros")
            sc, _ = read_tensor(path, module + ".scales")
            dq = packing.dequantize_gemm(
                torch.from_numpy(qw), torch.from_numpy(qz),
                torch.from_numpy(sc).to(torch.float32), bits, group)  # (in, out) F32
            full = dq.t().contiguous()  # (out, in)
        else:
            w, _ = read_tensor(path, module + ".weight")
            s, sd = read_tensor(path, module + ".scales")
            b, bd = read_tensor(path, module + ".biases")
            assert sd == "BF16" and bd == "BF16", (sd, bd)
            out = mx.dequantize(mx.array(w), mx.array(bf16_to_f32(s)), mx.array(bf16_to_f32(b)),
                                group_size=group, bits=bits, mode="affine")
            assert out.dtype == mx.float32, out.dtype
            full = torch.from_numpy(np.array(out))  # (out, in)
        out_features = full.shape[0]
        first = (out_features // 2 // ROWS) * ROWS if out_features > ROWS else 0
        rows = min(ROWS, out_features)
        window = full[first:first + rows].to(torch.float32).contiguous()
        tensors[name] = window
        cases.append({**decode_golden_json.hashed_case(name, window.numpy().astype("<f4").tobytes()),"name": name, "kind": kind, "repo": repo, "file": shard, "module": module,
                      "bits": bits, "group": group, "out_features": out_features,
                      "in_features": full.shape[1], "first_row": first, "rows": rows})
        files.setdefault(repo, set()).add(shard)
        print(name, tuple(tensors[name].shape), float(tensors[name].abs().max()), flush=True)

    out = Path(args.out_dir)
    (out / OUTPUT).write_text(json.dumps({
        "format": "llmp-c9-hashed-golden/1",
        "reference": "AutoAWQ 0.2.9 dequantize_gemm; mlx.core.dequantize 0.32.4 (CPU); scales and "
                     "biases widened to F32 first; rows are (output feature, input feature); "
                     "sha256 is of the F32 little-endian row-major output bytes",
        "sample_rule": decode_golden_json.SAMPLE_RULE,
        "cases": cases}, indent=1) + "\n")
    golden.write_provenance(
        out, generator="tools/reference/quant_decode_golden.py", command=args.command,
        image=args.container,
        source_pin=f"autoawq 0.2.9 (sdist sha256 f3397687118c7d23c769de0de05ff1dca8950a2644acbe1b6eb1399c691fe7ee); "
                   f"mlx {mx.__version__ if hasattr(mx, '__version__') else '0.32.4'}; torch {torch.__version__}",
        checkpoints=[golden.archive_files(args.hf_root, repo, sorted(fs))
                     for repo, fs in sorted(files.items())],
        outputs=[OUTPUT])


if __name__ == "__main__":
    main()
