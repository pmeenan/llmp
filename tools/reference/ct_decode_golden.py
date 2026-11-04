#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Golden dequantized compressed-tensors pack-quantized weights, on real archived tensors.

compressed-tensors 0.20.1's own ``PackedQuantizationCompressor.decompress``
(``unpack_from_int32`` then ``dequantize`` under the checkpoint's own
``QuantizationArgs``) on real modules of Google's Gemma 4 QAT W4A16
compressed-tensors checkpoints (symmetric int4, group 32, ``actorder: null``,
so static group order). The BF16 ``weight_scale`` is widened exactly to F32
before the call (so ``dequantize`` computes in F32); this is the only change
to the call. The golden holds 32 consecutive output features from the middle
of each module as F32 rows (out x in), kept as the SHA-256 of their bytes plus 16 sampled values (decode_golden_json.py). ``M35RealWeightsTest`` decodes the same
modules through our import route and CPU decoder under
``m35-c9-ct-decode/golden/bounds.json``.

Run only through ``ct_decode_golden.sh`` (the pinned quant image, no network,
archive read-only).
"""

import argparse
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

OUTPUT = "ct_decode.json"
ROWS = 32

E2B = "google/gemma-4-E2B-it-qat-w4a16-ct@971342c08f607aa7779983f6b5289778b5d271a7"
G12B = "google/gemma-4-12B-it-qat-w4a16-ct@1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee"

# name, repo, shard, module
CASES = [
    ("ct_e2b_q_proj", E2B, "model.safetensors", "model.language_model.layers.0.self_attn.q_proj"),
    ("ct_e2b_down_proj", E2B, "model.safetensors", "model.language_model.layers.0.mlp.down_proj"),
    ("ct_12b_down_proj", G12B, "model.safetensors", "model.language_model.layers.0.mlp.down_proj"),
]

DTYPES = {"I32": np.int32, "I64": np.int64}


def read_tensor(path, name):
    """(numpy array, or uint16 words for BF16; dtype string) from a safetensors file."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        entry = header[name]
        begin, end = entry["data_offsets"]
        f.seek(8 + n + begin)
        raw = f.read(end - begin)
    dtype = entry["dtype"]
    words = np.uint16 if dtype == "BF16" else DTYPES[dtype]
    return np.frombuffer(raw, dtype=words).reshape(entry["shape"]).copy(), dtype


def weight_args(config_path):
    """The checkpoint's own weights QuantizationArgs (the single Linear group)."""
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme

    q = json.loads(Path(config_path).read_text())["quantization_config"]
    assert q["format"] == "pack-quantized", q["format"]
    (group,) = q["config_groups"].values()
    w = group["weights"]
    assert w["actorder"] is None and w["symmetric"] and w["strategy"] == "group", w
    return QuantizationScheme(targets=group["targets"], weights=QuantizationArgs(**w)), w


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--command", required=True)
    parser.add_argument("--hf-root", required=True)
    args = parser.parse_args()

    import compressed_tensors
    from compressed_tensors.compressors.pack_quantized import PackedQuantizationCompressor

    tensors, cases, files = {}, [], {}
    for name, repo, shard, module in CASES:
        directory = Path(args.hf_root) / repo
        scheme, w = weight_args(directory / "config.json")
        path = directory / shard
        packed, pd = read_tensor(path, module + ".weight_packed")
        scale, sd = read_tensor(path, module + ".weight_scale")
        shape, _ = read_tensor(path, module + ".weight_shape")
        assert pd == "I32" and sd == "BF16", (pd, sd)
        scale_f32 = (scale.astype(np.uint32) << 16).view(np.float32)
        state = {"weight_packed": torch.from_numpy(packed),
                 "weight_scale": torch.from_numpy(scale_f32),
                 "weight_shape": torch.from_numpy(shape)}
        full = PackedQuantizationCompressor.decompress(state, scheme)["weight"]  # (out, in)
        assert full.dtype == torch.float32 and tuple(full.shape) == tuple(shape.tolist())
        out_features = full.shape[0]
        first = (out_features // 2 // ROWS) * ROWS if out_features > ROWS else 0
        rows = min(ROWS, out_features)
        window = full[first:first + rows].contiguous()
        tensors[name] = window
        cases.append({**decode_golden_json.hashed_case(name, window.numpy().astype("<f4").tobytes()),"name": name, "repo": repo, "file": shard, "module": module,
                      "bits": w["num_bits"], "group": w["group_size"],
                      "out_features": out_features, "in_features": int(full.shape[1]),
                      "first_row": first, "rows": rows})
        files.setdefault(repo, set()).add(shard)
        print(name, tuple(tensors[name].shape), float(tensors[name].abs().max()), flush=True)

    out = Path(args.out_dir)
    (out / OUTPUT).write_text(json.dumps({
        "format": "llmp-c9-hashed-golden/1",
        "reference": f"compressed-tensors {compressed_tensors.__version__} "
                     "PackedQuantizationCompressor.decompress; BF16 scales widened to F32 first; "
                     "rows are (output feature, input feature); sha256 is of the F32 "
                     "little-endian row-major output bytes",
        "sample_rule": decode_golden_json.SAMPLE_RULE,
        "cases": cases}, indent=1) + "\n")
    golden.write_provenance(
        out, generator="tools/reference/ct_decode_golden.py", command=args.command,
        image=args.container,
        source_pin=f"compressed-tensors {compressed_tensors.__version__}; torch {torch.__version__}",
        checkpoints=[golden.archive_files(args.hf_root, repo, sorted(fs | {"config.json"}),
                                          verify_bytes=("config.json",))
                     for repo, fs in sorted(files.items())],
        outputs=[OUTPUT])


if __name__ == "__main__":
    main()
