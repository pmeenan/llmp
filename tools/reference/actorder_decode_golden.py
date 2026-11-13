#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Golden dequantized act-order GPTQ and compressed-tensors weights, on real archived tensors.

GPTQModel 7.8.0's own ``TorchLinear.dequantize_weight`` (``scales[g_idx] * (q -
zeros[g_idx])``, every input column taking its group from ``g_idx``) on real
modules of two act-order checkpoints whose ``g_idx`` is not static group order:

* shuyuej's Llama 3.3 70B GPTQ (``desc_act: true``, GPTQ v1 zero points): the
  module's ``qweight``, ``qzeros``, ``scales`` and ``g_idx`` loaded as stored,
  then GPTQModel's ``convert_gptq_v1_to_v2_format_module``, as its loader does;
* RedHatAI's Llama 3.3 70B W4A16 compressed-tensors checkpoint (``actorder:
  group``, symmetric int4, group 128). compressed-tensors 0.20.1 (the pinned
  library) has no ``g_idx`` path in its decompressor, so its own
  ``unpack_from_int32`` unpacks the signed codes and the generator repacks them,
  plus 8, into GPTQ's int32 layout (``qweight`` [K / 8, N], code k at bits
  4 (k mod 8) of word k / 8) with the symmetric zero point 8 in v2 ``qzeros``,
  for the same GPTQModel call.

The F16 or BF16 scales are widened exactly to F32 before the call (so
``dequantize_weight`` computes in F32); this is the only change to the call.
The golden holds 32 consecutive output features from the middle of each module
as F32 rows (out x in), kept as the SHA-256 of their bytes plus 16 sampled
values (decode_golden_json.py). ``M35RealWeightsTest`` decodes the same modules
through our import route and CPU decoder under
``m35-f11b-actorder-decode/golden/bounds.json``.

Run only through ``actorder_decode_golden.sh`` (the pinned quant image, no
network, archive read-only).
"""

import argparse
import json
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/opt/quant/gptqmodel-7.8.0")

import golden  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import decode_golden_json  # noqa: E402

OUTPUT = "actorder_decode.json"
ROWS = 32

GPTQ = "shuyuej/Llama-3.3-70B-Instruct-GPTQ@3a7f7f7d46e362291821aaefb0a38b632f1190a8"
CT = "RedHatAI/Llama-3.3-70B-Instruct-quantized.w4a16@da23851b92f5ea8023d6c70f790feb8e05269812"

# name, repo, module
CASES = [
    ("gptq_q_proj", GPTQ, "model.layers.0.self_attn.q_proj"),
    ("gptq_down_proj", GPTQ, "model.layers.0.mlp.down_proj"),
    ("gptq_l40_v_proj", GPTQ, "model.layers.40.self_attn.v_proj"),
    ("ct_q_proj", CT, "model.layers.0.self_attn.q_proj"),
    ("ct_down_proj", CT, "model.layers.0.mlp.down_proj"),
    ("ct_l40_v_proj", CT, "model.layers.40.self_attn.v_proj"),
]

DTYPES = {"I32": np.int32, "I64": np.int64, "F16": np.float16}


def read_tensor(directory, name):
    """(numpy array, or uint16 words for BF16; dtype string; shard) of a tensor."""
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    shard = index["weight_map"][name]
    with open(directory / shard, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        entry = header[name]
        begin, end = entry["data_offsets"]
        f.seek(8 + n + begin)
        raw = f.read(end - begin)
    dtype = entry["dtype"]
    words = np.uint16 if dtype == "BF16" else DTYPES[dtype]
    return np.frombuffer(raw, dtype=words).reshape(entry["shape"]).copy(), dtype, shard


def widened(scale, dtype):
    """F16 or BF16 scales as exactly equal F32."""
    if dtype == "BF16":
        return (scale.astype(np.uint32) << 16).view(np.float32)
    assert dtype == "F16", dtype
    return scale.astype(np.float32)


def assert_act_order(g_idx, group):
    k = g_idx.shape[0]
    assert not np.array_equal(g_idx, np.arange(k, dtype=np.int64) // group), "static g_idx"
    assert np.array_equal(np.bincount(g_idx, minlength=k // group), np.full(k // group, group))


def gptq_case(directory, module, q):
    """GPTQ v1 tensors as stored; (K, N, group, buffers, v1)."""
    qweight, _, s1 = read_tensor(directory, module + ".qweight")
    qzeros, _, s2 = read_tensor(directory, module + ".qzeros")
    scales, sd, s3 = read_tensor(directory, module + ".scales")
    g_idx, _, s4 = read_tensor(directory, module + ".g_idx")
    assert q["quant_method"] == "gptq" and q["desc_act"] and q["bits"] == 4, q
    assert q.get("checkpoint_format", "gptq") == "gptq", q
    group = q["group_size"]
    k, n = qweight.shape[0] * 8, qweight.shape[1]
    assert_act_order(g_idx.astype(np.int64), group)
    return k, n, group, {"qweight": qweight, "qzeros": qzeros, "scales": widened(scales, sd),
                         "g_idx": g_idx}, True, {s1, s2, s3, s4}


def ct_case(directory, module, q):
    """compressed-tensors tensors repacked to GPTQ v2 with zero point 8."""
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

    assert q["format"] == "pack-quantized", q["format"]
    (cfg,) = q["config_groups"].values()
    w = cfg["weights"]
    assert w["actorder"] == "group" and w["symmetric"] and w["num_bits"] == 4, w
    assert w["strategy"] == "group", w
    group = w["group_size"]
    packed, pd, s1 = read_tensor(directory, module + ".weight_packed")
    scale, sd, s2 = read_tensor(directory, module + ".weight_scale")
    shape, _, s3 = read_tensor(directory, module + ".weight_shape")
    g_idx, _, s4 = read_tensor(directory, module + ".weight_g_idx")
    assert pd == "I32", pd
    n, k = (int(v) for v in shape)
    assert_act_order(g_idx.astype(np.int64), group)
    signed = unpack_from_int32(torch.from_numpy(packed), 4, torch.Size((n, k)))  # (N, K) int8
    assert signed.shape == (n, k) and int(signed.min()) >= -8 and int(signed.max()) <= 7
    codes = (signed.to(torch.int64) + 8).T.contiguous().numpy()  # (K, N) unsigned
    words = np.zeros((k // 8, n), dtype=np.uint32)
    for j in range(8):
        words |= codes[j::8, :].astype(np.uint32) << np.uint32(4 * j)
    qzeros = np.full((k // group, n // 8), 0x88888888, dtype=np.uint32)
    return k, n, group, {"qweight": words.view(np.int32), "qzeros": qzeros.view(np.int32),
                         "scales": widened(scale, sd).T.copy(), "g_idx": g_idx}, False, \
        {s1, s2, s3, s4}


def dequantize(k, n, group, buffers, v1):
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.utils.model import convert_gptq_v1_to_v2_format_module

    m = TorchLinear(bits=4, group_size=group, sym=True, desc_act=True, in_features=k,
                    out_features=n, bias=False, pack_dtype=torch.int32)
    m.qweight.data.copy_(torch.from_numpy(buffers["qweight"]))
    m.qzeros.data.copy_(torch.from_numpy(buffers["qzeros"]))
    m.g_idx.data.copy_(torch.from_numpy(buffers["g_idx"]))
    m.scales = torch.from_numpy(buffers["scales"])  # F32: the call computes in F32
    if v1:
        convert_gptq_v1_to_v2_format_module(m, bits=4, pack_dtype=torch.int32)
    with torch.inference_mode():
        full = m.dequantize_weight()  # (in, out)
    assert full.dtype == torch.float32 and tuple(full.shape) == (k, n), (full.dtype, full.shape)
    return full.T.contiguous()  # (out, in)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--command", required=True)
    parser.add_argument("--hf-root", required=True)
    args = parser.parse_args()

    import compressed_tensors
    import gptqmodel

    cases, files = [], {}
    for name, repo, module in CASES:
        directory = Path(args.hf_root) / repo
        q = json.loads((directory / "config.json").read_text())["quantization_config"]
        k, n, group, buffers, v1, shards = (gptq_case if repo == GPTQ else ct_case)(
            directory, module, q)
        full = dequantize(k, n, group, buffers, v1)
        first = (n // 2 // ROWS) * ROWS
        window = full[first:first + ROWS].contiguous()
        cases.append({**decode_golden_json.hashed_case(name, window.numpy().astype("<f4").tobytes()),
                      "name": name, "repo": repo, "module": module, "bits": 4, "group": group,
                      "out_features": n, "in_features": k, "first_row": first, "rows": ROWS})
        files.setdefault(repo, set()).update(shards | {"model.safetensors.index.json"})
        print(name, tuple(window.shape), float(window.abs().max()), flush=True)

    out = Path(args.out_dir)
    (out / OUTPUT).write_text(json.dumps({
        "format": "llmp-c9-hashed-golden/1",
        "reference": f"GPTQModel {gptqmodel.__version__} TorchLinear.dequantize_weight "
                     "(scales[g_idx] * (q - zeros[g_idx])); GPTQ v1 zero points converted by its "
                     "convert_gptq_v1_to_v2_format_module; compressed-tensors "
                     f"{compressed_tensors.__version__} unpack_from_int32 codes repacked to GPTQ "
                     "int32 with zero point 8; F16/BF16 scales widened to F32 first; rows are "
                     "(output feature, input feature); sha256 is of the F32 little-endian "
                     "row-major output bytes",
        "sample_rule": decode_golden_json.SAMPLE_RULE,
        "cases": cases}, indent=1) + "\n")
    golden.write_provenance(
        out, generator="tools/reference/actorder_decode_golden.py", command=args.command,
        image=args.container,
        source_pin=f"gptqmodel {gptqmodel.__version__} (sdist); compressed-tensors "
                   f"{compressed_tensors.__version__}; torch {torch.__version__}",
        checkpoints=[golden.archive_files(args.hf_root, repo, sorted(fs | {"config.json"}),
                                          verify_bytes=("config.json",
                                                        "model.safetensors.index.json"))
                     for repo, fs in sorted(files.items())],
        outputs=[OUTPUT])


if __name__ == "__main__":
    main()
