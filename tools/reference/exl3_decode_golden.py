#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Golden dequantized EXL3 weights from ExLlamaV3's own reconstruction.

For one real linear of each (codebook, bitrate) the archive holds, loads the
tensor's ``trellis``, ``suh``, ``svh`` (and ``mcg`` / ``mul1`` marker) with
safetensors, builds ExLlamaV3's ``LinearEXL3`` and takes
``get_weight_tensor()``: the original-basis weights W (in_features x
out_features, F16) after its CUDA reconstruction, both 128-point Hadamard
transforms and the sign vectors. The golden (JSON) holds 16 consecutive output
features (the start of the middle 128-wide Hadamard block) as F16 bit patterns,
four hex digits each (upstream reconstructs in F16, so nothing is lost).
``tests/unit/m35_format_and_kernel_qualification_test.cc``
(M35RealWeightsTest) decodes the same tensors with our CPU decoder and
compares under the bounds file ``m35-c9-exl3-decode/bounds.json``.

Run only through ``exl3_decode_golden.sh`` (the pinned exl3 image, GPU, no
network, archive read-only). Usage:

  exl3_decode_golden.py --out-dir OUT --container IMAGE@ID --command CMD --hf-root ROOT
"""

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import golden  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
import decode_golden_json  # noqa: E402

OUTPUT = "exl3_decode.json"
BLOCK = 128
ROWS = 16  # output features per case, from the start of the middle 128-block

# (codebook, K) -> the smallest real linear of that kind in the archive
# (chosen by scanning every archived EXL3 shard header, with a module's side vectors and markers
# looked up across all shards of its checkpoint). No archived checkpoint holds a 3inst linear (a
# module with neither a mcg nor a mul1 marker): 3inst has no real tensor to compare.
CASES = [
    ("mcg", "2", "turboderp/gemma-4-26B-A4B-it-exl3@d20a0b4062b632525d9e2263a170e9b0de1cbde4",
     "model-00001-of-00002.safetensors", "model.language_model.layers.0.experts.10.down_proj"),
    ("mcg", "3", "turboderp/gemma-4-26B-A4B-it-exl3@5b468457d26d607826eade1abd086dc9119000f2",
     "model-00001-of-00002.safetensors", "model.language_model.layers.0.experts.10.down_proj"),
    ("mcg", "4", "blockblockblock/Qwen2.5-0.5B-Instruct-exl3-4.0bpw@7009334dc77ad71f6a98d942d6df3ec64017f565",
     "model.safetensors", "model.layers.0.self_attn.k_proj"),
    ("mcg", "5", "blockblockblock/Qwen2.5-0.5B-Instruct-exl3-4.5bpw@030d3a4173c5a3e27e3c27dd7f6ab0fc00636d00",
     "model.safetensors", "model.layers.2.self_attn.k_proj"),
    ("mcg", "6", "blockblockblock/Qwen2.5-0.5B-Instruct-exl3-4.5bpw@030d3a4173c5a3e27e3c27dd7f6ab0fc00636d00",
     "model.safetensors", "model.layers.0.self_attn.k_proj"),
    ("mcg", "8", "blockblockblock/Qwen2.5-0.5B-Instruct-exl3-4.0bpw@7009334dc77ad71f6a98d942d6df3ec64017f565",
     "model.safetensors", "lm_head"),
    ("mul1", "2", "turboderp/Mistral-Small-4-119B-2603-exl3@2a11afcd95023bbe7e840cfe9978e85d6526c6d1",
     "model-00001-of-00004.safetensors", "language_model.model.layers.0.mlp.experts.10.down_proj"),
    ("mul1", "2.5", "benthecarman/MiMo-V2.6-Flash-RL-exl3@5ae87b830eb950c705967aea6130601a8e1f74a5",
     "model-00001-of-00012.safetensors", "model.layers.1.mlp.experts.10.down_proj"),
    ("mul1", "3", "turboderp/Qwen3.8-Flash-Next-exl3@69e33439ae950f17bcbe95c98f117d80f759ab6d",
     "model-00001-of-00007.safetensors", "model.language_model.layers.0.mlp.experts.10.down_proj"),
    ("mul1", "4", "turboderp/Mistral-Small-4-119B-2603-exl3@2a11afcd95023bbe7e840cfe9978e85d6526c6d1",
     "model-00001-of-00004.safetensors", "language_model.model.layers.0.self_attn.kv_a_proj_with_mqa"),
    ("mul1", "5", "turboderp/Qwen3.8-Flash-Next-exl3@69e33439ae950f17bcbe95c98f117d80f759ab6d",
     "model-00001-of-00007.safetensors", "model.language_model.layers.3.self_attn.k_proj"),
    ("mul1", "6", "turboderp/gpt-oss-120b-exl3@2afc5709f5cd74889dbf1ce0932b03f33edec515",
     "model-00001-of-00008.safetensors", "model.layers.0.self_attn.k_proj"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--command", required=True)
    parser.add_argument("--hf-root", required=True, help="the archive's hf/ directory")
    args = parser.parse_args()

    from exllamav3.modules.quant.exl3 import LinearEXL3
    import exllamav3

    tensors, cases, files = {}, [], {}
    for codebook, k, repo_rev, shard, base in CASES:
        path = Path(args.hf_root) / repo_rev / shard
        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            trellis = f.get_tensor(base + ".trellis").to("cuda")
            suh = f.get_tensor(base + ".suh").to("cuda")
            svh = f.get_tensor(base + ".svh").to("cuda")
            mcg = f.get_tensor(base + ".mcg").to("cuda") if base + ".mcg" in keys else None
            mul1 = f.get_tensor(base + ".mul1").to("cuda") if base + ".mul1" in keys else None
        have = "mcg" if mcg is not None else "mul1" if mul1 is not None else "3inst"
        assert have == codebook, (base, have, codebook)
        in_features, out_features = trellis.shape[0] * 16, trellis.shape[1] * 16
        linear = LinearEXL3(None, in_features, out_features, suh=suh, svh=svh, trellis=trellis,
                            mcg=mcg, mul1=mul1, key=base)
        assert str(linear.K) == k, (base, linear.K, k)
        weight = linear.get_weight_tensor()  # (in_features, out_features)
        assert weight.shape == (in_features, out_features)
        first = (out_features // BLOCK // 2) * BLOCK
        assert weight.dtype == torch.float16, weight.dtype  # upstream's F16 is stored losslessly
        window = weight[:, first:first + ROWS].t().contiguous().cpu()
        name = f"{codebook}_k{k}"
        words = window.view(torch.int16).flatten().tolist()  # (ROWS output features, in_features)
        tensors[name] = decode_golden_json.f16_hex(w & 0xFFFF for w in words)
        cases.append({"name": name, "repo": repo_rev, "file": shard, "tensor": base,
                      "codebook": codebook, "k": k, "in_features": in_features,
                      "out_features": out_features, "first_row": first, "rows": ROWS,
                      "f16_hex": tensors[name]})
        files.setdefault(repo_rev, set()).add(shard)
        print(name, tuple(window.shape), float(window.float().abs().max()), flush=True)

    out = Path(args.out_dir)
    for case in cases:
        del tensors[case["name"]]
    (out / OUTPUT).write_text(json.dumps({
        "format": "llmp-c9-exl3-golden/1",
        "reference": "exllamav3.LinearEXL3.get_weight_tensor() (CUDA reconstruct + Hadamards + "
                     "sign vectors), F16; rows are (output feature, input feature), values are "
                     "F16 bit patterns as 4 hex digits each",
        "cases": cases}, separators=(",", ":")) + "\n")
    golden.write_provenance(
        out, generator="tools/reference/exl3_decode_golden.py", command=args.command,
        image=args.container,
        source_pin=f"exllamav3 {exllamav3.__file__} v1.6.6 bd1f519172406a9560bd5c90e61000691bb69a07; "
                   f"torch {torch.__version__}",
        checkpoints=[golden.archive_files(args.hf_root, repo, sorted(fs))
                     for repo, fs in sorted(files.items())],
        outputs=[OUTPUT])


if __name__ == "__main__":
    main()
