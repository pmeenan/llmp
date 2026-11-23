#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent PyTorch/HF BF16-dequant truth logit dump for Nemotron 3.5 Lightning NVFP4.

Loads the ModelOpt MIXED_PRECISION checkpoint (NVFP4 experts/shared_experts/lm_head,
FP8 Mamba2 in_proj/out_proj, BF16 attention/embeddings/norms/conv1d, FP32 router)
directly into upstream Hugging Face ``NemotronHForCausalLM`` (pure PyTorch Mamba2
reference path, no vLLM, no static FP8 input_scale activation quantization, no
FP8 KV cache), dequantizing NVFP4 and FP8 weights to BF16 on GPU shard by shard,
and emits a standard ``llmp-logits/1`` dump with float64 log-softmax.
"""

from __future__ import annotations

import argparse
import gc
import json
import pathlib
import re
import sys

sys.dont_write_bytecode = True

E2M1_VALUES = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def dequant_nvfp4(weight_u8, weight_scale_fp8, weight_scale_2_f32, lut):
    """Dequantize ModelOpt W4A16_NVFP4 (group_size=16) to BF16."""
    import torch

    out_dim, packed_in = weight_u8.shape
    lo = weight_u8 & 0x0F
    hi = (weight_u8 >> 4) & 0x0F
    unpacked = torch.stack((lo, hi), dim=-1).reshape(out_dim, packed_in * 2)
    vals = lut[unpacked.to(torch.int64)]
    scales = weight_scale_fp8.to(torch.float32) * weight_scale_2_f32.to(torch.float32)
    deq = vals.reshape(out_dim, -1, 16) * scales.unsqueeze(-1)
    return deq.reshape(out_dim, packed_in * 2).to(torch.bfloat16)


def dequant_fp8(weight_fp8, weight_scale_f32):
    """Dequantize per-tensor FP8 weight to BF16 (no static input_scale quant)."""
    import torch

    return (weight_fp8.to(torch.float32) * weight_scale_f32.to(torch.float32)).to(torch.bfloat16)


def load_dequantized_model(ckpt_dir: pathlib.Path, device: str):
    import torch
    from safetensors import safe_open
    from transformers.models.nemotron_h import NemotronHConfig, NemotronHForCausalLM

    cfg_dict = json.loads((ckpt_dir / "config.json").read_text())
    cfg_dict.pop("quantization_config", None)
    cfg = NemotronHConfig(**cfg_dict)
    cfg._attn_implementation = "sdpa"

    with torch.device("meta"):
        model = NemotronHForCausalLM(cfg)

    # Materialize parameters and buffers on target device: BF16 for weights, FP32 for router.
    for name, param in list(model.named_parameters()):
        dtype = torch.float32 if ".mixer.gate." in name else torch.bfloat16
        parts = name.split(".")
        mod = model
        for p in parts[:-1]:
            mod = getattr(mod, p)
        setattr(mod, parts[-1], torch.nn.Parameter(
            torch.empty(param.shape, dtype=dtype, device=device), requires_grad=False))

    for name, buf in list(model.named_buffers()):
        dtype = torch.float32 if ".mixer.gate." in name else buf.dtype
        parts = name.split(".")
        mod = model
        for p in parts[:-1]:
            mod = getattr(mod, p)
        mod.register_buffer(parts[-1], torch.empty(buf.shape, dtype=dtype, device=device))

    params = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    loaded = set()
    expert_loaded: dict[str, int] = {}

    index = json.loads((ckpt_dir / "model.safetensors.index.json").read_text())["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for k, shard in index.items():
        if k.startswith("mtp."):
            continue
        by_shard.setdefault(shard, []).append(k)

    lut = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=device)
    expert_re = re.compile(
        r"^backbone\.layers\.(\d+)\.mixer\.experts\.(\d+)\.(up_proj|down_proj)\.weight$"
    )

    for shard_idx, (shard, keys) in enumerate(sorted(by_shard.items()), start=1):
        key_set = set(keys)
        with safe_open(str(ckpt_dir / shard), framework="pt", device=device) as f:
            for k in sorted(keys):
                if (k.endswith(".weight_scale") or k.endswith(".weight_scale_2")
                        or k.endswith(".input_scale") or k.endswith(".k_scale")
                        or k.endswith(".v_scale")):
                    continue

                t = f.get_tensor(k)
                base = k[:-len(".weight")] if k.endswith(".weight") else None
                if base and f"{base}.weight_scale_2" in key_set:
                    ws = f.get_tensor(f"{base}.weight_scale")
                    ws2 = f.get_tensor(f"{base}.weight_scale_2")
                    t = dequant_nvfp4(t, ws, ws2, lut)
                    del ws, ws2
                elif base and f"{base}.weight_scale" in key_set:
                    ws = f.get_tensor(f"{base}.weight_scale")
                    t = dequant_fp8(t, ws)
                    del ws

                m = expert_re.match(k)
                if m:
                    layer_i, exp_i, proj = int(m.group(1)), int(m.group(2)), m.group(3)
                    dst_name = f"model.layers.{layer_i}.mixer.experts.{proj}"
                    params[dst_name].data[exp_i].copy_(t)
                    expert_loaded[dst_name] = expert_loaded.get(dst_name, 0) + 1
                else:
                    dst_name = "model." + k[len("backbone."):] if k.startswith("backbone.") else k
                    if dst_name not in params:
                        raise KeyError(f"Unmapped checkpoint tensor: {k} -> {dst_name}")
                    params[dst_name].data.copy_(t.to(params[dst_name].dtype))
                    loaded.add(dst_name)
                del t
        if shard_idx % 10 == 0 or shard_idx == len(by_shard):
            print(f"Loaded shard {shard_idx}/{len(by_shard)}", flush=True)

    for dst_name, count in expert_loaded.items():
        expected = params[dst_name].shape[0]
        if count != expected:
            raise RuntimeError(f"{dst_name}: loaded {count}/{expected} experts")
        loaded.add(dst_name)

    missing = set(params.keys()) - loaded
    if missing:
        raise RuntimeError(f"Missing model parameters: {sorted(missing)[:10]}")

    gc.collect()
    torch.cuda.empty_cache()
    return model.eval()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ref-dir", default="/llmp", help="Directory containing logits.py")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rows", type=int, default=256)
    args = parser.parse_args()

    sys.path.insert(0, args.ref_dir)
    import logits
    import torch
    import transformers

    torch.manual_seed(0)
    prompts, prompts_sha = logits.load_prompts(args.prompts)
    model = load_dequantized_model(pathlib.Path(args.model), args.device)

    writer = logits.DumpWriter(
        args.out,
        engine="transformers-bf16-dequant",
        engine_pin=f"transformers=={transformers.__version__}, torch=={torch.__version__}",
        checkpoint=args.checkpoint,
        image=args.image,
        top_k=args.top_k,
        prompts_sha256=prompts_sha,
        settings={
            "dtype": "bfloat16 (router float32, log_softmax float64)",
            "dequant": "NVFP4->BF16, FP8->BF16 (no static input_scale quant, no FP8 KV)",
            "device": args.device,
            "attn": "sdpa",
            "mamba": "pure-pytorch",
            "model_class": type(model).__name__,
        },
        drivers=[__file__],
    )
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
    print(f"Wrote truth dump to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
