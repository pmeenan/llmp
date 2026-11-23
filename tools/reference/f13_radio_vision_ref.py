#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent PyTorch reference for C-RADIO + InternVL pixel-shuffle ReLU^2 projector.

Runs inside `llmp-hf-reference:20261103` (--network none --read-only) against
real BF16 weights from `model-00001-of-00088.safetensors` of
`NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`.

Reads raw F32 [3, H, W] unit-range ([0, 1]) planar images dumped by llmp's
`PreprocessImage` (or resizes PNG/JPG inputs directly via bicubic antialias)
and writes row-major F32 `[rows, 4096]` reference embeddings plus a JSON
manifest with eager-vs-SDPA self-variance.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file


def load_vision_weights(ckpt_dir: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    with open(ckpt_dir / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    shard = load_file(str(ckpt_dir / "model-00001-of-00088.safetensors"), device="cpu")
    vision = {k: v for k, v in shard.items() if not k.startswith("language_model.")}
    return cfg, vision


@torch.no_grad()
def radio_forward(
    pixel_values_unit: torch.Tensor,  # (1, 3, H, W) float32 in [0, 1]
    cfg: dict,
    w: dict[str, torch.Tensor],
    device: torch.device,
    attn_mode: str = "eager",
) -> torch.Tensor:
    vcfg = cfg["vision_config"]
    ps = int(vcfg["patch_size"])
    hidden = int(vcfg["hidden_size"])
    num_heads = int(vcfg["num_attention_heads"])
    head_dim = hidden // num_heads
    num_layers = int(vcfg["num_hidden_layers"])
    ln_eps = float(vcfg["layer_norm_eps"])
    max_side = int(vcfg["max_img_size"]) // ps
    num_skip = int(vcfg["num_cls_tokens"]) + int(vcfg["num_registers"])

    norm_mean = torch.tensor(vcfg["norm_mean"], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    norm_std = torch.tensor(vcfg["norm_std"], dtype=torch.float32, device=device).view(1, 3, 1, 1)

    x = pixel_values_unit.to(device=device, dtype=torch.float32)
    x = ((x - norm_mean) / norm_std).to(torch.bfloat16)

    # Patch embedding: (1, 3, H, W) -> (1, H/ps * W/ps, 3*ps*ps) -> Linear(embedder)
    b, c, h, w_px = x.shape
    rows, cols = h // ps, w_px // ps
    patches = x.reshape(b, c, rows, ps, cols, ps).permute(0, 2, 4, 1, 3, 5).reshape(b, rows * cols, c * ps * ps)
    embedder_w = w["vision_model.radio_model.model.patch_generator.embedder.weight"].to(device=device, dtype=torch.bfloat16)
    patches = F.linear(patches, embedder_w)

    # CPE position embedding: bilinear align_corners=False resize to (max_dim, max_dim), crop [:rows, :cols]
    pos_raw = w["vision_model.radio_model.model.patch_generator.pos_embed"].to(device=device)
    pos = pos_raw.reshape(1, max_side, max_side, hidden).permute(0, 3, 1, 2)
    max_dim = max(rows, cols)
    pos = F.interpolate(pos.float(), size=(max_dim, max_dim), mode="bilinear", align_corners=False).to(torch.bfloat16)
    pos = pos[..., :rows, :cols]
    pos = pos.flatten(2).permute(0, 2, 1)
    patches = patches + pos

    # Prepend CLS + register tokens
    prefix = w["vision_model.radio_model.model.patch_generator.cls_token.token"].to(device=device, dtype=torch.bfloat16)
    prefix = prefix.unsqueeze(0).expand(b, -1, -1)
    h_state = torch.cat([prefix, patches], dim=1)

    scale = head_dim**-0.5
    for i in range(num_layers):
        p = f"vision_model.radio_model.model.blocks.{i}."
        ln1_w = w[p + "norm1.weight"].to(device=device, dtype=torch.bfloat16)
        ln1_b = w[p + "norm1.bias"].to(device=device, dtype=torch.bfloat16)
        normed = F.layer_norm(h_state, (hidden,), ln1_w, ln1_b, ln_eps)

        qkv_w = w[p + "attn.qkv.weight"].to(device=device, dtype=torch.bfloat16)
        qkv_b = w[p + "attn.qkv.bias"].to(device=device, dtype=torch.bfloat16)
        qkv = F.linear(normed, qkv_w, qkv_b)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(b, -1, num_heads, head_dim).transpose(1, 2)
        k = k.view(b, -1, num_heads, head_dim).transpose(1, 2)
        v = v.view(b, -1, num_heads, head_dim).transpose(1, 2)

        if attn_mode == "sdpa":
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=scale)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            probs = F.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, v)

        attn_out = attn_out.transpose(1, 2).contiguous().reshape(b, -1, hidden)
        proj_w = w[p + "attn.proj.weight"].to(device=device, dtype=torch.bfloat16)
        proj_b = w[p + "attn.proj.bias"].to(device=device, dtype=torch.bfloat16)
        h_state = h_state + F.linear(attn_out, proj_w, proj_b)

        ln2_w = w[p + "norm2.weight"].to(device=device, dtype=torch.bfloat16)
        ln2_b = w[p + "norm2.bias"].to(device=device, dtype=torch.bfloat16)
        normed2 = F.layer_norm(h_state, (hidden,), ln2_w, ln2_b, ln_eps)

        fc1_w = w[p + "mlp.fc1.weight"].to(device=device, dtype=torch.bfloat16)
        fc1_b = w[p + "mlp.fc1.bias"].to(device=device, dtype=torch.bfloat16)
        fc2_w = w[p + "mlp.fc2.weight"].to(device=device, dtype=torch.bfloat16)
        fc2_b = w[p + "mlp.fc2.bias"].to(device=device, dtype=torch.bfloat16)
        mlp_out = F.linear(F.gelu(F.linear(normed2, fc1_w, fc1_b)), fc2_w, fc2_b)
        h_state = h_state + mlp_out

    # Drop CLS + register prefix tokens
    features = h_state[:, num_skip:, :]

    # Final LayerNorm (MTP Megatron-Core behavior)
    if "vision_projector.vision_final_layernorm.weight" in w:
        fln_w = w["vision_projector.vision_final_layernorm.weight"].to(device=device, dtype=torch.bfloat16)
        fln_b = w["vision_projector.vision_final_layernorm.bias"].to(device=device, dtype=torch.bfloat16)
        features = F.layer_norm(features, (hidden,), fln_w, fln_b, ln_eps)

    # Pixel shuffle v2 (downsample_ratio = 0.5)
    sf = float(cfg["downsample_ratio"])
    x_grid = features.reshape(b, rows, cols, hidden)
    x_grid = x_grid.view(b, rows, int(cols * sf), int(hidden / sf))
    x_grid = x_grid.permute(0, 2, 1, 3).contiguous()
    x_grid = x_grid.view(b, int(cols * sf), int(rows * sf), int(hidden / (sf * sf)))
    x_grid = x_grid.permute(0, 2, 1, 3).contiguous()
    x_flat = x_grid.reshape(b, -1, x_grid.shape[-1])

    # mlp1: RMSNorm (eps=1e-5) -> linear1 -> relu^2 -> linear2
    rms_w = w["mlp1.0.weight"].to(device=device, dtype=torch.float32)
    x_f32 = x_flat.float()
    var = x_f32.pow(2).mean(-1, keepdim=True)
    x_norm = (rms_w * (x_f32 * torch.rsqrt(var + 1e-5))).to(torch.bfloat16)

    l1_w = w["mlp1.1.weight"].to(device=device, dtype=torch.bfloat16)
    l2_w = w["mlp1.3.weight"].to(device=device, dtype=torch.bfloat16)
    h_mlp = F.relu(F.linear(x_norm, l1_w)).pow(2)
    out = F.linear(h_mlp, l2_w)
    return out.squeeze(0).float().cpu()  # (rows/2 * cols/2, 4096)


def compute_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    diff = a - b
    rel_rms = float(np.sqrt(np.mean(diff * diff) / np.mean(b * b)))
    max_abs = float(np.max(np.abs(diff)))
    dot = np.sum(a * b, axis=-1)
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    cos = dot / np.maximum(na * nb, 1e-12)
    return {
        "rel_rms": rel_rms,
        "max_abs": max_abs,
        "min_cos": float(np.min(cos)),
        "mean_cos": float(np.mean(cos)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--images", nargs="+", default=["shapes.png", "photo.jpg", "tall.png", "wide.png", "small.png"])
    ap.add_argument("--sizes", nargs="+", default=["512x512", "640x480", "384x768", "768x448", "512x512"])
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg, weights = load_vision_weights(args.ckpt)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"ckpt": str(args.ckpt), "device": str(device), "images": []}

    for name, sz in zip(args.images, args.sizes):
        w_px, h_px = (int(v) for v in sz.split("x"))
        img = Image.open(args.inputs / name).convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32)
        if t.shape[-2] != h_px or t.shape[-1] != w_px:
            t = F.interpolate(t, size=(h_px, w_px), mode="bicubic", align_corners=False, antialias=True)
        t_unit = t / 255.0  # (1, 3, H, W) float32 in [0, 1]

        # Save exact planar F32 [3, H, W] input so llmp can also verify pure tower math.
        stem = Path(name).stem
        t_unit.squeeze(0).contiguous().numpy().astype(np.float32).tofile(args.out / f"{stem}_input.f32")

        eager = radio_forward(t_unit, cfg, weights, device, attn_mode="eager").numpy()
        sdpa = radio_forward(t_unit, cfg, weights, device, attn_mode="sdpa").numpy()

        eager.astype(np.float32).tofile(args.out / f"{stem}_eager.f32")
        sdpa.astype(np.float32).tofile(args.out / f"{stem}_sdpa.f32")

        var = compute_metrics(sdpa, eager)
        entry = {
            "name": name,
            "stem": stem,
            "width": w_px,
            "height": h_px,
            "rows": int(eager.shape[0]),
            "dim": int(eager.shape[1]),
            "sdpa_vs_eager": var,
        }
        manifest["images"].append(entry)
        print(f"{name} ({w_px}x{h_px} -> {eager.shape[0]}x{eager.shape[1]}): "
              f"sdpa vs eager rel_rms={var['rel_rms']:.6f} min_cos={var['min_cos']:.6f} max_abs={var['max_abs']:.6f}",
              flush=True)

    with open(args.out / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
