#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent PyTorch BF16 reference for Inkling 2 Mini vision tower.

Runs inside `llmp-hf-reference:20261103` (--network none --read-only) against
real BF16 weights from `model-00001-of-00001.safetensors` of
`thinkingmachines/Inkling-2-Mini@ed40e7da625f594fc9c4990f5f66be24873c22d7`.

Implements the exact upstream `Inkling2VisionModel` math (transformers
`models/inkling2/modeling_inkling2.py`):
- Normalization: (x - 0.5) / 0.5 on [0, 1] RGB inputs.
- 20x20 HWC patch embedding (`patch_embedding.weight`, [1024, 1200], no bias).
- 32x32 bilinear (`align_corners=False`) interpolated position embedding.
- Prepended CLS token (`class_embedding + cls_position_embedding`) + `ln_pre`.
- 23 pre-LN ViT blocks with 2D axial pairwise RoPE (CLS at (0,0), patches at
  1-based (w+1, h+1), `theta = 10000.0`), LayerScale (`ls_1.gamma`,
  `ls_2.gamma`), and exact GELU (`F.gelu`).
- Drop CLS, 2x2 row-order spatial merge -> `proj_in` -> exact GELU -> `proj_out`
  into 2304 channels.

Writes planar F32 `[3, H, W]` unit-range inputs, row-major F32 `[rows, 2304]`
eager and SDPA outputs, and `manifest.json` with SDPA-vs-eager self-variance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import safe_open


def load_vision_weights(ckpt_dir: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    with open(ckpt_dir / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    vision: dict[str, torch.Tensor] = {}
    with safe_open(str(ckpt_dir / "model-00001-of-00001.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("model.visual."):
                vision[k] = f.get_tensor(k)
    return cfg, vision


def rotate_pairwise(x: torch.Tensor) -> torch.Tensor:
    x = x.view(*x.shape[:-1], -1, 2)
    x1, x2 = x.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(start_dim=-2)


def apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    qf, kf = q.float(), k.float()
    cos_f = cos.unsqueeze(-2).float()
    sin_f = sin.unsqueeze(-2).float()
    q_embed = (qf * cos_f) + (rotate_pairwise(qf) * sin_f)
    k_embed = (kf * cos_f) + (rotate_pairwise(kf) * sin_f)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


@torch.no_grad()
def inkling_vision_forward(
    pixel_values_unit: torch.Tensor,  # (1, 3, H, W) float32 in [0, 1]
    cfg: dict,
    w: dict[str, torch.Tensor],
    device: torch.device,
    attn_mode: str = "eager",
    compute_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    vcfg = cfg["vision_config"]
    ps = int(vcfg["native_patch_size"])
    merge = int(vcfg["adapter_merge_size"])
    hidden = int(vcfg["hidden_size"])
    num_heads = int(vcfg["num_attention_heads"])
    head_dim = hidden // num_heads
    num_layers = int(vcfg["num_hidden_layers"])
    ln_eps = float(vcfg["layer_norm_eps"])
    grid_size = int(vcfg["posemb_grid_size"])

    _, c, h_px, w_px = pixel_values_unit.shape
    assert c == 3 and h_px % (ps * merge) == 0 and w_px % (ps * merge) == 0
    rows = h_px // (ps * merge)
    cols = w_px // (ps * merge)
    h_p = rows * merge
    w_p = cols * merge

    # Normalize [0, 1] -> [-1, 1] in F32 then cast to compute_dtype
    x = ((pixel_values_unit.to(device=device, dtype=torch.float32) - 0.5) / 0.5).to(compute_dtype)

    # Exact HF Inkling2ImageProcessor + Inkling2VisionEmbeddings patch layout:
    # (3, rows, 40, cols, 40) -> (rows*cols, 40, 40, 3) -> (rows*cols, 2, 20, 2, 20, 3)
    # -> transpose(2, 3) -> (rows*cols*4, 20*20*3)
    pv = x.squeeze(0).reshape(3, rows, ps * merge, cols, ps * merge).permute(1, 3, 2, 4, 0)
    pv = pv.reshape(-1, ps * merge, ps * merge, 3)
    patches = pv.reshape(-1, merge, ps, merge, ps, 3).transpose(2, 3).reshape(-1, ps * ps * 3)

    pe_w = w["model.visual.backbone.embeddings.patch_embedding.weight"].to(device=device, dtype=compute_dtype)
    patch_emb = F.linear(patches, pe_w)

    # 32x32 bilinear (align_corners=False) position embedding in merge-block order
    pos_raw = w["model.visual.backbone.embeddings.position_embedding"].to(device=device)
    pos = pos_raw.reshape(1, grid_size, grid_size, hidden).permute(0, 3, 1, 2).float()
    pos = F.interpolate(pos, size=(h_p, w_p), mode="bilinear", align_corners=False)
    pos = (
        pos.squeeze(0)
        .permute(1, 2, 0)
        .reshape(rows, merge, cols, merge, hidden)
        .transpose(1, 2)
        .reshape(-1, hidden)
        .to(compute_dtype)
    )
    patch_emb = patch_emb + pos

    # Prepend CLS token: class_embedding + cls_position_embedding
    cls_tok = (
        w["model.visual.backbone.embeddings.class_embedding"].to(device=device, dtype=compute_dtype)
        + w["model.visual.backbone.embeddings.cls_position_embedding"].to(device=device, dtype=compute_dtype)
    ).unsqueeze(0)
    h_state = torch.cat([cls_tok, patch_emb], dim=0)  # (1 + h_p*w_p, 1024)

    # ln_pre
    ln_pre_w = w["model.visual.backbone.ln_pre.weight"].to(device=device, dtype=compute_dtype)
    ln_pre_b = w["model.visual.backbone.ln_pre.bias"].to(device=device, dtype=compute_dtype)
    h_state = F.layer_norm(h_state, (hidden,), ln_pre_w, ln_pre_b, ln_eps)

    # 2D axial pairwise RoPE: CLS at (0, 0), patches 1-indexed (h+1, w+1) in merge-block order
    spatial_dim = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32, device=device) / spatial_dim))
    hpos, wpos = torch.meshgrid(
        torch.arange(h_p, device=device), torch.arange(w_p, device=device), indexing="ij"
    )
    hpos = hpos.reshape(rows, merge, cols, merge).transpose(1, 2).flatten() + 1
    wpos = wpos.reshape(rows, merge, cols, merge).transpose(1, 2).flatten() + 1
    zero = torch.zeros(1, dtype=hpos.dtype, device=device)
    hpos = torch.cat([zero, hpos], dim=0)
    wpos = torch.cat([zero, wpos], dim=0)
    freq_h = hpos[:, None].float() * inv_freq
    freq_w = wpos[:, None].float() * inv_freq
    cos = torch.cat([freq_w.cos(), freq_h.cos()], dim=-1).repeat_interleave(2, dim=-1)
    sin = torch.cat([freq_w.sin(), freq_h.sin()], dim=-1).repeat_interleave(2, dim=-1)

    seq_len = h_state.shape[0]
    scale = head_dim**-0.5

    for i in range(num_layers):
        p = f"model.visual.backbone.layers.{i}."
        residual = h_state
        ln1_w = w[p + "ln_1.weight"].to(device=device, dtype=compute_dtype)
        ln1_b = w[p + "ln_1.bias"].to(device=device, dtype=compute_dtype)
        n1 = F.layer_norm(h_state, (hidden,), ln1_w, ln1_b, ln_eps)

        q = F.linear(
            n1,
            w[p + "self_attn.q_proj.weight"].to(device=device, dtype=compute_dtype),
            w[p + "self_attn.q_proj.bias"].to(device=device, dtype=compute_dtype),
        ).view(seq_len, num_heads, head_dim)
        k = F.linear(
            n1,
            w[p + "self_attn.k_proj.weight"].to(device=device, dtype=compute_dtype),
            w[p + "self_attn.k_proj.bias"].to(device=device, dtype=compute_dtype),
        ).view(seq_len, num_heads, head_dim)
        v = F.linear(
            n1,
            w[p + "self_attn.v_proj.weight"].to(device=device, dtype=compute_dtype),
            w[p + "self_attn.v_proj.bias"].to(device=device, dtype=compute_dtype),
        ).view(seq_len, num_heads, head_dim)

        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        q = q.transpose(0, 1).unsqueeze(0)  # (1, H, S, D)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)

        if attn_mode == "sdpa":
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=scale)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            attn_out = torch.matmul(probs, v)

        attn_out = attn_out.squeeze(0).transpose(0, 1).contiguous().reshape(seq_len, hidden)
        attn_out = F.linear(
            attn_out,
            w[p + "self_attn.out_proj.weight"].to(device=device, dtype=compute_dtype),
            w[p + "self_attn.out_proj.bias"].to(device=device, dtype=compute_dtype),
        )
        ls1 = w[p + "ls_1.gamma"].to(device=device, dtype=compute_dtype)
        h_state = residual + ls1 * attn_out

        residual = h_state
        ln2_w = w[p + "ln_2.weight"].to(device=device, dtype=compute_dtype)
        ln2_b = w[p + "ln_2.bias"].to(device=device, dtype=compute_dtype)
        n2 = F.layer_norm(h_state, (hidden,), ln2_w, ln2_b, ln_eps)
        mlp = F.linear(
            F.gelu(
                F.linear(
                    n2,
                    w[p + "mlp.c_fc.weight"].to(device=device, dtype=compute_dtype),
                    w[p + "mlp.c_fc.bias"].to(device=device, dtype=compute_dtype),
                )
            ),
            w[p + "mlp.c_proj.weight"].to(device=device, dtype=compute_dtype),
            w[p + "mlp.c_proj.bias"].to(device=device, dtype=compute_dtype),
        )
        ls2 = w[p + "ls_2.gamma"].to(device=device, dtype=compute_dtype)
        h_state = residual + ls2 * mlp

    # Drop CLS, merge 2x2 blocks (already in merge-block order) -> proj_in -> GELU -> proj_out
    patch_states = h_state[1:].reshape(-1, merge * merge * hidden)
    proj_in_w = w["model.visual.proj_in.weight"].to(device=device, dtype=compute_dtype)
    proj_out_w = w["model.visual.proj_out.weight"].to(device=device, dtype=compute_dtype)
    out = F.linear(F.gelu(F.linear(patch_states, proj_in_w)), proj_out_w)
    return out.float().cpu()  # (rows * cols, 2304)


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
    ap.add_argument(
        "--images",
        nargs="+",
        default=["shapes.png", "photo.jpg", "tall.png", "wide.png", "small.png"],
    )
    ap.add_argument(
        "--sizes",
        nargs="+",
        default=["480x480", "640x480", "320x720", "800x480", "120x80"],
    )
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
            t = F.interpolate(
                t, size=(h_px, w_px), mode="bicubic", align_corners=False, antialias=True
            )
        t_unit = t / 255.0

        stem = Path(name).stem
        t_unit.squeeze(0).contiguous().numpy().astype(np.float32).tofile(
            args.out / f"{stem}_input.f32"
        )

        eager = inkling_vision_forward(
            t_unit, cfg, weights, device, attn_mode="eager", compute_dtype=torch.bfloat16
        ).numpy()
        sdpa = inkling_vision_forward(
            t_unit, cfg, weights, device, attn_mode="sdpa", compute_dtype=torch.bfloat16
        ).numpy()
        fp32 = inkling_vision_forward(
            t_unit, cfg, weights, device, attn_mode="eager", compute_dtype=torch.float32
        ).numpy()

        eager.astype(np.float32).tofile(args.out / f"{stem}_eager.f32")
        sdpa.astype(np.float32).tofile(args.out / f"{stem}_sdpa.f32")
        fp32.astype(np.float32).tofile(args.out / f"{stem}_fp32.f32")

        var = compute_metrics(sdpa, eager)
        eager_vs_fp32 = compute_metrics(eager, fp32)
        sdpa_vs_fp32 = compute_metrics(sdpa, fp32)
        entry = {
            "name": name,
            "stem": stem,
            "width": w_px,
            "height": h_px,
            "rows": int(eager.shape[0]),
            "dim": int(eager.shape[1]),
            "sdpa_vs_eager": var,
            "eager_vs_fp32": eager_vs_fp32,
            "sdpa_vs_fp32": sdpa_vs_fp32,
        }
        manifest["images"].append(entry)
        print(
            f"{name} ({w_px}x{h_px} -> {eager.shape[0]}x{eager.shape[1]}): "
            f"sdpa_vs_eager rel_rms={var['rel_rms']:.6f} min_cos={var['min_cos']:.6f} | "
            f"eager_vs_fp32 rel_rms={eager_vs_fp32['rel_rms']:.6f} min_cos={eager_vs_fp32['min_cos']:.6f} | "
            f"sdpa_vs_fp32 rel_rms={sdpa_vs_fp32['rel_rms']:.6f} min_cos={sdpa_vs_fp32['min_cos']:.6f}",
            flush=True,
        )

    with open(args.out / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
