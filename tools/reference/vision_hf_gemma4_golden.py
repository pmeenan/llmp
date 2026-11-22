#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice P3a-3's second vision reference: Hugging Face transformers' Gemma 4 vision tower.

The pinned transformers (``Gemma4VisionModel`` and ``Gemma4MultimodalEmbedder``,
models/gemma4/modeling_gemma4.py) run on the archived Hugging Face release's
own weights (``model.vision_tower.*`` and ``model.embed_vision.*`` of the
BF16 safetensors, read as float32), over images fitted as llama.cpp mtmd fits
them for the ``gemma4v`` projector (tools/mtmd/mtmd-image.cpp:
``calc_size_preserved_ratio`` aligned to patch x pooling, bounded by 70 and
1120 soft tokens, then the bicubic aspect-preserving resize centred on black,
Pillow's ``Image.resize``), so the rows compare with mtmd's row for row. The
processor's own resize (``Gemma4ImageProcessor``: at most 280 soft tokens) is
not used: the gate's reference is mtmd's geometry.

    vision_hf_gemma4_golden.py encode --model-dir DIR --image FILE... --out-dir DIR
                               [--activation NAME] [--device cuda|cpu]
                               [--dtype float32|bfloat16] [--write-pixels]

writes ``embd.<i>.f32`` (F32 [tokens, text width], image i's projected rows)
and ``settings.json`` (each image's fitted size, tokens and the run's
settings); with ``--write-pixels`` also ``pixels.<i>.u8``, the fitted image
fed to the tower (H x W x 3 bytes, row-major RGB), so a native run can feed
the tower the same pixels (slice P3a-3b: the tower's rows move with a
pixel's last bit on the largest images, so the gate holds the input fixed
and compares the towers alone). ``--dtype bfloat16`` runs the whole tower
in BF16 (its weights and activations): transformers' own precision spread,
which bounds the encoder gate (P3a-3b, v2). ``--activation`` overrides the MLP's ``hidden_activation`` (the
checkpoint states ``gelu_pytorch_tanh``; llama.cpp's ``gemma4v`` graph runs
``gelu_quick``, as its mmproj states no ``clip.use_gelu``): the comparison
measures what that difference does to the rows.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True

PATCH = 16
POOL = 3
MIN_TOKENS = 70
MAX_TOKENS = 1120


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def target_size(width: int, height: int) -> tuple[int, int]:
    """mtmd's calc_size_preserved_ratio (float32 arithmetic, as its C++ forms it)."""
    align = PATCH * POOL
    min_px = MIN_TOKENS * align * align
    max_px = MAX_TOKENS * align * align

    def by(fn, x: float) -> int:
        return int(fn(f32(f32(x) / f32(align)))) * align

    def rnd(x: float) -> int:
        # std::round: half away from zero.
        v = f32(f32(x) / f32(align))
        return int(math.floor(v + 0.5)) * align

    w_bar = max(align, rnd(float(width)))
    h_bar = max(align, rnd(float(height)))
    # Each C++ float operation rounded to float32 (float * int, / int, sqrt).
    if w_bar * h_bar > max_px:
        beta = f32(math.sqrt(f32(f32(f32(float(height)) * width) / max_px)))
        h_bar = max(align, by(math.floor, f32(height / beta)))
        w_bar = max(align, by(math.floor, f32(width / beta)))
    elif w_bar * h_bar < min_px:
        beta = f32(math.sqrt(f32(min_px / f32(f32(float(height)) * width))))
        h_bar = by(math.ceil, f32(height * beta))
        w_bar = by(math.ceil, f32(width * beta))
    return w_bar, h_bar


def fit(image, width: int, height: int):
    """mtmd's resize with PAD_CEIL (img_tool::resize): aspect kept, centred on black."""
    from PIL import Image
    if image.size == (width, height):
        return image
    scale = min(f32(width / image.size[0]), f32(height / image.size[1]))
    nw = min(int(math.ceil(f32(image.size[0] * scale))), width)
    nh = min(int(math.ceil(f32(image.size[1] * scale))), height)
    resized = image.resize((nw, nh), resample=Image.BICUBIC)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(resized, ((width - nw) // 2, (height - nh) // 2))
    return canvas


def load(model_dir: Path, activation: str | None, device: str, dtype: str = "float32"):
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.gemma4 import modeling_gemma4 as m

    config = AutoConfig.from_pretrained(model_dir)
    vision_config = config.vision_config
    if activation:
        vision_config.hidden_activation = activation
    # The tower's rotary embedding is axial (the release's config names it
    # "default"; the class supports only "axial").
    vision_config.rope_parameters = dict(vision_config.rope_parameters, rope_type="axial")
    vision_config._attn_implementation = "eager"
    tower = m.Gemma4VisionModel(vision_config)
    embed = m.Gemma4MultimodalEmbedder(vision_config, config.text_config)
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())["weight_map"]
    else:
        # A release in one file (Gemma 4 E4B: model.safetensors, no index).
        with safe_open(model_dir / "model.safetensors", framework="pt") as f:
            index = {name: "model.safetensors" for name in f.keys()}
    state_t, state_e = {}, {}
    for name, shard in sorted(index.items()):
        for prefix, into in (("model.vision_tower.", state_t), ("model.embed_vision.", state_e)):
            if name.startswith(prefix):
                with safe_open(model_dir / shard, framework="pt") as f:
                    into[name[len(prefix):]] = f.get_tensor(name).float()
    for module, state in ((tower, state_t), (embed, state_e)):
        missing, unexpected = module.load_state_dict(state, strict=False)
        missing = [k for k in missing if "inv_freq" not in k]
        if missing or unexpected:
            raise SystemExit(f"weights differ: missing {missing}, unexpected {unexpected}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    kind = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
    tower = tower.to(kind).to(device).eval()
    embed = embed.to(kind).to(device).eval()
    return torch, tower, embed


def run_encode(args) -> int:
    from PIL import Image
    torch, tower, embed = load(Path(args.model_dir), args.activation, args.device, args.dtype)
    kind = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for i, path in enumerate(args.image):
        with Image.open(path) as opened:
            rgb = opened.convert("RGB")
        w, h = target_size(*rgb.size)
        fitted = fit(rgb, w, h)
        if args.write_pixels:
            (out / f"pixels.{i}.u8").write_bytes(fitted.tobytes())
        pixels = torch.frombuffer(bytearray(fitted.tobytes()), dtype=torch.uint8)
        image = pixels.reshape(h, w, 3).permute(2, 0, 1).float() / 255.0  # (C, H, W)
        ph, pw = h // PATCH, w // PATCH
        # Gemma4ImageProcessor's convert_image_to_patches and positions.
        patches = image.reshape(3, ph, PATCH, pw, PATCH).permute(1, 3, 2, 4, 0).reshape(ph * pw, -1)
        gx, gy = torch.meshgrid(torch.arange(pw), torch.arange(ph), indexing="xy")
        positions = torch.stack([gx, gy], dim=-1).reshape(ph * pw, 2)
        with torch.no_grad():
            hidden = tower(pixel_values=patches[None].to(args.device, kind),
                           pixel_position_ids=positions[None].to(args.device)).last_hidden_state
            rows = embed(inputs_embeds=hidden).float().cpu().contiguous()
        tokens = (pw // POOL) * (ph // POOL)
        if rows.shape != (tokens, embed.text_hidden_size):
            raise SystemExit(f"image {i}: rows {tuple(rows.shape)}, expected {tokens}")
        (out / f"embd.{i}.f32").write_bytes(rows.numpy().astype("<f4").tobytes())
        records.append({"image": Path(path).name, "source": list(rgb.size), "fitted": [w, h],
                        "tokens": tokens})
    import transformers
    settings = {"generator": "tools/reference/vision_hf_gemma4_golden.py",
                "transformers": transformers.__version__, "torch": torch.__version__,
                "device": args.device, "dtype": args.dtype, "pixels_written": args.write_pixels,
                "activation": args.activation or "checkpoint", "n_embd": embed.text_hidden_size,
                "images": records,
                "chunks": [{"type": "image", "rows": r["tokens"]} for r in records]}
    (out / "settings.json").write_text(json.dumps(settings, sort_keys=True) + "\n")
    print(json.dumps(settings, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("encode")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--image", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--activation")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--write-pixels", action="store_true")
    args = parser.parse_args()
    return {"encode": run_encode}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
