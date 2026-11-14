#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL tower rows, stage by stage, from transformers in float32 (P1c).

Loads only the visual tower (``Qwen3_5VisionModel``, the revision's
``model.visual.*`` tensors) of a Qwen3.5-format checkpoint and runs the
images below through the revision's own image processor, then the tower,
once in float32 (BF16 weights widened exactly, TF32 off, eager attention:
the truth) and once in BF16 as upstream loads it (the reference's own
spread). For each image it writes, in raster patch order (row y W + x, the
native planes' order; transformers emits merge-block order):

  pixels.<n>   F32 [3, H, W]: the processor's pixel_values (first temporal
               frame) un-normalized to unit range, so the native tower
               encodes exactly the pixels transformers did
  patch.<n>    the patch embedding (Conv3d over the temporal pair)
  table.<n>    the position table resampled to the image's patch grid
               (get_vision_interpolation_indices_and_weights: bilinear,
               aligned corners, what fast_pos_embed_interpolate did)
  embed.<n>    patch + table, block 0's input
  block0.<n>   block 0's output
  merged.<n>   F32 [cells, out]: the merger's rows (pooler_output)

and ``qwen_tower_hf.json``: each stage's BF16-against-float32 spread
(relative RMS, least row cosine, max |delta|), each image's grid and the
largest |unit pixel - byte / 255| (0 when the processor's resize was the
identity, as it is for cell-aligned images).

Images, from DIR (docs/experiments/m35-p3b1-tower/inputs): wide-a (56
patches across, past the 48 x 48 table: the table is resized up on one
axis and down on the other), tall-a (the transpose case) and square-a, the
top-left 480 x 480 of photo-a (30 x 30 patches: a square grid, the
control), cut in memory without resampling.

Run only through ``qwen_tower_hf_golden.sh`` (the pinned llmp-hf-reference
image, GPU, no network, archive read-only).
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden  # noqa: E402

OUTPUT = "qwen_tower_hf.safetensors"
SPREAD = "qwen_tower_hf.json"
# name: (file, crop or None)
IMAGES = {"wide": ("wide-a.png", None), "tall": ("tall-a.png", None),
          "square": ("photo-a.png", (0, 0, 480, 480))}
STAGES = ("patch", "table", "embed", "block0", "merged")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hf-root", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--command", required=True)
    args = parser.parse_args()

    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
    from transformers.vision_utils import (get_vision_interpolation_indices_and_weights,
                                           get_vision_position_ids)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    directory = Path(args.hf_root) / args.repo
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "model.visual."
    shards = sorted({f for k, f in index.items() if k.startswith(prefix)})
    state = {}
    for shard in shards:
        with safe_open(directory / shard, framework="pt") as f:
            for key in f.keys():
                if key.startswith(prefix):
                    state[key[len(prefix):]] = f.get_tensor(key)
    stored = {t.dtype for t in state.values()}
    config = transformers.AutoConfig.from_pretrained(directory, local_files_only=True)
    processor = transformers.AutoProcessor.from_pretrained(directory, local_files_only=True)
    image_processor = processor.image_processor
    mean = torch.tensor(image_processor.image_mean, dtype=torch.float64)
    std = torch.tensor(image_processor.image_std, dtype=torch.float64)
    patch, merge = config.vision_config.patch_size, config.vision_config.spatial_merge_size

    def build(dtype, attention):
        vision_config = config.vision_config
        vision_config._attn_implementation = attention
        model = Qwen3_5VisionModel(vision_config)
        model.load_state_dict(state, strict=True)
        return model.to(device="cuda", dtype=dtype).eval()

    inputs, sources = {}, {}
    for name, (file, crop) in IMAGES.items():
        with Image.open(Path(args.inputs) / file) as image:
            image = image.convert("RGB")
            if crop is not None:
                image = image.crop(crop)
            inputs[name] = image
        sources[name] = {"file": file, "file_sha256": golden.sha256_file(Path(args.inputs) / file),
                         "crop": list(crop) if crop else None,
                         "rgb_sha256": hashlib.sha256(inputs[name].tobytes()).hexdigest()}

    def run(model, pixel_values, grid):
        captured = {}
        hooks = [model.patch_embed.register_forward_hook(
                     lambda m, a, out: captured.__setitem__("patch", out)),
                 model.blocks[0].register_forward_pre_hook(
                     lambda m, a, kw: captured.__setitem__(
                         "embed", (a[0] if a else kw["hidden_states"]).clone()), with_kwargs=True),
                 model.blocks[0].register_forward_hook(
                     lambda m, a, out: captured.__setitem__(
                         "block0", out[0] if isinstance(out, tuple) else out))]
        with torch.inference_mode():
            out = model(pixel_values.to(device="cuda", dtype=model.patch_embed.proj.weight.dtype),
                        grid_thw=grid)
            indices, weights = get_vision_interpolation_indices_and_weights(
                grid, num_grid_per_side=model.num_grid_per_side, mode=model.interpolation_mode,
                align_corners=model.interpolation_align_corners, spatial_merge_size=merge)
            table = (model.pos_embed(indices) * weights[:, :, None]).sum(1)
            captured["table"] = table.to(captured["patch"].dtype)
        for h in hooks:
            h.remove()
        captured["merged"] = out.pooler_output
        return {k: v.float().cpu() for k, v in captured.items()}

    processed = {}
    for name, image in inputs.items():
        batch = image_processor(images=[image], return_tensors="pt")
        grid = batch["image_grid_thw"]
        t, hp, wp = (int(v) for v in grid[0].tolist())
        if t != 1:
            raise SystemExit(f"{name}: grid {grid.tolist()} is not one frame")
        positions = get_vision_position_ids(grid, merge)
        raster = positions[:, 0] * wp + positions[:, 1]
        pv = batch["pixel_values"].double().view(-1, 3, config.vision_config.temporal_patch_size,
                                                 patch, patch)
        frames = pv[:, :, 0]
        if not torch.equal(pv[:, :, 0], pv[:, :, 1]):
            raise SystemExit(f"{name}: the temporal pair differs")
        ordered = torch.empty_like(frames)
        ordered[raster] = frames
        planes = ordered.view(hp, wp, 3, patch, patch).permute(2, 0, 3, 1, 4).reshape(
            3, hp * patch, wp * patch)
        unit = planes * std[:, None, None] + mean[:, None, None]
        width, height = wp * patch, hp * patch
        byte_error = None
        if image.width == width and image.height == height:
            raw = torch.from_numpy(np.asarray(image, dtype=np.float64)).permute(2, 0, 1) / 255.0
            byte_error = float((unit - raw).abs().max())
        processed[name] = {"pixel_values": batch["pixel_values"], "grid": grid.to("cuda"),
                           "raster": raster, "unit": unit.float(),
                           "record": {"grid_thw": [t, hp, wp], "width": width, "height": height,
                                      "source_size": [image.width, image.height],
                                      "max_unit_minus_byte": byte_error}}

    def raster_order(rows, raster):
        out = torch.empty_like(rows)
        out[raster] = rows
        return out

    results = {}
    for label, dtype, attention in (("fp32", torch.float32, "eager"),
                                    ("bf16", torch.bfloat16, "sdpa")):
        model = build(dtype, attention)
        results[label] = {}
        for name, p in processed.items():
            stages = run(model, p["pixel_values"], p["grid"])
            results[label][name] = {
                k: (v if k == "merged" else raster_order(v, p["raster"])).contiguous()
                for k, v in stages.items()}
        del model
        torch.cuda.empty_cache()

    def spread(a, b):
        a, b = a.double(), b.double()
        cos = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))
        return {"rel_rms": float((a - b).norm() / b.norm()), "min_row_cosine": float(cos.min()),
                "max_abs": float((a - b).abs().max())}

    tensors, record = {}, {}
    for name, p in processed.items():
        tensors[f"pixels.{name}"] = p["unit"].contiguous()
        for stage in STAGES:
            tensors[f"{stage}.{name}"] = results["fp32"][name][stage]
        record[name] = {**p["record"], **sources[name],
                        "bf16_vs_fp32": {s: spread(results["bf16"][name][s],
                                                   results["fp32"][name][s]) for s in STAGES},
                        "rows": {s: list(results["fp32"][name][s].shape) for s in STAGES}}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / OUTPUT))
    output = {"generator": "tools/reference/qwen_tower_hf_golden.py", "repo": args.repo,
              "truth": "float32 (BF16 weights widened), TF32 off, eager attention",
              "spread": "bfloat16 as stored, sdpa attention, against the truth",
              "stored_dtypes": sorted(str(d) for d in stored),
              "image_processor": type(image_processor).__name__,
              "interpolation": {"mode": "bilinear", "align_corners": True},
              "transformers": transformers.__version__, "torch": torch.__version__,
              "images": record}
    (out_dir / SPREAD).write_text(json.dumps(output, indent=1, sort_keys=True) + "\n")
    print(json.dumps(output, indent=1, sort_keys=True))
    golden.write_provenance(
        out_dir, generator="tools/reference/qwen_tower_hf_golden.py", command=args.command,
        image=args.image,
        source_pin=f"transformers=={transformers.__version__} Qwen3_5VisionModel, "
                   f"torch {torch.__version__}",
        checkpoints=[golden.archive_files(args.hf_root, args.repo,
                                          ["config.json", "processor_config.json",
                                           "model.safetensors.index.json", *shards],
                                          verify_bytes=("config.json", "processor_config.json"))],
        outputs=[OUTPUT, SPREAD], inputs={"images": sources})


if __name__ == "__main__":
    main()
