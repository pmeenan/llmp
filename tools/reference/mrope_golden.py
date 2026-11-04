#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Golden M-RoPE positions and rotations from Hugging Face transformers (slice I3).

The engine takes each injected prompt row's rotary positions from its caller
(engine/model_runner.h SegmentWork::rope_positions, four sections section-
major: GGML's M-RoPE layout) and rotates with the IR's multi-section modes
(ir/op.h kRope kMulti, kInterleavedMulti). This generator records, for a
prompt of text, an image grid and more text:

- the 3-D positions transformers' Qwen2-VL assigns
  (``Qwen2VLModel.get_rope_index``), which engine/injected_rows.h
  ``GridPositions`` must reproduce;
- Qwen2-VL's rotation of random queries at those positions
  (``Qwen2VLRotaryEmbedding``, its sections in turn, and
  ``apply_rotary_pos_emb``): kMulti;
- Qwen3-VL's text rotation (``Qwen3VLTextRotaryEmbedding``, interleaved
  M-RoPE, and ``apply_rotary_pos_emb``): kInterleavedMulti.

``tests/unit/injected_rows_test.cc`` (golden docs/experiments/m35-i3-mrope/golden/) compares the reference executor's
rotations and the engine's positions with them. The inputs are synthetic and
exactly reproducible (media_ops_golden.py's hashed values). Run only through
``mrope_golden.sh`` (the pinned hf reference image, no network):

  mrope_golden.py --out-dir OUT_DIR --container IMAGE@DIGEST --command CMD
"""

import argparse
import functools
import json
import math
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))  # golden.py (python -I drops it)

import golden  # noqa: E402

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers.models.qwen2_vl import modeling_qwen2_vl  # noqa: E402
from transformers.models.qwen3_vl import modeling_qwen3_vl  # noqa: E402

HASH_MULTIPLIER = 2654435761
OUTPUT = "mrope_golden.json"

# The prompt: 5 text tokens, an image of a 2 x 6 x 8 patch grid merged 2 x 2
# (1 x 3 x 4 = 12 rows), then 7 text tokens. The token IDs are Qwen2-VL's
# roles only (any text ID, its image and vision-start IDs).
IMAGE_ID, VISION_START, TEXT = 151655, 151652, 100
GRID = (1, 6, 8)  # t, h, w in patches
MERGE = 2
BEFORE, AFTER = 5, 7


def hashed(count, seed, scale_log2):
    index = torch.arange(count, dtype=torch.int64)
    h = (index * HASH_MULTIPLIER + seed) & 0xFFFFFFFF
    centred = (h >> 8) - (1 << 23)
    return centred.to(torch.float64) * math.ldexp(1.0, scale_log2 - 23)


def prompt_ids():
    rows = GRID[0] * (GRID[1] // MERGE) * (GRID[2] // MERGE)
    ids = [TEXT] * (BEFORE - 1) + [VISION_START] + [IMAGE_ID] * rows + [TEXT] * AFTER
    return ids, BEFORE, rows


def positions_case():
    ids, first, rows = prompt_ids()
    config = types.SimpleNamespace(
        vision_config=types.SimpleNamespace(spatial_merge_size=MERGE),
        image_token_id=IMAGE_ID, video_token_id=IMAGE_ID + 1, vision_start_token_id=VISION_START)
    holder = types.SimpleNamespace(config=config)
    holder.get_vision_position_ids = functools.partial(
        modeling_qwen2_vl.Qwen2VLModel.get_vision_position_ids, holder)
    input_ids = torch.tensor([ids])
    position_ids, deltas = modeling_qwen2_vl.Qwen2VLModel.get_rope_index(
        holder, input_ids=input_ids, mm_token_type_ids=(input_ids == IMAGE_ID).to(torch.int32),
        image_grid_thw=torch.tensor([list(GRID)]), video_grid_thw=None,
        attention_mask=torch.ones(1, len(ids), dtype=torch.int64))
    return {"name": "qwen2_vl_positions", "ids": ids, "image_first": first, "image_rows": rows,
            "grid": list(GRID), "merge": MERGE,
            "positions": position_ids[:, 0, :].tolist(),  # [3, T]: t, h, w
            "delta": int(deltas.reshape(-1)[0])}


def rotation_case(name, mode, head_dim, heads, sections, theta, positions):
    """Rotate hashed queries [T, heads, D] (GGML ne [D, heads, T]) at `positions` [3, T]."""
    t = len(positions[0])
    q = hashed(head_dim * heads * t, 0x1357 + head_dim, 0).reshape(1, t, heads, head_dim)
    q = q.to(torch.float32).transpose(1, 2)  # [1, heads, T, D], HF's layout
    pos = torch.tensor(positions, dtype=torch.int64).unsqueeze(1)  # [3, 1, T]
    if mode == "multi":
        config = types.SimpleNamespace(
            rope_parameters={"rope_type": "default", "rope_theta": theta, "mrope_section": sections},
            hidden_size=head_dim * heads, num_attention_heads=heads, head_dim=head_dim,
            max_position_embeddings=4096)
        rotary = modeling_qwen2_vl.Qwen2VLRotaryEmbedding(config)
        cos, sin = rotary(q, pos)
        y, _ = modeling_qwen2_vl.apply_rotary_pos_emb(q, q, cos, sin)
        source = "modeling_qwen2_vl Qwen2VLRotaryEmbedding (sections in turn), apply_rotary_pos_emb"
    else:
        config = types.SimpleNamespace(
            rope_parameters={"rope_type": "default", "rope_theta": theta, "mrope_section": sections,
                             "mrope_interleaved": True},
            hidden_size=head_dim * heads, num_attention_heads=heads, head_dim=head_dim,
            max_position_embeddings=4096)
        rotary = modeling_qwen3_vl.Qwen3VLTextRotaryEmbedding(config)
        cos, sin = rotary(q, pos)
        y, _ = modeling_qwen3_vl.apply_rotary_pos_emb(q, q, cos, sin)
        source = "modeling_qwen3_vl Qwen3VLTextRotaryEmbedding, apply_rotary_pos_emb"
    y = y.transpose(1, 2).reshape(-1).to(torch.float64)  # [T, heads, D] row-major = GGML order
    return {"name": name, "mode": mode, "head_dim": head_dim, "heads": heads, "rows": t,
            "sections": sections, "theta": theta, "seed": 0x1357 + head_dim, "scale_log2": 0,
            "positions": positions, "source": source, "y": y.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--command", required=True)
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    positions = positions_case()
    cases = [positions,
             rotation_case("qwen2_vl_rotation", "multi", 32, 2, [4, 6, 6], 1000000.0,
                           positions["positions"]),
             rotation_case("qwen3_vl_text_rotation", "interleaved", 32, 2, [6, 5, 5], 5000000.0,
                           positions["positions"])]
    inputs = {"hash_multiplier": HASH_MULTIPLIER,
              "recipe": "value(i) = (((i * K + seed) mod 2^32) >> 8) - 2^23, times "
                        "2^(scale_log2 - 23), cast to float32; q's GGML ne [D, heads, T]"}
    out = Path(args.out_dir)
    with open(out / OUTPUT, "w", encoding="utf-8") as f:
        json.dump({"inputs": inputs, "cases": cases}, f, indent=1)
        f.write("\n")
    golden.write_provenance(
        out, generator="tools/reference/mrope_golden.py", command=args.command,
        image=args.container,
        source_pin=f"torch {torch.__version__}, transformers {transformers.__version__} "
                   "(modeling_qwen2_vl Qwen2VLModel.get_rope_index, Qwen2VLRotaryEmbedding, "
                   "apply_rotary_pos_emb; modeling_qwen3_vl "
                   "Qwen3VLTextRotaryEmbedding, apply_rotary_pos_emb)",
        checkpoints=[], outputs=[OUTPUT], inputs=inputs)


if __name__ == "__main__":
    main()
