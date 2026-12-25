# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare the pinned ViDoRe ColQwen2.5 v0.2 text encoder for native import.

Run offline in the Transformers reference container with the archive hf tree
mounted read-only at /hf. No checkpoint code runs. The result is a text-only
safetensors directory, distinct from the unadapted Qwen2.5-VL base.
"""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

BASE = Path("/hf/vidore/colqwen2.5-base@92908120384b7a2110c5beda3ab29cbdb2c08e49")
ADAPTER = Path("/hf/vidore/colqwen2.5-v0.2@dcbe8d9cede518bce830488364ba0e40c873645b")


def merge(output):
    cfg = json.loads((BASE / "config.json").read_text())
    adapter = json.loads((ADAPTER / "adapter_config.json").read_text())
    if (adapter["base_model_name_or_path"] != "vidore/colqwen2.5-base"
            or adapter["peft_type"] != "LORA" or adapter["bias"] != "none"
            or any(adapter[k] for k in ("use_dora", "use_rslora", "fan_in_fan_out",
                                        "alpha_pattern", "rank_pattern", "lora_bias"))):
        raise ValueError("unsupported adapter")
    rank = adapter["r"]
    scale = adapter["lora_alpha"] / rank
    updates = load_file(ADAPTER / "adapter_model.safetensors")
    tensors = {}
    for shard in sorted(BASE.glob("model-*-of-*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as source:
            for key in source.keys():
                if key.startswith("visual."):
                    continue
                if key in tensors:
                    raise ValueError(f"duplicate weight {key}")
                weight = source.get_tensor(key)
                if key.endswith("_proj.weight"):
                    prefix = "base_model.model." + key.removesuffix(".weight")
                    a = updates.pop(prefix + ".lora_A.weight")
                    b = updates.pop(prefix + ".lora_B.weight")
                    if a.shape != (rank, weight.shape[1]) or b.shape != (weight.shape[0], rank):
                        raise ValueError(f"invalid adapter dimensions for {key}")
                    weight = torch.addmm(weight.float(), b.float(), a.float(),
                                         alpha=scale).to(weight.dtype)
                tensors[key] = weight
    if updates or "custom_text_proj.weight" not in tensors:
        raise ValueError("incomplete adapter merge")
    # Text positions coincide, but injected document patches use separate axes.
    if cfg["rope_scaling"]["rope_type"] != "default" or cfg["use_sliding_window"]:
        raise ValueError("unsupported text attention configuration")
    cfg["rope_parameters"] = {"mrope_section": cfg["rope_scaling"]["mrope_section"]}
    for key in ("vision_config", "image_token_id", "video_token_id", "vision_start_token_id",
                "vision_end_token_id", "vision_token_id", "rope_scaling", "tie_word_embeddings"):
        del cfg[key]
    cfg.update(model_type="colqwen2_5_text", architectures=["ColQwen2_5Text"])
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "merged"
        path.mkdir()
        save_file(tensors, path / "model.safetensors", metadata={
            "format": "pt", "base": BASE.name, "adapter": ADAPTER.name})
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                     "added_tokens.json", "merges.txt", "vocab.json"):
            shutil.copyfile(ADAPTER / name, path / name)
        (path / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        path.rename(output)
    print(f"merged {len(tensors)} tensors into {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    os.umask(0o077)
    with torch.inference_mode():
        merge(parser.parse_args().output)
