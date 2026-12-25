# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline retrieval fixtures for the pinned Transformers image on a Spark.

Set NVIDIA_TF32_OVERRIDE=0 and TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0.
Mount the archive's hf directory read-only at /hf. Each output line includes
the projected rows before normalization and the independent retrieval score.
Generate a second JSONL with LLMP_RETRIEVAL_FP32=1 for the ColQwen FP32
comparison, keeping the same rounded checkpoint and adapter weights.
"""

import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from PIL import Image, ImageDraw
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoProcessor, Qwen2_5_VLModel, SiglipModel

SIGLIP = Path("/hf/google/siglip-base-patch16-224@7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed")
BASE = Path("/hf/vidore/colqwen2.5-base@92908120384b7a2110c5beda3ab29cbdb2c08e49")
ADAPTER = Path("/hf/vidore/colqwen2.5-v0.2@dcbe8d9cede518bce830488364ba0e40c873645b")


def report(name, query, document):
    q, d = (F.normalize(x.float(), dim=-1) for x in (query, document))
    score = (q @ d.T).amax(dim=1).sum()
    print(json.dumps(dict(model=name, torch=torch.__version__, transformers=transformers.__version__,
                          score=score.item(), query=query.float().tolist(),
                          document=document.float().tolist()), allow_nan=False), flush=True)


def siglip(text, image):
    processor = AutoProcessor.from_pretrained(SIGLIP)
    model, info = SiglipModel.from_pretrained(SIGLIP, output_loading_info=True)
    if info["missing_keys"] or info["unexpected_keys"]:
        raise ValueError(info)
    inputs = processor(text=[text], images=[image], padding="max_length", max_length=64,
                       return_tensors="pt").to("cuda")
    if tower := os.getenv("LLMP_SIGLIP_ABBA"):
        model.eval().cuda()
        encoder = model.text_model if tower == "text" else model.vision_model
        host = inputs["input_ids" if tower == "text" else "pixel_values"].cpu()
        print("READY", flush=True)
        for line in sys.stdin:
            if line.strip() != "run":
                break
            start = time.perf_counter()
            for _ in range(20):
                if os.getenv("LLMP_REFERENCE_INTAKE"):
                    if tower == "text":
                        host = processor(text=[text], padding="max_length", max_length=64,
                                         return_tensors="pt")["input_ids"]
                    else:
                        host = processor(images=[image], return_tensors="pt")["pixel_values"]
                rows = encoder(host.cuda()).pooler_output
                F.normalize(rows.float(), dim=-1).cpu()
            print("SECONDS", (time.perf_counter() - start) / 20, flush=True)
        return
    out = model.eval().cuda()(**inputs)
    report("siglip", out.text_model_output.pooler_output, out.vision_model_output.pooler_output)


def colqwen(text, image):
    processor = AutoProcessor.from_pretrained(ADAPTER)
    model, info = Qwen2_5_VLModel.from_pretrained(BASE, dtype=torch.bfloat16,
                                                  output_loading_info=True)
    if info["missing_keys"] or any("custom_text_proj" not in k for k in info["unexpected_keys"]):
        raise ValueError(info)
    model.eval().cuda()
    config = json.loads((ADAPTER / "adapter_config.json").read_text())
    scale = config["lora_alpha"] / config["r"]
    adapter = load_file(ADAPTER / "adapter_model.safetensors", device="cuda")

    def merge(name, weight):
        prefix = "base_model.model." + name
        a = adapter.pop(prefix + ".lora_A.weight")
        b = adapter.pop(prefix + ".lora_B.weight")
        return torch.addmm(weight.float(), b.float(), a.float(), alpha=scale).to(weight.dtype)

    for name, weight in model.language_model.named_parameters():
        if name.endswith("_proj.weight"):
            weight.copy_(merge("model." + name.removesuffix(".weight"), weight))
    index = json.loads((BASE / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(BASE / index["custom_text_proj.weight"], framework="pt", device=0) as f:
        proj = merge("custom_text_proj", f.get_tensor("custom_text_proj.weight"))
        bias = f.get_tensor("custom_text_proj.bias")
    if adapter:
        raise ValueError(list(adapter))

    # Keep the same merged BF16 weights and isolate arithmetic precision.
    if os.getenv("LLMP_RETRIEVAL_FP32"):
        model.float()
        proj = proj.float()
        bias = bias.float()

    def encode(prompt, **kwargs):
        inputs = processor(text=[prompt], return_tensors="pt", **kwargs).to("cuda")
        hidden = model(**inputs, use_cache=False).last_hidden_state[0]
        return F.linear(hidden.to(proj.dtype), proj, bias)

    prompt = "Query: " + text + "<|endoftext|>" * 10
    query = encode(prompt)
    if os.getenv("LLMP_QUERY_ABBA") or os.getenv("LLMP_DOCUMENT_ABBA"):
        kwargs = {}
        if os.getenv("LLMP_DOCUMENT_ABBA"):
            prompt = ("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
                      "Describe the image.<|im_end|><|endoftext|>")
            kwargs["images"] = [image]
        torch.cuda.synchronize()
        print("READY", flush=True)
        for line in sys.stdin:
            if line.strip() != "run":
                break
            start = time.perf_counter()
            for _ in range(20):
                F.normalize(encode(prompt, **kwargs).float(), dim=-1).cpu()
            print("SECONDS", (time.perf_counter() - start) / 20, flush=True)
        return
    document = encode("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
                      "Describe the image.<|im_end|><|endoftext|>", images=[image])
    report("colqwen", query, document)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        page = Image.new("RGB", (224, 224), "white")
        ImageDraw.Draw(page).rectangle((48, 48, 175, 175), fill="red")
        runs = (siglip, colqwen)
        if os.getenv("LLMP_QUERY_ABBA") or os.getenv("LLMP_DOCUMENT_ABBA"):
            runs = (colqwen,)
        elif os.getenv("LLMP_SIGLIP_ABBA"):
            runs = (siglip,)
        for run in runs:
            run("a red square", page)
