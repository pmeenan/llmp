# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

import base64
import io

from .client import Client


def encode_image(image):
    from PIL import Image

    if len(image) != 1:
        raise ValueError("LlmpImageEdit expects one image")
    buf = io.BytesIO()
    pixels = image[0].detach().cpu().clamp(0, 1).mul(255).round().byte().numpy()
    Image.fromarray(pixels).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def decode_image(raw):
    import numpy
    import torch
    from PIL import Image

    with Image.open(io.BytesIO(raw)) as image:
        return torch.from_numpy(numpy.array(image.convert("RGB"))).float().div(255).unsqueeze(0)


class LlmpListModelsNode:
    CATEGORY = "llmp"
    FUNCTION = "run"
    RETURN_TYPES = ("STRING",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    @classmethod
    def IS_CHANGED(cls):
        return float("nan")

    def run(self):
        return ("\n".join(m["id"] for m in Client().models()),)


class LlmpChatNode:
    CATEGORY = "llmp"
    FUNCTION = "run"
    RETURN_TYPES = ("STRING",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("STRING",), "prompt": ("STRING", {"multiline": True})}}

    def run(self, model, prompt):
        result = Client().request("/chat/completions", {
            "model": model, "messages": [{"role": "user", "content": prompt}]})
        return (result["choices"][0]["message"].get("content") or "",)


class LlmpImageGenerateNode(LlmpChatNode):
    RETURN_TYPES = ("IMAGE",)
    route = "/images/generations"

    def run(self, model, prompt, image=None):
        body = {"model": model, "prompt": prompt, "response_format": "b64_json"}
        if image is not None:
            body["image"] = encode_image(image)
        result = Client().request(self.route, body)
        return (decode_image(base64.b64decode(result["data"][0]["b64_json"], validate=True)),)


class LlmpImageEditNode(LlmpImageGenerateNode):
    route = "/images/edits"

    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        inputs["required"]["image"] = ("IMAGE",)
        return inputs


NODE_CLASS_MAPPINGS = {node.__name__: node for node in (
    LlmpChatNode, LlmpImageGenerateNode, LlmpImageEditNode, LlmpListModelsNode)}
