# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""INK-4b diagnosis: the PR model's per-component outputs inside chosen stored layers.

Loads the full Inkling 2 Mini model of transformers PR #51050 as truth.py does (BF16, eager
attention and experts, TF32 off), runs the first `--tokens` ids of the prompts file's first
document, and saves the first visit's outputs of each listed layer's submodules as F32
`OUT/L<layer>.<name>.f32` (row-major, the batch dimension dropped; shapes in the manifest): `attn_in` (the attention input norm's
output), `attn` (self_attn), `attn_conv`, `mlp_mix` (mlp_input's first mix), `moe_in` (the MLP
input norm), `moe`, `mlp_conv`, `out` (the layer's output), plus `L<layer>.manifest.json`.

  python3 -I -B hooks.py --pr-src /pr/src --ckpt /ckpt --prompts P.json --out D --layers 0,1 --tokens 64
"""
import argparse
import json
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("--pr-src", required=True)
p.add_argument("--ckpt", required=True)
p.add_argument("--prompts", required=True)
p.add_argument("--out", required=True)
p.add_argument("--layers", default="0")
p.add_argument("--tokens", type=int, default=64)
args = p.parse_args()
sys.path.insert(0, args.pr_src)

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers.models.inkling2_loop import modeling_inkling2_loop as M  # noqa: E402

assert os.path.realpath(transformers.__file__).startswith(os.path.realpath(args.pr_src))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model = M.Inkling2LoopForConditionalGeneration.from_pretrained(
    args.ckpt, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager",
    experts_implementation="eager").eval()
text = next(m for m in model.modules() if isinstance(m, M.Inkling2LoopTextModel))
os.makedirs(args.out, exist_ok=True)

captured = {}


def save(layer, name):
    def hook(module, inputs, output):
        key = (layer, name)
        if key in captured:  # the first visit only
            return
        value = output[0] if isinstance(output, tuple) else output
        value = value.detach().float()
        if value.dim() >= 3 and value.shape[0] == 1:
            value = value[0]
        captured[key] = value.contiguous().cpu()
    return hook


for layer in (int(x) for x in args.layers.split(",")):
    L = text.layers[layer]
    sliding = hasattr(L, "input_layernorm")
    (L.input_layernorm if sliding else L.q_input_layernorm).register_forward_hook(save(layer, "attn_in"))
    if not sliding:
        L.k_input_layernorm.register_forward_hook(save(layer, "k_in"))
        L.v_input_layernorm.register_forward_hook(save(layer, "v_in"))
    L.self_attn.register_forward_hook(save(layer, "attn"))
    L.post_attention_convolution.register_forward_hook(save(layer, "attn_conv"))
    L.mlp_input.register_forward_hook(save(layer, "mlp_mix"))
    L.post_attention_layernorm.register_forward_hook(save(layer, "moe_in"))
    L.mlp.register_forward_hook(save(layer, "moe"))
    L.post_mlp_convolution.register_forward_hook(save(layer, "mlp_conv"))
    L.register_forward_hook(save(layer, "out"))
    for name in ("q_proj", "k_proj", "v_proj", "o_proj", "sink_proj", "relative_position_bias"):
        if hasattr(L.self_attn, name):
            getattr(L.self_attn, name).register_forward_hook(save(layer, name))
    L.mlp.gate.register_forward_hook(save(layer, "router"))

prompts = json.load(open(args.prompts))
ids = torch.tensor([prompts["documents"][0]["ids"][:args.tokens]], dtype=torch.long, device="cuda")
with torch.no_grad():
    model(input_ids=ids, use_cache=False)
manifest = {}
for (layer, name), value in captured.items():
    path = os.path.join(args.out, f"L{layer}.{name}.f32")
    value.numpy().tofile(path)
    manifest[f"L{layer}.{name}"] = list(value.shape)
json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=1)
print(json.dumps(manifest))
