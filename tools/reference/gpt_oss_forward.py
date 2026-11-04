#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced gpt-oss forward through transformers' own modules, layer by layer.

The exact-arithmetic reference of the F4 same-weights gate
(docs/experiments/m35-gpt-oss-120b, section 4): transformers' ``GptOssDecoderLayer``,
``GptOssRotaryEmbedding`` and ``GptOssRMSNorm`` (5.22.1, in ``llmp-hf-reference``)
instantiated from the archived ``openai/gpt-oss-120b`` config, one layer resident at a
time, its MXFP4 experts dequantized by transformers' own
``integrations.mxfp4.convert_moe_packed_tensors`` (exact: every FP4 value times a power of
two is representable). Attention is transformers' ``eager_attention_forward`` (sinks as
an extra logit, the row maximum subtracted), called over query chunks so a 9,216-token
prompt fits; the masks are the causal mask and the 128-key window on sliding layers.

Variants (each its own dump, ``OUT_PREFIX-VARIANT.jsonl``):

- ``fp32``: every module in float32 (the exact forward);
- ``bf16``: every module and the stream in bfloat16, as transformers runs it in that
  dtype (the BF16 engines' precision class);
- ``q8``: float32, with each expert product's input quantized as GGML's Q8_1 (int8, one
  scale per 32 values) and K/V rounded to F16 after the rotation (GGML engines' class).

A prompt runs in stages so each stays within a supervised job: ``--layers A:B`` reads the
stream after layer A from ``--state`` (or embeds the tokens at A = 0), runs layers A to
B - 1 and writes the stream after B; when B is the layer count it applies the final norm
and head and writes the dumps (float64 log-softmax over the whole vocabulary, as every
logits.py driver). Run inside the image by ``gpt_oss_forward.sh``.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import logits  # noqa: E402

VARIANTS = ("fp32", "bf16", "q8")


def q8_1(x):
    """GGML's Q8_1 rounding of activations: per 32 values, d = max|x| / 127, round(x / d) * d."""
    import torch
    shape = x.shape
    blocks = x.float().reshape(-1, 32)
    d = blocks.abs().amax(dim=1, keepdim=True) / 127.0
    q = torch.where(d > 0, torch.round(blocks / torch.where(d > 0, d, torch.ones_like(d))),
                    torch.zeros_like(blocks))
    return (q * d).reshape(shape).to(x.dtype)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="the archived revision's directory")
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--checkpoint", required=True, help="REPO@REV")
    parser.add_argument("--image", required=True)
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--state", required=True, help="directory of the stream between stages")
    parser.add_argument("--layers", default="0:36", help="A:B, layers A to B - 1")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--q-chunk", type=int, default=1024, help="query rows a softmax")
    parser.add_argument("--rows", type=int, default=128, help="rows per float64 log-softmax")
    parser.add_argument("--gguf", help="take the Q8_0 attention, embedding and head from this GGUF "
                        "(dequantized by gguf-py), the rest from the safetensors: a weights diagnostic")
    args = parser.parse_args()

    import torch
    import transformers
    from safetensors import safe_open
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.gpt_oss import modeling_gpt_oss as m

    # Exact FP32 products: the NGC base enables TF32 (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 and
    # float32 matmul precision "high"), which rounds float32 products' inputs to 10 mantissa
    # bits; the wrapper clears the override and this run refuses if TF32 is still on.
    import os
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0") != "0":
        raise SystemExit("TF32 is forced on (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE): not an FP32 forward")
    variants = args.variants.split(",")
    if not variants or any(v not in VARIANTS for v in variants):
        raise SystemExit(f"variants are {VARIANTS}")
    # Every checkpoint tensor is BF16 or MXFP4 (FP4 times a power of two), so a layer
    # cast to bfloat16 and back is unchanged; bf16 still runs last.
    variants.sort(key=lambda v: v == "bf16")
    first, last = (int(x) for x in args.layers.split(":"))
    dev = "cuda"
    model_dir = pathlib.Path(args.model)
    prompts, prompts_sha = logits.load_prompts(args.prompts)
    if len(prompts["documents"]) != 1:
        raise SystemExit("one document a prompts file")
    ids = prompts["documents"][0]["ids"]
    n = len(ids)
    state = pathlib.Path(args.state)
    state.mkdir(parents=True, exist_ok=True)

    config = transformers.AutoConfig.from_pretrained(model_dir, local_files_only=True)
    layers = config.num_hidden_layers
    if not 0 <= first < last <= layers:
        raise SystemExit(f"--layers within 0:{layers}")
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    handles = {}

    gguf_tensors = {}
    if args.gguf:
        import numpy as np
        from gguf import GGUFReader
        from gguf.quants import dequantize
        reader = GGUFReader(args.gguf)
        gguf_tensors = {t.name: t for t in reader.tensors}

    # The GGUF's names for the tensors it stores in Q8_0 (llama.cpp's gpt-oss conversion).
    def gguf_name(name):
        if name == "model.embed_tokens.weight":
            return "token_embd.weight"
        if name == "lm_head.weight":
            return "output.weight"
        for hf, gg in (("self_attn.q_proj.weight", "attn_q.weight"),
                       ("self_attn.k_proj.weight", "attn_k.weight"),
                       ("self_attn.v_proj.weight", "attn_v.weight"),
                       ("self_attn.o_proj.weight", "attn_output.weight")):
            if name.startswith("model.layers.") and name.endswith(hf):
                return f"blk.{name.split('.')[2]}.{gg}"
        return None

    def tensor(name):
        gg = gguf_name(name) if args.gguf else None
        if gg is not None:
            t = gguf_tensors[gg]
            values = np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)
            return torch.from_numpy(values.reshape([int(x) for x in reversed(t.shape)]).copy())
        shard = index[name]
        if shard not in handles:
            handles[shard] = safe_open(str(model_dir / shard), framework="pt", device="cpu")
        return handles[shard].get_tensor(name)

    round_kv = {"flag": False}

    def chunked_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        # transformers' eager_attention_forward over query chunks: each row's softmax is
        # independent, so this is the same arithmetic in bounded memory.
        if round_kv["flag"]:
            key, value = key.half().to(query.dtype), value.half().to(query.dtype)
        outs = []
        for q0 in range(0, query.shape[2], args.q_chunk):
            q1 = min(query.shape[2], q0 + args.q_chunk)
            mask = attention_mask[:, :, q0:q1] if attention_mask is not None else None
            out, _ = m.eager_attention_forward(module, query[:, :, q0:q1], key, value, mask,
                                               scaling=scaling, dropout=0.0)
            outs.append(out)
        return torch.cat(outs, dim=1), None

    if hasattr(ALL_ATTENTION_FUNCTIONS, "register"):
        ALL_ATTENTION_FUNCTIONS.register("llmp_chunked_eager", chunked_eager)
    else:
        ALL_ATTENTION_FUNCTIONS["llmp_chunked_eager"] = chunked_eager
    config._attn_implementation = "llmp_chunked_eager"
    config._experts_implementation = "eager"

    dtype_of = {"fp32": torch.float32, "q8": torch.float32, "bf16": torch.bfloat16}
    positions = torch.arange(n, device=dev)[None, :]
    rotary = m.GptOssRotaryEmbedding(config).to(dev)

    def masks(dtype):
        q = torch.arange(n, device=dev)
        causal = q[None, :] <= q[:, None]
        window = causal & (q[:, None] - q[None, :] < config.sliding_window)
        neg = torch.finfo(dtype).min
        to_add = lambda keep: torch.where(keep, 0.0, neg).to(dtype)[None, None]  # noqa: E731
        return {"full_attention": to_add(causal), "sliding_attention": to_add(window)}

    streams = {}
    for v in variants:
        if first == 0:
            embed = tensor("model.embed_tokens.weight")
            streams[v] = embed[torch.tensor(ids)].to(dev, dtype_of[v])[None]
            del embed
        else:
            streams[v] = torch.load(state / f"{v}-after-{first}.pt", map_location=dev)
            if streams[v].shape != (1, n, config.hidden_size):
                raise SystemExit(f"{v}: the stored stream is not this prompt's")
    mask_of = {v: masks(dtype_of[v]) for v in variants}
    started = time.time()
    with torch.no_grad():
        for layer in range(first, last):
            prefix = f"model.layers.{layer}."
            weights = {}
            for name in ("input_layernorm.weight", "post_attention_layernorm.weight",
                         "self_attn.q_proj.weight", "self_attn.q_proj.bias",
                         "self_attn.k_proj.weight", "self_attn.k_proj.bias",
                         "self_attn.v_proj.weight", "self_attn.v_proj.bias",
                         "self_attn.o_proj.weight", "self_attn.o_proj.bias", "self_attn.sinks",
                         "mlp.router.weight", "mlp.router.bias",
                         "mlp.experts.gate_up_proj_bias", "mlp.experts.down_proj_bias"):
                weights[name] = tensor(prefix + name).to(dev, torch.float32)
            for proj in ("gate_up_proj", "down_proj"):
                weights[f"mlp.experts.{proj}"] = convert_moe_packed_tensors(
                    tensor(prefix + f"mlp.experts.{proj}_blocks").to(dev),
                    tensor(prefix + f"mlp.experts.{proj}_scales").to(dev), dtype=torch.float32)
            with torch.device(dev):
                module = m.GptOssDecoderLayer(config, layer).to(torch.float32).eval()
            missing, unexpected = module.load_state_dict(weights, strict=True)
            if missing or unexpected:
                raise SystemExit(f"layer {layer}: missing {missing}, unexpected {unexpected}")
            del weights
            layer_type = config.layer_types[layer]
            for v in variants:
                module.to(dtype_of[v])
                hooks = []
                if v == "q8":
                    experts = module.mlp.experts
                    hooks.append(experts.register_forward_pre_hook(
                        lambda _m, a: (q8_1(a[0]),) + tuple(a[1:])))
                    apply_gate = type(experts)._apply_gate
                    experts._apply_gate = lambda gate_up, e=experts: q8_1(apply_gate(e, gate_up))
                round_kv["flag"] = v == "q8"
                x = streams[v]
                cos_sin = rotary(x, positions)
                streams[v] = module(x, attention_mask=mask_of[v][layer_type], position_ids=positions,
                                    position_embeddings=cos_sin)
                for h in hooks:
                    h.remove()
                if v == "q8":
                    del module.mlp.experts._apply_gate
                round_kv["flag"] = False
            print(json.dumps({"layer": layer, "seconds": round(time.time() - started, 1)}),
                  flush=True)
            del module
            torch.cuda.empty_cache()
        if last < layers:
            for v in variants:
                torch.save(streams[v], state / f"{v}-after-{last}.pt")
            return 0
        norm = m.GptOssRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(dev)
        norm.weight.copy_(tensor("model.norm.weight").to(dev, torch.float32))
        head = tensor("lm_head.weight").to(dev, torch.float32)
        targets = torch.tensor(ids[1:], device=dev)
        for v in variants:
            writer = logits.DumpWriter(
                f"{args.out_prefix}-{v}.jsonl", engine=f"transformers-gpt-oss-forward-{v}",
                engine_pin=f"transformers=={transformers.__version__}, torch=={torch.__version__}",
                checkpoint=args.checkpoint, image=args.image, top_k=args.top_k,
                prompts_sha256=prompts_sha,
                settings={"variant": v, "modules": "GptOssDecoderLayer, GptOssRotaryEmbedding, "
                          "GptOssRMSNorm", "experts": "convert_moe_packed_tensors float32",
                          "attention": "eager_attention_forward over query chunks",
                          "q_chunk": args.q_chunk, "log_softmax": "float64",
                          "float32_matmul_precision": torch.get_float32_matmul_precision(),
                          "tf32": torch.backends.cuda.matmul.allow_tf32,
                          "gguf_weights": args.gguf},
                drivers=[__file__])
            try:
                z = norm.to(dtype_of[v])(streams[v][0])[:-1]
                w = head.to(dtype_of[v])
                for s0 in range(0, n - 1, args.rows):
                    s1 = min(n - 1, s0 + args.rows)
                    lp = torch.log_softmax((z[s0:s1] @ w.T).double(), dim=-1)
                    t = targets[s0:s1]
                    target_lp = lp.gather(1, t[:, None])[:, 0].tolist()
                    values, indices = lp.topk(args.top_k, dim=-1)
                    values, indices = values.tolist(), indices.tolist()
                    for j in range(s1 - s0):
                        writer.row(0, s0 + j + 1, int(t[j]), target_lp[j],
                                   list(zip(indices[j], values[j])))
            finally:
                writer.close()
            print(v, "written", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
