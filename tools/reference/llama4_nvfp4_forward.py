#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced FP32 Llama 4 text forward over a ModelOpt NVFP4 checkpoint's weights (truth arm).

The exact-arithmetic reference of F7b's quality gate (docs/experiments/m35-f7b-llama4-nvfp4,
prereg.json "verdict" (b)): transformers' own ``Llama4TextDecoderLayer`` (attention with
``no_rope_layers``, ``use_qk_norm``'s L2 norm, ``attn_temperature_tuning`` with ``floor_scale``
and ``attn_scale``; the MoE with its sigmoid top-k router scaling the expert input, the stacked
``Llama4TextExperts`` and the shared expert), ``Llama4TextRotaryEmbedding`` and
``Llama4TextRMSNorm`` (5.22.1, in ``llmp-hf-reference``), instantiated from the checkpoint's
``text_config``, one layer resident at a time, every module, activation and the residual stream in
float32 with TF32 off. Layers whose ``layer_types`` entry is ``chunked_attention`` see the
chunked causal mask of ``attention_chunk_size`` (transformers' ``chunked_causal_mask_function``:
key and query in the same chunk of absolute positions, key not after query); the others the
causal mask.

Weights: ModelOpt NVFP4 (group 16), dequantized exactly to float32,
``W = e2m1(code) * float(weight_scale) * weight_scale_2``:

- a dense linear (``<m>.weight`` U8 [N, K / 2], ``<m>.weight_scale`` F8_E4M3 [N, K / 16],
  ``<m>.weight_scale_2`` F32 scalar): byte j of row n holds inputs 2j (low nibble) and 2j + 1
  (high nibble);
- the stacked routed experts (``<m>.gate_up_proj`` U8 [E, K / 2, 2F] and ``<m>.down_proj`` U8
  [E, F / 2, K], ``<m>.<p>_weight_scale`` F8_E4M3 [E, blocks, N], one ``<m>.<p>_weight_scale_2``
  scalar for every expert): input-major, byte (e, j, n) holds inputs 2j and 2j + 1 of output
  column n, the fused one gate then up along N — the very layout ``Llama4TextExperts`` takes
  (gate_up_proj [E, hidden, 2 * inter], down_proj [E, inter, hidden], ``x @ W``), as the importer
  reads it (src/import/readers/hf_quant.cc, tests/unit/import_expert_relayout_test.cc).

``input_scale`` (activations), ``k_scale`` and ``v_scale`` (an FP8 KV cache) are ignored: the
activations and K/V stay float32. Unquantized tensors (embeddings, norms, router, lm_head) are
upcast from BF16. Before the forward a self-check dequantizes layer 0's projections and refuses to
run unless each is finite and its 16-input blocks carry ModelOpt's per-block maximum code (|6|)
on the K axis (1.0 on the K axis against about 0.82-0.85 on the output axis in the probe, which shows the axis is
the right one).

Several prompts files run through one load of each layer; each writes ``OUT_PREFIX-NAME.jsonl``
(float64 log-softmax over the whole vocabulary). Run inside the image by
``llama4_nvfp4_forward.sh``.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import logits  # noqa: E402

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
PREFIX = "language_model.model."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="the revision's directory")
    parser.add_argument("--prompts", required=True, nargs="+", help="NAME=PROMPTS.json")
    parser.add_argument("--checkpoint", required=True, help="REPO@REV")
    parser.add_argument("--image", required=True)
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--q-chunk", type=int, default=1024, help="query rows a softmax")
    parser.add_argument("--rows", type=int, default=128, help="rows per float64 log-softmax")
    parser.add_argument("--layers", type=int, default=0,
                        help="a probe: only the first N decoder layers (the dump says so)")
    args = parser.parse_args()

    import torch
    import transformers
    from safetensors import safe_open
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.llama4 import modeling_llama4 as m

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0") != "0":
        raise SystemExit("TF32 is forced on (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE): not an FP32 forward")
    dev = "cuda"
    model_dir = pathlib.Path(args.model)
    raw = json.loads((model_dir / "config.json").read_text())
    q = raw["quantization_config"]
    if q.get("quant_method") != "modelopt" or q.get("quant_algo") != "NVFP4":
        raise SystemExit(f"not a ModelOpt NVFP4 checkpoint: {q}")
    for g in q["config_groups"].values():
        w = g["weights"]
        assert (w["num_bits"], w["type"], w["group_size"]) == (4, "float", 16), w
    config = transformers.AutoConfig.from_pretrained(model_dir, local_files_only=True).text_config
    config.torch_dtype = torch.float32
    layers = args.layers or config.num_hidden_layers
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    handles = {}

    def tensor(name):
        shard = index[name]
        if shard not in handles:
            handles[shard] = safe_open(str(model_dir / shard), framework="pt", device="cpu")
        return handles[shard].get_tensor(name)

    lut = torch.tensor(E2M1, dtype=torch.float32, device=dev)

    def codes_of(packed, dim):
        """U8 codes packed two a byte along ``dim`` -> int64 codes, input 2j low, 2j + 1 high."""
        assert packed.dtype == torch.uint8, packed.dtype
        lo, hi = packed & 15, packed >> 4
        return torch.stack((lo, hi), dim=dim + 1).flatten(dim, dim + 1).long()

    def dequant_dense(module):
        """``<module>.weight`` -> float32 (N, K) on the device."""
        packed = tensor(module + ".weight").to(dev)
        scale = tensor(module + ".weight_scale")
        s2 = tensor(module + ".weight_scale_2")
        assert scale.dtype == torch.float8_e4m3fn and s2.dtype == torch.float32 and s2.numel() == 1
        n, k = packed.shape[0], packed.shape[1] * 2
        assert tuple(scale.shape) == (n, k // 16), (module, packed.shape, scale.shape)
        codes = codes_of(packed, 1)
        s = scale.to(dev).float().repeat_interleave(16, dim=1)
        return (lut[codes] * s) * s2.to(dev).float()

    def dequant_stacked(name):
        """``<m>.gate_up_proj`` or ``<m>.down_proj`` -> float32 (E, K, N) on the device."""
        packed = tensor(name)
        scale = tensor(name + "_weight_scale")
        s2 = tensor(name + "_weight_scale_2").to(dev).float()
        assert scale.dtype == torch.float8_e4m3fn and s2.numel() == 1
        e, k, n = packed.shape[0], packed.shape[1] * 2, packed.shape[2]
        assert tuple(scale.shape) == (e, k // 16, n), (name, packed.shape, scale.shape)
        out = torch.empty((e, k, n), dtype=torch.float32, device=dev)
        for i in range(e):  # one expert's int64 codes at a time
            codes = codes_of(packed[i].to(dev), 0)
            s = scale[i].to(dev).float().repeat_interleave(16, dim=0)
            out[i] = (lut[codes] * s) * s2
        return out

    def block_max_fraction(codes, axis):
        """The share of 16-code blocks along ``axis`` (of a 2-D code tensor) whose max |value| is 6."""
        mags = lut[codes].abs()
        if axis == 1:
            mags = mags.reshape(mags.shape[0], -1, 16).amax(-1)
        else:
            mags = mags.reshape(-1, 16, mags.shape[1]).amax(1)
        return float((mags == 6.0).float().mean())

    # Self-check on layer 0 before any forward.
    checks = []
    with torch.no_grad():
        l0 = f"{PREFIX}layers.0."
        for proj in ("self_attn.q_proj", "self_attn.o_proj", "feed_forward.shared_expert.down_proj"):
            w = dequant_dense(l0 + proj)
            codes = codes_of(tensor(l0 + proj + ".weight").to(dev), 1)
            on_k, on_n = block_max_fraction(codes, 1), block_max_fraction(codes, 0)
            checks.append({"tensor": proj, "shape": list(w.shape), "finite": bool(torch.isfinite(w).all()),
                           "max_abs": float(w.abs().max()), "rms": float(w.pow(2).mean().sqrt()),
                           "blocks_max6_on_k": round(on_k, 4), "blocks_max6_on_n": round(on_n, 4)})
        for proj in ("gate_up_proj", "down_proj"):
            name = l0 + "feed_forward.experts." + proj
            w = dequant_stacked(name)
            codes = codes_of(tensor(name)[0].to(dev), 0)  # expert 0, (K, N)
            on_k, on_n = block_max_fraction(codes, 0), block_max_fraction(codes, 1)
            checks.append({"tensor": "experts." + proj, "shape": list(w.shape),
                           "finite": bool(torch.isfinite(w).all()), "max_abs": float(w.abs().max()),
                           "rms": float(w.pow(2).mean().sqrt()),
                           "blocks_max6_on_k": round(on_k, 4), "blocks_max6_on_n": round(on_n, 4)})
            del w
        expected = {"self_attn.q_proj": [config.num_attention_heads * config.head_dim, config.hidden_size],
                    "self_attn.o_proj": [config.hidden_size, config.num_attention_heads * config.head_dim],
                    "feed_forward.shared_expert.down_proj": [config.hidden_size, config.intermediate_size],
                    "experts.gate_up_proj": [config.num_local_experts, config.hidden_size,
                                             2 * config.intermediate_size],
                    "experts.down_proj": [config.num_local_experts, config.intermediate_size,
                                          config.hidden_size]}
        for c in checks:
            print("self-check", json.dumps(c), flush=True)
            if (c["shape"] != expected[c["tensor"]] or not c["finite"] or c["blocks_max6_on_k"] < 0.95
                    or c["blocks_max6_on_n"] >= c["blocks_max6_on_k"] or not 0 < c["max_abs"] < 1e3):
                raise SystemExit(f"dequantization self-check failed: {c}")
        torch.cuda.empty_cache()

    def chunked_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        # transformers' Llama 4 eager_attention_forward over query chunks: each row's softmax is
        # independent, so this is the same arithmetic in bounded memory.
        outs = []
        for q0 in range(0, query.shape[2], args.q_chunk):
            q1 = min(query.shape[2], q0 + args.q_chunk)
            out, _ = m.eager_attention_forward(module, query[:, :, q0:q1], key, value,
                                               attention_mask[:, :, q0:q1], scaling=scaling,
                                               dropout=0.0)
            outs.append(out)
        return torch.cat(outs, dim=1), None

    if hasattr(ALL_ATTENTION_FUNCTIONS, "register"):
        ALL_ATTENTION_FUNCTIONS.register("llmp_chunked_eager", chunked_eager)
    else:
        ALL_ATTENTION_FUNCTIONS["llmp_chunked_eager"] = chunked_eager
    config._attn_implementation = "llmp_chunked_eager"

    chunk = config.attention_chunk_size
    runs = []
    embed = tensor(PREFIX + "embed_tokens.weight")
    for item in args.prompts:
        name, path = item.split("=", 1)
        prompts, sha = logits.load_prompts(path)
        if len(prompts["documents"]) != 1:
            raise SystemExit("one document a prompts file")
        ids = prompts["documents"][0]["ids"]
        n = len(ids)
        pos = torch.arange(n, device=dev)
        causal = pos[None, :] <= pos[:, None]
        same_chunk = (pos[None, :] // chunk) == (pos[:, None] // chunk)
        low = torch.finfo(torch.float32).min
        masks = {"full_attention": torch.where(causal, 0.0, low)[None, None],
                 "chunked_attention": torch.where(causal & same_chunk, 0.0, low)[None, None]}
        runs.append({"name": name, "ids": ids, "sha": sha, "masks": masks, "positions": pos[None, :],
                     "x": embed[torch.tensor(ids)].to(dev, torch.float32)[None]})
    del embed
    rotary = m.Llama4TextRotaryEmbedding(config).to(dev)
    for r in runs:
        r["freqs"] = rotary(r["x"], r["positions"])
    dense = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
    started = time.time()
    with torch.no_grad():
        for layer in range(layers):
            prefix = f"{PREFIX}layers.{layer}."
            with torch.device("meta"):
                module = m.Llama4TextDecoderLayer(config, layer)
            moe = module.is_moe_layer
            if moe:
                dense_here = dense + ("feed_forward.shared_expert.gate_proj",
                                      "feed_forward.shared_expert.up_proj",
                                      "feed_forward.shared_expert.down_proj")
            else:
                dense_here = dense + ("feed_forward.gate_proj", "feed_forward.up_proj",
                                      "feed_forward.down_proj")
            weights = {f"{p}.weight": dequant_dense(prefix + p) for p in dense_here}
            if moe:
                for p in ("gate_up_proj", "down_proj"):
                    weights[f"feed_forward.experts.{p}"] = dequant_stacked(prefix + "feed_forward.experts." + p)
                weights["feed_forward.router.weight"] = \
                    tensor(prefix + "feed_forward.router.weight").to(dev, torch.float32)
            for p in ("input_layernorm.weight", "post_attention_layernorm.weight"):
                weights[p] = tensor(prefix + p).to(dev, torch.float32)
            missing, unexpected = module.load_state_dict(weights, strict=True, assign=True)
            if missing or unexpected:
                raise SystemExit(f"layer {layer}: missing {missing}, unexpected {unexpected}")
            for k, v in module.state_dict().items():
                if v.device.type != "cuda" or v.dtype != torch.float32:
                    raise SystemExit(f"layer {layer}: {k} is {v.dtype} on {v.device}")
            module.eval()
            del weights
            kind = config.layer_types[layer]
            for r in runs:
                r["x"] = module(r["x"], attention_mask=r["masks"][kind], position_ids=r["positions"],
                                position_embeddings=r["freqs"])
            print(json.dumps({"layer": layer, "kind": kind, "rope": bool(config.no_rope_layers[layer]),
                              "moe": moe, "seconds": round(time.time() - started, 1),
                              "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}), flush=True)
            del module
            torch.cuda.empty_cache()
        norm = m.Llama4TextRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(dev)
        norm.weight.copy_(tensor(PREFIX + "norm.weight").to(dev, torch.float32))
        head = tensor("language_model.lm_head.weight").to(dev, torch.float32)
        for r in runs:
            ids, n = r["ids"], len(r["ids"])
            targets = torch.tensor(ids[1:], device=dev)
            probe = "" if layers == config.num_hidden_layers else f"-probe{layers}"
            writer = logits.DumpWriter(
                f"{args.out_prefix}-{r['name']}.jsonl",
                engine="transformers-llama4-nvfp4-forward-fp32" + probe,
                engine_pin=f"transformers=={transformers.__version__}, torch=={torch.__version__}",
                checkpoint=args.checkpoint, image=args.image, top_k=args.top_k,
                prompts_sha256=r["sha"],
                settings={"modules": "Llama4TextDecoderLayer, Llama4TextRotaryEmbedding, Llama4TextRMSNorm",
                          "weights": "ModelOpt NVFP4 dequantized to float32: e2m1 * e4m3 block scale "
                                     "(16 inputs) * tensor scale; input/k/v scales ignored",
                          "activations": "float32", "layers": layers,
                          "attention": "eager_attention_forward over query chunks; chunked causal mask "
                                       f"of {chunk} on chunked_attention layers",
                          "q_chunk": args.q_chunk, "log_softmax": "float64",
                          "float32_matmul_precision": torch.get_float32_matmul_precision(),
                          "tf32": torch.backends.cuda.matmul.allow_tf32,
                          "self_check": checks},
                drivers=[__file__])
            try:
                z = norm(r["x"][0])[:-1]
                nll = 0.0
                for s0 in range(0, n - 1, args.rows):
                    s1 = min(n - 1, s0 + args.rows)
                    lp = torch.log_softmax((z[s0:s1] @ head.T).double(), dim=-1)
                    t = targets[s0:s1]
                    target_lp = lp.gather(1, t[:, None])[:, 0].tolist()
                    nll -= sum(target_lp)
                    values, indices = lp.topk(args.top_k, dim=-1)
                    values, indices = values.tolist(), indices.tolist()
                    for j in range(s1 - s0):
                        writer.row(0, s0 + j + 1, int(t[j]), target_lp[j],
                                   list(zip(indices[j], values[j])))
            finally:
                writer.close()
            import math
            print(r["name"], "written, ppl", round(math.exp(nll / (n - 1)), 4), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
