#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced FP32 Llama forward over a 4-bit checkpoint's own weights (the truth arm).

The exact-arithmetic reference of F11's quality gate (docs/experiments/m35-f11-llama33-70b):
transformers' ``LlamaDecoderLayer``, ``LlamaRotaryEmbedding`` and ``LlamaRMSNorm`` (5.22.1,
in ``llmp-hf-reference``) instantiated from the checkpoint's config, one layer resident at a
time, every module and the residual stream in float32 with TF32 off. The quantized linears
are dequantized to float32 here, exactly as upstream's libraries do it:

- AWQ GEMM (AutoAWQ ``dequantize_gemm``): ``(q - z) * s`` with AutoAWQ's nibble order;
- GPTQ v1 (GPTQModel ``TorchLinear.dequantize_weight`` after its v1-to-v2 zero shift):
  ``s[g_idx[k]] * (q - (z + 1)[g_idx[k]])``, act-order included;
- compressed-tensors pack-quantized, symmetric (``unpack_from_int32``, offset 8):
  ``s[g_idx[k]] * (u - 8)``, act-order included.

The hf image carries none of those libraries, so before the forward this script dequantizes
every module of the committed upstream goldens for this revision
(docs/experiments/m35-c9-affine-decode, m35-f11b-actorder-decode: AutoAWQ 0.2.9, GPTQModel
7.8.0, compressed-tensors 0.20.1) and refuses to run unless each window's SHA-256 is equal.

Several prompts files run through one load of each layer; each writes its own dump
``OUT_PREFIX-NAME.jsonl`` (float64 log-softmax over the whole vocabulary, as every logits.py
driver). Run inside the image by ``llama_quant_forward.sh``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import logits  # noqa: E402

AWQ_REVERSE_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)  # AutoAWQ packing_utils


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="the revision's directory")
    parser.add_argument("--prompts", required=True, nargs="+", help="NAME=PROMPTS.json")
    parser.add_argument("--checkpoint", required=True, help="REPO@REV")
    parser.add_argument("--image", required=True)
    parser.add_argument("--goldens", required=True, nargs="+", help="upstream decode goldens")
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--q-chunk", type=int, default=1024, help="query rows a softmax")
    parser.add_argument("--rows", type=int, default=128, help="rows per float64 log-softmax")
    parser.add_argument("--rope-f64", action="store_true",
                        help="RoPE's frequencies, angles, cos and sin in float64 (llama3 scaling "
                        "as transformers' _compute_llama3_parameters), rounded to float32 once")
    args = parser.parse_args()

    import torch
    import transformers
    from safetensors import safe_open
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.llama import modeling_llama as m

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0") != "0":
        raise SystemExit("TF32 is forced on (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE): not an FP32 forward")
    dev = "cuda"
    model_dir = pathlib.Path(args.model)
    config = transformers.AutoConfig.from_pretrained(model_dir, local_files_only=True)
    q = config.quantization_config if isinstance(config.quantization_config, dict) else \
        config.quantization_config.to_dict()
    method = q["quant_method"]
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    handles = {}

    def tensor(name):
        shard = index[name]
        if shard not in handles:
            handles[shard] = safe_open(str(model_dir / shard), framework="pt", device="cpu")
        return handles[shard].get_tensor(name)

    def has(name):
        return name in index

    shifts = torch.arange(0, 32, 4, device=dev, dtype=torch.int32)

    def nibbles_last(packed):
        """int32 (..., C) -> (..., C * 8), nibble j of word c at index 8c + j."""
        x = (packed.to(dev)[..., None] >> shifts) & 15
        return x.reshape(*packed.shape[:-1], packed.shape[-1] * 8)

    def dequant(module):
        """The module's weight, float32 (out, in), on the device."""
        if method == "awq":
            assert q.get("version", "gemm").lower() == "gemm" and q["bits"] == 4, q
            group = q["group_size"]
            qw = nibbles_last(tensor(module + ".qweight"))  # (in, out) in packed order
            qz = nibbles_last(tensor(module + ".qzeros"))  # (in / g, out)
            order = torch.arange(qw.shape[1], device=dev).view(-1, 8)[:, list(AWQ_REVERSE_ORDER)].reshape(-1)
            qw, qz = qw[:, order], qz[:, order]
            s = tensor(module + ".scales").to(dev, torch.float32)
            w = (qw - qz.repeat_interleave(group, dim=0)).to(torch.float32) * \
                s.repeat_interleave(group, dim=0)
            return w.T.contiguous()
        if method == "gptq":
            assert q["bits"] == 4 and q.get("checkpoint_format", "gptq") == "gptq" and q["sym"], q
            qw = tensor(module + ".qweight").to(dev)  # (in / 8, out): nibble j is input 8r + j
            k, n = qw.shape[0] * 8, qw.shape[1]
            codes = ((qw[:, None, :] >> shifts[None, :, None]) & 15).reshape(k, n)
            zeros = nibbles_last(tensor(module + ".qzeros")) + 1  # v1 stores z - 1
            g = tensor(module + ".g_idx").to(dev, torch.int64)
            s = tensor(module + ".scales").to(dev, torch.float32)
            w = s[g] * (codes - zeros[g]).to(torch.float32)  # (in, out)
            return w.T.contiguous()
        if method == "compressed-tensors":
            assert q["format"] == "pack-quantized", q
            (cfg,) = q["config_groups"].values()
            wq = cfg["weights"]
            assert wq["num_bits"] == 4 and wq["symmetric"] and wq["strategy"] == "group", wq
            n, k = (int(v) for v in tensor(module + ".weight_shape"))
            u = nibbles_last(tensor(module + ".weight_packed"))[:, :k]  # (out, in)
            s = tensor(module + ".weight_scale").to(dev, torch.float32)  # (out, in / g)
            if has(module + ".weight_g_idx"):
                g = tensor(module + ".weight_g_idx").to(dev, torch.int64)
            else:
                g = torch.arange(k, device=dev) // wq["group_size"]
            return s[:, g] * (u - 8).to(torch.float32)
        raise SystemExit(f"unsupported quant_method {method}")

    # Every upstream golden of this revision first: equal SHA-256 or no forward.
    revision = args.checkpoint
    checked = 0
    for path in args.goldens:
        for case in json.loads(pathlib.Path(path).read_text())["cases"]:
            if case.get("repo") != revision:
                continue
            full = dequant(case["module"])
            assert tuple(full.shape) == (case["out_features"], case["in_features"]), full.shape
            window = full[case["first_row"]:case["first_row"] + case["rows"]].contiguous().cpu()
            digest = hashlib.sha256(window.numpy().astype("<f4").tobytes()).hexdigest()
            if digest != case["sha256"]:
                raise SystemExit(f"{case['name']}: dequantized window {digest} != upstream {case['sha256']}")
            print(f"golden {case['name']}: equal to upstream", flush=True)
            checked += 1
    if checked == 0:
        raise SystemExit(f"no upstream golden names {revision}")

    def chunked_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        # transformers' eager_attention_forward over query chunks: each row's softmax is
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

    runs = []
    embed = tensor("model.embed_tokens.weight")
    for item in args.prompts:
        name, path = item.split("=", 1)
        prompts, sha = logits.load_prompts(path)
        if len(prompts["documents"]) != 1:
            raise SystemExit("one document a prompts file")
        ids = prompts["documents"][0]["ids"]
        n = len(ids)
        keep = torch.arange(n, device=dev)
        mask = torch.where(keep[None, :] <= keep[:, None], 0.0,
                           torch.finfo(torch.float32).min)[None, None]
        runs.append({"name": name, "ids": ids, "sha": sha, "mask": mask,
                     "positions": keep[None, :],
                     "x": embed[torch.tensor(ids)].to(dev, torch.float32)[None]})
    del embed
    rotary = m.LlamaRotaryEmbedding(config).to(dev)

    def rope64(positions):
        """cos and sin (float32) of float64 angles: transformers' float32 inv_freq @ positions
        rounds each angle once in float32, which at position 9K is ~5e-4 rad."""
        import math
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        params = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
        base = params.get("rope_theta", getattr(config, "rope_theta", None))
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float64, device=dev) / head_dim))
        if params.get("rope_type", params.get("type")) == "llama3":
            factor, low, high = params["factor"], params["low_freq_factor"], params["high_freq_factor"]
            old = params["original_max_position_embeddings"]
            low_wave, high_wave = old / low, old / high
            wave = 2 * math.pi / inv
            scaled = torch.where(wave > low_wave, inv / factor, inv)
            smooth = (old / wave - low) / (high - low)
            smoothed = (1 - smooth) * scaled / factor + smooth * scaled
            medium = ~(wave < high_wave) & ~(wave > low_wave)
            inv = torch.where(medium, smoothed, scaled)
        elif params.get("rope_type", params.get("type", "default")) not in (None, "default"):
            raise SystemExit(f"--rope-f64: unsupported rope_type {params}")
        angles = positions[0].to(torch.float64)[:, None] * inv[None, :]
        emb = torch.cat((angles, angles), dim=-1)
        return emb.cos().to(torch.float32)[None], emb.sin().to(torch.float32)[None]
    linears = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    started = time.time()
    with torch.no_grad():
        for layer in range(config.num_hidden_layers):
            prefix = f"model.layers.{layer}."
            weights = {f"{p}.weight": dequant(prefix + p) for p in linears}
            for p in linears:
                if has(prefix + p + ".bias"):
                    weights[f"{p}.bias"] = tensor(prefix + p + ".bias").to(dev, torch.float32)
            for p in ("input_layernorm.weight", "post_attention_layernorm.weight"):
                weights[p] = tensor(prefix + p).to(dev, torch.float32)
            with torch.device(dev):
                module = m.LlamaDecoderLayer(config, layer).to(torch.float32).eval()
            missing, unexpected = module.load_state_dict(weights, strict=True)
            if missing or unexpected:
                raise SystemExit(f"layer {layer}: missing {missing}, unexpected {unexpected}")
            del weights
            for r in runs:
                cos_sin = rope64(r["positions"]) if args.rope_f64 else rotary(r["x"], r["positions"])
                r["x"] = module(r["x"], attention_mask=r["mask"], position_ids=r["positions"],
                                position_embeddings=cos_sin)
            print(json.dumps({"layer": layer, "seconds": round(time.time() - started, 1)}), flush=True)
            del module
            torch.cuda.empty_cache()
        norm = m.LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(dev)
        norm.weight.copy_(tensor("model.norm.weight").to(dev, torch.float32))
        head = tensor("lm_head.weight").to(dev, torch.float32)
        for r in runs:
            ids, n = r["ids"], len(r["ids"])
            targets = torch.tensor(ids[1:], device=dev)
            writer = logits.DumpWriter(
                f"{args.out_prefix}-{r['name']}.jsonl",
                engine="transformers-llama-forward-fp32" + ("-rope64" if args.rope_f64 else ""),
                engine_pin=f"transformers=={transformers.__version__}, torch=={torch.__version__}",
                checkpoint=args.checkpoint, image=args.image, top_k=args.top_k,
                prompts_sha256=r["sha"],
                settings={"modules": "LlamaDecoderLayer, LlamaRotaryEmbedding, LlamaRMSNorm",
                          "weights": f"{method} dequantized to float32 (upstream goldens equal: {checked})",
                          "attention": "eager_attention_forward over query chunks",
                          "rope": "float64 angles" if args.rope_f64 else "LlamaRotaryEmbedding",
                          "q_chunk": args.q_chunk, "log_softmax": "float64",
                          "float32_matmul_precision": torch.get_float32_matmul_precision(),
                          "tf32": torch.backends.cuda.matmul.allow_tf32},
                drivers=[__file__])
            try:
                z = norm(r["x"][0])[:-1]
                for s0 in range(0, n - 1, args.rows):
                    s1 = min(n - 1, s0 + args.rows)
                    lp = torch.log_softmax((z[s0:s1] @ head.T).double(), dim=-1)
                    t = targets[s0:s1]
                    target_lp = lp.gather(1, t[:, None])[:, 0].tolist()
                    values, indices = lp.topk(args.top_k, dim=-1)
                    values, indices = values.tolist(), indices.tolist()
                    for j in range(s1 - s0):
                        writer.row(0, s0 + j + 1, int(t[j]), target_lp[j],
                                   list(zip(indices[j], values[j])))
            finally:
                writer.close()
            print(r["name"], "written", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
