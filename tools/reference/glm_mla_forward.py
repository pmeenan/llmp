#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced GLM-4.7-Flash forward over a Q8_0 GGUF's own weights (the truth arm).

The independent truth of MLA-MHA2's GLM quality re-gate (docs/experiments/m35-mla-mha2,
prereg.json section glm_truth_regate): transformers' ``Glm4MoeLiteDecoderLayer``,
``Glm4MoeLiteRotaryEmbedding`` and ``Glm4MoeLiteRMSNorm`` (5.22.1, in ``llmp-hf-reference``)
instantiated from a config built from the GGUF's metadata, one layer resident at a time,
every module and the residual stream in float32 with TF32 off. The weights are the GGUF's,
dequantized by gguf-py (``gguf.quants.dequantize``: Q8_0's d x q is exact in float32; F32
tensors as stored) and mapped from llama.cpp's deepseek2 names to transformers' names:

- ``attn_k_b`` and ``attn_v_b``: llama.cpp's converter (conversion/deepseek.py,
  ``DeepseekV2Model.modify_tensors``) views ``kv_b_proj`` [H x (nope + v), kv_lora] as
  [H, nope + v, kv_lora], splits it into k_b [H, nope, kv_lora] and v_b [H, v, kv_lora] and
  stores k_b transposed ([H, kv_lora, nope]); ``kv_b_proj`` is rebuilt here exactly as
  cat(k_b.transpose(1, 2), v_b, dim=1).reshape(H x (nope + v), kv_lora);
- ``ffn_{gate,up,down}_exps``: the converter stacks the experts' [out, in] matrices on a
  leading expert axis; ``experts.gate_up_proj`` is cat(gate, up) on the output axis, as
  transformers' Glm4MoeLiteExperts chunks it;
- the rotary part is not permuted by the converter, and llama.cpp ropes deepseek2 with
  LLAMA_ROPE_TYPE_NORM (adjacent pairs), which is transformers' ``rope_interleave=True``.

Attention is computed here over query chunks (causal; each row's softmax is independent)
in two arms run through one load of each layer, each its own dump
``OUT_PREFIX-ARM-NAME.jsonl``:

- ``f32``: scores, softmax and P x V in float32 (transformers' eager arithmetic);
- ``f64attn``: scores, softmax and P x V in float64 from the same float32 Q, K and V, the
  output rounded to float32 once (the truth's own variance on the arithmetic axis).

K and V stay float32 (never F16). Several prompts files (NAME=PATH) run through each layer
load; the dumps are float64 log-softmax over the whole vocabulary (logits.py's format). Run
inside the image by ``glm_mla_forward.sh``.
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

ARMS = ("f32", "f64attn")
ARCH = "deepseek2"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gguf", required=True, help="the Q8_0 GGUF")
    parser.add_argument("--prompts", required=True, nargs="+", help="NAME=PROMPTS.json")
    parser.add_argument("--checkpoint", required=True, help="REPO@REV/FILE")
    parser.add_argument("--image", required=True)
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--layers", type=int, default=None,
                        help="run only the first N layers (a probe; no dumps are written)")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--q-chunk", type=int, default=512, help="query rows a softmax")
    parser.add_argument("--rows", type=int, default=128, help="rows per float64 log-softmax")
    args = parser.parse_args()

    import numpy as np
    import torch
    import transformers
    from gguf import GGUFReader, GGMLQuantizationType
    from gguf.quants import dequantize
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.glm4_moe_lite import modeling_glm4_moe_lite as m
    from transformers.models.glm4_moe_lite.configuration_glm4_moe_lite import Glm4MoeLiteConfig

    # Exact FP32 products: the NGC base enables TF32; the wrapper clears the override and
    # this run refuses if TF32 is still on.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0") != "0":
        raise SystemExit("TF32 is forced on (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE): not an FP32 forward")
    if torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision() != "highest":
        raise SystemExit("TF32 is still on: not an FP32 forward")
    arms = args.arms.split(",")
    if not arms or any(a not in ARMS for a in arms):
        raise SystemExit(f"arms are {ARMS}")
    dev = "cuda"

    reader = GGUFReader(args.gguf)
    fields = reader.fields
    tensors = {t.name: t for t in reader.tensors}

    def meta(key, default=None):
        f = fields.get(key)
        if f is None:
            if default is None:
                raise SystemExit(f"GGUF metadata {key} is missing")
            return default
        return f.contents()

    if meta("general.architecture") != ARCH:
        raise SystemExit(f"not a {ARCH} GGUF: {meta('general.architecture')}")

    def a(key, default=None):
        return meta(f"{ARCH}.{key}", default)

    # Every config value and its source (recorded in the dumps' settings).
    n_layer = int(a("block_count"))
    n_head = int(a("attention.head_count"))
    rope_dim = int(a("rope.dimension_count"))
    key_mla = int(a("attention.key_length_mla"))
    n_dense = int(a("leading_dense_block_count"))
    if int(a("expert_group_count")) != 1 or int(a("expert_group_used_count")) != 1:
        raise SystemExit("grouped routing is not this model's")
    if int(a("expert_gating_func")) != 2:
        raise SystemExit("expert_gating_func is not 2 (sigmoid)")
    for key in ("rope.scaling.type", "rope.scaling.factor", "rope.scaling.yarn_log_multiplier"):
        if f"{ARCH}.{key}" in fields:
            raise SystemExit(f"{key} is set: this forward models default RoPE only")
    cfg = {
        "vocab_size": (int(a("vocab_size")), f"{ARCH}.vocab_size"),
        "hidden_size": (int(a("embedding_length")), f"{ARCH}.embedding_length"),
        "intermediate_size": (int(a("feed_forward_length")), f"{ARCH}.feed_forward_length"),
        "moe_intermediate_size": (int(a("expert_feed_forward_length")),
                                  f"{ARCH}.expert_feed_forward_length"),
        "num_hidden_layers": (n_layer, f"{ARCH}.block_count"),
        "num_attention_heads": (n_head, f"{ARCH}.attention.head_count"),
        # The converter writes head_count_kv = 1 (MLA as MQA); kv_b_proj expands per head.
        "num_key_value_heads": (n_head, f"{ARCH}.attention.head_count (kv_b_proj expands every head)"),
        "n_shared_experts": (int(a("expert_shared_count")), f"{ARCH}.expert_shared_count"),
        "n_routed_experts": (int(a("expert_count")), f"{ARCH}.expert_count"),
        "routed_scaling_factor": (float(a("expert_weights_scale")), f"{ARCH}.expert_weights_scale"),
        "kv_lora_rank": (int(a("attention.kv_lora_rank")), f"{ARCH}.attention.kv_lora_rank"),
        "q_lora_rank": (int(a("attention.q_lora_rank")), f"{ARCH}.attention.q_lora_rank"),
        "qk_rope_head_dim": (rope_dim, f"{ARCH}.rope.dimension_count"),
        "v_head_dim": (int(a("attention.value_length_mla")), f"{ARCH}.attention.value_length_mla"),
        "qk_nope_head_dim": (key_mla - rope_dim,
                             f"{ARCH}.attention.key_length_mla - rope.dimension_count"),
        "n_group": (1, f"{ARCH}.expert_group_count"),
        "topk_group": (1, f"{ARCH}.expert_group_used_count"),
        "num_experts_per_tok": (int(a("expert_used_count")), f"{ARCH}.expert_used_count"),
        "norm_topk_prob": (bool(a("expert_weights_norm", False)), f"{ARCH}.expert_weights_norm"),
        "hidden_act": ("silu", "llama.cpp models/deepseek2.cpp (LLM_FFN_SILU)"),
        "max_position_embeddings": (int(a("context_length")), f"{ARCH}.context_length"),
        "rms_norm_eps": (float(a("attention.layer_norm_rms_epsilon")),
                         f"{ARCH}.attention.layer_norm_rms_epsilon"),
        "tie_word_embeddings": (False, "output.weight present"),
        "rope_parameters": ({"rope_type": "default", "rope_theta": float(a("rope.freq_base"))},
                            f"{ARCH}.rope.freq_base, no rope.scaling keys"),
        "rope_interleave": (True, "llama.cpp llama_model_rope_type: DEEPSEEK2 is "
                            "LLAMA_ROPE_TYPE_NORM; the converter does not permute"),
        "mlp_layer_types": (["dense"] * n_dense + ["sparse"] * (n_layer - n_dense),
                            f"{ARCH}.leading_dense_block_count"),
        "attention_bias": (False, "no attention bias tensors"),
    }
    if "output.weight" not in tensors:
        raise SystemExit("no output.weight: tied embeddings are not modelled")
    config = Glm4MoeLiteConfig(**{k: v for k, (v, _) in cfg.items()})
    config._attn_implementation = "llmp_chunked"
    config._experts_implementation = "eager"
    print(json.dumps({k: v for k, (v, _) in cfg.items()}), flush=True)
    H, nope, vdim = n_head, config.qk_nope_head_dim, config.v_head_dim
    kv_lora, hidden = config.kv_lora_rank, config.hidden_size

    def gg(name, shape):
        """The GGUF tensor as float32 with torch's [out, in] (numpy, reversed ne) shape."""
        if name not in tensors:
            raise SystemExit(f"GGUF tensor {name} is missing")
        t = tensors[name]
        if t.tensor_type == GGMLQuantizationType.F32:
            values = np.asarray(t.data, dtype=np.float32)
        elif t.tensor_type == GGMLQuantizationType.Q8_0:
            values = np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)
        else:
            raise SystemExit(f"{name}: {t.tensor_type.name} is neither Q8_0 nor F32")
        ne = [int(x) for x in t.shape]
        torch_shape = list(reversed(ne))
        if torch_shape != list(shape):
            raise SystemExit(f"{name}: shape {torch_shape}, expected {list(shape)}")
        return torch.from_numpy(values.reshape(torch_shape).copy())

    def layer_weights(i):
        b = f"blk.{i}."
        w = {
            "input_layernorm.weight": gg(b + "attn_norm.weight", [hidden]),
            "post_attention_layernorm.weight": gg(b + "ffn_norm.weight", [hidden]),
            "self_attn.q_a_proj.weight": gg(b + "attn_q_a.weight", [config.q_lora_rank, hidden]),
            "self_attn.q_a_layernorm.weight": gg(b + "attn_q_a_norm.weight", [config.q_lora_rank]),
            "self_attn.q_b_proj.weight": gg(b + "attn_q_b.weight",
                                            [H * (nope + rope_dim), config.q_lora_rank]),
            "self_attn.kv_a_proj_with_mqa.weight": gg(b + "attn_kv_a_mqa.weight",
                                                      [kv_lora + rope_dim, hidden]),
            "self_attn.kv_a_layernorm.weight": gg(b + "attn_kv_a_norm.weight", [kv_lora]),
            "self_attn.o_proj.weight": gg(b + "attn_output.weight", [hidden, H * vdim]),
        }
        k_b = gg(b + "attn_k_b.weight", [H, kv_lora, nope])  # stored transposed per head
        v_b = gg(b + "attn_v_b.weight", [H, vdim, kv_lora])
        w["self_attn.kv_b_proj.weight"] = torch.cat(
            (k_b.transpose(1, 2), v_b), dim=1).reshape(H * (nope + vdim), kv_lora).contiguous()
        if config.mlp_layer_types[i] == "dense":
            inter = config.intermediate_size
            w["mlp.gate_proj.weight"] = gg(b + "ffn_gate.weight", [inter, hidden])
            w["mlp.up_proj.weight"] = gg(b + "ffn_up.weight", [inter, hidden])
            w["mlp.down_proj.weight"] = gg(b + "ffn_down.weight", [hidden, inter])
        else:
            E, inter = config.n_routed_experts, config.moe_intermediate_size
            sh = inter * config.n_shared_experts
            w["mlp.gate.weight"] = gg(b + "ffn_gate_inp.weight", [E, hidden])
            w["mlp.gate.e_score_correction_bias"] = gg(b + "exp_probs_b.bias", [E])
            gate = gg(b + "ffn_gate_exps.weight", [E, inter, hidden])
            up = gg(b + "ffn_up_exps.weight", [E, inter, hidden])
            w["mlp.experts.gate_up_proj"] = torch.cat((gate, up), dim=1)
            del gate, up
            w["mlp.experts.down_proj"] = gg(b + "ffn_down_exps.weight", [E, hidden, inter])
            w["mlp.shared_experts.gate_proj.weight"] = gg(b + "ffn_gate_shexp.weight", [sh, hidden])
            w["mlp.shared_experts.up_proj.weight"] = gg(b + "ffn_up_shexp.weight", [sh, hidden])
            w["mlp.shared_experts.down_proj.weight"] = gg(b + "ffn_down_shexp.weight", [hidden, sh])
        return w

    current = {"arm": "f32"}

    def chunked(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        # Causal attention over query chunks; rows are independent, keys past the chunk's
        # last row are masked for every row of it, so they are not read.
        if key.dtype != torch.float32 or value.dtype != torch.float32:
            raise SystemExit("K and V are not float32")
        wide = current["arm"] == "f64attn"
        n = query.shape[2]
        outs = []
        for q0 in range(0, n, args.q_chunk):
            q1 = min(n, q0 + args.q_chunk)
            q, k, v = query[:, :, q0:q1], key[:, :, :q1], value[:, :, :q1]
            if wide:
                q, k, v = q.double(), k.double(), v.double()
            s = torch.matmul(q, k.transpose(2, 3)) * scaling
            rows = torch.arange(q0, q1, device=s.device)[:, None]
            cols = torch.arange(q1, device=s.device)[None, :]
            s = s.masked_fill(cols > rows, float("-inf"))
            p = torch.softmax(s, dim=-1)
            del s
            outs.append(torch.matmul(p, v).to(torch.float32))
            del p
        return torch.cat(outs, dim=2).transpose(1, 2).contiguous(), None

    if hasattr(ALL_ATTENTION_FUNCTIONS, "register"):
        ALL_ATTENTION_FUNCTIONS.register("llmp_chunked", chunked)
    else:
        ALL_ATTENTION_FUNCTIONS["llmp_chunked"] = chunked

    runs = []
    embed = gg("token_embd.weight", [config.vocab_size, hidden])
    for item in args.prompts:
        name, path = item.split("=", 1)
        prompts, sha = logits.load_prompts(path)
        if len(prompts["documents"]) != 1:
            raise SystemExit("one document a prompts file")
        ids = prompts["documents"][0]["ids"]
        if max(ids) >= config.vocab_size:
            raise SystemExit(f"{name}: an ID outside the vocabulary")
        x = embed[torch.tensor(ids)].to(dev, torch.float32)[None]
        runs.append({"name": name, "ids": ids, "sha": sha,
                     "positions": torch.arange(len(ids), device=dev)[None, :],
                     "x": {arm: x.clone() for arm in arms}})
    del embed
    rotary = m.Glm4MoeLiteRotaryEmbedding(config).to(dev)
    layers = args.layers or n_layer
    started = time.time()
    with torch.no_grad():
        for layer in range(layers):
            weights = layer_weights(layer)
            with torch.device(dev):
                module = m.Glm4MoeLiteDecoderLayer(config, layer).to(torch.float32).eval()
            missing, unexpected = module.load_state_dict(weights, strict=True)
            if missing or unexpected:
                raise SystemExit(f"layer {layer}: missing {missing}, unexpected {unexpected}")
            del weights
            loaded = time.time()
            for r in runs:
                cos_sin = rotary(r["x"][arms[0]], r["positions"])
                for arm in arms:
                    current["arm"] = arm
                    r["x"][arm] = module(r["x"][arm], attention_mask=None,
                                         position_ids=r["positions"], position_embeddings=cos_sin)
            print(json.dumps({"layer": layer, "load_s": round(loaded - started, 1),
                              "seconds": round(time.time() - started, 1),
                              "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}),
                  flush=True)
            del module
            torch.cuda.empty_cache()
        if layers < n_layer:
            print(f"probe: {layers} of {n_layer} layers, no dumps", flush=True)
            return 0
        norm = m.Glm4MoeLiteRMSNorm(hidden, eps=config.rms_norm_eps).to(dev)
        norm.weight.copy_(gg("output_norm.weight", [hidden]).to(dev))
        head = gg("output.weight", [config.vocab_size, hidden]).to(dev)
        for r in runs:
            ids, n = r["ids"], len(r["ids"])
            targets = torch.tensor(ids[1:], device=dev)
            for arm in arms:
                writer = logits.DumpWriter(
                    f"{args.out_prefix}-{arm}-{r['name']}.jsonl",
                    engine=f"transformers-glm4-moe-lite-forward-{arm}",
                    engine_pin=f"transformers=={transformers.__version__}, torch=={torch.__version__}",
                    checkpoint=args.checkpoint, image=args.image, top_k=args.top_k,
                    prompts_sha256=r["sha"],
                    settings={"arm": arm,
                              "modules": "Glm4MoeLiteDecoderLayer, Glm4MoeLiteRotaryEmbedding, "
                                         "Glm4MoeLiteRMSNorm",
                              "weights": "GGUF Q8_0/F32 dequantized by gguf-py to float32",
                              "config_sources": {k: s for k, (_, s) in cfg.items()},
                              "attention": ("float64 scores, softmax and P x V" if arm == "f64attn"
                                            else "float32 scores, softmax and P x V")
                                           + " over causal query chunks; K and V float32",
                              "q_chunk": args.q_chunk, "log_softmax": "float64",
                              "float32_matmul_precision": torch.get_float32_matmul_precision(),
                              "tf32": torch.backends.cuda.matmul.allow_tf32},
                    drivers=[__file__])
                try:
                    z = norm(r["x"][arm][0])[:-1]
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
                print(arm, r["name"], "written", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
