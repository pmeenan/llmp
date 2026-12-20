#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Exact FP32-dequantized ModelOpt MIXED_PRECISION forward for Nemotron-3.5-Decision-8B-NVFP4.

Following ``tools/reference/llama4_nvfp4_forward.py``: loads the archived NVFP4
checkpoint's weights directly from ``model.safetensors``, dequantizes every
quantized projection to exact float32 with TF32 off:

  - FP8 (``weight`` F8_E4M3 [N, K], ``weight_scale`` F32 scalar):
      ``W = float(weight) * weight_scale``
  - NVFP4 (``weight`` U8 [N, K / 2], ``weight_scale`` F8_E4M3 [N, K / 16],
           ``weight_scale_2`` F32 scalar; low nibble = 2j, high nibble = 2j+1):
      ``W = e2m1(code) * float(weight_scale) * weight_scale_2``
  - Unquantized (``embed_tokens``, ``lm_head``, ``norm``, layer norms):
      BF16 upcast exactly to float32.

``input_scale`` tensors are ignored (activations stay float32;
``kv_cache_quant_algo`` is ``None``). Before any forward pass, a self-check
verifies FP8 and NVFP4 dequantization (finiteness, shapes, magnitudes, and
NVFP4's per-16-block max |6| fraction on the K axis).

Instantiates transformers' ``Ministral3DecoderLayer``,
``Ministral3RotaryEmbedding``, and ``Ministral3RMSNorm`` (with
``config.is_causal = False`` and ``layer.self_attn.is_causal = False``),
streams one layer at a time across ALL prepared decision sequences in exact
float32 using chunked eager attention (bounded memory even at >19K tokens,
exact block mask computed per query chunk from ``state_length`` / ``marks``).

Also compares NVFP4 FP32-dequantized outputs against the BF16 SDPA golden JSON
when ``--bf16-golden`` is provided, and writes compact golden JSON +
``provenance-nvfp4.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import golden  # noqa: E402
import nemotron_decision_golden as ndg  # noqa: E402

OUTPUT = "nemotron_decision_nvfp4_golden.json"
PROVENANCE_OUTPUT = "provenance-nvfp4.json"
DEFAULT_REPO = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4@ef1a265d1bb1cf78685ef48cf249a9e3e0b28535"
CHECKPOINT_FILES = [
    "chat_template.jinja",
    "config.json",
    "decision.json",
    "decision_template.jinja",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _load_decision_utils(bf16_dir: Path):
    spec = importlib.util.spec_from_file_location(
        "nemotron_decision_utils_nvfp4", bf16_dir / "decision_utils.py"
    )
    du = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(du)
    return du


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="staged NVFP4 checkpoint directory")
    parser.add_argument("--bf16-dir", required=True, help="staged BF16 dir (for decision_utils.py)")
    parser.add_argument("--bf16-golden", default="", help="optional BF16 golden JSON for comparison")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="REPO@FULL_40_HEX")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--command", required=True)
    parser.add_argument("--q-chunk", type=int, default=512, help="query rows per chunked eager step")
    args = parser.parse_args()

    import torch
    import transformers
    from safetensors import safe_open
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.ministral3 import modeling_ministral3 as m3

    # Strict FP32 arithmetic: TF32 completely off.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0") != "0":
        raise SystemExit("TF32 is forced on (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE): not an FP32 forward")

    dev = "cuda"
    model_dir = Path(args.model).resolve()
    bf16_dir = Path(args.bf16_dir).resolve()
    raw_cfg = json.loads((model_dir / "config.json").read_text())
    qcfg = raw_cfg["quantization_config"]
    if qcfg.get("quant_method") != "modelopt" or qcfg.get("quant_algo") != "MIXED_PRECISION":
        raise SystemExit(f"unexpected quantization_config: {qcfg.get('quant_method')}/{qcfg.get('quant_algo')}")
    quant_layers = qcfg["quantized_layers"]
    for group in qcfg["config_groups"].values():
        w = group["weights"]
        if w["num_bits"] == 4:
            assert (w["type"], w["group_size"]) == ("float", 16), w
        elif w["num_bits"] == 8:
            assert w["type"] == "float", w
        else:
            raise SystemExit(f"unexpected bit width in config_groups: {w}")
    assert qcfg.get("kv_cache_quant_algo") is None, qcfg.get("kv_cache_quant_algo")
    for name, meta in quant_layers.items():
        if meta["quant_algo"] not in ("FP8", "NVFP4"):
            raise SystemExit(f"unsupported per-layer quant_algo {meta} for {name}")

    config = transformers.AutoConfig.from_pretrained(model_dir, local_files_only=True)
    config.torch_dtype = torch.float32
    config.is_causal = False
    config.use_cache = False

    du = _load_decision_utils(bf16_dir)
    dc = du.DecisionConfig.from_pretrained(model_dir, local_files_only=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False
    )

    handle = safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu")
    lut = torch.tensor(E2M1, dtype=torch.float32, device=dev)

    def get_tensor(name: str):
        return handle.get_tensor(name)

    def codes_of(packed):
        assert packed.dtype == torch.uint8, packed.dtype
        lo, hi = packed & 15, packed >> 4
        return torch.stack((lo, hi), dim=2).flatten(1, 2).long()

    def dequant_linear(prefix: str):
        algo = quant_layers[prefix]["quant_algo"]
        if algo == "FP8":
            w_f8 = get_tensor(prefix + ".weight")
            scale = get_tensor(prefix + ".weight_scale")
            assert w_f8.dtype == torch.float8_e4m3fn, (prefix, w_f8.dtype)
            assert scale.dtype == torch.float32 and scale.numel() == 1, (prefix, scale.dtype, scale.shape)
            return w_f8.to(dev).float() * scale.to(dev).float()
        if algo == "NVFP4":
            packed = get_tensor(prefix + ".weight").to(dev)
            scale = get_tensor(prefix + ".weight_scale")
            s2 = get_tensor(prefix + ".weight_scale_2")
            assert scale.dtype == torch.float8_e4m3fn, (prefix, scale.dtype)
            assert s2.dtype == torch.float32 and s2.numel() == 1, (prefix, s2.dtype, s2.shape)
            n, k = packed.shape[0], packed.shape[1] * 2
            assert tuple(scale.shape) == (n, k // 16), (prefix, packed.shape, scale.shape)
            codes = codes_of(packed)
            s = scale.to(dev).float().repeat_interleave(16, dim=1)
            return (lut[codes] * s) * s2.to(dev).float()
        raise SystemExit(f"unknown quant_algo {algo} for {prefix}")

    def block_max_fraction(codes, axis: int, threshold: float = 6.0) -> float:
        mags = lut[codes].abs()
        if axis == 1:
            mags = mags.reshape(mags.shape[0], -1, 16).amax(-1)
        else:
            mags = mags.reshape(-1, 16, mags.shape[1]).amax(1)
        return float((mags >= threshold).float().mean())

    # Self-check FP8 and NVFP4 dequantization before any forward (including cosine sim vs BF16).
    bf16_idx = json.loads((bf16_dir / "model.safetensors.index.json").read_text())["weight_map"]
    bf16_handles = {}

    def get_bf16_weight(name: str):
        shard = bf16_idx[name]
        if shard not in bf16_handles:
            bf16_handles[shard] = safe_open(str(bf16_dir / shard), framework="pt", device="cpu")
        return bf16_handles[shard].get_tensor(name).to(dev).float()

    fp8_samples = [k for k, v in sorted(quant_layers.items()) if v["quant_algo"] == "FP8"][:2]
    nvfp4_samples = [k for k, v in sorted(quant_layers.items()) if v["quant_algo"] == "NVFP4"][:3]
    checks = []
    with torch.no_grad():
        for name in fp8_samples + nvfp4_samples:
            algo = quant_layers[name]["quant_algo"]
            w = dequant_linear(name)
            w_bf = get_bf16_weight(name + ".weight")
            cos_bf = float((w.flatten() @ w_bf.flatten()) / (w.norm() * w_bf.norm()))
            rel_bf = float((w - w_bf).norm() / w_bf.norm())
            del w_bf
            entry = {
                "tensor": name,
                "algo": algo,
                "shape": list(w.shape),
                "finite": bool(torch.isfinite(w).all()),
                "max_abs": round(float(w.abs().max()), 6),
                "rms": round(float(w.pow(2).mean().sqrt()), 6),
                "cos_vs_bf16": round(cos_bf, 6),
                "rel_err_vs_bf16": round(rel_bf, 6),
            }
            min_cos = 0.99 if algo == "FP8" else 0.95
            if cos_bf < min_cos:
                raise SystemExit(f"BF16 cosine self-check failed: {entry}")
            if algo == "NVFP4":
                codes = codes_of(get_tensor(name + ".weight").to(dev))
                ge4_k = block_max_fraction(codes, 1, threshold=4.0)
                ge4_n = block_max_fraction(codes, 0, threshold=4.0)
                max6_k = block_max_fraction(codes, 1, threshold=6.0)
                entry["blocks_max_ge4_on_k"] = round(ge4_k, 4)
                entry["blocks_max_ge4_on_n"] = round(ge4_n, 4)
                entry["blocks_max6_on_k"] = round(max6_k, 4)
                if ge4_k < 0.99 or ge4_n >= ge4_k:
                    raise SystemExit(f"NVFP4 axis self-check failed: {entry}")
            if not entry["finite"] or not (0 < entry["max_abs"] < 1e3):
                raise SystemExit(f"dequantization self-check failed: {entry}")
            checks.append(entry)
            print("self-check", json.dumps(entry), flush=True)
            del w
        bf16_handles.clear()
        torch.cuda.empty_cache()

    # Exact chunked eager attention: supports either full bidirectional (spec=None)
    # or packed decision block masks computed per query chunk (O(q_chunk * S) memory).
    active_layout = {"spec": None}

    def _chunk_mask(q0: int, q1: int, size: int, spec: dict, dtype):
        seg = spec["seg_ids"]
        state_reads = spec["state_reads_questions"]
        qs = seg[q0:q1, None]
        ks = seg[None, :]
        allowed = (ks == 0) | (qs == ks)
        if state_reads:
            allowed = allowed | (qs == 0)
        low = torch.finfo(dtype).min
        return torch.where(allowed, 0.0, low)[None, None]

    def chunked_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        assert module.is_causal is False, "expected non-causal bidirectional attention"
        spec = active_layout["spec"]
        size = query.shape[2]
        outs = []
        for q0 in range(0, size, args.q_chunk):
            q1 = min(size, q0 + args.q_chunk)
            if spec is not None:
                cmask = _chunk_mask(q0, q1, size, spec, query.dtype)
            elif attention_mask is not None:
                cmask = attention_mask[:, :, q0:q1, :]
            else:
                cmask = None
            out, _ = m3.eager_attention_forward(
                module, query[:, :, q0:q1], key, value, cmask, scaling=scaling, dropout=0.0
            )
            outs.append(out)
        return torch.cat(outs, dim=1), None

    if hasattr(ALL_ATTENTION_FUNCTIONS, "register"):
        ALL_ATTENTION_FUNCTIONS.register("llmp_nemotron_chunked_eager", chunked_eager)
    else:
        ALL_ATTENTION_FUNCTIONS["llmp_nemotron_chunked_eager"] = chunked_eager
    config._attn_implementation = "llmp_nemotron_chunked_eager"

    # Build exact same sequences as BF16 golden via decision_utils.prepare_decisions.
    requests = ndg.build_requests()
    embed = get_tensor("model.embed_tokens.weight")
    runs = []
    for item in requests:
        req = {k: item[k] for k in ("state", "questions")}
        for layout in ndg.layouts_for_case(item["id"]):
            batches = du.prepare_decisions(
                req, tokenizer, dc, config.max_position_embeddings, decision_attention_layout=layout
            )
            for b_idx, b in enumerate(batches):
                ids_t = b.model_inputs["input_ids"]
                pos_t = b.model_inputs["position_ids"].to(dev)
                marks = list(b.model_inputs["marks"])
                size = ids_t.shape[1]
                dl = b.model_inputs.get("decision_layout")
                spec = None
                if dl is not None and not (len(marks) == 1 and dl["decision_attention_layout"] == "state_sees_all_questions"):
                    s_len = dl["state_length"]
                    boundaries = torch.tensor([s_len, *marks[:-1]], device=dev)
                    seg_ids = torch.bucketize(torch.arange(size, device=dev), boundaries, right=True)
                    spec = {
                        "state_length": s_len,
                        "marks": marks,
                        "seg_ids": seg_ids,
                        "state_reads_questions": dl["decision_attention_layout"] == "state_sees_all_questions",
                    }
                    # Cross-check chunked mask matches decision_utils.packed_attention_layout on short/med cases.
                    if size <= 1024:
                        _, dense = du.packed_attention_layout(
                            s_len, marks, device=dev,
                            state_reads_questions=spec["state_reads_questions"],
                            dtype=torch.float32,
                        )
                        rebuilt = _chunk_mask(0, size, size, spec, torch.float32)
                        assert torch.equal(rebuilt, dense), f"mask mismatch on {item['id']}/{layout}"
                x = embed[ids_t[0]].to(dev, torch.float32)[None]
                runs.append(
                    {
                        "case_id": item["id"],
                        "layout": layout,
                        "batch_idx": b_idx,
                        "size": size,
                        "marks": marks,
                        "candidate_ids": [list(c) for c in b.model_inputs["candidate_ids"]],
                        "questions": b.questions,
                        "positions": pos_t,
                        "spec": spec,
                        "x": x,
                        "input_sha": ndg.sha256_ints(ids_t[0].tolist()),
                    }
                )
    del embed
    print(f"Prepared {len(runs)} sequences (total {sum(r['size'] for r in runs)} tokens)", flush=True)

    # Precompute RoPE embeddings per sequence in FP32.
    rotary = m3.Ministral3RotaryEmbedding(config).to(dev)
    for r in runs:
        r["freqs"] = rotary(r["x"], r["positions"])

    started = time.perf_counter()
    dense_projs = (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    )
    with torch.no_grad():
        for layer_idx in range(config.num_hidden_layers):
            prefix = f"model.layers.{layer_idx}."
            with torch.device("meta"):
                layer = m3.Ministral3DecoderLayer(config, layer_idx)
            layer.self_attn.is_causal = False
            weights = {}
            algos_here = set()
            for p in dense_projs:
                full = prefix + p
                weights[f"{p}.weight"] = dequant_linear(full)
                algos_here.add(quant_layers[full]["quant_algo"])
            for p in ("input_layernorm.weight", "post_attention_layernorm.weight"):
                weights[p] = get_tensor(prefix + p).to(dev, torch.float32)
            missing, unexpected = layer.load_state_dict(weights, strict=True, assign=True)
            if missing or unexpected:
                raise SystemExit(f"layer {layer_idx}: missing={missing}, unexpected={unexpected}")
            for k, v in layer.state_dict().items():
                if v.device.type != "cuda" or v.dtype != torch.float32:
                    raise SystemExit(f"layer {layer_idx}: {k} is {v.dtype} on {v.device}")
            layer.eval()
            del weights

            for r in runs:
                active_layout["spec"] = r["spec"]
                r["x"] = layer(
                    r["x"],
                    attention_mask=None,
                    position_ids=r["positions"],
                    position_embeddings=r["freqs"],
                    use_cache=False,
                )
            active_layout["spec"] = None
            if layer_idx in (0, 4, 16, 33) or layer_idx % 8 == 0:
                print(
                    json.dumps(
                        {
                            "layer": layer_idx,
                            "algos": sorted(algos_here),
                            "elapsed_s": round(time.perf_counter() - started, 1),
                            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                        }
                    ),
                    flush=True,
                )
            del layer
            torch.cuda.empty_cache()

        norm = m3.Ministral3RMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(dev)
        norm.weight.copy_(get_tensor("model.norm.weight").to(dev, torch.float32))
        head = get_tensor("lm_head.weight").to(dev, torch.float32)

        results = {}
        for r in runs:
            cid, layout = r["case_id"], r["layout"]
            results.setdefault(cid, {}).setdefault(layout, {})
            idx = torch.tensor(r["marks"], device=dev) - 1
            selected = norm(r["x"][0, idx])
            logits_all = selected @ head.T
            scores = [logits_all[i, codes] for i, codes in enumerate(r["candidate_ids"])]
            decoded = du.decode_decision(scores, r["questions"])
            for score, q in zip(scores, r["questions"]):
                raw_logits = score.double().cpu().tolist()
                results[cid][layout][q["name"]] = {
                    "logits": raw_logits,
                    "probabilities": ndg.softmax_f64(raw_logits),
                    "answer": decoded[q["name"]],
                }
        del head, norm
        torch.cuda.empty_cache()

    total_s = time.perf_counter() - started
    vs_bf16 = None
    if args.bf16_golden:
        bf16 = json.loads(Path(args.bf16_golden).read_text())
        bf16_cases = {c["id"]: c for c in bf16["cases"]}
        max_pd = 0.0
        max_ld = 0.0
        max_sd = 0.0
        flips = 0
        total_q = 0
        worst_p_loc = None
        worst_l_loc = None
        by_case = {}
        for cid, layouts in results.items():
            for layout, qs in layouts.items():
                bqs = bf16_cases[cid]["layouts"][layout]["questions_bf16_sdpa"]
                cp, cl, cf = 0.0, 0.0, 0
                for qn, nv in qs.items():
                    bv = bqs[qn]
                    total_q += 1
                    pd = max(abs(a - b) for a, b in zip(nv["probabilities"], bv["probabilities"]))
                    ld = max(abs(a - b) for a, b in zip(nv["logits"], bv["logits"]))
                    cp = max(cp, pd)
                    cl = max(cl, ld)
                    if pd > max_pd:
                        max_pd = pd
                        worst_p_loc = f"{cid}/{layout}/{qn}"
                    if ld > max_ld:
                        max_ld = ld
                        worst_l_loc = f"{cid}/{layout}/{qn}"
                    if nv["answer"]["type"] == "score":
                        max_sd = max(max_sd, abs(nv["answer"]["score"] - bv["answer"]["score"]))
                    if nv["answer"]["type"] == "choice" and nv["answer"]["choice"] != bv["answer"]["choice"]:
                        flips += 1
                        cf += 1
                by_case[f"{cid}/{layout}"] = {
                    "max_prob_delta": round(cp, 6),
                    "max_logit_delta": round(cl, 6),
                    "choice_flips": cf,
                }
        vs_bf16 = {
            "compared_questions": total_q,
            "max_prob_delta": round(max_pd, 6),
            "max_logit_delta": round(max_ld, 6),
            "max_score_delta": round(max_sd, 6),
            "choice_flips": flips,
            "worst_prob_location": worst_p_loc,
            "worst_logit_location": worst_l_loc,
            "by_case_layout": by_case,
        }

    # Build compact output JSON matching BF16 golden schema.
    cases_out = []
    for item in requests:
        cid = item["id"]
        layouts_out = {}
        for layout in ndg.layouts_for_case(cid):
            matching = [r for r in runs if r["case_id"] == cid and r["layout"] == layout]
            layouts_out[layout] = {
                "seq_lengths": [r["size"] for r in matching],
                "marks": [r["marks"] for r in matching],
                "input_ids_sha256": [r["input_sha"] for r in matching],
                "questions_nvfp4_fp32": results[cid][layout],
            }
        cases_out.append({"id": cid, "category": item["category"], "layouts": layouts_out})

    algo_counts = {}
    for meta in quant_layers.values():
        a = meta["quant_algo"]
        algo_counts[a] = algo_counts.get(a, 0) + 1

    output = {
        "format": "llmp-nemotron-decision-nvfp4-golden/1",
        "generator": "tools/reference/nemotron_decision_nvfp4_forward.py",
        "repo": args.repo,
        "quantization": {
            "quant_method": qcfg["quant_method"],
            "quant_algo": qcfg["quant_algo"],
            "producer": qcfg.get("producer"),
            "kv_cache_quant_algo": qcfg.get("kv_cache_quant_algo"),
            "ignore": qcfg.get("ignore"),
            "layer_counts": algo_counts,
        },
        "arithmetic": {
            "weights": "ModelOpt MIXED_PRECISION dequantized to float32 (FP8: w*scale; NVFP4 g16: e2m1*e4m3_scale*scale_2); input_scale ignored",
            "activations": "float32",
            "attention": "Ministral3 eager_attention_forward over query chunks (exact block mask)",
            "q_chunk": args.q_chunk,
            "tf32": torch.backends.cuda.matmul.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        },
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "self_check": checks,
        "elapsed_seconds": round(total_s, 2),
        "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "vs_bf16_sdpa": vs_bf16,
        "cases": cases_out,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ndg.dump_compact_json(out_dir / OUTPUT, output)
    print("NVFP4_SUMMARY", json.dumps({"elapsed_s": output["elapsed_seconds"], "peak_gib": output["peak_gpu_gib"], "vs_bf16_sdpa": vs_bf16}, indent=1), flush=True)

    # Write provenance-nvfp4.json so it sits beside BF16 provenance.json without clobbering.
    repo_name, commit = golden.split_revision(args.repo)
    manifest = json.loads((model_dir / golden.MANIFEST).read_text())
    assert manifest["repo"] == repo_name and manifest["commit"] == commit
    by_path = {f["path"]: f for f in manifest["files"]}
    verify = {"config.json", "decision.json", "decision_template.jinja", "special_tokens_map.json"}
    files = []
    for p in sorted(CHECKPOINT_FILES):
        entry = by_path[p]
        assert entry["present"] is True and entry["sha256"]
        assert (model_dir / p).stat().st_size == entry["size"]
        if p in verify:
            assert golden.sha256_file(model_dir / p) == entry["sha256"], f"hash mismatch for {p}"
        files.append({"path": p, "size": entry["size"], "sha256": entry["sha256"]})
    req_digest = hashlib.sha256(
        json.dumps(requests, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    bf16_extra = {"bf16_utils_source": str(bf16_dir / "decision_utils.py")}
    bf16_manifest_path = bf16_dir / golden.MANIFEST
    if bf16_manifest_path.is_file():
        bf16_manifest = json.loads(bf16_manifest_path.read_text())
        bf16_extra["bf16_checkpoint_repo"] = bf16_manifest["repo"]
        bf16_extra["bf16_checkpoint_revision"] = bf16_manifest["commit"]
    else:
        bf16_extra["bf16_checkpoint_dir"] = bf16_dir.name
    golden.write_provenance(
        out_dir,
        generator="tools/reference/nemotron_decision_nvfp4_forward.py",
        command=args.command,
        image=args.image,
        source_pin=f"transformers.models.ministral3 (transformers=={transformers.__version__}, torch=={torch.__version__})",
        checkpoints=[{"repo": repo_name, "revision": commit, "files": files}],
        outputs=[OUTPUT],
        inputs={
            "request_ids": [r["id"] for r in requests],
            "requests_sha256": req_digest,
            "q_chunk": args.q_chunk,
        },
        extra=bf16_extra,
        filename=PROVENANCE_OUTPUT,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
