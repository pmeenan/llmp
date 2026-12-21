#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""D-142 reference & HTTP speed benchmark harness for Nemotron-3.5-Decision-8B and Clef.

Two modes using identical deterministic benchmark cells:

1. PyTorch/Transformers reference mode (run inside `llmp-hf-reference:20261207`):
     nemotron_decision_bench.py --model-path /ckpt/NVIDIA-Nemotron-3.5-Decision-8B-BF16@23d5cfcf \\
       --backend sdpa|flash_attention_2|flex_attention|flex_attention_compiled \\
       --out /out/result.json

   Compares attention backends for `NemotronForDecision` (including NVIDIA's
   custom varlen `flash_attention_2` adapter and `torch.compile` +
   `flex_attention` with `packed_flex_mask` for `state_sees_no_questions`).
   Never falls back silently if a requested backend fails.

2. HTTP `/v1/systemone` client mode (stdlib only, no torch required):
     nemotron_decision_bench.py --llmp-url http://127.0.0.1:8080 --model <alias> \\
       --out /out/llmp_result.json

Standard benchmark cells:
  - 1k_8q_no_q     : ~1K-token state + 8 mixed questions,  state_sees_no_questions
  - 8k_16q_no_q    : ~8K-token state + 16 mixed questions, state_sees_no_questions
  - 19k_4q_no_q    : ~19K-token state + 4 mixed questions, state_sees_no_questions
                     (exercises YaRN + llama_4_scaling_beta past 16,384)
  - 1k_8q_own_q    : ~1K-token state + 8 mixed questions,  state_sees_own_question
  - 4k_warm_8q_no_q: 1 cold + 4 repeated 8-question turns over the same ~4K state
                     (distinct question ids/wording each turn to measure state KV reuse
                     without triggering a whole-response cache)
  - c1_distinct, c2_distinct, c4_distinct:
                     C1/C2/C4 concurrent 1K+8q requests with distinct states
  - c1_shared, c2_shared, c4_shared:
                     C1/C2/C4 concurrent 1K+8q requests sharing the exact same state
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_CELLS = (
    "1k_8q_no_q",
    "8k_16q_no_q",
    "19k_4q_no_q",
    "1k_8q_own_q",
    "4k_warm_8q_no_q",
    "c1_distinct",
    "c2_distinct",
    "c4_distinct",
    "c1_shared",
    "c2_shared",
    "c4_shared",
)

# Deterministic incident-log paragraphs (~95-115 tokens each on typical BPE tokenizers).
# Realistic, non-degenerate text so tokenizers, attention, and KV reuse behave naturally.
_STATE_TEMPLATES = (
    (
        "Service {svc} in region {reg} reported elevated p99 latency ({lat} ms vs {base} ms SLO) "
        "starting at 2026-12-{day:02d}T{hr:02d}:{mn:02d}Z after deployment {rev}. "
        "Error budget burn rate reached {burn:.1f}x over a 15-minute window; HTTP 503 responses "
        "originated primarily from shard-{shard} following connection pool exhaustion on {db}. "
        "On-call note: canary instances remained healthy until traffic weight crossed {pct}%."
    ),
    (
        "Audit entry #{idx}: worker node {svc}-{shard} rotated TLS leaf certificate issued by "
        "internal CA tier-2. Queue depth peaked at {qlen} messages before autoscaling added "
        "{n} replicas. Upstream dependency {dep} logged {retry} retryable deadline errors during "
        "the failover transition. Memory RSS stabilized at {rss} MiB with zero OOM kills and "
        "checksum verification passed on snapshot snap-{rev}."
    ),
    (
        "Customer ticket TKT-{idx:05d} (severity {sev}): tenant {tenant} observed intermittent "
        "timeouts on batch export endpoint /v2/reports between {hr:02d}:00Z and {hr2:02d}:30Z. "
        "Support verified API quota was not exceeded ({used}/{quota} calls). Related trace "
        "tr-{rev}-{shard} shows lock contention inside table ledger_{shard} during concurrent "
        "vacuum. Workaround applied: retry backoff raised to {lat} ms and read replica promoted."
    ),
    (
        "Change review CHG-{idx:04d} for pipeline {svc}-ingest: schema migration adds nullable "
        "column region_code without backfilling historical partitions. Load test on staging "
        "sustained {qlen} events/s at {rss} MiB heap and {lat} ms median commit latency. "
        "Rollback plan drops the new index and restores consumer group offset {rev}. "
        "Security review approved token scoping for service account sa-{dep}."
    ),
)

_SVCS = ("billing-api", "edge-proxy", "search-rank", "ledger-sync", "auth-gw", "media-pipe")
_REGS = ("us-west-2", "us-east-1", "eu-central-1", "ap-northeast-1")
_DBS = ("pg-primary-a", "pg-primary-b", "cockroach-eu", "redis-session-3")
_DEPS = ("identity-svc", "kms-signer", "feature-store", "notify-bus")
_SEVS = ("P2", "P3", "P1", "P2")
_TENANTS = ("northwind", "globex", "initech", "acme-corp", "umbrella-lab")


def build_state_text(target_paragraphs: int, *, seed_offset: int = 0, tag: str = "main") -> str:
    """Build deterministic structured operational text with predictable token length."""
    lines = [f"Incident dossier [{tag}] CASE_ID=0000 (seed={seed_offset}, entries={target_paragraphs}):"]
    for i in range(target_paragraphs):
        k = i + seed_offset * 1009
        tpl = _STATE_TEMPLATES[k % len(_STATE_TEMPLATES)]
        hr = (k * 7) % 24
        lines.append(
            tpl.format(
                idx=10000 + k,
                svc=_SVCS[k % len(_SVCS)],
                reg=_REGS[(k // 3) % len(_REGS)],
                lat=120 + (k * 37) % 1400,
                base=80 + (k * 13) % 120,
                day=1 + (k % 28),
                hr=hr,
                hr2=(hr + 1) % 24,
                mn=(k * 11) % 60,
                rev=f"{(k * 2654435761) & 0xFFFFFF:06x}",
                burn=1.2 + ((k * 17) % 90) / 10.0,
                shard=k % 12,
                db=_DBS[(k // 2) % len(_DBS)],
                pct=10 + (k * 15) % 85,
                qlen=400 + (k * 193) % 9600,
                n=2 + (k % 8),
                dep=_DEPS[(k // 5) % len(_DEPS)],
                retry=5 + (k * 29) % 220,
                rss=1024 + (k * 131) % 6144,
                sev=_SEVS[k % len(_SEVS)],
                tenant=_TENANTS[(k // 4) % len(_TENANTS)],
                used=1500 + (k * 43) % 8000,
                quota=10000,
            )
        )
    return "\n".join(lines)


# Mixed question pool compatible with BOTH NemotronForDecision and /v1/systemone.
def build_questions(count: int, *, turn_tag: str = "t0") -> dict[str, dict[str, Any]]:
    """Build `count` mixed noul / choice / score questions with valid schemas."""
    catalog: list[tuple[str, dict[str, Any]]] = [
        (
            "has_p1_impact",
            {
                "type": "noul",
                "instructions": f"[{turn_tag}] Does the dossier contain at least one P1 severity incident?",
                "criteria": {
                    "false": "No P1 incident appears in the dossier.",
                    "true": "At least one P1 incident appears in the dossier.",
                },
            },
        ),
        (
            "primary_root_cause",
            {
                "type": "choice",
                "instructions": f"[{turn_tag}] Which failure mode best characterizes the latency spikes?",
                "criteria": {
                    "db_contention": "Database lock contention or connection pool exhaustion.",
                    "dns_failure": "DNS resolution timeouts across regions.",
                    "bad_cert": "Expired TLS certificates blocking handshakes.",
                    "quota_limit": "Tenant API rate-limit or quota exhaustion.",
                },
            },
        ),
        (
            "operational_risk",
            {
                "type": "score",
                "instructions": f"[{turn_tag}] Rate the overall operational risk described in the dossier.",
                "criteria": [
                    "Negligible risk; routine maintenance only.",
                    "Low risk; isolated minor warnings.",
                    "Moderate risk; degraded SLO with active mitigation.",
                    "High risk; broad customer-visible outage or data hazard.",
                ],
            },
        ),
        (
            "rollback_needed",
            {
                "type": "noul",
                "instructions": f"[{turn_tag}] Do the notes recommend an immediate deployment rollback?",
                "criteria": {
                    "false": "Workarounds or scaling suffice without rollback.",
                    "true": "Immediate rollback is required to restore service.",
                },
            },
        ),
        (
            "priority_team",
            {
                "type": "choice",
                "instructions": f"[{turn_tag}] Which engineering team should own the primary follow-up?",
                "criteria": {
                    "storage": "Database and storage reliability team.",
                    "edge": "API gateway and traffic routing team.",
                    "security": "Identity, PKI, and KMS security team.",
                    "billing": "Tenant metering and billing pipeline team.",
                },
            },
        ),
        (
            "stability_trend",
            {
                "type": "score",
                "instructions": f"[{turn_tag}] How stable does recovery appear across the reported entries?",
                "criteria": [
                    "Unstable and actively worsening.",
                    "Volatile with recurring timeouts.",
                    "Partially stabilized behind workarounds.",
                    "Fully recovered with healthy checks.",
                    "Healthy with preventive hardening complete.",
                ],
            },
        ),
        (
            "quota_exceeded",
            {
                "type": "noul",
                "instructions": f"[{turn_tag}] Did any customer ticket confirm that API quota was exceeded?",
                "criteria": {
                    "false": "Quotas were verified not to be exceeded.",
                    "true": "At least one ticket exceeded its API quota.",
                },
            },
        ),
        (
            "escalation_channel",
            {
                "type": "choice",
                "instructions": f"[{turn_tag}] Select the appropriate escalation tier for leadership comms.",
                "criteria": {
                    "none": "No escalation beyond on-call summary.",
                    "internal": "Internal engineering status update.",
                    "exec": "Executive incident bridge and customer advisory.",
                },
            },
        ),
    ]
    out: dict[str, dict[str, Any]] = {}
    for i in range(count):
        base_name, q = catalog[i % len(catalog)]
        qid = f"{turn_tag}_{base_name}" if i < len(catalog) else f"{turn_tag}_{base_name}_{i // len(catalog)}"
        if i >= len(catalog):
            q = dict(q)
            q["instructions"] = f"{q['instructions']} (check #{i + 1})"
        out[qid] = q
    return out


# Approximate paragraph counts (~95 tok/paragraph) for 1K / 4K / 8K / 19K states.
# In PyTorch mode we calibrate precisely against the checkpoint tokenizer; in HTTP
# mode we use the calibrated constants so both modes send identical prompt bytes!
_DEFAULT_PARAGRAPHS = {
    1024: 10,
    4096: 43,
    8192: 86,
    19456: 204,
}


def calibrate_paragraphs(tokenizer, target_tokens: int, *, seed_offset: int = 0) -> tuple[int, int]:
    """Return (paragraphs, exact_state_tokens) closest to target_tokens using the tokenizer."""
    n = _DEFAULT_PARAGRAPHS.get(target_tokens, max(1, target_tokens // 95))
    ids_n = len(tokenizer.encode(build_state_text(n, seed_offset=seed_offset), add_special_tokens=False))
    if ids_n > 0:
        est = max(1, round(n * target_tokens / ids_n))
        # One refinement step
        ids_e = len(tokenizer.encode(build_state_text(est, seed_offset=seed_offset), add_special_tokens=False))
        n, exact = est, ids_e
    else:
        exact = ids_n
    return n, exact


def build_cell_specs(
    paragraphs_map: dict[int, int],
    *,
    warm_turns: int = 4,
) -> dict[str, dict[str, Any]]:
    """Build deterministic request specs for all standard benchmark cells."""
    p1k = paragraphs_map[1024]
    p4k = paragraphs_map[4096]
    p8k = paragraphs_map[8192]
    p19k = paragraphs_map[19456]

    state_1k_shared = build_state_text(p1k, seed_offset=0, tag="1k-shared")
    state_1k_distinct = [build_state_text(p1k, seed_offset=10 + i, tag=f"1k-d{i}") for i in range(4)]
    state_4k = build_state_text(p4k, seed_offset=1, tag="4k-warm")
    state_8k = build_state_text(p8k, seed_offset=2, tag="8k-main")
    state_19k = build_state_text(p19k, seed_offset=3, tag="19k-yarn")

    specs: dict[str, dict[str, Any]] = {
        "1k_8q_no_q": {
            "kind": "single",
            "layout": "state_sees_no_questions",
            "requests": [{"state": state_1k_shared, "questions": build_questions(8, turn_tag="c1")}],
        },
        "8k_16q_no_q": {
            "kind": "single",
            "layout": "state_sees_no_questions",
            "requests": [{"state": state_8k, "questions": build_questions(16, turn_tag="c2")}],
        },
        "19k_4q_no_q": {
            "kind": "single",
            "layout": "state_sees_no_questions",
            "requests": [{"state": state_19k, "questions": build_questions(4, turn_tag="c3")}],
        },
        "1k_8q_own_q": {
            "kind": "single",
            "layout": "state_sees_own_question",
            "requests": [{"state": state_1k_shared, "questions": build_questions(8, turn_tag="c4")}],
        },
        "4k_warm_8q_no_q": {
            "kind": "warm",
            "layout": "state_sees_no_questions",
            "requests": [
                {"state": state_4k, "questions": build_questions(8, turn_tag=f"w{t}")}
                for t in range(1 + warm_turns)
            ],
        },
    }
    for c in (1, 2, 4):
        specs[f"c{c}_distinct"] = {
            "kind": "concurrent",
            "concurrency": c,
            "layout": "state_sees_no_questions",
            "requests": [
                {"state": state_1k_distinct[i], "questions": build_questions(8, turn_tag=f"cd{i}")}
                for i in range(c)
            ],
        }
        specs[f"c{c}_shared"] = {
            "kind": "concurrent",
            "concurrency": c,
            "layout": "state_sees_no_questions",
            "requests": [
                {"state": state_1k_shared, "questions": build_questions(8, turn_tag=f"cs{i}")}
                for i in range(c)
            ],
        }
    return specs


_NONCE_PLACEHOLDER = "CASE_ID=0000"


def with_case_nonce(request: dict[str, Any], nonce: int) -> dict[str, Any]:
    """Return a shallow copy of `request` with a fixed-width CASE_ID nonce in state."""
    state = request["state"]
    if _NONCE_PLACEHOLDER not in state:
        raise ValueError(f"Missing nonce placeholder {_NONCE_PLACEHOLDER!r} in benchmark state")
    updated = dict(request)
    updated["state"] = state.replace(_NONCE_PLACEHOLDER, f"CASE_ID={nonce % 10000:04d}", 1)
    return updated
def summarize_ms(samples: list[float]) -> dict[str, float]:
    if not samples:
        return {"n": 0, "mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "stdev": 0.0}
    return {
        "n": len(samples),
        "mean": statistics.fmean(samples),
        "median": statistics.median(samples),
        "min": min(samples),
        "max": max(samples),
        "stdev": statistics.stdev(samples) if len(samples) > 1 else 0.0,
    }


def compact_answer_sample(answers: dict[str, Any]) -> dict[str, Any]:
    """Keep a tiny deterministic snapshot of answers for cross-backend sanity checks."""
    out: dict[str, Any] = {}
    for k in list(answers.keys())[:4]:
        a = answers[k]
        if not isinstance(a, dict):
            out[k] = a
            continue
        if "noul" in a:
            out[k] = {"type": "noul", "noul": round(float(a["noul"]), 5)}
        elif "probabilities" in a and isinstance(a["probabilities"], dict):
            probs = {pk: round(float(pv), 5) for pk, pv in sorted(a["probabilities"].items())}
            item: dict[str, Any] = {"type": a.get("type", "choice"), "probs": probs}
            if "score" in a:
                item["score"] = round(float(a["score"]), 5)
            out[k] = item
        elif "choice" in a:
            out[k] = {"type": a.get("type", "choice"), "choice": a["choice"],
                      "confidence": round(float(a.get("confidence", 0.0)), 5)}
        else:
            out[k] = a
    return out


def _sync_cuda(torch_mod) -> None:
    if torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()


def _load_nemotron_model(model_path: str, backend: str, dtype_str: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype_str]
    compiled_model = False
    attn_impl = backend
    if backend == "flex_attention_compiled":
        attn_impl = "flex_attention"
        compiled_model = True
    elif backend == "flash_attention_2_compiled":
        attn_impl = "flash_attention_2"
        compiled_model = True

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False, local_files_only=True)
    t0 = time.perf_counter()
    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=dtype,
        attn_implementation=attn_impl,
    ).eval().cuda()
    _sync_cuda(torch)
    load_s = time.perf_counter() - t0
    resolved_attn = model.model.config._attn_implementation

    if compiled_model:
        # Compile the backbone while leaving Python decision layout construction eager.
        model.model = torch.compile(model.model, dynamic=False)

    return model, tokenizer, resolved_attn, load_s


def _run_pytorch_request(torch_mod, model, tokenizer, request: dict[str, Any], layout: str):
    """Run one request through NemotronForDecision, timing prepare/model/decode separately."""
    t_prep0 = time.perf_counter()
    batches = model.prepare_decisions(request, tokenizer=tokenizer, decision_attention_layout=layout)
    prep_ms = (time.perf_counter() - t_prep0) * 1000.0
    input_tokens = sum(int(b.model_inputs["input_ids"].numel()) for b in batches)
    seq_lens = [int(b.model_inputs["input_ids"].shape[1]) for b in batches]
    state_lens = [
        int(b.model_inputs["decision_layout"]["state_length"])
        if b.model_inputs.get("decision_layout") else None
        for b in batches
    ]

    _sync_cuda(torch_mod)
    t_mod0 = time.perf_counter()
    scores_list = []
    with torch_mod.no_grad():
        for b in batches:
            scores_list.append((model.decide(**b.model_inputs), b.questions))
    _sync_cuda(torch_mod)
    model_ms = (time.perf_counter() - t_mod0) * 1000.0

    t_dec0 = time.perf_counter()
    answers: dict[str, Any] = {}
    for scores, qs in scores_list:
        answers.update(model.decode_decision(scores, qs))
    decode_ms = (time.perf_counter() - t_dec0) * 1000.0

    return {
        "input_tokens": input_tokens,
        "num_reads": len(batches),
        "seq_lens": seq_lens,
        "state_lens": state_lens,
        "prep_ms": prep_ms,
        "model_ms": model_ms,
        "decode_ms": decode_ms,
        "e2e_ms": prep_ms + model_ms + decode_ms,
        "answers": answers,
    }


def run_pytorch_mode(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import transformers

    torch.set_grad_enabled(False)
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    model, tokenizer, resolved_attn, load_s = _load_nemotron_model(args.model_path, args.backend, args.dtype)

    # Calibrate paragraph counts once against the actual Nemotron tokenizer unless overridden.
    paragraphs_map: dict[int, int] = {}
    calibrated_tokens: dict[str, int] = {}
    if args.use_default_paragraphs:
        paragraphs_map = dict(_DEFAULT_PARAGRAPHS)
    else:
        for tgt in (1024, 4096, 8192, 19456):
            n, exact = calibrate_paragraphs(tokenizer, tgt)
            paragraphs_map[tgt] = n
            calibrated_tokens[str(tgt)] = exact

    specs = build_cell_specs(paragraphs_map, warm_turns=args.warm_turns)
    cells_to_run = [c.strip() for c in args.cells.split(",") if c.strip()] if args.cells else list(DEFAULT_CELLS)

    result: dict[str, Any] = {
        "mode": "pytorch_reference",
        "model_path": args.model_path,
        "backend_requested": args.backend,
        "backend_resolved": resolved_attn,
        "dtype": args.dtype,
        "device": device_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "transformers_version": transformers.__version__,
        "load_seconds": round(load_s, 3),
        "paragraphs_map": {str(k): v for k, v in paragraphs_map.items()},
        "calibrated_state_tokens": calibrated_tokens,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "cells": {},
        "notes": [
            "NemotronForDecision._score_options requires input_ids.shape[0] == 1 (no batch>1 API).",
            "Concurrent cells (c1/c2/c4) execute sequentially through the native model API.",
            "state_sees_no_questions uses packed_flex_mask (flex_attention), custom varlen FA2 "
            "(flash_attention_2), or dense bool mask (sdpa).",
        ],
    }

    nonce_seq = 1
    def next_nonce() -> int:
        nonlocal nonce_seq
        val = nonce_seq
        nonce_seq += 1
        return val

    for cell_name in cells_to_run:
        if cell_name not in specs:
            raise ValueError(f"Unknown cell: {cell_name}")
        spec = specs[cell_name]
        layout = spec["layout"]
        reqs = spec["requests"]
        kind = spec["kind"]
        print(f"[{args.backend}] cell={cell_name} kind={kind} layout={layout} ...", flush=True)

        if kind == "single":
            req = reqs[0]
            # Warmup (includes torch.compile / Triton kernel compile when applicable).
            t_w0 = time.perf_counter()
            for _ in range(args.warmup):
                _run_pytorch_request(torch, model, tokenizer, with_case_nonce(req, next_nonce()), layout)
            warmup_s = time.perf_counter() - t_w0

            model_samples, e2e_samples, prep_samples = [], [], []
            last = None
            for _ in range(args.repeats):
                last = _run_pytorch_request(torch, model, tokenizer, with_case_nonce(req, next_nonce()), layout)
                model_samples.append(last["model_ms"])
                e2e_samples.append(last["e2e_ms"])
                prep_samples.append(last["prep_ms"])
            assert last is not None
            mean_mod = statistics.fmean(model_samples)
            mean_e2e = statistics.fmean(e2e_samples)
            tok = last["input_tokens"]
            entry = {
                "kind": kind,
                "layout": layout,
                "input_tokens": tok,
                "num_reads": last["num_reads"],
                "seq_lens": last["seq_lens"],
                "state_lens": last["state_lens"],
                "warmup_seconds": round(warmup_s, 3),
                "model_ms": summarize_ms(model_samples),
                "prep_ms": summarize_ms(prep_samples),
                "e2e_ms": summarize_ms(e2e_samples),
                "model_tok_s": tok / (mean_mod / 1000.0) if mean_mod > 0 else 0.0,
                "e2e_tok_s": tok / (mean_e2e / 1000.0) if mean_e2e > 0 else 0.0,
                "req_s": 1000.0 / mean_e2e if mean_e2e > 0 else 0.0,
                "model_req_s": 1000.0 / mean_mod if mean_mod > 0 else 0.0,
                "sample_answers": compact_answer_sample(last["answers"]),
            }
            print(
                f"  -> tok={tok} reads={last['num_reads']} model={mean_mod:.2f}ms "
                f"({entry['model_tok_s']:.0f} tok/s) e2e={mean_e2e:.2f}ms (warmup={warmup_s:.2f}s)",
                flush=True,
            )

        elif kind == "warm":
            # Measure turn 0 (cold for this state) and turns 1..N (repeated same 4K state).
            # Run one warmup pass on a fresh nonce to eliminate kernel-compile time.
            t_w0 = time.perf_counter()
            for _ in range(max(1, args.warmup)):
                _run_pytorch_request(torch, model, tokenizer, with_case_nonce(reqs[0], next_nonce()), layout)
            warmup_s = time.perf_counter() - t_w0

            cold_mod, cold_e2e = [], []
            warm_mod, warm_e2e = [], []
            last = None
            for _ in range(args.repeats):
                rep_nonce = next_nonce()
                r0 = _run_pytorch_request(torch, model, tokenizer, with_case_nonce(reqs[0], rep_nonce), layout)
                cold_mod.append(r0["model_ms"])
                cold_e2e.append(r0["e2e_ms"])
                for req in reqs[1:]:
                    rw = _run_pytorch_request(torch, model, tokenizer, with_case_nonce(req, rep_nonce), layout)
                    warm_mod.append(rw["model_ms"])
                    warm_e2e.append(rw["e2e_ms"])
                    last = rw
            assert last is not None
            mean_warm_mod = statistics.fmean(warm_mod)
            mean_warm_e2e = statistics.fmean(warm_e2e)
            tok = last["input_tokens"]
            entry = {
                "kind": kind,
                "layout": layout,
                "input_tokens_per_turn": tok,
                "num_turns": len(reqs),
                "warmup_seconds": round(warmup_s, 3),
                "cold_model_ms": summarize_ms(cold_mod),
                "cold_e2e_ms": summarize_ms(cold_e2e),
                "warm_model_ms": summarize_ms(warm_mod),
                "warm_e2e_ms": summarize_ms(warm_e2e),
                "warm_model_tok_s": tok / (mean_warm_mod / 1000.0) if mean_warm_mod > 0 else 0.0,
                "warm_e2e_tok_s": tok / (mean_warm_e2e / 1000.0) if mean_warm_e2e > 0 else 0.0,
                "warm_req_s": 1000.0 / mean_warm_e2e if mean_warm_e2e > 0 else 0.0,
                "sample_answers": compact_answer_sample(last["answers"]),
            }
            print(
                f"  -> tok/turn={tok} cold={statistics.fmean(cold_mod):.2f}ms "
                f"warm={mean_warm_mod:.2f}ms ({entry['warm_model_tok_s']:.0f} tok/s)",
                flush=True,
            )

        elif kind == "concurrent":
            c = spec["concurrency"]
            is_distinct = cell_name.endswith("_distinct")
            t_w0 = time.perf_counter()
            for _ in range(args.warmup):
                warm_req = with_case_nonce(reqs[0], next_nonce()) if is_distinct else reqs[0]
                _run_pytorch_request(torch, model, tokenizer, warm_req, layout)
            warmup_s = time.perf_counter() - t_w0

            wave_mod_samples, wave_e2e_samples = [], []
            total_tokens = 0
            for _ in range(args.repeats):
                sum_mod = 0.0
                sum_e2e = 0.0
                total_tokens = 0
                for req in reqs:
                    r_in = with_case_nonce(req, next_nonce()) if is_distinct else req
                    r = _run_pytorch_request(torch, model, tokenizer, r_in, layout)
                    sum_mod += r["model_ms"]
                    sum_e2e += r["e2e_ms"]
                    total_tokens += r["input_tokens"]
                wave_mod_samples.append(sum_mod)
                wave_e2e_samples.append(sum_e2e)
            mean_mod = statistics.fmean(wave_mod_samples)
            mean_e2e = statistics.fmean(wave_e2e_samples)
            entry = {
                "kind": kind,
                "concurrency": c,
                "layout": layout,
                "executed": "sequential_api_single_batch_only",
                "total_input_tokens_per_wave": total_tokens,
                "warmup_seconds": round(warmup_s, 3),
                "wave_model_ms": summarize_ms(wave_mod_samples),
                "wave_e2e_ms": summarize_ms(wave_e2e_samples),
                "per_req_model_ms": mean_mod / c,
                "per_req_e2e_ms": mean_e2e / c,
                "model_tok_s": total_tokens / (mean_mod / 1000.0) if mean_mod > 0 else 0.0,
                "e2e_tok_s": total_tokens / (mean_e2e / 1000.0) if mean_e2e > 0 else 0.0,
                "req_s": c / (mean_e2e / 1000.0) if mean_e2e > 0 else 0.0,
                "model_req_s": c / (mean_mod / 1000.0) if mean_mod > 0 else 0.0,
            }
            print(
                f"  -> c={c} tok/wave={total_tokens} wave_model={mean_mod:.2f}ms "
                f"({entry['model_tok_s']:.0f} tok/s, {entry['model_req_s']:.2f} req/s)",
                flush=True,
            )
        else:
            raise ValueError(f"Unsupported kind: {kind}")

        result["cells"][cell_name] = entry

    result["peak_cuda_memory_mib"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    return result


def _http_post_systemone(
    base_url: str,
    model: str,
    request: dict[str, Any],
    *,
    layout: str | None = None,
    send_layout: bool = False,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    payload = dict(request)
    payload["model"] = model
    if send_layout and layout is not None:
        payload["decision_attention_layout"] = layout
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/systemone",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from /v1/systemone: {body}") from exc
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    parsed = json.loads(raw)
    usage = parsed.get("usage", {})
    return {
        "e2e_ms": elapsed_ms,
        "input_tokens": int(usage.get("input_tokens", usage.get("prompt_tokens", 0))),
        "answers": parsed.get("answers", {}),
    }


def run_llmp_mode(args: argparse.Namespace) -> dict[str, Any]:
    paragraphs_map = dict(_DEFAULT_PARAGRAPHS)
    if args.paragraphs_json:
        loaded = json.loads(Path(args.paragraphs_json).read_text())
        if "paragraphs_map" in loaded:
            loaded = loaded["paragraphs_map"]
        paragraphs_map = {int(k): int(v) for k, v in loaded.items()}

    specs = build_cell_specs(paragraphs_map, warm_turns=args.warm_turns)
    cells_to_run = [c.strip() for c in args.cells.split(",") if c.strip()] if args.cells else list(DEFAULT_CELLS)

    result: dict[str, Any] = {
        "mode": "llmp_http",
        "llmp_url": args.llmp_url,
        "model": args.model,
        "send_layout": bool(args.send_layout),
        "paragraphs_map": {str(k): v for k, v in paragraphs_map.items()},
        "warmup": args.warmup,
        "repeats": args.repeats,
        "cells": {},
    }

    nonce_seq = 1
    def next_nonce() -> int:
        nonlocal nonce_seq
        val = nonce_seq
        nonce_seq += 1
        return val

    for cell_name in cells_to_run:
        if cell_name not in specs:
            raise ValueError(f"Unknown cell: {cell_name}")
        spec = specs[cell_name]
        layout = spec["layout"]
        reqs = spec["requests"]
        kind = spec["kind"]
        print(f"[llmp:{args.model}] cell={cell_name} kind={kind} layout={layout} ...", flush=True)

        if kind == "single":
            req = reqs[0]
            for _ in range(args.warmup):
                _http_post_systemone(args.llmp_url, args.model, with_case_nonce(req, next_nonce()),
                                     layout=layout, send_layout=args.send_layout)
            e2e_samples = []
            last = None
            for _ in range(args.repeats):
                last = _http_post_systemone(args.llmp_url, args.model, with_case_nonce(req, next_nonce()),
                                            layout=layout, send_layout=args.send_layout)
                e2e_samples.append(last["e2e_ms"])
            assert last is not None
            mean_e2e = statistics.fmean(e2e_samples)
            tok = last["input_tokens"]
            entry = {
                "kind": kind,
                "layout": layout,
                "input_tokens": tok,
                "e2e_ms": summarize_ms(e2e_samples),
                "e2e_tok_s": tok / (mean_e2e / 1000.0) if mean_e2e > 0 else 0.0,
                "req_s": 1000.0 / mean_e2e if mean_e2e > 0 else 0.0,
                "sample_answers": compact_answer_sample(last["answers"]),
            }
            print(f"  -> tok={tok} e2e={mean_e2e:.2f}ms ({entry['e2e_tok_s']:.0f} tok/s)", flush=True)

        elif kind == "warm":
            # Warmup once on a fresh nonce to avoid first-request compilation effects
            # without pre-populating any measured repeat's state.
            for _ in range(max(1, args.warmup)):
                _http_post_systemone(args.llmp_url, args.model, with_case_nonce(reqs[0], next_nonce()),
                                     layout=layout, send_layout=args.send_layout)
            cold_e2e, warm_e2e = [], []
            last = None
            for _ in range(args.repeats):
                rep_nonce = next_nonce()
                r0 = _http_post_systemone(args.llmp_url, args.model, with_case_nonce(reqs[0], rep_nonce),
                                          layout=layout, send_layout=args.send_layout)
                cold_e2e.append(r0["e2e_ms"])
                for req in reqs[1:]:
                    rw = _http_post_systemone(args.llmp_url, args.model, with_case_nonce(req, rep_nonce),
                                              layout=layout, send_layout=args.send_layout)
                    warm_e2e.append(rw["e2e_ms"])
                    last = rw
            assert last is not None
            mean_warm = statistics.fmean(warm_e2e)
            tok = last["input_tokens"]
            entry = {
                "kind": kind,
                "layout": layout,
                "input_tokens_per_turn": tok,
                "num_turns": len(reqs),
                "cold_e2e_ms": summarize_ms(cold_e2e),
                "warm_e2e_ms": summarize_ms(warm_e2e),
                "warm_e2e_tok_s": tok / (mean_warm / 1000.0) if mean_warm > 0 else 0.0,
                "warm_req_s": 1000.0 / mean_warm if mean_warm > 0 else 0.0,
                "sample_answers": compact_answer_sample(last["answers"]),
            }
            print(
                f"  -> tok/turn={tok} cold={statistics.fmean(cold_e2e):.2f}ms "
                f"warm={mean_warm:.2f}ms ({entry['warm_e2e_tok_s']:.0f} tok/s)",
                flush=True,
            )

        elif kind == "concurrent":
            c = spec["concurrency"]
            is_distinct = cell_name.endswith("_distinct")
            for _ in range(args.warmup):
                warm_req = with_case_nonce(reqs[0], next_nonce()) if is_distinct else reqs[0]
                _http_post_systemone(args.llmp_url, args.model, warm_req,
                                     layout=layout, send_layout=args.send_layout)
            wave_e2e_samples = []
            total_tokens = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                for _ in range(args.repeats):
                    wave_reqs = [
                        with_case_nonce(req, next_nonce()) if is_distinct else req
                        for req in reqs
                    ]
                    t0 = time.perf_counter()
                    futs = [
                        ex.submit(
                            _http_post_systemone,
                            args.llmp_url,
                            args.model,
                            req,
                            layout=layout,
                            send_layout=args.send_layout,
                        )
                        for req in wave_reqs
                    ]
                    res = [f.result() for f in futs]
                    wave_ms = (time.perf_counter() - t0) * 1000.0
                    wave_e2e_samples.append(wave_ms)
                    total_tokens = sum(r["input_tokens"] for r in res)
            mean_wave = statistics.fmean(wave_e2e_samples)
            entry = {
                "kind": kind,
                "concurrency": c,
                "layout": layout,
                "executed": "http_concurrent_threads",
                "total_input_tokens_per_wave": total_tokens,
                "wave_e2e_ms": summarize_ms(wave_e2e_samples),
                "per_req_e2e_ms": mean_wave / c,
                "e2e_tok_s": total_tokens / (mean_wave / 1000.0) if mean_wave > 0 else 0.0,
                "req_s": c / (mean_wave / 1000.0) if mean_wave > 0 else 0.0,
            }
            print(
                f"  -> c={c} tok/wave={total_tokens} wave={mean_wave:.2f}ms "
                f"({entry['e2e_tok_s']:.0f} tok/s, {entry['req_s']:.2f} req/s)",
                flush=True,
            )
        else:
            raise ValueError(f"Unsupported kind: {kind}")

        result["cells"][cell_name] = entry

    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model-path", help="Local checkpoint directory (PyTorch/Transformers reference mode).")
    mode.add_argument("--llmp-url", help="Base URL of llmp-runtime (e.g. http://127.0.0.1:8080).")

    p.add_argument("--model", default="", help="Model alias for --llmp-url mode.")
    p.add_argument("--backend", default="flash_attention_2",
                   choices=("sdpa", "flash_attention_2", "flex_attention",
                            "flash_attention_2_compiled", "flex_attention_compiled"),
                   help="Attention backend for PyTorch reference mode.")
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    p.add_argument("--send-layout", action="store_true", default=True,
                   help="Include decision_attention_layout in /v1/systemone JSON body (--llmp-url mode; default on).")
    p.add_argument("--no-send-layout", action="store_false", dest="send_layout",
                   help="Omit decision_attention_layout from /v1/systemone JSON body (e.g. for Clef).")
    p.add_argument("--paragraphs-json", default="",
                   help="Optional JSON file containing paragraphs_map (e.g. a reference result JSON) "
                        "so --llmp-url mode matches the reference prompt bytes exactly.")
    p.add_argument("--use-default-paragraphs", action="store_true",
                   help="Skip tokenizer calibration and use fixed paragraph counts.")
    p.add_argument("--cells", default="", help="Comma-separated subset of cells to run.")
    p.add_argument("--warmup", type=int, default=2, help="Warmup iterations per cell.")
    p.add_argument("--repeats", type=int, default=5, help="Measured iterations per cell.")
    p.add_argument("--warm-turns", type=int, default=4, help="Repeated warm turns after turn 0 in 4k_warm_8q_no_q.")
    p.add_argument("--out", required=True, help="Output JSON file path.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.llmp_url and not args.model:
        print("--model is required with --llmp-url", file=sys.stderr)
        return 2

    if args.model_path:
        data = run_pytorch_mode(args)
    else:
        data = run_llmp_mode(args)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
