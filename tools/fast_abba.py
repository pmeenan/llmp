#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Fast D-142-compliant interleaved ABBA (n=3 blocks) benchmark runner.

Runs paired ABBA blocks (A -> B -> B -> A x N) comparing `llmp-runtime` against
`llama-server` (llama.cpp v1.0.0) or `vLLM` (vLLM v0.33.0) on DGX Sparks with:

1. Dual-resident mode (`--mode auto|dual|swap`, `--dual-limit-gib 45`):
   When the model size fits twice in 128 GiB RAM (`<= dual_limit_gib`), keeps
   both `llmp-runtime` and the reference server resident and alternates arms
   strictly sequentially (`A -> B -> B -> A x N`) with zero concurrent GPU
   overlap.
   - For `llama-server` (`--split-phases auto` or `always`), splits dual mode
     into two D-142-fair dual-resident phases (4 loads total instead of 24):
     Phase 1 (`speed`, `slots=1` / `-np 1`) and Phase 2 (`batch`,
     `slots=--slots` / `-np --slots`), avoiding the `-np 4` `kv_unified`
     slowdown on hybrid SWA / KV-shared models during single-stream prefill.
   - For `vLLM` (`--split-phases auto` or `never`), uses a single dual-resident
     startup (2 loads total) for both `speed` and `batch`.
2. Sequential swap mode (`> dual_limit_gib` or `--mode swap`):
   Starts one engine at a time (`A -> B -> B -> A x N`), reusing the running
   server across consecutive same-engine arms (`B -> B` within a block and
   `A -> A` across block boundaries) and running
   `sudo -n /usr/local/sbin/llmp-drop-caches` once before each engine switch
   while keeping page cache warm between `speed` and `batch` within an arm.
3. Fail-fast after Block 1 (`--fail-fast 0.96`, `0` disables):
   After Block 1 (`A1, B1, B2, A2`), if any required cell has ratio < fail_fast,
   stops early and emits an honest `NOT_QUALIFIED (early_stop_block1)` report.
   `greedy_ok` is recorded as a diagnostic only (per D-085/D-142 speed over
   bit-exactness; 4-slot contamination is gated by the Q-gate).
4. Strict D-142 controls:
   - Always passes `"cache_prompt": false` to `llama-server` and verifies
     `timings.cache_n == 0` on every single row (fails immediately on violation).
   - Sends fresh per-request IDs (`X-Request-Id`) to `llmp-runtime`.
   - Evaluates paired blocks through `tools/parity_gate.py` (`evaluate_gate`)
     and emits canonical D-142 JSON + Markdown summary tables.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import math
import os
import pathlib
import re
import shlex
import signal
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Callable, Protocol, Sequence

sys.dont_write_bytecode = True

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import parity_gate as pg  # noqa: E402

STRIDE = 1531
DEFAULT_DUAL_LIMIT_GIB = 45.0
DEFAULT_BATCH_CONTEXT = 4096
DEFAULT_REF_BATCH_CONTEXT = 6144
DEFAULT_FAIL_FAST = 0.96
DEFAULT_NEAR_TIE_MARGIN = 0.5
DEFAULT_BLOCK_TIMEOUT_S = 1800.0
DEFAULT_DROP_CACHES_CMD = ("sudo", "-n", "/usr/local/sbin/llmp-drop-caches")
DEFAULT_LLAMA_IMAGE = (
    "ghcr.io/ggml-org/llama.cpp@sha256:"
    "5580745c230d8c184b9d8a12ecec6a728dde1ccc602f8c7357a1ac3236899d09"
)
DEFAULT_VLLM_IMAGE = "llmp-vllm-reference:20261207"

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class CacheViolationError(RuntimeError):
    """Raised immediately when llama-server reports timings.cache_n != 0."""


class BlockTimeoutError(RuntimeError):
    """Raised when a paired ABBA block exceeds `--block-timeout`."""

    def __init__(
        self,
        message: str,
        *,
        block_idx: int = 0,
        timeout_s: float = 0.0,
        elapsed_s: float = 0.0,
        blocks_completed: int = 0,
        phase: str | None = None,
    ) -> None:
        super().__init__(message)
        self.block_idx = block_idx
        self.timeout_s = timeout_s
        self.elapsed_s = elapsed_s
        self.blocks_completed = blocks_completed
        self.phase = phase


class ResumeProvenanceError(ValueError):
    """Raised when `--resume` finds mismatched or missing provenance/workload metadata."""


class MeasurementValidityError(RuntimeError):
    """Raised when an ABBA block has missing/invalid samples, unbalanced arms, or token count mismatches."""


class EngineServer(Protocol):
    """Lifecycle handle for one serving engine instance."""

    engine_key: str  # "llmp" or "ref"
    api: str  # "llmp" (OpenAI /v1/completions) or "llama" (/completion)
    model: str  # served model alias

    def start(self, run_dir: pathlib.Path) -> str:
        """Start the server and wait until ready; return its base URL."""
        ...

    def stop(self) -> None:
        """Stop the server cleanly."""
        ...


@dataclasses.dataclass(frozen=True)
class BenchConfig:
    model: str
    reference: str
    mode: str = "auto"  # "auto", "dual", "swap"
    split_phases: str = "auto"  # "auto", "always", "never"
    dual_limit_gib: float = DEFAULT_DUAL_LIMIT_GIB
    blocks: int = 3
    repeats: int = 1
    depths: tuple[int, ...] = (8192,)
    max_context: int | None = None
    cells: tuple[int, ...] = (1, 2, 4)
    prompt: int = 1024
    gen: int = 128
    gen_long: int = 256
    fail_fast: float = DEFAULT_FAIL_FAST
    near_tie_margin: float = DEFAULT_NEAR_TIE_MARGIN
    no_solo: bool = False
    unique_prompts: bool = False
    ignore_eos: bool = False
    skip_speed: bool = False
    skip_batch: bool = False
    equiv_bound: float | None = None
    confidence: float = 0.95
    request_timeout_s: float = 3600.0
    block_timeout_s: float = DEFAULT_BLOCK_TIMEOUT_S
    telemetry: bool = True


# ---------------------------------------------------------------------------
# Layer 1: Zero-Overhead Analytical Roofline
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class HardwareCeilings:
    """Hardware memory-bandwidth and compute ceilings for roofline analysis."""

    gpu_name: str = "NVIDIA GB10"
    bw_peak_gb_s: float = 273.0
    bw_sustained_gb_s: float = 242.0  # M0 measured GB10 device-VMM scan (docs/environment.md)
    bf16_tflops: float = 100.0
    fp8_tflops: float = 200.0
    fp4_tflops: float = 400.0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# Known GPU ceilings keyed by lowercase substring matched against nvidia-smi GPU name.
_KNOWN_GPU_CEILINGS: tuple[tuple[str, HardwareCeilings], ...] = (
    (
        "gb10",
        HardwareCeilings(
            gpu_name="NVIDIA GB10",
            bw_peak_gb_s=273.0,
            bw_sustained_gb_s=242.0,
            bf16_tflops=100.0,
            fp8_tflops=200.0,
            fp4_tflops=400.0,
        ),
    ),
    (
        "3080 ti",
        HardwareCeilings(
            gpu_name="NVIDIA GeForce RTX 3080 Ti",
            bw_peak_gb_s=912.4,
            bw_sustained_gb_s=800.0,
            bf16_tflops=136.0,
            fp8_tflops=136.0,
            fp4_tflops=136.0,
        ),
    ),
)


def hardware_ceilings_for_gpu_name(gpu_name: str | None) -> HardwareCeilings:
    """Resolve hardware ceilings from a GPU name, defaulting to NVIDIA GB10."""
    if gpu_name:
        cleaned = gpu_name.strip()
        lower = cleaned.lower()
        for needle, ceilings in _KNOWN_GPU_CEILINGS:
            if needle in lower:
                return dataclasses.replace(ceilings, gpu_name=cleaned)
        return HardwareCeilings(gpu_name=cleaned)
    return HardwareCeilings()


def detect_hardware_ceilings() -> HardwareCeilings:
    """Auto-detect GPU ceilings via `nvidia-smi --query-gpu=name`, defaulting to GB10."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                name = line.strip()
                if name:
                    return hardware_ceilings_for_gpu_name(name)
    except (OSError, subprocess.SubprocessError):
        pass
    return HardwareCeilings()


@dataclasses.dataclass(frozen=True)
class AttnLayerGeometry:
    """Per-layer KV-cache and attention FLOPs geometry extracted from spec.json."""

    kind: str
    heads: int
    kv_heads: int
    key_dim: int
    value_dim: int
    kv_bytes_per_tok: float
    window: int = 0


@dataclasses.dataclass(frozen=True)
class ArtifactGeometry:
    """Analytical model geometry parsed from a v1 llmpalooza artifact directory."""

    architecture: str
    weight_bytes: int
    shared_weight_bytes: int
    expert_weight_bytes_total: int
    row_table_bytes: int
    shared_params: int
    expert_params_total: int
    active_params: float
    total_params: int
    num_experts: int
    top_k: int
    kv_encoding: str
    kv_elem_bytes: float
    kv_bytes_per_tok: float
    n_kv_layers: int
    n_recurrent_layers: int
    attn_layers: tuple[AttnLayerGeometry, ...]
    compute_precision: str = "bf16"  # "bf16", "fp8", or "fp4"
    notes: tuple[str, ...] = ()

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 0 and self.expert_weight_bytes_total > 0

    def active_weight_bytes_at_concurrency(self, concurrency: int) -> float:
        """Expected weight bytes read from memory in one decode step at concurrency C."""
        c = max(int(concurrency), 1)
        if not self.is_moe:
            return float(self.shared_weight_bytes)
        e = self.num_experts
        k = self.top_k if self.top_k > 0 else 1
        k = min(k, e)
        unique_experts = e * (1.0 - ((e - k) / float(e)) ** c)
        return float(self.shared_weight_bytes) + (unique_experts / float(e)) * float(
            self.expert_weight_bytes_total
        )

    def kv_bytes_at_depth(self, depth: float) -> float:
        """Total KV-cache bytes read per sequence at context depth `depth`."""
        d = max(float(depth), 0.0)
        if self.attn_layers:
            total = 0.0
            for layer in self.attn_layers:
                eff_d = min(d, float(layer.window)) if layer.window > 0 else d
                total += layer.kv_bytes_per_tok * eff_d
            return total
        return self.kv_bytes_per_tok * d

    def attn_flops_per_tok_at_depth(self, depth: float) -> float:
        """Causal self-attention FLOPs per token at prefill depth `depth`."""
        d = max(float(depth), 0.0)
        if not self.attn_layers or d <= 0.0:
            return 0.0
        total = 0.0
        for layer in self.attn_layers:
            if layer.heads <= 0 or (layer.key_dim <= 0 and layer.value_dim <= 0):
                continue
            eff_d = min(d, float(layer.window)) if layer.window > 0 else d
            # Causal QK^T (heads * key_dim * eff_d) + AV (heads * value_dim * eff_d).
            total += float(layer.heads) * float(layer.key_dim + layer.value_dim) * eff_d
        return total

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "is_moe": self.is_moe,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "weight_bytes": self.weight_bytes,
            "shared_weight_bytes": self.shared_weight_bytes,
            "expert_weight_bytes_total": self.expert_weight_bytes_total,
            "row_table_bytes": self.row_table_bytes,
            "shared_params": self.shared_params,
            "expert_params_total": self.expert_params_total,
            "active_params": self.active_params,
            "total_params": self.total_params,
            "kv_encoding": self.kv_encoding,
            "kv_elem_bytes": self.kv_elem_bytes,
            "kv_bytes_per_tok": self.kv_bytes_per_tok,
            "n_kv_layers": self.n_kv_layers,
            "n_recurrent_layers": self.n_recurrent_layers,
            "compute_precision": self.compute_precision,
            "notes": list(self.notes),
        }


def kv_encoding_elem_bytes(kv_encoding: str) -> float:
    """Return KV cache element byte size for a `--kv-encoding` string."""
    enc = (kv_encoding or "f16").strip().lower()
    if enc in ("f32", "fp32"):
        return 4.0
    if enc in ("f16", "fp16", "bf16"):
        return 2.0
    if enc in ("fp8", "f8_e4m3", "f8_e5m2", "q8_0", "q8"):
        return 1.0
    if enc in ("q4_0", "q4_1", "q4", "fp4"):
        return 0.5
    return 2.0


def _prod_ne(ne: Any) -> int:
    if not isinstance(ne, list) or not ne:
        return 0
    prod = 1
    for dim in ne:
        if not isinstance(dim, int) or dim <= 0:
            return 0
        prod *= dim
    return prod


def _classify_compute_precision(encoding: str, params: dict[str, Any]) -> str:
    enc = encoding.lower()
    if enc == "nvfp4" and bool(params.get("fp4_inputs")):
        return "fp4"
    if enc == "mxfp8" or (enc in ("fp8_scaled", "f8_e4m3") and bool(params.get("fp8_inputs"))):
        return "fp8"
    return "bf16"


def inspect_artifact_geometry(
    artifact_dir: pathlib.Path | None,
    *,
    kv_encoding: str = "f16",
) -> ArtifactGeometry | None:
    """Parse model weight/param/KV geometry from a v1 llmpalooza artifact directory.

    Degrades gracefully (returns None) if the directory or required index/manifest
    files are missing or unreadable.
    """
    if artifact_dir is None:
        return None
    try:
        manifest_path = artifact_dir / "manifest.json"
        index_path = artifact_dir / "index.json"
        if not manifest_path.is_file() or not index_path.is_file():
            return None
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None

    if not isinstance(manifest, dict) or not isinstance(index, dict):
        return None

    notes: list[str] = []
    model_meta = manifest.get("model") if isinstance(manifest.get("model"), dict) else {}
    architecture = str(model_meta.get("architecture") or "unknown")
    num_experts = int(model_meta.get("expert_count") or 0)

    shared_weight_bytes = 0
    row_table_bytes = 0
    shared_params = 0
    precision_bytes: dict[str, int] = {"bf16": 0, "fp8": 0, "fp4": 0}

    resources = index.get("resources")
    if isinstance(resources, list):
        for res in resources:
            if not isinstance(res, dict):
                continue
            b = int(res.get("bytes") or 0)
            is_row_table = res.get("access") == "rows"
            if is_row_table:
                row_table_bytes += b
            else:
                shared_weight_bytes += b
            fmt = res.get("format") if isinstance(res.get("format"), dict) else {}
            part = str(res.get("part") or "data")
            if not is_row_table and part in ("data", "codes"):
                elems = _prod_ne(fmt.get("ne"))
                shared_params += elems
                enc = str(fmt.get("encoding") or "")
                params = fmt.get("params") if isinstance(fmt.get("params"), dict) else {}
                prec = _classify_compute_precision(enc, params)
                precision_bytes[prec] += b

    expert_weight_bytes_total = 0
    expert_params_total = 0
    expert_arrays = index.get("expert_arrays")
    if isinstance(expert_arrays, list):
        for arr in expert_arrays:
            if not isinstance(arr, dict):
                continue
            count = int(arr.get("count") or 0)
            if count > num_experts:
                num_experts = count
            slice_b = int(arr.get("slice_bytes") or 0)
            total_b = count * slice_b
            expert_weight_bytes_total += total_b
            fmt = arr.get("format") if isinstance(arr.get("format"), dict) else {}
            part = str(arr.get("part") or "data")
            if part in ("data", "codes"):
                elems = _prod_ne(fmt.get("ne"))
                expert_params_total += count * elems
                enc = str(fmt.get("encoding") or "")
                params = fmt.get("params") if isinstance(fmt.get("params"), dict) else {}
                prec = _classify_compute_precision(enc, params)
                precision_bytes[prec] += total_b

    weight_bytes = shared_weight_bytes + expert_weight_bytes_total + row_table_bytes
    if weight_bytes <= 0:
        return None

    compute_precision = max(precision_bytes.items(), key=lambda kv: kv[1])[0]
    kv_elem_bytes = kv_encoding_elem_bytes(kv_encoding)

    # Parse spec.json for top_k and per-layer attention/KV geometry.
    top_k = 0
    attn_layers: list[AttnLayerGeometry] = []
    n_recurrent_layers = 0
    spec_path = artifact_dir / "spec.json"
    if spec_path.is_file():
        try:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            spec = None
            notes.append("spec.json unreadable; KV cache and MoE top_k unavailable")
        if isinstance(spec, dict) and isinstance(spec.get("stages"), list):
            stages = [s for s in spec["stages"] if isinstance(s, dict)]
            target_stage = next((s for s in stages if s.get("role") == "target"), None)
            if target_stage is None and stages:
                target_stage = stages[0]
            if target_stage is not None and isinstance(target_stage.get("layers"), list):
                for layer in target_stage["layers"]:
                    if not isinstance(layer, list):
                        continue
                    for comp in layer:
                        if not isinstance(comp, dict):
                            continue
                        kind = str(comp.get("kind") or "")
                        cparams = comp.get("params") if isinstance(comp.get("params"), dict) else {}
                        if kind == "ffn.moe":
                            if top_k <= 0:
                                used_val = cparams.get("used", cparams.get("top_k", 0))
                                if isinstance(used_val, int) and used_val > 0:
                                    top_k = used_val
                            if num_experts <= 0:
                                exp_val = cparams.get("experts", 0)
                                if isinstance(exp_val, int) and exp_val > 0:
                                    num_experts = exp_val
                        elif kind in ("attention.dense", "attention.qsa"):
                            kv_heads = int(cparams.get("kv_heads") or 0)
                            heads = int(cparams.get("heads") or kv_heads)
                            key_dim = int(cparams.get("key_dim") or cparams.get("head_dim") or 0)
                            value_dim = int(cparams.get("value_dim") or key_dim)
                            window = int(cparams.get("window") or 0)
                            if kv_heads > 0 and key_dim > 0:
                                kv_b = float(kv_heads) * float(key_dim + value_dim) * kv_elem_bytes
                                attn_layers.append(
                                    AttnLayerGeometry(
                                        kind=kind,
                                        heads=heads,
                                        kv_heads=kv_heads,
                                        key_dim=key_dim,
                                        value_dim=value_dim,
                                        kv_bytes_per_tok=kv_b,
                                        window=window,
                                    )
                                )
                        elif kind == "attention.mla":
                            heads = int(cparams.get("heads") or 0)
                            kv_lora = int(cparams.get("kv_lora_rank") or 0)
                            qk_rope = int(cparams.get("qk_rope_dim") or 0)
                            key_dim = int(cparams.get("key_dim") or (kv_lora + qk_rope))
                            value_dim = int(cparams.get("value_dim") or kv_lora)
                            window = int(cparams.get("window") or 0)
                            if kv_lora > 0:
                                kv_b = float(kv_lora + qk_rope) * kv_elem_bytes
                                attn_layers.append(
                                    AttnLayerGeometry(
                                        kind=kind,
                                        heads=heads,
                                        kv_heads=1,
                                        key_dim=key_dim,
                                        value_dim=value_dim,
                                        kv_bytes_per_tok=kv_b,
                                        window=window,
                                    )
                                )
                        elif kind == "attention.mqa":
                            heads = int(cparams.get("heads") or 0)
                            key_dim = int(cparams.get("key_dim") or cparams.get("head_dim") or 0)
                            value_dim = int(cparams.get("value_dim") or key_dim)
                            window = int(cparams.get("window") or 0)
                            if key_dim > 0:
                                kv_b = float(key_dim + value_dim) * kv_elem_bytes
                                attn_layers.append(
                                    AttnLayerGeometry(
                                        kind=kind,
                                        heads=heads,
                                        kv_heads=1,
                                        key_dim=key_dim,
                                        value_dim=value_dim,
                                        kv_bytes_per_tok=kv_b,
                                        window=window,
                                    )
                                )
                        elif kind in ("attention.gdn", "attention.mamba2", "attention.kda"):
                            n_recurrent_layers += 1
    else:
        notes.append("spec.json absent; KV cache bytes set to 0")

    if num_experts > 0 and expert_weight_bytes_total > 0 and top_k <= 0:
        top_k = 1
        notes.append("MoE top_k absent from spec.json; defaulted to 1")

    total_params = shared_params + expert_params_total
    if num_experts > 0 and expert_params_total > 0 and top_k > 0:
        active_params = float(shared_params) + (float(min(top_k, num_experts)) / float(num_experts)) * float(
            expert_params_total
        )
    else:
        active_params = float(shared_params)

    kv_bytes_per_tok = sum(layer.kv_bytes_per_tok for layer in attn_layers)
    if not attn_layers and "spec.json absent; KV cache bytes set to 0" not in notes:
        notes.append("no KV-cache attention layers found in spec.json; KV bytes set to 0")

    return ArtifactGeometry(
        architecture=architecture,
        weight_bytes=weight_bytes,
        shared_weight_bytes=shared_weight_bytes,
        expert_weight_bytes_total=expert_weight_bytes_total,
        row_table_bytes=row_table_bytes,
        shared_params=shared_params,
        expert_params_total=expert_params_total,
        active_params=active_params,
        total_params=total_params,
        num_experts=num_experts,
        top_k=top_k,
        kv_encoding=kv_encoding,
        kv_elem_bytes=kv_elem_bytes,
        kv_bytes_per_tok=kv_bytes_per_tok,
        n_kv_layers=len(attn_layers),
        n_recurrent_layers=n_recurrent_layers,
        attn_layers=tuple(attn_layers),
        compute_precision=compute_precision,
        notes=tuple(notes),
    )


def compute_decode_roofline(
    *,
    geom: ArtifactGeometry,
    hw: HardwareCeilings,
    decode_tok_s: float,
    concurrency: int,
    depth: float,
) -> dict[str, Any]:
    """Compute analytical effective decode memory bandwidth (GB/s and % ceiling)."""
    c = max(int(concurrency), 1)
    active_weight_b = geom.active_weight_bytes_at_concurrency(c)
    kv_b = geom.kv_bytes_at_depth(depth)
    bytes_per_step = active_weight_b + float(c) * kv_b
    step_rate = float(decode_tok_s) / float(c)
    eff_bw_gb_s = (bytes_per_step * step_rate) / 1e9
    return {
        "phase": "decode",
        "concurrency": c,
        "depth": depth,
        "active_weight_bytes": active_weight_b,
        "kv_bytes_per_seq": kv_b,
        "eff_bw_gb_s": eff_bw_gb_s,
        "bw_pct_peak": (100.0 * eff_bw_gb_s / hw.bw_peak_gb_s) if hw.bw_peak_gb_s > 0 else 0.0,
        "bw_pct_sustained": (
            (100.0 * eff_bw_gb_s / hw.bw_sustained_gb_s) if hw.bw_sustained_gb_s > 0 else 0.0
        ),
    }


def compute_prefill_roofline(
    *,
    geom: ArtifactGeometry,
    hw: HardwareCeilings,
    prefill_tok_s: float,
    depth: float,
) -> dict[str, Any]:
    """Compute analytical effective prefill compute (TFLOPS and % peak ceiling)."""
    attn_flops_per_tok = geom.attn_flops_per_tok_at_depth(depth)
    flops_per_tok = 2.0 * geom.active_params + attn_flops_per_tok
    eff_tflops = (flops_per_tok * float(prefill_tok_s)) / 1e12
    if geom.compute_precision == "fp4":
        peak_tflops = hw.fp4_tflops
    elif geom.compute_precision == "fp8":
        peak_tflops = hw.fp8_tflops
    else:
        peak_tflops = hw.bf16_tflops
    return {
        "phase": "prefill",
        "depth": depth,
        "flops_per_tok": flops_per_tok,
        "attn_flops_per_tok": attn_flops_per_tok,
        "compute_precision": geom.compute_precision,
        "peak_tflops": peak_tflops,
        "eff_tflops": eff_tflops,
        "tflops_pct_peak": (100.0 * eff_tflops / peak_tflops) if peak_tflops > 0 else 0.0,
    }


def _build_roofline_summary(
    *,
    geom: ArtifactGeometry,
    hw: HardwareCeilings,
    cfg: BenchConfig,
    depths: Sequence[int],
    eval_cells: Sequence[int],
    engine_cell_means: dict[str, dict[str, float | None]],
) -> dict[str, Any]:
    """Compute roofline section for summary.json / screen_summary.json."""
    depth_by_label = {depth_label(d): d for d in depths}
    batch_depth = float(cfg.prompt) + float(cfg.gen) / 2.0
    cells_out: dict[str, dict[str, Any]] = {}

    for d in depths:
        lbl = depth_label(d)
        p_name = f"prefill_{lbl}"
        d_name = f"decode_{lbl}"
        p_entry: dict[str, Any] = {}
        d_entry: dict[str, Any] = {}
        for eng, means in engine_cell_means.items():
            pv = means.get(p_name)
            if pv is not None and pv > 0.0:
                p_entry[eng] = compute_prefill_roofline(
                    geom=geom, hw=hw, prefill_tok_s=pv, depth=float(d)
                )
            dv = means.get(d_name)
            if dv is not None and dv > 0.0:
                d_entry[eng] = compute_decode_roofline(
                    geom=geom, hw=hw, decode_tok_s=dv, concurrency=1, depth=float(d)
                )
        if p_entry:
            cells_out[p_name] = p_entry
        if d_entry:
            cells_out[d_name] = d_entry

    for c in eval_cells:
        c_name = f"c{c}_decode"
        c_entry: dict[str, Any] = {}
        for eng, means in engine_cell_means.items():
            cv = means.get(c_name)
            if cv is not None and cv > 0.0:
                c_entry[eng] = compute_decode_roofline(
                    geom=geom, hw=hw, decode_tok_s=cv, concurrency=c, depth=batch_depth
                )
        if c_entry:
            cells_out[c_name] = c_entry

    _ = depth_by_label
    return {
        "hardware": hw.to_dict(),
        "model": geom.to_dict(),
        "cells": cells_out,
    }


# ---------------------------------------------------------------------------
# Layer 2: Lightweight Persistent nvidia-smi Telemetry Sampler (2 Hz)
# ---------------------------------------------------------------------------

DEFAULT_TELEMETRY_INTERVAL_MS = 500


@dataclasses.dataclass(frozen=True)
class TelemetrySample:
    """One parsed GPU telemetry sample from `nvidia-smi`."""

    ts: float
    gpu_util_pct: float | None = None
    sm_clock_mhz: float | None = None
    power_w: float | None = None
    temp_c: float | None = None


def _parse_optional_float(raw: str) -> float | None:
    s = raw.strip()
    if not s or s.startswith("[") or s.upper() in ("N/A", "NA", "NONE", "NOT SUPPORTED"):
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def parse_nvidia_smi_timestamp(raw: str) -> float | None:
    """Parse an `nvidia-smi` CSV timestamp string (`YYYY/MM/DD HH:MM:SS.fff`) to epoch seconds."""
    s = raw.strip()
    if not s:
        return None
    for fmt in ("%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.datetime.strptime(s, fmt).timestamp()
        except ValueError:
            continue
    return None


def parse_nvidia_smi_csv_line(
    line: str,
    *,
    ts_override: float | None = None,
) -> TelemetrySample | None:
    """Parse one `nvidia-smi --query-gpu=timestamp,utilization.gpu,clocks.current.sm,power.draw,temperature.gpu` CSV line."""
    text = line.strip()
    if not text:
        return None
    parts = [p.strip() for p in text.split(",")]
    if len(parts) < 5:
        return None
    ts = ts_override if ts_override is not None else parse_nvidia_smi_timestamp(parts[0])
    if ts is None:
        return None
    return TelemetrySample(
        ts=float(ts),
        gpu_util_pct=_parse_optional_float(parts[1]),
        sm_clock_mhz=_parse_optional_float(parts[2]),
        power_w=_parse_optional_float(parts[3]),
        temp_c=_parse_optional_float(parts[4]),
    )


def slice_telemetry_samples(
    samples: Sequence[TelemetrySample],
    start_ts: float,
    end_ts: float,
) -> list[TelemetrySample]:
    """Return samples whose timestamp falls within `[start_ts, end_ts]`."""
    return [s for s in samples if start_ts <= s.ts <= end_ts]


def summarize_telemetry_samples(samples: Sequence[TelemetrySample]) -> dict[str, Any]:
    """Aggregate mean/min/max for GPU util, SM clock, power, and temperature."""

    def _agg(values: list[float]) -> dict[str, float | None]:
        if not values:
            return {"mean": None, "min": None, "max": None}
        return {
            "mean": statistics.fmean(values),
            "min": min(values),
            "max": max(values),
        }

    return {
        "sample_count": len(samples),
        "gpu_util_pct": _agg([s.gpu_util_pct for s in samples if s.gpu_util_pct is not None]),
        "sm_clock_mhz": _agg([s.sm_clock_mhz for s in samples if s.sm_clock_mhz is not None]),
        "power_w": _agg([s.power_w for s in samples if s.power_w is not None]),
        "temp_c": _agg([s.temp_c for s in samples if s.temp_c is not None]),
    }


class GpuTelemetrySampler:
    """Persistent `nvidia-smi -lms 500` subprocess sampler (1 process per arm, 2 Hz)."""

    def __init__(self, interval_ms: int = DEFAULT_TELEMETRY_INTERVAL_MS) -> None:
        self.interval_ms = max(int(interval_ms), 50)
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._samples: list[TelemetrySample] = []

    def start(self) -> bool:
        """Spawn the persistent `nvidia-smi` subprocess; returns False if unavailable."""
        cmd = [
            "nvidia-smi",
            "--query-gpu=timestamp,utilization.gpu,clocks.current.sm,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
            "-lms",
            str(self.interval_ms),
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except OSError:
            self._proc = None
            return False

        def _reader() -> None:
            proc = self._proc
            if proc is None or proc.stdout is None:
                return
            try:
                for line in proc.stdout:
                    now_ts = time.monotonic()
                    sample = parse_nvidia_smi_csv_line(line, ts_override=now_ts)
                    if sample is not None:
                        with self._lock:
                            self._samples.append(sample)
            except (OSError, ValueError):
                pass

        self._thread = threading.Thread(target=_reader, daemon=True)
        self._thread.start()
        return True

    def stop(self) -> list[TelemetrySample]:
        """Terminate `nvidia-smi` cleanly and return all collected samples."""
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._lock:
            return list(self._samples)

    def samples(self) -> list[TelemetrySample]:
        with self._lock:
            return list(self._samples)


def effective_depths(
    depths: Sequence[int],
    *,
    max_context: int | None,
    gen: int,
    gen_long: int,
) -> tuple[int, ...]:
    """Auto-cap depths to `max_context - max(gen_long, gen)` when max_context is set."""
    if not depths:
        return ()
    reserve = max(gen_long, gen, 1)
    out: list[int] = []
    for d in depths:
        if d <= 0:
            raise ValueError(f"depth must be positive, got {d}")
        capped = d
        if max_context is not None:
            limit = max_context - reserve
            if limit <= 0:
                raise ValueError(
                    f"max_context ({max_context}) must exceed generation reserve ({reserve})"
                )
            capped = min(d, limit)
        if capped not in out:
            out.append(capped)
    return tuple(out)


def depth_label(depth: int) -> str:
    """Canonical short label for a depth (e.g. 8192 -> '8k', 7680 -> '7680')."""
    if depth >= 1024 and depth % 1024 == 0:
        return f"{depth // 1024}k"
    return str(depth)


def measure_path_size_bytes(path: pathlib.Path) -> int:
    """Return total regular-file bytes for a file or directory tree."""
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            fp = pathlib.Path(root) / name
            try:
                if fp.is_file() and not fp.is_symlink():
                    total += fp.stat().st_size
            except OSError:
                continue
    return total


def estimate_model_size_gib(
    paths: Sequence[pathlib.Path],
    override_gib: float | None = None,
) -> float:
    """Estimate per-engine model footprint in GiB (max across provided paths)."""
    if override_gib is not None:
        if not math.isfinite(override_gib) or override_gib < 0.0:
            raise ValueError(f"model_size_gib must be finite and >= 0, got {override_gib}")
        return float(override_gib)
    sizes = [measure_path_size_bytes(p) for p in paths if p is not None]
    if not sizes:
        return 0.0
    return max(sizes) / float(1 << 30)


def resolve_mode(mode: str, model_size_gib: float, dual_limit_gib: float) -> str:
    """Select 'dual' or 'swap' from requested mode and per-engine model size."""
    if mode in ("dual", "swap"):
        return mode
    if mode != "auto":
        raise ValueError(f"mode must be 'auto', 'dual', or 'swap', got {mode!r}")
    return "dual" if model_size_gib <= dual_limit_gib else "swap"


def resolve_split_phases(split_phases: str, ref_api: str, resolved_mode: str) -> bool:
    """Decide whether dual-resident mode splits into separate speed (slots=1) and batch phases."""
    if split_phases not in ("auto", "always", "never"):
        raise ValueError(
            f"split_phases must be 'auto', 'always', or 'never', got {split_phases!r}"
        )
    if resolved_mode != "dual":
        return False
    if split_phases == "always":
        return True
    if split_phases == "never":
        return False
    return ref_api == "llama"


def read_ids(path: pathlib.Path) -> list[int]:
    """Read little-endian int32 token IDs from a binary `.i32` file."""
    raw = path.read_bytes()
    if len(raw) < 4 or len(raw) % 4 != 0:
        raise ValueError(f"{path}: expected non-empty int32 binary file, got {len(raw)} bytes")
    return list(struct.unpack(f"<{len(raw) // 4}i", raw))


def sha256_file(path: pathlib.Path) -> str:
    """Return lowercase hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def sha256_ids(ids: Sequence[int]) -> str:
    """Return lowercase hex SHA-256 digest of little-endian int32 token IDs."""
    return hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()


def validate_resume_provenance(
    saved: Any,
    current: dict[str, Any],
) -> None:
    """Strictly verify that a persisted checkpoint matches current provenance/workload."""
    if not isinstance(saved, dict) or not saved:
        raise ResumeProvenanceError(
            "cannot --resume: persisted checkpoint has no provenance metadata"
        )
    all_keys = sorted(set(saved.keys()) | set(current.keys()))
    mismatches: list[str] = []
    for key in all_keys:
        if key not in saved:
            mismatches.append(f"{key}: missing in checkpoint (current={current[key]!r})")
        elif key not in current:
            mismatches.append(f"{key}: unexpected in checkpoint (saved={saved[key]!r})")
        elif saved[key] != current[key]:
            mismatches.append(f"{key}: saved={saved[key]!r} != current={current[key]!r}")
    if mismatches:
        raise ResumeProvenanceError(
            f"cannot --resume: provenance/workload mismatch ({'; '.join(mismatches)})"
        )


def _is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(
        exc.reason, (TimeoutError, socket.timeout)
    ):
        return True
    return False


def _remaining_block_timeout(
    *,
    request_timeout_s: float,
    block_deadline: float | None,
    block_started: float,
    block_timeout_s: float,
    block_idx: int,
    blocks_completed: int = 0,
    phase: str | None = None,
    context: str = "",
) -> float:
    """Return effective timeout for the next request, or raise BlockTimeoutError if expired."""
    if block_deadline is None:
        return request_timeout_s
    now = time.monotonic()
    remaining = block_deadline - now
    if remaining <= 0.0:
        elapsed = now - block_started
        phase_str = f" phase={phase}" if phase else ""
        ctx_str = f" ({context})" if context else ""
        raise BlockTimeoutError(
            f"block {block_idx}{phase_str} exceeded --block-timeout {block_timeout_s:.1f}s "
            f"(elapsed {elapsed:.1f}s{ctx_str}); {blocks_completed} completed block(s) persisted",
            block_idx=block_idx,
            timeout_s=block_timeout_s,
            elapsed_s=elapsed,
            blocks_completed=blocks_completed,
            phase=phase,
        )
    return min(request_timeout_s, remaining)


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _wait_http_200(
    url: str,
    *,
    timeout_s: float,
    poll_alive: Callable[[], bool],
    label: str,
) -> float:
    started = time.monotonic()
    deadline = started + timeout_s
    while time.monotonic() < deadline:
        if not poll_alive():
            raise RuntimeError(f"{label} exited before becoming ready")
        try:
            req = urllib.request.Request(url, method="GET")
            with OPENER.open(req, timeout=5.0) as resp:
                if resp.status == 200:
                    return time.monotonic() - started
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.25)
    raise RuntimeError(f"{label} was not ready within {timeout_s:.0f}s ({url})")


def post_json(
    base: str,
    path: str,
    body: dict[str, Any],
    *,
    timeout_s: float = 3600.0,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(
        base.rstrip("/") + path,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    with OPENER.open(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def verify_llama_cache_n(reply: dict[str, Any], *, context: str) -> None:
    """Enforce timings.cache_n == 0 on every llama-server response."""
    timings = reply.get("timings")
    if isinstance(timings, dict) and "cache_n" in timings:
        cache_n = timings["cache_n"]
        if cache_n != 0:
            raise CacheViolationError(
                f"llama-server cache violation ({context}): timings.cache_n={cache_n} (expected 0)"
            )


def verify_openai_cached_tokens(reply: dict[str, Any], *, context: str) -> None:
    """Enforce usage.prompt_tokens_details.cached_tokens == 0 on OpenAI-API servers."""
    usage = reply.get("usage")
    if isinstance(usage, dict):
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict) and "cached_tokens" in details:
            cached = details["cached_tokens"]
            if cached:
                raise CacheViolationError(
                    f"OpenAI-API cache violation ({context}): "
                    f"usage.prompt_tokens_details.cached_tokens={cached} (expected 0)"
                )


def complete(
    api: str,
    base: str,
    model: str,
    prompt: list[int],
    gen: int,
    *,
    probs: bool = False,
    need_tokens: bool = False,
    need_margins: bool = False,
    ignore_eos: bool = False,
    timeout_s: float = 3600.0,
    context_label: str = "",
    check_cache: bool = True,
) -> dict[str, Any]:
    """Send one greedy completion request and return wall time, count, tokens, margins.

    `need_tokens` requests generated token IDs without requiring top-2 logprob margins;
    `need_margins` (or legacy `probs=True`) additionally requests top-2 logprobs for
    near-tie margin checks (used only in untimed solo passes, never timed llama batch cells).
    """
    want_margins = bool(probs or need_margins)
    want_tokens = bool(probs or need_tokens or want_margins)
    started = time.monotonic()
    if api == "llmp":
        req_id = uuid.uuid4().hex
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "max_tokens": gen,
            "temperature": 0,
            "return_tokens_as_token_ids": True,
        }
        if ignore_eos:
            body["ignore_eos"] = True
        if want_margins:
            body["logprobs"] = 2
        elif want_tokens:
            body["logprobs"] = 1
        reply = post_json(
            base,
            "/v1/completions",
            body,
            timeout_s=timeout_s,
            extra_headers={"X-Request-Id": req_id},
        )
        wall = time.monotonic() - started
        if check_cache:
            verify_openai_cached_tokens(reply, context=context_label or f"gen={gen}")
        choice = reply["choices"][0]
        tokens: list[int] | None = None
        margins: list[float] | None = None
        if want_tokens:
            lp = choice["logprobs"]
            tokens = [int(str(t).removeprefix("token_id:")) for t in lp["tokens"]]
            if want_margins:
                margins = []
                for top in lp["top_logprobs"]:
                    values = sorted(top.values(), reverse=True)
                    margins.append(values[0] - values[1] if len(values) > 1 else float("inf"))
        count = int(reply["usage"]["completion_tokens"])
        return {
            "wall": wall,
            "count": count,
            "tokens": tokens,
            "margins": margins,
            "finish": choice.get("finish_reason"),
            "request_id": req_id,
        }

    if api == "llama":
        body = {
            "prompt": prompt,
            "n_predict": gen,
            "temperature": 0,
            "top_k": 1,
            "cache_prompt": False,
            "return_tokens": True,
        }
        if ignore_eos:
            body["ignore_eos"] = True
        if want_margins:
            body["n_probs"] = 2
        reply = post_json(base, "/completion", body, timeout_s=timeout_s)
        wall = time.monotonic() - started
        verify_llama_cache_n(reply, context=context_label or f"gen={gen}")
        tokens = reply.get("tokens")
        margins = None
        if want_margins:
            margins = []
            for step in reply["completion_probabilities"]:
                values = sorted((t["logprob"] for t in step["top_logprobs"]), reverse=True)
                margins.append(values[0] - values[1] if len(values) > 1 else float("inf"))
        return {
            "wall": wall,
            "count": int(reply["tokens_predicted"]),
            "tokens": tokens,
            "margins": margins,
            "timings": reply.get("timings"),
            "finish": reply.get("stop_type"),
        }

    raise ValueError(f"unsupported api: {api!r}")


def together(
    api: str,
    base: str,
    model: str,
    prompts: list[list[int]],
    gen: int,
    *,
    probs: bool = False,
    need_tokens: bool = False,
    need_margins: bool = False,
    ignore_eos: bool = False,
    timeout_s: float = 3600.0,
    context_label: str = "",
) -> tuple[float, list[dict[str, Any]]]:
    """Release all prompts concurrently via a thread barrier; return (wall_s, results)."""
    results: list[dict[str, Any] | None] = [None] * len(prompts)
    errors: list[BaseException] = []
    barrier = threading.Barrier(len(prompts))

    def worker(idx: int) -> None:
        try:
            barrier.wait()
            results[idx] = complete(
                api,
                base,
                model,
                prompts[idx],
                gen,
                probs=probs,
                need_tokens=need_tokens,
                need_margins=need_margins,
                ignore_eos=ignore_eos,
                timeout_s=timeout_s,
                context_label=f"{context_label}[{idx}]",
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(prompts))]
    started = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - started
    if errors:
        raise errors[0]
    return wall, [r for r in results if r is not None]


def _check_parting(
    mine: list[int],
    ref_tokens: list[int],
    ref_margins: list[float],
    near_tie_margin: float,
) -> dict[str, Any]:
    part = next(
        (k for k in range(min(len(mine), len(ref_tokens))) if mine[k] != ref_tokens[k]),
        None,
    )
    if part is None and len(mine) != len(ref_tokens):
        part = min(len(mine), len(ref_tokens))
    margin = ref_margins[part] if part is not None and part < len(ref_margins) else None
    return {
        "equal": part is None,
        "parts_at": part,
        "solo_margin": margin,
        "near_tie": part is not None and margin is not None and margin < near_tie_margin,
    }


def warmup_engine(
    api: str,
    base: str,
    model: str,
    ids: list[int],
    depths: Sequence[int],
    prompt_len: int,
    *,
    cells: Sequence[int] = (),
    timeout_s: float = 3600.0,
) -> None:
    """Warm up prefill, 1-slot decode, and batched decode graphs before timed arms."""
    warm_lengths: list[int] = list(depths)
    if prompt_len > 0 and prompt_len not in warm_lengths:
        warm_lengths.append(prompt_len)
    for length in warm_lengths:
        if len(ids) < length:
            raise ValueError(f"not enough token IDs ({len(ids)}) for warmup depth {length}")
        complete(
            api,
            base,
            model,
            ids[-length:],
            4,
            probs=False,
            timeout_s=timeout_s,
            context_label=f"warmup_{length}",
            check_cache=False,
        )
    batch_prompt = min(prompt_len if prompt_len > 0 else 64, 64)
    if batch_prompt > 0 and len(ids) >= batch_prompt:
        import concurrent.futures

        for c in sorted({int(x) for x in cells if int(x) > 1}):
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                futs = []
                for j in range(c):
                    start = max(0, len(ids) - batch_prompt - (c * 10 + j) * 17)
                    futs.append(
                        ex.submit(
                            complete,
                            api,
                            base,
                            model,
                            ids[start : start + batch_prompt],
                            4,
                            probs=False,
                            timeout_s=timeout_s,
                            context_label=f"warmup_c{c}_{j}",
                            check_cache=False,
                        )
                    )
                for f in futs:
                    f.result()


_NONCE_SPEED_1_RE = re.compile(r"^d(\d+)_r(\d+)_1$")
_NONCE_SPEED_GEN_RE = re.compile(r"^d(\d+)_r(\d+)_gen(\d+)$")
_NONCE_BATCH_1_RE = re.compile(r"^c(\d+)_1_(\d+)$")
_NONCE_BATCH_GEN_RE = re.compile(r"^c(\d+)_gen_(\d+)$")


class PromptNonceAllocator:
    """Stateless/schedule-derived bijective nonce prefix encoder for `--unique-prompts`.

    Encodes `(block_idx, arm_rep, tag)` densely into a base-`len(pool)` prefix
    of distinct corpus token IDs (LSB-first).

    - When constructed with the run's schedule (`depths`, `cells`, `repeats`,
      `gen`), known schedule tags map densely into `[0, num_tags * arm_reps *
      blocks)` with cell/slot/repeat varying fastest so even 2-token prompts on
      a 4096-ID pool or 4-token prompts on a 256-ID pool never overflow and
      distinct cells differ in the very first tokens on a 2-ID pool.
    - When called statelessly without a schedule (`key_to_index`), standard
      power-of-two depths/gens and batch cells pack into <= 24 bits (2 tokens
      on a 4096-ID pool, 4 tokens on a 256-ID pool) with `cell`/`repeat` in
      bits 0..2 so C1 vs C4 differs in token 0 even on a 2-ID pool.
    - Because the mapping is deterministic and bijective:
      - Paired ref and cand arms receive identical prompts.
      - `--resume` at block `k > 0` produces byte-identical prompts to block `k`
        of an uninterrupted run.
      - Distinct `(block_idx, arm_rep, tag)` keys never collide.
    """

    _KEY_BITS = 60

    def __init__(
        self,
        pool: Sequence[int],
        *,
        depths: Sequence[int] = (),
        cells: Sequence[int] = (),
        repeats: int = 0,
        gen: int = 0,
        gen_long: int = 0,
        arm_reps: int = 2,
    ) -> None:
        self.pool: list[int] = list(pool)
        if len(self.pool) < 2:
            raise ValueError(
                "unique-prompts nonce allocator requires at least 2 distinct corpus "
                f"token IDs (got {len(self.pool)})"
            )
        p_len = len(self.pool)
        self._arm_reps: int = max(1, int(arm_reps))
        self._tag_to_slot: dict[str, int] = {}
        schedule_tags: list[str] = []
        sorted_cells = sorted({int(c) for c in cells if int(c) > 0})
        if sorted_cells:
            max_cell = max(sorted_cells)
            # Vary cell fastest so distinct cells (e.g. C1 vs C4) differ in
            # the lowest-order prefix tokens even on a 2-ID corpus.
            for phase in ("1", "gen"):
                for stream_i in range(max_cell):
                    for cell in sorted_cells:
                        if stream_i < cell:
                            schedule_tags.append(f"c{cell}_{phase}_{stream_i}")
        sorted_depths = sorted({int(d) for d in depths if int(d) > 0})
        if sorted_depths and repeats > 0:
            depth_phases: list[str] = ["1", f"gen{int(gen)}"]
            if int(gen_long) > int(gen):
                depth_phases.append(f"gen{int(gen_long)}")
            for phase in depth_phases:
                for r in range(int(repeats)):
                    for depth in sorted_depths:
                        schedule_tags.append(f"d{depth}_r{r}_{phase}")
        for slot, tag in enumerate(schedule_tags):
            self._tag_to_slot[tag] = slot
        self._sched_cap: int = len(self._tag_to_slot) * self._arm_reps * 1024
        w = 1
        cap = p_len
        target = (1 << self._KEY_BITS) + self._sched_cap
        while cap < target:
            w += 1
            cap *= p_len
        self.width: int = w

    @classmethod
    def from_ids(
        cls,
        ids: Sequence[int],
        max_pool: int = 4096,
        *,
        depths: Sequence[int] = (),
        cells: Sequence[int] = (),
        repeats: int = 0,
        gen: int = 0,
        gen_long: int = 0,
        arm_reps: int = 2,
    ) -> "PromptNonceAllocator":
        pool: list[int] = []
        seen: set[int] = set()
        for tid in ids:
            if tid not in seen:
                seen.add(tid)
                pool.append(tid)
                if len(pool) >= max_pool:
                    break
        return cls(
            pool,
            depths=depths,
            cells=cells,
            repeats=repeats,
            gen=gen,
            gen_long=gen_long,
            arm_reps=arm_reps,
        )

    @staticmethod
    def _pow2_exp(val: int, max_exp: int) -> int | None:
        if val > 0 and (val & (val - 1)) == 0:
            exp = val.bit_length() - 1
            if exp <= max_exp:
                return exp
        return None

    @staticmethod
    def key_to_index(*, block_idx: int, arm_rep: int, tag: str) -> int:
        """Pure stateless dense injection from `(block_idx, arm_rep, tag)` to `[0, 2^60)`."""
        if not (0 <= block_idx < 1024):
            raise ValueError(f"block_idx out of range for nonce encoding: {block_idx}")
        if not (0 <= arm_rep < 8):
            raise ValueError(f"arm_rep out of range for nonce encoding: {arm_rep}")
        m = _NONCE_SPEED_1_RE.match(tag)
        if m is not None:
            depth, r = int(m.group(1)), int(m.group(2))
            if not (0 <= depth < (1 << 20)):
                raise ValueError(f"depth/cell out of range for nonce encoding: {depth}")
            if not (0 <= r < 1024):
                raise ValueError(f"repeat/stream out of range for nonce encoding: {r}")
            d_exp = PromptNonceAllocator._pow2_exp(depth, 31)
            if d_exp is not None and r < 8 and arm_rep < 2:
                # 22 bits: fits in 2 tokens on 4096-ID pool and 4 tokens on 256-ID pool.
                return r | (0 << 3) | (arm_rep << 6) | (d_exp << 7) | (block_idx << 12)
            return (
                (r & 0x7)
                | (4 << 3)
                | (arm_rep << 6)
                | (block_idx << 9)
                | ((r >> 3) << 19)
                | (depth << 26)
            )
        m = _NONCE_SPEED_GEN_RE.match(tag)
        if m is not None:
            depth, r, gen_n = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if not (0 <= depth < (1 << 20)):
                raise ValueError(f"depth/cell out of range for nonce encoding: {depth}")
            if not (0 <= r < 1024):
                raise ValueError(f"repeat/stream out of range for nonce encoding: {r}")
            if not (0 <= gen_n < (1 << 14)):
                raise ValueError(f"gen_n out of range for nonce encoding: {gen_n}")
            d_exp = PromptNonceAllocator._pow2_exp(depth, 31)
            g_exp = PromptNonceAllocator._pow2_exp(gen_n, 15)
            if d_exp is not None and g_exp is not None and r < 8 and arm_rep < 2 and block_idx < 256:
                # 24 bits: fits in 2 tokens on 4096-ID pool and 4 tokens on 256-ID pool.
                return (
                    r
                    | (1 << 3)
                    | (arm_rep << 6)
                    | (d_exp << 7)
                    | (g_exp << 12)
                    | (block_idx << 16)
                )
            return (
                (r & 0x7)
                | (5 << 3)
                | (arm_rep << 6)
                | (block_idx << 9)
                | ((r >> 3) << 19)
                | (gen_n << 26)
                | (depth << 40)
            )
        m = _NONCE_BATCH_1_RE.match(tag)
        is_gen = False
        if m is None:
            m = _NONCE_BATCH_GEN_RE.match(tag)
            is_gen = m is not None
        if m is not None:
            cell, stream_i = int(m.group(1)), int(m.group(2))
            if not (0 <= cell < (1 << 20)):
                raise ValueError(f"depth/cell out of range for nonce encoding: {cell}")
            if not (0 <= stream_i < 1024):
                raise ValueError(f"repeat/stream out of range for nonce encoding: {stream_i}")
            if cell < 16 and stream_i < 16 and arm_rep < 2:
                # 22 bits with cell_lo in bits 0..2 so C1 vs C4 differs in token 0
                # even on a 2-ID corpus.
                kind = 3 if is_gen else 2
                return (
                    (cell & 0x7)
                    | (kind << 3)
                    | (((cell >> 3) & 0x1) << 6)
                    | (stream_i << 7)
                    | (arm_rep << 11)
                    | (block_idx << 12)
                )
            return (
                (cell & 0x7)
                | (6 << 3)
                | ((1 if is_gen else 0) << 6)
                | (arm_rep << 7)
                | (block_idx << 10)
                | (stream_i << 20)
                | ((cell >> 3) << 30)
            )
        # Extensibility fallback for non-standard tags: kind=7 + 18-bit hash in
        # low 32 bits for block_idx < 256 (fits in 4 tokens on 256-ID pool).
        h = int.from_bytes(
            hashlib.sha256(f"{block_idx}:{arm_rep}:{tag}".encode("utf-8")).digest()[:4],
            "little",
        ) & ((1 << 18) - 1)
        block_lo = block_idx & 0xFF
        block_hi = (block_idx >> 8) & 0x3
        return (
            (h & 0x7)
            | (7 << 3)
            | (arm_rep << 6)
            | (block_lo << 9)
            | ((h >> 3) << 17)
            | (block_hi << 32)
        )

    def _resolve_index(self, *, block_idx: int, arm_rep: int, tag: str) -> int:
        if self._tag_to_slot:
            if not (0 <= block_idx < 1024):
                raise ValueError(f"block_idx out of range for nonce encoding: {block_idx}")
            if not (0 <= arm_rep < self._arm_reps):
                raise ValueError(f"arm_rep out of range for nonce encoding: {arm_rep}")
            slot = self._tag_to_slot.get(tag)
            if slot is not None:
                num_tags = len(self._tag_to_slot)
                return slot + num_tags * (arm_rep + self._arm_reps * block_idx)
        return self._sched_cap + self.key_to_index(
            block_idx=block_idx, arm_rep=arm_rep, tag=tag
        )

    def encode_index(self, prompt: list[int], idx: int) -> list[int]:
        if not prompt:
            return prompt
        p_len = len(self.pool)
        eff_width = min(len(prompt), self.width)
        prefix: list[int] = []
        rem = idx
        for pos in range(eff_width):
            digit = rem % p_len
            rem //= p_len
            # Offset each position bijectively so idx=0 differs from prompt[:eff_width].
            prefix.append(self.pool[(digit + pos + 1) % p_len])
        if rem != 0:
            raise ValueError(
                f"nonce index {idx} overflowed width {eff_width} for prompt of length "
                f"{len(prompt)} (pool={p_len})"
            )
        return [*prefix, *prompt[eff_width:]]

    def apply(self, prompt: list[int], *, block_idx: int, arm_rep: int, tag: str) -> list[int]:
        if not prompt:
            return prompt
        idx = self._resolve_index(block_idx=block_idx, arm_rep=arm_rep, tag=tag)
        return self.encode_index(prompt, idx)


def run_arm_workload(
    *,
    api: str,
    base: str,
    model: str,
    ids: list[int],
    cfg: BenchConfig,
    depths: Sequence[int],
    arm_label: str,
    run_speed: bool = True,
    run_batch: bool = True,
    telemetry_factory: Callable[[], GpuTelemetrySampler] | None = None,
    telemetry_samples_out: dict[str, list[TelemetrySample]] | None = None,
    block_deadline: float | None = None,
    block_started: float | None = None,
    block_idx: int = 0,
    arm_rep: int = 0,
    blocks_completed: int = 0,
    phase: str | None = None,
    nonce_allocator: PromptNonceAllocator | None = None,
) -> dict[str, Any]:
    """Execute speed and/or batch workloads for a single arm against one running server."""
    started = time.monotonic()
    blk_started = started if block_started is None else block_started
    sampler: GpuTelemetrySampler | None = None
    if cfg.telemetry:
        sampler = telemetry_factory() if telemetry_factory is not None else GpuTelemetrySampler()
        if not sampler.start():
            sampler = None

    block_num = block_idx + 1

    def _budget(ctx: str) -> float:
        return _remaining_block_timeout(
            request_timeout_s=cfg.request_timeout_s,
            block_deadline=block_deadline,
            block_started=blk_started,
            block_timeout_s=cfg.block_timeout_s,
            block_idx=block_num,
            blocks_completed=blocks_completed,
            phase=phase,
            context=ctx,
        )

    def _call_complete(
        prompt_ids: list[int],
        gen_n: int,
        *,
        probs: bool = False,
        need_tokens: bool = False,
        need_margins: bool = False,
        context_label: str,
        check_cache: bool = True,
    ) -> dict[str, Any]:
        req_timeout = _budget(context_label)
        try:
            res = complete(
                api,
                base,
                model,
                prompt_ids,
                gen_n,
                probs=probs,
                need_tokens=need_tokens,
                need_margins=need_margins,
                ignore_eos=cfg.ignore_eos,
                timeout_s=req_timeout,
                context_label=context_label,
                check_cache=check_cache,
            )
        except BaseException as exc:
            if block_deadline is not None and _is_timeout_error(exc):
                elapsed = time.monotonic() - blk_started
                phase_str = f" phase={phase}" if phase else ""
                raise BlockTimeoutError(
                    f"block {block_num}{phase_str} timed out during {context_label} "
                    f"(--block-timeout {cfg.block_timeout_s:.1f}s, elapsed {elapsed:.1f}s); "
                    f"{blocks_completed} completed block(s) persisted",
                    block_idx=block_num,
                    timeout_s=cfg.block_timeout_s,
                    elapsed_s=elapsed,
                    blocks_completed=blocks_completed,
                    phase=phase,
                ) from exc
            raise
        if block_deadline is not None and time.monotonic() >= block_deadline:
            _budget(context_label)
        return res

    def _call_together(
        prompt_list: list[list[int]],
        gen_n: int,
        *,
        probs: bool = False,
        need_tokens: bool = False,
        need_margins: bool = False,
        context_label: str,
    ) -> tuple[float, list[dict[str, Any]]]:
        req_timeout = _budget(context_label)
        try:
            res = together(
                api,
                base,
                model,
                prompt_list,
                gen_n,
                probs=probs,
                need_tokens=need_tokens,
                need_margins=need_margins,
                ignore_eos=cfg.ignore_eos,
                timeout_s=req_timeout,
                context_label=context_label,
            )
        except BaseException as exc:
            if block_deadline is not None and _is_timeout_error(exc):
                elapsed = time.monotonic() - blk_started
                phase_str = f" phase={phase}" if phase else ""
                raise BlockTimeoutError(
                    f"block {block_num}{phase_str} timed out during {context_label} "
                    f"(--block-timeout {cfg.block_timeout_s:.1f}s, elapsed {elapsed:.1f}s); "
                    f"{blocks_completed} completed block(s) persisted",
                    block_idx=block_num,
                    timeout_s=cfg.block_timeout_s,
                    elapsed_s=elapsed,
                    blocks_completed=blocks_completed,
                    phase=phase,
                ) from exc
            raise
        if block_deadline is not None and time.monotonic() >= block_deadline:
            _budget(context_label)
        return res

    cell_windows: dict[str, list[tuple[float, float]]] = {}
    speed_rows: list[dict[str, Any]] = []
    batch_cells: list[dict[str, Any]] = []
    local_allocator: PromptNonceAllocator | None = None
    if cfg.unique_prompts:
        local_allocator = (
            nonce_allocator
            if nonce_allocator is not None
            else PromptNonceAllocator.from_ids(
                ids,
                depths=depths if run_speed else (),
                cells=cfg.cells if run_batch else (),
                repeats=cfg.repeats,
                gen=cfg.gen,
                gen_long=cfg.gen_long,
            )
        )

    def _with_nonce(prompt: list[int], tag: str) -> list[int]:
        if not cfg.unique_prompts or not prompt or local_allocator is None:
            return prompt
        # Pure stateless bijection from (block_idx, arm_rep, tag) to a
        # fixed-width prefix so reference and candidate receive identical
        # prompts, --resume reproduces identical prompts, and distinct keys
        # never collide.
        return local_allocator.apply(
            prompt, block_idx=block_idx, arm_rep=arm_rep, tag=tag
        )

    try:
        if run_speed:
            for depth in depths:
                lbl = depth_label(depth)
                for r in range(cfg.repeats):
                    start_idx = r * STRIDE
                    prompt = ids[start_idx : start_idx + depth]
                    if len(prompt) != depth:
                        raise ValueError(
                            f"not enough token IDs ({len(ids)}) for depth={depth} repeat={r} "
                            f"(need {start_idx + depth})"
                        )
                    t_p0 = time.monotonic()
                    one = _call_complete(
                        _with_nonce(prompt, f"d{depth}_r{r}_1"),
                        1,
                        context_label=f"{arm_label}:speed_d{depth}_r{r}_1",
                    )
                    t_p1 = time.monotonic()
                    cell_windows.setdefault(f"prefill_{lbl}", []).append((t_p0, t_p1))

                    t_d0 = time.monotonic()
                    full = _call_complete(
                        _with_nonce(prompt, f"d{depth}_r{r}_gen{cfg.gen}"),
                        cfg.gen,
                        context_label=f"{arm_label}:speed_d{depth}_r{r}_gen{cfg.gen}",
                    )
                    t_d1 = time.monotonic()
                    decode_tok_s = _safe_rate(full["count"] - 1, full["wall"] - one["wall"])
                    row: dict[str, Any] = {
                        "depth": depth,
                        "repeat": r,
                        "prefill_s": one["wall"],
                        "prefill_tok_s": depth / max(one["wall"], 1e-9),
                        "gen_wall_s": full["wall"],
                        "tokens": full["count"],
                        "decode_tok_s": decode_tok_s,
                        "timings": full.get("timings"),
                    }
                    if cfg.gen_long and cfg.gen_long > cfg.gen:
                        longer = _call_complete(
                            _with_nonce(prompt, f"d{depth}_r{r}_gen{cfg.gen_long}"),
                            cfg.gen_long,
                            context_label=f"{arm_label}:speed_d{depth}_r{r}_gen{cfg.gen_long}",
                        )
                        t_d1 = time.monotonic()
                        slope_dt = longer["wall"] - full["wall"]
                        slope_dtok = longer["count"] - full["count"]
                        row["decode_slope_tok_s"] = _safe_rate(slope_dtok, slope_dt)
                        if row["decode_slope_tok_s"] is None:
                            row["decode_slope_invalid_reason"] = (
                                f"undefined slope: delta_tok={slope_dtok}, delta_t={slope_dt:.6g}s"
                            )
                        row["gen_long_wall_s"] = longer["wall"]
                        row["tokens_long"] = longer["count"]
                    cell_windows.setdefault(f"decode_{lbl}", []).append((t_d0, t_d1))
                    speed_rows.append(row)

        if run_batch and cfg.cells:
            max_cell = max(cfg.cells)
            prompts = [ids[i * STRIDE : i * STRIDE + cfg.prompt] for i in range(max_cell)]
            for i, p in enumerate(prompts):
                if len(p) != cfg.prompt:
                    raise ValueError(
                        f"not enough token IDs ({len(ids)}) for batch prompt[{i}] len={cfg.prompt}"
                    )
            solo = (
                []
                if (cfg.no_solo or cfg.unique_prompts)
                else [
                    _call_complete(
                        p,
                        cfg.gen,
                        need_tokens=True,
                        need_margins=True,
                        context_label=f"{arm_label}:batch_solo_{i}",
                    )
                    for i, p in enumerate(prompts)
                ]
            )
            for cell in cfg.cells:
                p_one = [
                    _with_nonce(prompts[i], f"c{cell}_1_{i}") for i in range(cell)
                ]
                p_gen = [
                    _with_nonce(prompts[i], f"c{cell}_gen_{i}") for i in range(cell)
                ]
                wall1, _ = _call_together(
                    p_one,
                    1,
                    need_tokens=False,
                    need_margins=False,
                    context_label=f"{arm_label}:batch_c{cell}_1",
                )
                t_c0 = time.monotonic()
                wall, results = _call_together(
                    p_gen,
                    cfg.gen,
                    need_tokens=not cfg.no_solo,
                    need_margins=False,
                    context_label=f"{arm_label}:batch_c{cell}_gen{cfg.gen}",
                )
                t_c1 = time.monotonic()
                cell_windows.setdefault(f"c{cell}_decode", []).append((t_c0, t_c1))

                decode_tokens = sum(max(r["count"] - 1, 0) for r in results)
                total_tokens = sum(r["count"] for r in results)
                batch_decode_tok_s = _safe_rate(decode_tokens, wall - wall1)
                cell_solo = (
                    [
                        _call_complete(
                            p_gen[i],
                            cfg.gen,
                            need_tokens=True,
                            need_margins=True,
                            context_label=f"{arm_label}:batch_c{cell}_solo_{i}",
                            check_cache=False,
                        )
                        for i in range(cell)
                    ]
                    if (cfg.unique_prompts and not cfg.no_solo)
                    else solo
                )
                greedy: list[dict[str, Any]] = []
                if cell_solo:
                    for i, r in enumerate(results):
                        info = _check_parting(
                            r["tokens"] or [],
                            cell_solo[i]["tokens"] or [],
                            cell_solo[i]["margins"] or [],
                            cfg.near_tie_margin,
                        )
                        greedy.append({"request": i, **info})
                greedy_ok: bool | None = (
                    all(g["equal"] or g["near_tie"] for g in greedy) if cell_solo else None
                )
                batch_cells.append(
                    {
                        "cell": cell,
                        "prefill_wall_s": wall1,
                        "wall_s": wall,
                        "tokens": decode_tokens,
                        "total_tokens": total_tokens,
                        "decode_tok_s": batch_decode_tok_s,
                        "wall_tok_s": _safe_rate(total_tokens, wall),
                        "greedy_ok": greedy_ok,
                        "greedy": greedy,
                    }
                )
    finally:
        collected_samples = sampler.stop() if sampler is not None else []

    arm_result: dict[str, Any] = {
        "arm_label": arm_label,
        "duration_s": time.monotonic() - started,
        "speed": speed_rows,
        "batch": batch_cells,
    }
    if collected_samples:
        arm_telemetry: dict[str, Any] = {}
        for cell_name, windows in cell_windows.items():
            sliced: list[TelemetrySample] = []
            for t0, t1 in windows:
                sliced.extend(slice_telemetry_samples(collected_samples, t0, t1))
            if sliced:
                arm_telemetry[cell_name] = summarize_telemetry_samples(sliced)
                if telemetry_samples_out is not None:
                    telemetry_samples_out.setdefault(cell_name, []).extend(sliced)
        if arm_telemetry:
            arm_result["telemetry"] = arm_telemetry
    return arm_result


def _safe_rate(delta_tok: int, delta_t: float) -> float | None:
    """Return delta_tok / delta_t when both are strictly positive and finite, else None."""
    if delta_tok <= 0 or not math.isfinite(delta_t) or delta_t <= 0.0:
        return None
    rate = float(delta_tok) / float(delta_t)
    return rate if math.isfinite(rate) and rate > 0.0 else None


def _extract_arm_metrics(arm: dict[str, Any], use_slope: bool) -> dict[str, list[float]]:
    """Extract cell_name -> list of observed metric values from one arm."""
    out: dict[str, list[float]] = {}
    for row in arm["speed"]:
        lbl = depth_label(int(row["depth"]))
        prefill_val = row.get("prefill_tok_s")
        if prefill_val is not None:
            fval = float(prefill_val)
            if math.isfinite(fval) and fval > 0.0:
                out.setdefault(f"prefill_{lbl}", []).append(fval)
        dec_key = "decode_slope_tok_s" if (use_slope and "decode_slope_tok_s" in row) else "decode_tok_s"
        dec_val = row.get(dec_key)
        if dec_val is not None:
            fval = float(dec_val)
            if math.isfinite(fval) and fval > 0.0:
                out.setdefault(f"decode_{lbl}", []).append(fval)
    for cell_row in arm["batch"]:
        c = int(cell_row["cell"])
        dec_val = cell_row.get("decode_tok_s")
        if dec_val is not None:
            fval = float(dec_val)
            if math.isfinite(fval) and fval > 0.0:
                out.setdefault(f"c{c}_decode", []).append(fval)
        wall_val = cell_row.get("wall_tok_s")
        if wall_val is not None:
            fval = float(wall_val)
            if math.isfinite(fval) and fval > 0.0:
                out.setdefault(f"c{c}_wall_tok_s", []).append(fval)
    return out


def _cell_specs(depths: Sequence[int], cells: Sequence[int]) -> list[tuple[str, str, str, bool]]:
    """Return ordered list of (name, phase, metric, required)."""
    specs: list[tuple[str, str, str, bool]] = []
    for d in depths:
        lbl = depth_label(d)
        specs.append((f"prefill_{lbl}", "prefill", "throughput", True))
        specs.append((f"decode_{lbl}", "decode", "throughput", True))
    for c in cells:
        specs.append((f"c{c}_decode", "decode", "throughput", True))
    for c in cells:
        specs.append((f"c{c}_wall_tok_s", "wall", "throughput", False))
    return specs


def _is_speed_cell(name: str) -> bool:
    return name.startswith("prefill_") or name.startswith("decode_")


def _extract_arm_cell_strict(
    arm: dict[str, Any],
    name: str,
    use_slope: bool,
    *,
    block_label: str,
) -> tuple[list[float], list[tuple[int, ...]]]:
    """Strictly extract metric values and token-count tuples for `name` from one arm.

    Never silently drops `None` or non-finite samples: raises `MeasurementValidityError`
    when an arm that ran the cell's phase is missing a valid measurement.
    """
    arm_lbl = str(arm.get("arm_label") or arm.get("engine") or "?")
    vals: list[float] = []
    tok_counts: list[tuple[int, ...]] = []
    if _is_speed_cell(name):
        is_prefill = name.startswith("prefill_")
        want_lbl = name.split("_", 1)[1]
        matched = [row for row in arm.get("speed") or [] if depth_label(int(row["depth"])) == want_lbl]
        if not matched:
            raise MeasurementValidityError(
                f"{block_label} {arm_lbl} cell {name}: missing speed row(s)"
            )
        for row in matched:
            if is_prefill:
                raw_val = row.get("prefill_tok_s")
                reason = f"prefill_tok_s={raw_val!r}"
            else:
                dec_key = "decode_slope_tok_s" if (use_slope and "decode_slope_tok_s" in row) else "decode_tok_s"
                raw_val = row.get(dec_key)
                reason = str(row.get("decode_slope_invalid_reason") or f"{dec_key}={raw_val!r}")
                if "tokens" in row:
                    if use_slope and "tokens_long" in row:
                        tok_counts.append((int(row["tokens"]), int(row["tokens_long"])))
                    else:
                        tok_counts.append((int(row["tokens"]),))
            if raw_val is None:
                raise MeasurementValidityError(
                    f"{block_label} {arm_lbl} cell {name}: invalid/missing sample ({reason})"
                )
            fval = float(raw_val)
            if not math.isfinite(fval) or fval <= 0.0:
                raise MeasurementValidityError(
                    f"{block_label} {arm_lbl} cell {name}: non-positive/non-finite sample ({fval!r})"
                )
            vals.append(fval)
        return vals, tok_counts

    # Batch cell: c<N>_decode or c<N>_wall_tok_s
    is_wall = name.endswith("_wall_tok_s")
    cell_num = int(name[1:].split("_", 1)[0])
    matched_b = [row for row in arm.get("batch") or [] if int(row["cell"]) == cell_num]
    if not matched_b:
        raise MeasurementValidityError(
            f"{block_label} {arm_lbl} cell {name}: missing batch row"
        )
    key = "wall_tok_s" if is_wall else "decode_tok_s"
    for row in matched_b:
        raw_val = row.get(key)
        if raw_val is None:
            raise MeasurementValidityError(
                f"{block_label} {arm_lbl} cell {name}: invalid/missing sample ({key}=None)"
            )
        fval = float(raw_val)
        if not math.isfinite(fval) or fval <= 0.0:
            raise MeasurementValidityError(
                f"{block_label} {arm_lbl} cell {name}: non-positive/non-finite sample ({fval!r})"
            )
        vals.append(fval)
        if "tokens" in row and "total_tokens" in row:
            tok_counts.append((int(row["tokens"]), int(row["total_tokens"])))
        elif "tokens" in row:
            tok_counts.append((int(row["tokens"]),))
    return vals, tok_counts


def _build_gate_payload(
    *,
    cfg: BenchConfig,
    depths: Sequence[int],
    completed_blocks: Sequence[dict[str, Any]],
    cells: Sequence[int] | None = None,
) -> tuple[dict[str, Any], dict[str, tuple[list[float], list[float]]]]:
    """Build parity_gate.py payload and raw value lists per cell.

    Enforces strict ABBA measurement validity:
    - Never silently omits `None`/invalid samples or drops a failed block.
    - Refuses unbalanced arm/sample counts within any block (e.g., `[A1]` vs `[B1, B2]`).
    - Verifies matching generated token counts between `llmp` and `ref` in every cell.
    """
    use_slope = bool(cfg.gen_long and cfg.gen_long > cfg.gen)
    effective_cells = cfg.cells if cells is None else cells
    specs = _cell_specs(depths, effective_cells)
    raw_by_cell: dict[str, tuple[list[float], list[float]]] = {
        name: ([], []) for name, _, _, _ in specs
    }
    payload_cells: list[dict[str, Any]] = []
    for name, phase, metric, required in specs:
        phase_key = "speed" if _is_speed_cell(name) else "batch"
        blocks_json: list[dict[str, Any]] = []
        for idx, blk in enumerate(completed_blocks, start=1):
            blk_lbl = f"block {blk.get('block', idx)}"
            llmp_phase_arms = [a for a in blk.get("llmp_arms") or [] if a.get(phase_key)]
            ref_phase_arms = [a for a in blk.get("ref_arms") or [] if a.get(phase_key)]
            if not llmp_phase_arms and not ref_phase_arms:
                # Split-phase checkpointing: this phase has not run yet in this block.
                continue
            if not llmp_phase_arms or not ref_phase_arms or len(llmp_phase_arms) != len(ref_phase_arms):
                raise MeasurementValidityError(
                    f"{blk_lbl} cell {name}: unbalanced ABBA arms "
                    f"(llmp={len(llmp_phase_arms)}, ref={len(ref_phase_arms)})"
                )
            llmp_vals: list[float] = []
            ref_vals: list[float] = []
            llmp_toks: list[tuple[int, ...]] = []
            ref_toks: list[tuple[int, ...]] = []
            for arm in llmp_phase_arms:
                v, t = _extract_arm_cell_strict(arm, name, use_slope, block_label=blk_lbl)
                llmp_vals.extend(v)
                llmp_toks.extend(t)
            for arm in ref_phase_arms:
                v, t = _extract_arm_cell_strict(arm, name, use_slope, block_label=blk_lbl)
                ref_vals.extend(v)
                ref_toks.extend(t)
            if len(llmp_vals) != len(ref_vals) or not llmp_vals:
                raise MeasurementValidityError(
                    f"{blk_lbl} cell {name}: unbalanced sample counts "
                    f"(llmp={len(llmp_vals)}, ref={len(ref_vals)})"
                )
            if llmp_toks and ref_toks and llmp_toks != ref_toks:
                raise MeasurementValidityError(
                    f"{blk_lbl} cell {name}: generated token count mismatch between "
                    f"llmp ({llmp_toks}) and ref ({ref_toks}); pass --ignore-eos or resolve divergence"
                )
            blocks_json.append({"llmp": llmp_vals, "ref": ref_vals})
            raw_by_cell[name][0].extend(llmp_vals)
            raw_by_cell[name][1].extend(ref_vals)
        payload_cells.append(
            {
                "name": name,
                "phase": phase,
                "metric": metric,
                "reference": cfg.reference,
                "required": required,
                "blocks": blocks_json,
            }
        )
    payload: dict[str, Any] = {
        "model": cfg.model,
        "reference": cfg.reference,
        "cells": payload_cells,
    }
    if cfg.equiv_bound is not None:
        payload["equiv_bound"] = cfg.equiv_bound
    return payload, raw_by_cell


def _check_block1_fail_fast(
    *,
    gate_result: pg.GateResult,
    block1_llmp_arms: Sequence[dict[str, Any]],
    fail_fast: float,
) -> list[str]:
    """Return early-stop reasons after Block 1, or [] to continue."""
    if fail_fast <= 0.0:
        return []
    reasons: list[str] = []
    for cell in gate_result.cells:
        if cell.required and cell.ratio is not None and cell.ratio < fail_fast:
            reasons.append(
                f"{cell.name} Block 1 ratio {cell.ratio:.4f}x < fail_fast {fail_fast:.4f}x"
            )
    _ = block1_llmp_arms  # greedy_ok is diagnostic-only (D-085/D-142, owner 2026-11-26)
    return reasons


def _stats(vals: Sequence[float]) -> dict[str, float | None]:
    if not vals:
        return {"mean": None, "std": None, "min": None, "max": None}
    mean = statistics.fmean(vals)
    std = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return {"mean": mean, "std": std, "min": min(vals), "max": max(vals)}


def _format_roofline_telemetry_markdown(
    summary: dict[str, Any],
    *,
    engines: Sequence[str],
) -> list[str]:
    """Format concise 'Roofline & Telemetry' Markdown section when data is present."""
    roofline = summary.get("roofline")
    telemetry = summary.get("telemetry")
    if not roofline and not telemetry:
        return []

    rf_cells = roofline.get("cells", {}) if isinstance(roofline, dict) else {}
    tl_cells = telemetry.get("cells", {}) if isinstance(telemetry, dict) else {}
    ordered_cells: list[str] = []
    for cell in summary.get("cells", []):
        cname = cell["name"]
        if cname in rf_cells or cname in tl_cells:
            ordered_cells.append(cname)
    for cname in list(rf_cells.keys()) + list(tl_cells.keys()):
        if cname not in ordered_cells:
            ordered_cells.append(cname)

    lines: list[str] = ["", "### Roofline & Telemetry", ""]
    if isinstance(roofline, dict):
        hw = roofline.get("hardware", {})
        mdl = roofline.get("model", {})
        if hw:
            lines.append(
                f"- **Hardware:** `{hw.get('gpu_name', 'unknown')}` "
                f"(peak `{hw.get('bw_peak_gb_s', 0.0):.1f} GB/s`, "
                f"sustained `{hw.get('bw_sustained_gb_s', 0.0):.1f} GB/s`, "
                f"BF16 `{hw.get('bf16_tflops', 0.0):.0f}` / "
                f"FP8 `{hw.get('fp8_tflops', 0.0):.0f}` / "
                f"FP4 `{hw.get('fp4_tflops', 0.0):.0f} TFLOPS`)"
            )
        if mdl:
            wb_gb = float(mdl.get("weight_bytes", 0)) / 1e9
            act_b = float(mdl.get("active_params", 0.0)) / 1e9
            kv_kib = float(mdl.get("kv_bytes_per_tok", 0.0)) / 1024.0
            if mdl.get("is_moe"):
                sh_gb = float(mdl.get("shared_weight_bytes", 0)) / 1e9
                ex_gb = float(mdl.get("expert_weight_bytes_total", 0)) / 1e9
                moe_desc = (
                    f" (`{sh_gb:.2f} GB` shared, `{ex_gb:.2f} GB` experts, "
                    f"`E={mdl.get('num_experts', 0)}`, `top_k={mdl.get('top_k', 0)}`)"
                )
            else:
                moe_desc = " (dense)"
            lines.append(
                f"- **Model:** `{wb_gb:.2f} GB` weights{moe_desc}, "
                f"`{act_b:.2f}B` active params, "
                f"`{kv_kib:.1f} KiB/tok` KV (`{mdl.get('kv_encoding', 'f16')}`, "
                f"`{mdl.get('n_kv_layers', 0)}` KV layers)"
            )
            notes = mdl.get("notes") or []
            if notes:
                lines.append(f"- **Roofline notes:** {'; '.join(str(n) for n in notes)}")

    if not ordered_cells:
        return lines

    lines.append("")
    lines.append(
        "| Cell | Engine | Eff. BW / Compute | % Ceiling | GPU Util | SM Clock | Power | Temp |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")

    def _fmt_metric(tl: dict[str, Any] | None, key: str, fmt: str) -> str:
        if not isinstance(tl, dict):
            return "-"
        entry = tl.get(key)
        if not isinstance(entry, dict) or entry.get("mean") is None:
            return "-"
        return fmt.format(entry["mean"])

    for cname in ordered_cells:
        rf_for_cell = rf_cells.get(cname, {})
        tl_for_cell = tl_cells.get(cname, {})
        for eng in engines:
            rf_e = rf_for_cell.get(eng) if isinstance(rf_for_cell, dict) else None
            tl_e = tl_for_cell.get(eng) if isinstance(tl_for_cell, dict) else None
            if rf_e is None and tl_e is None:
                continue
            if isinstance(rf_e, dict) and rf_e.get("phase") == "prefill":
                eff_s = f"{rf_e['eff_tflops']:.1f} TFLOPS"
                prec_lbl = str(rf_e.get("compute_precision", "bf16")).upper()
                pct_s = f"{rf_e['tflops_pct_peak']:.1f}% {prec_lbl}"
            elif isinstance(rf_e, dict) and rf_e.get("phase") == "decode":
                eff_s = f"{rf_e['eff_bw_gb_s']:.1f} GB/s"
                pct_s = f"{rf_e['bw_pct_sustained']:.1f}% sust ({rf_e['bw_pct_peak']:.1f}% pk)"
            else:
                eff_s = "-"
                pct_s = "-"
            util_s = _fmt_metric(tl_e, "gpu_util_pct", "{:.0f}%")
            clk_s = _fmt_metric(tl_e, "sm_clock_mhz", "{:.0f} MHz")
            pwr_s = _fmt_metric(tl_e, "power_w", "{:.1f} W")
            tmp_s = _fmt_metric(tl_e, "temp_c", "{:.0f}°C")
            lines.append(
                f"| `{cname}` | `{eng}` | {eff_s} | {pct_s} | "
                f"{util_s} | {clk_s} | {pwr_s} | {tmp_s} |"
            )
    return lines


def format_markdown_summary(summary: dict[str, Any]) -> str:
    """Format canonical D-142 Markdown summary table."""
    lines: list[str] = []
    lines.append(f"## Fast ABBA Summary: `{summary['model']}` vs `{summary['reference']}`")
    lines.append("")
    split_note = ", split_phases=true" if summary.get("split_phases") else ""
    lines.append(
        f"- **Mode:** `{summary['mode']}` "
        f"(model size `{summary['model_size_gib']:.2f} GiB`, "
        f"dual limit `{summary['dual_limit_gib']:.1f} GiB`{split_note})"
    )
    lines.append(
        f"- **Blocks:** `{summary['blocks_completed']}/{summary['blocks_planned']}` "
        f"(`repeats={summary['config']['repeats']}`, "
        f"`gen={summary['config']['gen']}`, `gen_long={summary['config']['gen_long']}`)"
    )
    lines.append(
        f"- **Controls:** `greedy_ok={str(summary['greedy_ok']).lower()}`, "
        f"`cache_n_violations={summary['cache_n_violations']}`"
    )
    lines.append(f"- **Verdict:** **`{summary['verdict']}`**")
    if summary.get("early_stop_reasons"):
        lines.append("- **Early-stop reasons:**")
        for r in summary["early_stop_reasons"]:
            lines.append(f"  - {r}")
    lines.append("")
    lines.append(
        f"| Cell | Phase | `llmp` mean ± std | `{summary['reference']}` mean ± std | "
        "Ratio (`llmp/ref`) | 95% CI | Spread | Status |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | --- | ---: | --- |")
    for cell in summary["cells"]:
        l_mean = cell["llmp_mean"]
        l_std = cell["llmp_std"]
        r_mean = cell["ref_mean"]
        r_std = cell["ref_std"]
        l_s = f"{l_mean:.2f} ± {l_std:.2f}" if l_mean is not None else "-"
        r_s = f"{r_mean:.2f} ± {r_std:.2f}" if r_mean is not None else "-"
        ratio_s = f"**{cell['ratio']:.4f}×**" if cell["ratio"] is not None else "-"
        ci_s = (
            f"[{cell['ci_low']:.4f}, {cell['ci_high']:.4f}]"
            if cell["ci_low"] is not None and cell["ci_high"] is not None
            else "-"
        )
        spread_s = f"{cell['spread']:.4f}" if cell["spread"] is not None else "-"
        lines.append(
            f"| `{cell['name']}` | {cell['phase']} | {l_s} | {r_s} | "
            f"{ratio_s} | {ci_s} | {spread_s} | `{cell['status']}` |"
        )
    lines.extend(_format_roofline_telemetry_markdown(summary, engines=("llmp", "ref")))
    if summary["parity_gate"]["reasons"]:
        lines.append("")
        lines.append("### Blocking findings (D-142)")
        for reason in summary["parity_gate"]["reasons"]:
            lines.append(f"- {reason}")
    if summary["greedy_failures"]:
        lines.append("")
        lines.append("### Greedy batch failures")
        for fail in summary["greedy_failures"]:
            lines.append(f"- {fail}")
    return "\n".join(lines)


def format_screen_markdown_summary(summary: dict[str, Any]) -> str:
    """Format clean Markdown summary table for an `--llmp-only` screen run."""
    cfg = summary["config"]
    greedy_str = (
        "skipped" if summary["greedy_ok"] is None else str(summary["greedy_ok"]).lower()
    )
    lines: list[str] = [
        f"## LLMP-Only Screen Summary: `{summary['model']}`",
        "",
        f"- **Mode:** `llmp_only` (`skip_speed={str(summary['skip_speed']).lower()}`, "
        f"`skip_batch={str(summary['skip_batch']).lower()}`)",
        f"- **Workload:** `depths={cfg['depths']}`, `cells={cfg['cells']}`, "
        f"`prompt={cfg['prompt']}`, `gen={cfg['gen']}`, `gen_long={cfg['gen_long']}`, "
        f"`repeats={cfg['repeats']}`",
        f"- **Controls:** `greedy_ok={greedy_str}`",
        f"- **Verdict:** **`{summary['verdict']}`**",
        "",
        "| Cell | Phase | `llmp` mean ± std | Min | Max |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for cell in summary["cells"]:
        mean_s = f"{cell['mean']:.2f} ± {cell['std']:.2f}"
        lines.append(
            f"| `{cell['name']}` | {cell['phase']} | {mean_s} | "
            f"{cell['min']:.2f} | {cell['max']:.2f} |"
        )
    lines.extend(_format_roofline_telemetry_markdown(summary, engines=("llmp",)))
    if summary["greedy_failures"]:
        lines.append("")
        lines.append("### Greedy batch failures")
        for fail in summary["greedy_failures"]:
            lines.append(f"- {fail}")
    return "\n".join(lines)


def _build_telemetry_summary(
    samples_by_engine_cell: dict[str, dict[str, list[TelemetrySample]]],
    *,
    interval_ms: int = DEFAULT_TELEMETRY_INTERVAL_MS,
) -> dict[str, Any] | None:
    """Aggregate collected TelemetrySample lists into summary['telemetry']."""
    all_cell_names: list[str] = []
    for eng_cells in samples_by_engine_cell.values():
        for cname in eng_cells:
            if cname not in all_cell_names:
                all_cell_names.append(cname)
    if not all_cell_names:
        return None
    cells_out: dict[str, dict[str, Any]] = {}
    for cname in all_cell_names:
        cell_entry: dict[str, Any] = {}
        for eng, eng_cells in samples_by_engine_cell.items():
            samples = eng_cells.get(cname)
            if samples:
                cell_entry[eng] = summarize_telemetry_samples(samples)
        if cell_entry:
            cells_out[cname] = cell_entry
    if not cells_out:
        return None
    return {
        "sample_interval_ms": interval_ms,
        "cells": cells_out,
    }


def run_llmp_only(
    *,
    cfg: BenchConfig,
    ids: list[int],
    llmp_server: EngineServer,
    out_dir: pathlib.Path,
    artifact_dir: pathlib.Path | None = None,
    kv_encoding: str = "f16",
    hardware_ceilings: HardwareCeilings | None = None,
    telemetry_factory: Callable[[], GpuTelemetrySampler] | None = None,
) -> dict[str, Any]:
    """Run a lightweight single-arm (`llmp_1`) screening pass without a reference server."""
    out_dir.mkdir(parents=True, exist_ok=True)
    depths = (
        ()
        if cfg.skip_speed
        else effective_depths(
            cfg.depths,
            max_context=cfg.max_context,
            gen=cfg.gen,
            gen_long=cfg.gen_long,
        )
    )
    eval_cells = () if cfg.skip_batch else cfg.cells
    run_speed = not cfg.skip_speed and bool(depths)
    run_batch = not cfg.skip_batch and bool(eval_cells)
    if not run_speed and not run_batch:
        raise ValueError(
            "llmp-only screen has no workload to run (both speed and batch skipped/empty)"
        )

    arm_dir = out_dir / "llmp_1"
    arm_dir.mkdir(parents=True, exist_ok=True)
    telemetry_samples: dict[str, list[TelemetrySample]] = {}
    llmp_started = False
    try:
        base = llmp_server.start(arm_dir)
        llmp_started = True
        warmup_engine(
            llmp_server.api,
            base,
            llmp_server.model,
            ids,
            depths if run_speed else (),
            cfg.prompt if run_batch else 0,
            cells=eval_cells if run_batch else (),
            timeout_s=cfg.request_timeout_s,
        )
        arm = run_arm_workload(
            api=llmp_server.api,
            base=base,
            model=llmp_server.model,
            ids=ids,
            cfg=cfg,
            depths=depths,
            arm_label="llmp_1",
            run_speed=run_speed,
            run_batch=run_batch,
            telemetry_factory=telemetry_factory,
            telemetry_samples_out=telemetry_samples,
        )
        arm["engine"] = "llmp"
    finally:
        if llmp_started:
            llmp_server.stop()

    use_slope = bool(cfg.gen_long and cfg.gen_long > cfg.gen)
    raw_metrics = _extract_arm_metrics(arm, use_slope)
    specs = _cell_specs(depths, eval_cells)

    screen_cells: list[dict[str, Any]] = []
    metrics_summary: dict[str, float] = {}
    for name, phase, metric, _required in specs:
        vals = [float(v) for v in raw_metrics.get(name, ())]
        if not vals:
            continue
        st = _stats(vals)
        mean_val = st["mean"]
        assert mean_val is not None
        metrics_summary[name] = mean_val
        screen_cells.append(
            {
                "name": name,
                "phase": phase,
                "metric": metric,
                "mean": mean_val,
                "std": st["std"],
                "min": st["min"],
                "max": st["max"],
                "values": vals,
            }
        )

    greedy_failures: list[str] = []
    greedy_checks: list[bool] = []
    for bcell in arm["batch"]:
        if bcell["greedy_ok"] is not None:
            greedy_checks.append(bool(bcell["greedy_ok"]))
            if bcell["greedy_ok"] is False:
                greedy_failures.append(f"{arm['arm_label']} c{bcell['cell']}")
    greedy_ok: bool | None = (len(greedy_failures) == 0) if greedy_checks else None

    summary: dict[str, Any] = {
        "model": cfg.model,
        "mode": "llmp_only",
        "llmp_only": True,
        "skip_speed": cfg.skip_speed,
        "skip_batch": cfg.skip_batch,
        "blocks_planned": 1,
        "blocks_completed": 1,
        "greedy_ok": greedy_ok,
        "greedy_failures": greedy_failures,
        "verdict": "SCREEN_ONLY",
        "config": {
            "depths": list(depths),
            "cells": list(eval_cells),
            "prompt": cfg.prompt,
            "gen": cfg.gen,
            "gen_long": cfg.gen_long,
            "repeats": cfg.repeats,
            "telemetry": cfg.telemetry,
        },
        "metrics": metrics_summary,
        "cells": screen_cells,
        "arms": [arm],
    }

    geom = inspect_artifact_geometry(artifact_dir, kv_encoding=kv_encoding)
    if geom is not None:
        hw = hardware_ceilings or detect_hardware_ceilings()
        summary["roofline"] = _build_roofline_summary(
            geom=geom,
            hw=hw,
            cfg=cfg,
            depths=depths,
            eval_cells=eval_cells,
            engine_cell_means={"llmp": {k: float(v) for k, v in metrics_summary.items()}},
        )

    tl_summary = _build_telemetry_summary({"llmp": telemetry_samples})
    if tl_summary is not None:
        summary["telemetry"] = tl_summary

    summary.update(metrics_summary)

    (out_dir / "screen_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "screen_summary.md").write_text(
        format_screen_markdown_summary(summary) + "\n", encoding="utf-8"
    )
    return summary


def _merge_split_phase_blocks(
    speed_blocks: Sequence[dict[str, Any]],
    batch_blocks: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Combine per-phase speed and batch blocks into paired block dicts."""
    merged: list[dict[str, Any]] = []
    total_blk = max(len(speed_blocks), len(batch_blocks))
    for i in range(total_blk):
        llmp_arms: list[dict[str, Any]] = []
        ref_arms: list[dict[str, Any]] = []
        if i < len(speed_blocks):
            llmp_arms.extend(speed_blocks[i]["llmp_arms"])
            ref_arms.extend(speed_blocks[i]["ref_arms"])
        if i < len(batch_blocks):
            llmp_arms.extend(batch_blocks[i]["llmp_arms"])
            ref_arms.extend(batch_blocks[i]["ref_arms"])
        merged.append({"block": i + 1, "llmp_arms": llmp_arms, "ref_arms": ref_arms})
    return merged


def _arms_from_blocks(blocks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reconstruct ordered ABBA arms (A, B, B, A per block) from persisted blocks."""
    arms: list[dict[str, Any]] = []
    for blk in blocks:
        llmp_arms = list(blk["llmp_arms"])
        ref_arms = list(blk["ref_arms"])
        if len(llmp_arms) == 2 and len(ref_arms) == 2:
            arms.extend([llmp_arms[0], ref_arms[0], ref_arms[1], llmp_arms[1]])
        else:
            arms.extend(llmp_arms)
            arms.extend(ref_arms)
    return arms


def _validate_persisted_blocks(blocks: Any, *, label: str) -> list[dict[str, Any]]:
    if not isinstance(blocks, list):
        raise ResumeProvenanceError(
            f"cannot --resume: persisted {label} must be a list"
        )
    out: list[dict[str, Any]] = []
    for expected_idx, blk in enumerate(blocks, start=1):
        if (
            not isinstance(blk, dict)
            or blk.get("block") != expected_idx
            or not isinstance(blk.get("llmp_arms"), list)
            or not isinstance(blk.get("ref_arms"), list)
        ):
            raise ResumeProvenanceError(
                f"cannot --resume: corrupt block entry at index {expected_idx} in {label}"
            )
        out.append(
            {
                "block": expected_idx,
                "llmp_arms": list(blk["llmp_arms"]),
                "ref_arms": list(blk["ref_arms"]),
            }
        )
    return out


def _load_resume_state(
    out_dir: pathlib.Path,
    *,
    expected_provenance: dict[str, Any],
    split_phases: bool,
) -> dict[str, Any] | None:
    """Load and strictly validate persisted block state for `--resume`."""
    cp_path = out_dir / "checkpoint.json"
    sum_path = out_dir / "summary.json"
    candidates: list[tuple[int, pathlib.Path, dict[str, Any]]] = []
    for path in (cp_path, sum_path):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ResumeProvenanceError(
                f"cannot --resume: failed to parse {path}: {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise ResumeProvenanceError(
                f"cannot --resume: expected JSON object in {path}"
            )
        has_blocks = (
            ("speed_blocks" in data or "batch_blocks" in data)
            if split_phases
            else ("completed_blocks" in data)
        )
        score = int(data.get("blocks_completed") or 0) if has_blocks else -1
        candidates.append((score, path, data))

    if not candidates:
        return None

    # Prefer the file with the most completed blocks (tie-break: checkpoint.json first).
    candidates.sort(key=lambda item: (item[0], 1 if item[1] == cp_path else 0), reverse=True)
    _, chosen_path, data = candidates[0]

    validate_resume_provenance(data.get("provenance"), expected_provenance)

    cache_n_violations = int(data.get("cache_n_violations") or 0)
    if split_phases:
        if "speed_blocks" not in data or "batch_blocks" not in data:
            raise ResumeProvenanceError(
                f"cannot --resume: {chosen_path} is missing speed_blocks/batch_blocks"
            )
        speed_blocks = _validate_persisted_blocks(data["speed_blocks"], label="speed_blocks")
        batch_blocks = _validate_persisted_blocks(data["batch_blocks"], label="batch_blocks")
        all_arms = _arms_from_blocks(speed_blocks) + _arms_from_blocks(batch_blocks)
        return {
            "source_path": chosen_path,
            "speed_blocks": speed_blocks,
            "batch_blocks": batch_blocks,
            "completed_blocks": _merge_split_phase_blocks(speed_blocks, batch_blocks),
            "all_arms": all_arms,
            "cache_n_violations": cache_n_violations,
        }

    if "completed_blocks" not in data:
        raise ResumeProvenanceError(
            f"cannot --resume: {chosen_path} is missing completed_blocks"
        )
    completed_blocks = _validate_persisted_blocks(
        data["completed_blocks"], label="completed_blocks"
    )
    return {
        "source_path": chosen_path,
        "completed_blocks": completed_blocks,
        "all_arms": _arms_from_blocks(completed_blocks),
        "cache_n_violations": cache_n_violations,
    }


def run_abba(
    *,
    cfg: BenchConfig,
    ids: list[int],
    llmp_server: EngineServer,
    ref_server: EngineServer,
    out_dir: pathlib.Path,
    model_size_gib: float,
    drop_caches_fn: Callable[[], None] | None = None,
    llmp_batch_server: EngineServer | None = None,
    ref_batch_server: EngineServer | None = None,
    artifact_dir: pathlib.Path | None = None,
    kv_encoding: str = "f16",
    hardware_ceilings: HardwareCeilings | None = None,
    telemetry_factory: Callable[[], GpuTelemetrySampler] | None = None,
    resume: bool = False,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute interleaved ABBA (A -> B -> B -> A x N) in dual or swap mode."""
    if not math.isfinite(cfg.block_timeout_s) or cfg.block_timeout_s < 0.0:
        raise ValueError(
            f"block_timeout_s must be finite and >= 0, got {cfg.block_timeout_s}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_mode = resolve_mode(cfg.mode, model_size_gib, cfg.dual_limit_gib)
    split_phases = resolve_split_phases(cfg.split_phases, ref_server.api, resolved_mode)
    depths = (
        ()
        if cfg.skip_speed
        else effective_depths(
            cfg.depths,
            max_context=cfg.max_context,
            gen=cfg.gen,
            gen_long=cfg.gen_long,
        )
    )
    eval_cells = () if cfg.skip_batch else cfg.cells
    run_speed = not cfg.skip_speed and bool(depths)
    run_batch = not cfg.skip_batch and bool(eval_cells)
    if not run_speed and not run_batch:
        raise ValueError(
            "no workload to run (both speed and batch skipped/empty)"
        )

    full_provenance: dict[str, Any] = {
        "model": cfg.model,
        "reference": cfg.reference,
        "mode": resolved_mode,
        "split_phases": split_phases,
        "depths": list(depths),
        "cells": list(eval_cells),
        "prompt": cfg.prompt,
        "gen": cfg.gen,
        "gen_long": cfg.gen_long,
        "repeats": cfg.repeats,
        "max_context": cfg.max_context,
        "no_solo": cfg.no_solo,
        "ignore_eos": cfg.ignore_eos,
        "unique_prompts": cfg.unique_prompts,
        "prompt_schedule": "shared_paired_v4" if cfg.unique_prompts else "corpus_default",
        "skip_speed": cfg.skip_speed,
        "skip_batch": cfg.skip_batch,
        "near_tie_margin": cfg.near_tie_margin,
        "equiv_bound": cfg.equiv_bound,
        "confidence": cfg.confidence,
        "kv_encoding": kv_encoding,
        "ids_sha256": sha256_ids(ids),
    }
    if provenance:
        full_provenance.update(provenance)
    if artifact_dir is not None and "artifact_seal" not in full_provenance:
        full_provenance["artifact_seal"] = compute_artifact_seal(artifact_dir)

    completed_blocks: list[dict[str, Any]] = []
    speed_blocks: list[dict[str, Any]] = []
    batch_blocks: list[dict[str, Any]] = []
    all_arms: list[dict[str, Any]] = []
    telemetry_by_engine: dict[str, dict[str, list[TelemetrySample]]] = {"llmp": {}, "ref": {}}
    early_stopped = False
    early_stop_reasons: list[str] = []
    cache_n_violations = 0
    phase_blocks: dict[str, int] | None = None
    blocks_completed_override: int | None = None
    resumed_from_blocks = 0

    if resume:
        restored = _load_resume_state(
            out_dir,
            expected_provenance=full_provenance,
            split_phases=split_phases,
        )
        if restored is not None:
            all_arms = restored["all_arms"]
            cache_n_violations = restored["cache_n_violations"]
            if split_phases:
                speed_blocks = restored["speed_blocks"]
                batch_blocks = restored["batch_blocks"]
                completed_blocks = restored["completed_blocks"]
                if run_speed and run_batch:
                    resumed_from_blocks = min(len(speed_blocks), len(batch_blocks))
                else:
                    resumed_from_blocks = max(len(speed_blocks), len(batch_blocks))
            else:
                completed_blocks = restored["completed_blocks"]
                resumed_from_blocks = len(completed_blocks)
            print(
                f"[fast_abba] resuming from {restored['source_path'].name}: "
                f"{resumed_from_blocks} completed block(s) loaded (target={cfg.blocks})",
                flush=True,
            )

    nonce_allocator = (
        PromptNonceAllocator.from_ids(
            ids,
            depths=depths,
            cells=eval_cells,
            repeats=cfg.repeats,
            gen=cfg.gen,
            gen_long=cfg.gen_long,
        )
        if cfg.unique_prompts
        else None
    )

    def _run_one_arm(
        engine_key: str,
        srv: EngineServer,
        base: str,
        label: str,
        *,
        run_speed: bool = run_speed,
        run_batch: bool = run_batch,
        block_deadline: float | None = None,
        block_started: float | None = None,
        block_idx: int = 0,
        arm_rep: int = 0,
        blocks_completed: int = 0,
        phase: str | None = None,
    ) -> dict[str, Any]:
        nonlocal cache_n_violations
        try:
            arm = run_arm_workload(
                api=srv.api,
                base=base,
                model=srv.model,
                ids=ids,
                cfg=cfg,
                depths=depths,
                arm_label=label,
                run_speed=run_speed,
                run_batch=run_batch,
                telemetry_factory=telemetry_factory,
                telemetry_samples_out=telemetry_by_engine[engine_key],
                block_deadline=block_deadline,
                block_started=block_started,
                block_idx=block_idx,
                arm_rep=arm_rep,
                blocks_completed=blocks_completed,
                phase=phase,
                nonce_allocator=nonce_allocator,
            )
            arm["engine"] = engine_key
            return arm
        except CacheViolationError:
            cache_n_violations += 1
            raise

    def _write_checkpoint(
        b_idx: int,
        *,
        phase: str | None = None,
        cur_completed: Sequence[dict[str, Any]] | None = None,
        cur_speed_blocks: Sequence[dict[str, Any]] | None = None,
        cur_batch_blocks: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        """Persist completed blocks atomically after each block so timeouts never lose work."""
        blocks_to_save = list(completed_blocks if cur_completed is None else cur_completed)
        if not blocks_to_save:
            return
        cp_payload, cp_raw = _build_gate_payload(
            cfg=cfg, depths=depths, completed_blocks=blocks_to_save, cells=eval_cells
        )
        cp_gate = pg.evaluate_gate(
            cp_payload,
            equiv_bound_override=cfg.equiv_bound,
            confidence=cfg.confidence,
        )
        cp_enriched: list[dict[str, Any]] = []
        for cell_res in cp_gate.cells:
            lv, rv = cp_raw.get(cell_res.name, ([], []))
            ls = _stats(lv)
            rs = _stats(rv)
            entry = cell_res.to_dict()
            entry.update(
                {
                    "llmp_mean": ls["mean"],
                    "llmp_std": ls["std"],
                    "llmp_min": ls["min"],
                    "llmp_max": ls["max"],
                    "ref_mean": rs["mean"],
                    "ref_std": rs["std"],
                    "ref_min": rs["min"],
                    "ref_max": rs["max"],
                }
            )
            cp_enriched.append(entry)
        cp_greedy_failures = [
            f"{a['arm_label']} c{bc['cell']}"
            for a in all_arms
            if a["engine"] == "llmp"
            for bc in a["batch"]
            if bc["greedy_ok"] is False
        ]
        cp_blocks_completed = len(blocks_to_save)
        if split_phases and cur_speed_blocks is not None and cur_batch_blocks is not None:
            if run_speed and run_batch:
                cp_blocks_completed = (
                    min(len(cur_speed_blocks), len(cur_batch_blocks))
                    if cur_batch_blocks
                    else 0
                )
            else:
                cp_blocks_completed = max(len(cur_speed_blocks), len(cur_batch_blocks))
        cp_summary: dict[str, Any] = {
            "model": cfg.model,
            "reference": cfg.reference,
            "mode": resolved_mode,
            "split_phases": split_phases,
            "model_size_gib": model_size_gib,
            "dual_limit_gib": cfg.dual_limit_gib,
            "blocks_planned": cfg.blocks,
            "blocks_completed": cp_blocks_completed,
            "early_stopped": False,
            "early_stop_reasons": [],
            "greedy_ok": len(cp_greedy_failures) == 0,
            "greedy_failures": cp_greedy_failures,
            "cache_n_violations": cache_n_violations,
            "verdict": (
                "QUALIFIED"
                if cp_gate.verdict == "QUALIFIED" and cache_n_violations == 0
                else "NOT_QUALIFIED"
            ),
            "gate_verdict": cp_gate.verdict,
            "provenance": full_provenance,
            "completed_blocks": blocks_to_save,
            "cells": cp_enriched,
            "parity_gate": cp_gate.to_dict(),
            "parity_gate_input": cp_payload,
            "arms": all_arms,
        }
        if split_phases and cur_speed_blocks is not None and cur_batch_blocks is not None:
            cp_summary["speed_blocks"] = list(cur_speed_blocks)
            cp_summary["batch_blocks"] = list(cur_batch_blocks)
            cp_summary["phase_blocks"] = {
                "speed": len(cur_speed_blocks),
                "batch": len(cur_batch_blocks),
            }
        tmp_path = out_dir / "checkpoint.json.tmp"
        tmp_path.write_text(json.dumps(cp_summary, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, out_dir / "checkpoint.json")
        ratios = " ".join(
            f"{c['name']}={c['ratio']:.4f}x({c['status']})"
            if c["ratio"] is not None
            else f"{c['name']}=-({c['status']})"
            for c in cp_enriched
        )
        phase_prefix = f"{phase} " if phase else ""
        print(
            f"[fast_abba] {phase_prefix}block {b_idx}/{cfg.blocks} done: "
            f"verdict={cp_summary['verdict']} {ratios}",
            flush=True,
        )

    def _run_dual_phase(
        *,
        phase_name: str,
        phase_llmp: EngineServer,
        phase_ref: EngineServer,
        run_speed: bool,
        run_batch: bool,
        warm_depths: Sequence[int],
        warm_prompt: int,
        eval_depths: Sequence[int],
        eval_cells: Sequence[int],
        existing_blocks: Sequence[dict[str, Any]] = (),
        on_block_done: Callable[[int, list[dict[str, Any]]], None] | None = None,
    ) -> tuple[list[dict[str, Any]], bool, list[str]]:
        phase_completed: list[dict[str, Any]] = list(existing_blocks)
        if len(phase_completed) >= cfg.blocks:
            return phase_completed, False, []
        llmp_dir = out_dir / f"dual_{phase_name}_llmp"
        ref_dir = out_dir / f"dual_{phase_name}_ref"
        llmp_dir.mkdir(parents=True, exist_ok=True)
        ref_dir.mkdir(parents=True, exist_ok=True)
        llmp_started = False
        ref_started = False
        phase_early_stopped = False
        phase_reasons: list[str] = []
        try:
            llmp_base = phase_llmp.start(llmp_dir)
            llmp_started = True
            ref_base = phase_ref.start(ref_dir)
            ref_started = True

            # Sequential warmup: A then B (zero GPU overlap).
            warmup_engine(
                phase_llmp.api,
                llmp_base,
                phase_llmp.model,
                ids,
                warm_depths,
                warm_prompt,
                cells=eval_cells if run_batch else (),
                timeout_s=cfg.request_timeout_s,
            )
            warmup_engine(
                phase_ref.api,
                ref_base,
                phase_ref.model,
                ids,
                warm_depths,
                warm_prompt,
                cells=eval_cells if run_batch else (),
                timeout_s=cfg.request_timeout_s,
            )

            for b_idx in range(len(phase_completed) + 1, cfg.blocks + 1):
                block_started = time.monotonic()
                block_deadline = (
                    block_started + cfg.block_timeout_s if cfg.block_timeout_s > 0.0 else None
                )
                blk_llmp: list[dict[str, Any]] = []
                blk_ref: list[dict[str, Any]] = []
                blk_arms: list[dict[str, Any]] = []
                for step_idx, engine_key in enumerate(("llmp", "ref", "ref", "llmp"), start=1):
                    label = f"{phase_name}_b{b_idx}_{engine_key}_{step_idx}"
                    arm_rep = 0 if step_idx in (1, 2) else 1
                    if engine_key == "llmp":
                        arm = _run_one_arm(
                            "llmp",
                            phase_llmp,
                            llmp_base,
                            label,
                            run_speed=run_speed,
                            run_batch=run_batch,
                            block_deadline=block_deadline,
                            block_started=block_started,
                            block_idx=b_idx - 1,
                            arm_rep=arm_rep,
                            blocks_completed=len(phase_completed),
                            phase=phase_name,
                        )
                        arm["phase"] = phase_name
                        blk_llmp.append(arm)
                    else:
                        arm = _run_one_arm(
                            "ref",
                            phase_ref,
                            ref_base,
                            label,
                            run_speed=run_speed,
                            run_batch=run_batch,
                            block_deadline=block_deadline,
                            block_started=block_started,
                            block_idx=b_idx - 1,
                            arm_rep=arm_rep,
                            blocks_completed=len(phase_completed),
                            phase=phase_name,
                        )
                        arm["phase"] = phase_name
                        blk_ref.append(arm)
                    blk_arms.append(arm)
                all_arms.extend(blk_arms)
                phase_completed.append(
                    {"block": b_idx, "llmp_arms": blk_llmp, "ref_arms": blk_ref}
                )
                if on_block_done is not None:
                    on_block_done(b_idx, phase_completed)
                if b_idx == 1 and cfg.blocks > 1 and cfg.fail_fast > 0.0:
                    payload_b1, _ = _build_gate_payload(
                        cfg=cfg,
                        depths=eval_depths,
                        completed_blocks=phase_completed,
                        cells=eval_cells,
                    )
                    gate_b1 = pg.evaluate_gate(
                        payload_b1,
                        equiv_bound_override=cfg.equiv_bound,
                        confidence=cfg.confidence,
                    )
                    phase_reasons = _check_block1_fail_fast(
                        gate_result=gate_b1,
                        block1_llmp_arms=blk_llmp,
                        fail_fast=cfg.fail_fast,
                    )
                    if phase_reasons:
                        phase_early_stopped = True
                        break
        finally:
            if ref_started:
                phase_ref.stop()
            if llmp_started:
                phase_llmp.stop()
        return phase_completed, phase_early_stopped, phase_reasons

    if resolved_mode == "dual" and split_phases:
        if run_speed:
            def _on_speed_block(b_idx: int, cur_speed: list[dict[str, Any]]) -> None:
                merged = _merge_split_phase_blocks(cur_speed, batch_blocks)
                _write_checkpoint(
                    b_idx,
                    phase="speed",
                    cur_completed=merged,
                    cur_speed_blocks=cur_speed,
                    cur_batch_blocks=batch_blocks,
                )

            speed_blocks, early_stopped, early_stop_reasons = _run_dual_phase(
                phase_name="speed",
                phase_llmp=llmp_server,
                phase_ref=ref_server,
                run_speed=True,
                run_batch=False,
                warm_depths=depths,
                warm_prompt=0,
                eval_depths=depths,
                eval_cells=(),
                existing_blocks=speed_blocks,
                on_block_done=_on_speed_block,
            )

        if not early_stopped and run_batch:
            def _on_batch_block(b_idx: int, cur_batch: list[dict[str, Any]]) -> None:
                merged = _merge_split_phase_blocks(speed_blocks, cur_batch)
                _write_checkpoint(
                    b_idx,
                    phase="batch",
                    cur_completed=merged,
                    cur_speed_blocks=speed_blocks,
                    cur_batch_blocks=cur_batch,
                )

            batch_blocks, early_stopped, early_stop_reasons = _run_dual_phase(
                phase_name="batch",
                phase_llmp=llmp_batch_server or llmp_server,
                phase_ref=ref_batch_server or ref_server,
                run_speed=False,
                run_batch=True,
                warm_depths=(),
                warm_prompt=cfg.prompt,
                eval_depths=(),
                eval_cells=eval_cells,
                existing_blocks=batch_blocks,
                on_block_done=_on_batch_block,
            )

        completed_blocks = _merge_split_phase_blocks(speed_blocks, batch_blocks)
        total_blk = len(completed_blocks)

        phase_blocks = {"speed": len(speed_blocks), "batch": len(batch_blocks)}
        if run_speed and run_batch:
            blocks_completed_override = (
                min(len(speed_blocks), len(batch_blocks))
                if batch_blocks
                else len(speed_blocks)
            )
        else:
            blocks_completed_override = total_blk
    elif resolved_mode == "dual":
        if len(completed_blocks) < cfg.blocks:
            llmp_dir = out_dir / "dual_llmp"
            ref_dir = out_dir / "dual_ref"
            llmp_dir.mkdir(parents=True, exist_ok=True)
            ref_dir.mkdir(parents=True, exist_ok=True)
            llmp_started = False
            ref_started = False
            try:
                llmp_base = llmp_server.start(llmp_dir)
                llmp_started = True
                ref_base = ref_server.start(ref_dir)
                ref_started = True

                # Sequential warmup: A then B (zero GPU overlap).
                warmup_engine(
                    llmp_server.api,
                    llmp_base,
                    llmp_server.model,
                    ids,
                    depths if run_speed else (),
                    cfg.prompt if run_batch else 0,
                    cells=eval_cells if run_batch else (),
                    timeout_s=cfg.request_timeout_s,
                )
                warmup_engine(
                    ref_server.api,
                    ref_base,
                    ref_server.model,
                    ids,
                    depths if run_speed else (),
                    cfg.prompt if run_batch else 0,
                    cells=eval_cells if run_batch else (),
                    timeout_s=cfg.request_timeout_s,
                )

                for b_idx in range(len(completed_blocks) + 1, cfg.blocks + 1):
                    block_started = time.monotonic()
                    block_deadline = (
                        block_started + cfg.block_timeout_s if cfg.block_timeout_s > 0.0 else None
                    )
                    blk_llmp: list[dict[str, Any]] = []
                    blk_ref: list[dict[str, Any]] = []
                    blk_arms: list[dict[str, Any]] = []
                    for step_idx, engine_key in enumerate(("llmp", "ref", "ref", "llmp"), start=1):
                        label = f"b{b_idx}_{engine_key}_{step_idx}"
                        arm_rep = 0 if step_idx in (1, 2) else 1
                        if engine_key == "llmp":
                            arm = _run_one_arm(
                                "llmp",
                                llmp_server,
                                llmp_base,
                                label,
                                block_deadline=block_deadline,
                                block_started=block_started,
                                block_idx=b_idx - 1,
                                arm_rep=arm_rep,
                                blocks_completed=len(completed_blocks),
                            )
                            blk_llmp.append(arm)
                        else:
                            arm = _run_one_arm(
                                "ref",
                                ref_server,
                                ref_base,
                                label,
                                block_deadline=block_deadline,
                                block_started=block_started,
                                block_idx=b_idx - 1,
                                arm_rep=arm_rep,
                                blocks_completed=len(completed_blocks),
                            )
                            blk_ref.append(arm)
                        blk_arms.append(arm)
                    all_arms.extend(blk_arms)
                    completed_blocks.append(
                        {"block": b_idx, "llmp_arms": blk_llmp, "ref_arms": blk_ref}
                    )
                    _write_checkpoint(b_idx)
                    if b_idx == 1 and cfg.blocks > 1 and cfg.fail_fast > 0.0:
                        payload_b1, _ = _build_gate_payload(
                            cfg=cfg,
                            depths=depths,
                            completed_blocks=completed_blocks,
                            cells=eval_cells,
                        )
                        gate_b1 = pg.evaluate_gate(
                            payload_b1,
                            equiv_bound_override=cfg.equiv_bound,
                            confidence=cfg.confidence,
                        )
                        early_stop_reasons = _check_block1_fail_fast(
                            gate_result=gate_b1,
                            block1_llmp_arms=blk_llmp,
                            fail_fast=cfg.fail_fast,
                        )
                        if early_stop_reasons:
                            early_stopped = True
                            break
            finally:
                if ref_started:
                    ref_server.stop()
                if llmp_started:
                    llmp_server.stop()
    else:
        # Sequential swap mode: one engine at a time, reusing the running
        # server across consecutive same-engine arms (ref->ref within a block
        # and llmp->llmp across block boundaries) and dropping caches once
        # before each engine switch (keeping page cache warm between speed
        # and batch within an arm).
        active_engine: str | None = None
        active_srv: EngineServer | None = None
        active_base = ""
        try:
            for b_idx in range(len(completed_blocks) + 1, cfg.blocks + 1):
                block_started = time.monotonic()
                block_deadline = (
                    block_started + cfg.block_timeout_s if cfg.block_timeout_s > 0.0 else None
                )
                blk_llmp = []
                blk_ref = []
                blk_arms = []
                for step_idx, engine_key in enumerate(("llmp", "ref", "ref", "llmp"), start=1):
                    label = f"b{b_idx}_{engine_key}_{step_idx}"
                    if engine_key != active_engine:
                        _remaining_block_timeout(
                            request_timeout_s=cfg.request_timeout_s,
                            block_deadline=block_deadline,
                            block_started=block_started,
                            block_timeout_s=cfg.block_timeout_s,
                            block_idx=b_idx,
                            blocks_completed=len(completed_blocks),
                            context=f"{label}:start",
                        )
                        if active_srv is not None:
                            active_srv.stop()
                            active_srv = None
                            active_engine = None
                            active_base = ""
                        if drop_caches_fn is not None:
                            drop_caches_fn()
                        srv = llmp_server if engine_key == "llmp" else ref_server
                        arm_dir = out_dir / label
                        arm_dir.mkdir(parents=True, exist_ok=True)
                        active_base = srv.start(arm_dir)
                        active_srv = srv
                        active_engine = engine_key
                        warm_timeout = _remaining_block_timeout(
                            request_timeout_s=cfg.request_timeout_s,
                            block_deadline=block_deadline,
                            block_started=block_started,
                            block_timeout_s=cfg.block_timeout_s,
                            block_idx=b_idx,
                            blocks_completed=len(completed_blocks),
                            context=f"{label}:warmup",
                        )
                        try:
                            warmup_engine(
                                srv.api,
                                active_base,
                                srv.model,
                                ids,
                                depths if run_speed else (),
                                cfg.prompt if run_batch else 0,
                                cells=eval_cells if run_batch else (),
                                timeout_s=warm_timeout,
                            )
                        except BaseException as exc:
                            if block_deadline is not None and _is_timeout_error(exc):
                                elapsed = time.monotonic() - block_started
                                raise BlockTimeoutError(
                                    f"block {b_idx} timed out during {label}:warmup "
                                    f"(--block-timeout {cfg.block_timeout_s:.1f}s, "
                                    f"elapsed {elapsed:.1f}s); "
                                    f"{len(completed_blocks)} completed block(s) persisted",
                                    block_idx=b_idx,
                                    timeout_s=cfg.block_timeout_s,
                                    elapsed_s=elapsed,
                                    blocks_completed=len(completed_blocks),
                                ) from exc
                            raise
                    assert active_srv is not None
                    arm_rep = 0 if step_idx in (1, 2) else 1
                    arm = _run_one_arm(
                        engine_key,
                        active_srv,
                        active_base,
                        label,
                        block_deadline=block_deadline,
                        block_started=block_started,
                        block_idx=b_idx - 1,
                        arm_rep=arm_rep,
                        blocks_completed=len(completed_blocks),
                    )

                    if engine_key == "llmp":
                        blk_llmp.append(arm)
                    else:
                        blk_ref.append(arm)
                    blk_arms.append(arm)

                all_arms.extend(blk_arms)
                completed_blocks.append(
                    {"block": b_idx, "llmp_arms": blk_llmp, "ref_arms": blk_ref}
                )
                _write_checkpoint(b_idx)
                if b_idx == 1 and cfg.blocks > 1 and cfg.fail_fast > 0.0:
                    payload_b1, _ = _build_gate_payload(
                        cfg=cfg,
                        depths=depths,
                        completed_blocks=completed_blocks,
                        cells=eval_cells,
                    )
                    gate_b1 = pg.evaluate_gate(
                        payload_b1,
                        equiv_bound_override=cfg.equiv_bound,
                        confidence=cfg.confidence,
                    )
                    early_stop_reasons = _check_block1_fail_fast(
                        gate_result=gate_b1,
                        block1_llmp_arms=blk_llmp,
                        fail_fast=cfg.fail_fast,
                    )
                    if early_stop_reasons:
                        early_stopped = True
                        break
        finally:
            if active_srv is not None:
                active_srv.stop()

    payload, raw_by_cell = _build_gate_payload(
        cfg=cfg, depths=depths, completed_blocks=completed_blocks, cells=eval_cells
    )
    gate_result = pg.evaluate_gate(
        payload,
        equiv_bound_override=cfg.equiv_bound,
        confidence=cfg.confidence,
    )

    greedy_failures: list[str] = []
    for arm in all_arms:
        if arm["engine"] != "llmp":
            continue
        for bcell in arm["batch"]:
            if bcell["greedy_ok"] is False:
                greedy_failures.append(f"{arm['arm_label']} c{bcell['cell']}")
    greedy_ok = len(greedy_failures) == 0

    if early_stopped:
        verdict = "NOT_QUALIFIED (early_stop_block1)"
    elif gate_result.verdict == "QUALIFIED" and cache_n_violations == 0:
        verdict = "QUALIFIED"
    else:
        verdict = "NOT_QUALIFIED"

    enriched_cells: list[dict[str, Any]] = []
    for cell_res in gate_result.cells:
        llmp_vals, ref_vals = raw_by_cell.get(cell_res.name, ([], []))
        l_stats = _stats(llmp_vals)
        r_stats = _stats(ref_vals)
        entry = cell_res.to_dict()
        entry.update(
            {
                "llmp_mean": l_stats["mean"],
                "llmp_std": l_stats["std"],
                "llmp_min": l_stats["min"],
                "llmp_max": l_stats["max"],
                "ref_mean": r_stats["mean"],
                "ref_std": r_stats["std"],
                "ref_min": r_stats["min"],
                "ref_max": r_stats["max"],
            }
        )
        enriched_cells.append(entry)

    summary: dict[str, Any] = {
        "model": cfg.model,
        "reference": cfg.reference,
        "mode": resolved_mode,
        "split_phases": split_phases,
        "model_size_gib": model_size_gib,
        "dual_limit_gib": cfg.dual_limit_gib,
        "blocks_planned": cfg.blocks,
        "blocks_completed": (
            blocks_completed_override
            if blocks_completed_override is not None
            else len(completed_blocks)
        ),
        "resumed_from_blocks": resumed_from_blocks,
        "early_stopped": early_stopped,
        "early_stop_reasons": early_stop_reasons,
        "greedy_ok": greedy_ok,
        "greedy_failures": greedy_failures,
        "cache_n_violations": cache_n_violations,
        "verdict": verdict,
        "gate_verdict": gate_result.verdict,
        "provenance": full_provenance,
        "completed_blocks": completed_blocks,
        "config": {
            "depths": list(depths),
            "cells": list(eval_cells),
            "prompt": cfg.prompt,
            "gen": cfg.gen,
            "gen_long": cfg.gen_long,
            "repeats": cfg.repeats,
            "fail_fast": cfg.fail_fast,
            "split_phases": cfg.split_phases,
            "skip_speed": cfg.skip_speed,
            "skip_batch": cfg.skip_batch,
            "equiv_bound": cfg.equiv_bound,
            "confidence": cfg.confidence,
            "block_timeout_s": cfg.block_timeout_s,
            "telemetry": cfg.telemetry,
        },
        "cells": enriched_cells,
        "parity_gate": gate_result.to_dict(),
        "parity_gate_input": payload,
        "arms": all_arms,
    }
    if phase_blocks is not None:
        summary["phase_blocks"] = phase_blocks
        summary["speed_blocks"] = speed_blocks
        summary["batch_blocks"] = batch_blocks

    geom = inspect_artifact_geometry(artifact_dir, kv_encoding=kv_encoding)
    if geom is not None:
        hw = hardware_ceilings or detect_hardware_ceilings()
        llmp_means = {c["name"]: c["llmp_mean"] for c in enriched_cells}
        ref_means = {c["name"]: c["ref_mean"] for c in enriched_cells}
        summary["roofline"] = _build_roofline_summary(
            geom=geom,
            hw=hw,
            cfg=cfg,
            depths=depths,
            eval_cells=eval_cells,
            engine_cell_means={"llmp": llmp_means, "ref": ref_means},
        )

    tl_summary = _build_telemetry_summary(telemetry_by_engine)
    if tl_summary is not None:
        summary["telemetry"] = tl_summary

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(
        format_markdown_summary(summary) + "\n", encoding="utf-8"
    )
    return summary


# ---------------------------------------------------------------------------
# Concrete EngineServer implementations for DGX Spark runs
# ---------------------------------------------------------------------------


class LlmpRuntimeServer:
    """Manages one `llmp-runtime` process on loopback."""

    engine_key = "llmp"
    api = "llmp"

    def __init__(
        self,
        *,
        runtime: pathlib.Path,
        store: pathlib.Path,
        artifact: str,
        model: str,
        port: int,
        context: int,
        slots: int,
        prefill_chunk: int = 0,
        kv_encoding: str = "f16",
        extra_toml: str = "",
        runtime_env: dict[str, str] | None = None,
        ready_timeout_s: float = 600.0,
    ) -> None:
        self.runtime = runtime
        self.store = store
        self.artifact = artifact
        self.model = model
        self.port = port
        self.context = context
        self.slots = slots
        self.prefill_chunk = prefill_chunk
        self.kv_encoding = kv_encoding
        self.extra_toml = extra_toml
        self.runtime_env = dict(runtime_env or {})
        self.ready_timeout_s = ready_timeout_s
        self._proc: subprocess.Popen[bytes] | None = None
        self._log: Any = None

    def _write_config(self, run_dir: pathlib.Path) -> pathlib.Path:
        lines = [
            "schema_version = 2",
            "[storage]",
            f'data_dir = "{run_dir / "data"}"',
            f'installed = "{self.store}"',
            "[client]",
            'bind = ["loopback"]',
            f"port = {self.port}",
            f'[models."{self.model}"]',
            f'artifact = "{self.artifact}"',
            f"context = {self.context}",
            f"max_slots = {self.slots}",
        ]
        if self.prefill_chunk > 0:
            lines.append(f"prefill_chunk = {self.prefill_chunk}")
        if self.kv_encoding:
            lines.append(f'kv_cache_encoding = "{self.kv_encoding}"')
        text = "\n".join(lines) + "\n"
        if self.extra_toml:
            text += self.extra_toml + "\n"
        cfg_path = run_dir / "llmp.toml"
        cfg_path.write_text(text, encoding="utf-8")
        return cfg_path

    def start(self, run_dir: pathlib.Path) -> str:
        if _port_open(self.port):
            raise RuntimeError(f"port {self.port} is already in use")
        cfg_path = self._write_config(run_dir)
        self._log = open(run_dir / "llmp-runtime.log", "wb")
        env = dict(os.environ)
        env.update(self.runtime_env)
        self._proc = subprocess.Popen(
            [
                str(self.runtime),
                "--config",
                str(cfg_path),
                "--anchor",
                str(run_dir / "enrollment"),
            ],
            stdout=self._log,
            stderr=subprocess.STDOUT,
            env=env,
        )
        base = f"http://127.0.0.1:{self.port}"
        try:
            _wait_http_200(
                f"{base}/v1/models",
                timeout_s=self.ready_timeout_s,
                poll_alive=lambda: self._proc is not None and self._proc.poll() is None,
                label="llmp-runtime",
            )
        except BaseException:
            self.stop()
            raise
        return base

    def stop(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.send_signal(signal.SIGTERM)
                try:
                    self._proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait()
            self._proc = None
        if self._log is not None:
            self._log.close()
            self._log = None


_LLAMA_KV_MAP: dict[str, tuple[str, str]] = {
    "f16": ("f16", "f16"),
    "fp16": ("f16", "f16"),
    "bf16": ("bf16", "bf16"),
    "f32": ("f32", "f32"),
    "fp32": ("f32", "f32"),
    "q8_0": ("q8_0", "q8_0"),
    "q8": ("q8_0", "q8_0"),
    "q4_0": ("q4_0", "q4_0"),
    "q4": ("q4_0", "q4_0"),
    "q4_1": ("q4_1", "q4_1"),
    "q5_0": ("q5_0", "q5_0"),
    "q5_1": ("q5_1", "q5_1"),
}

_VLLM_KV_MAP: dict[str, str] = {
    "f16": "bfloat16",
    "fp16": "bfloat16",
    "bf16": "bfloat16",
    "fp8": "fp8",
    "f8_e4m3": "fp8_e4m3",
    "fp8_e4m3": "fp8_e4m3",
    "f8_e5m2": "fp8_e5m2",
    "fp8_e5m2": "fp8_e5m2",
}


def _extract_flag_value(args: Sequence[str], flags: Sequence[str]) -> str | None:
    """Return the last value passed for any flag in `flags` (handling `--flag=val` and `--flag val`)."""
    found: str | None = None
    i = 0
    while i < len(args):
        arg = args[i]
        matched = False
        for flag in flags:
            if arg == flag:
                if i + 1 < len(args):
                    found = args[i + 1]
                    i += 1
                matched = True
                break
            if arg.startswith(flag + "="):
                found = arg.split("=", 1)[1]
                matched = True
                break
        i += 1
        if matched:
            continue
    return found


def resolve_llama_kv_types(
    kv_encoding: str,
    extra_args: Sequence[str],
    *,
    allow_mismatch: bool = False,
) -> tuple[str | None, str | None] | None:
    """Resolve `-ctk`/`-ctv` for `DockerLlamaServer` from `--kv-encoding`.

    Returns `(ctk, ctv)` where each side is the value to emit or `None` when
    `extra_args` already specifies it, or `None` when neither side should be emitted.
    Refuses unsupported or mismatched KV encodings unless `allow_mismatch=True`.
    """
    enc = (kv_encoding or "f16").strip().lower()
    mapped = _LLAMA_KV_MAP.get(enc)
    override_k = _extract_flag_value(extra_args, ("-ctk", "--cache-type-k"))
    override_v = _extract_flag_value(extra_args, ("-ctv", "--cache-type-v"))
    if override_k is not None or override_v is not None:
        if not allow_mismatch:
            if (
                mapped is None
                or (override_k is not None and override_k.strip().lower() != mapped[0])
                or (override_v is not None and override_v.strip().lower() != mapped[1])
            ):
                raise ValueError(
                    f"llama-server extra_args KV cache override (-ctk={override_k!r}, -ctv={override_v!r}) "
                    f"mismatches --kv-encoding={kv_encoding!r}; pass --allow-kv-mismatch to opt in"
                )
            return (
                None if override_k is not None else mapped[0],
                None if override_v is not None else mapped[1],
            )
        return None
    if mapped is None:
        if allow_mismatch:
            return ("f16", "f16")
        raise ValueError(
            f"cannot propagate --kv-encoding={kv_encoding!r} to llama-server (-ctk/-ctv); "
            "pass --allow-kv-mismatch to compare mismatched KV encodings"
        )
    return mapped


def resolve_vllm_kv_dtype(
    kv_encoding: str,
    extra_args: Sequence[str],
    *,
    allow_mismatch: bool = False,
) -> str | None:
    """Resolve `--kv-cache-dtype` for `DockerVllmServer` from `--kv-encoding`.

    Returns the dtype string to emit, or `None` when `extra_args` already specifies it.
    Refuses unsupported or mismatched KV encodings unless `allow_mismatch=True`.
    """
    enc = (kv_encoding or "f16").strip().lower()
    mapped = _VLLM_KV_MAP.get(enc)
    override = _extract_flag_value(extra_args, ("--kv-cache-dtype",))
    if override is not None:
        if not allow_mismatch:
            if mapped is None or override.strip().lower() != mapped:
                raise ValueError(
                    f"vLLM extra_args --kv-cache-dtype={override!r} mismatches "
                    f"--kv-encoding={kv_encoding!r}; pass --allow-kv-mismatch to opt in"
                )
        return None
    if mapped is None:
        if allow_mismatch:
            return "bfloat16"
        raise ValueError(
            f"cannot propagate --kv-encoding={kv_encoding!r} to vLLM (--kv-cache-dtype); "
            "pass --allow-kv-mismatch to compare mismatched KV encodings"
        )
    return mapped


class DockerLlamaServer:
    """Manages one containerized `llama-server` on loopback."""

    engine_key = "ref"
    api = "llama"

    def __init__(
        self,
        *,
        image: str,
        checkpoint: pathlib.Path,
        model: str,
        port: int,
        context: int,
        slots: int,
        kv_encoding: str = "f16",
        allow_kv_mismatch: bool = False,
        extra_args: Sequence[str] = (),
        ready_timeout_s: float = 600.0,
    ) -> None:
        self.image = image
        self.checkpoint = checkpoint
        self.model = model
        self.port = port
        self.context = context
        self.slots = slots
        self.kv_encoding = kv_encoding
        self.allow_kv_mismatch = allow_kv_mismatch
        self.extra_args = list(extra_args)
        self.ready_timeout_s = ready_timeout_s
        self._kv_types = resolve_llama_kv_types(
            kv_encoding, self.extra_args, allow_mismatch=allow_kv_mismatch
        )
        self._container_name: str | None = None
        self._run_dir: pathlib.Path | None = None

    def build_docker_cmd(self, name: str) -> list[str]:
        """Construct the `docker run` command for `llama-server`."""
        ckpt_dir = self.checkpoint.parent
        ckpt_file = self.checkpoint.name
        has_load_mode = any(
            a in ("--load-mode", "-lm") or a.startswith("--load-mode=")
            for a in self.extra_args
        )
        load_mode_args = [] if has_load_mode else ["--load-mode", "dio"]
        kv_args: list[str] = []
        if self._kv_types is not None:
            if self._kv_types[0] is not None:
                kv_args.extend(["-ctk", self._kv_types[0]])
            if self._kv_types[1] is not None:
                kv_args.extend(["-ctv", self._kv_types[1]])
        return [
            "sudo",
            "-n",
            "docker",
            "run",
            "-d",
            "--name",
            name,
            "--network",
            "host",
            "--read-only",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--tmpfs",
            "/tmp:rw,size=256m",
            "--ulimit",
            "core=0",
            "--device",
            "nvidia.com/gpu=all",
            "--mount",
            f"type=bind,src={ckpt_dir},dst=/model,readonly",
            "--entrypoint",
            "/app/llama-server",
            self.image,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-m",
            f"/model/{ckpt_file}",
            "-ngl",
            "999",
            "-fa",
            "on",
            *kv_args,
            "-c",
            str(self.context),
            "-np",
            str(self.slots),
            *load_mode_args,
            *self.extra_args,
        ]

    def start(self, run_dir: pathlib.Path) -> str:
        if _port_open(self.port):
            raise RuntimeError(f"port {self.port} is already in use")
        self._run_dir = run_dir
        name = f"llmp-fast-abba-llama-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self._container_name = name
        cmd = self.build_docker_cmd(name)
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        base = f"http://127.0.0.1:{self.port}"
        try:
            _wait_http_200(
                f"{base}/health",
                timeout_s=self.ready_timeout_s,
                poll_alive=lambda: _docker_running(name),
                label=f"llama-server ({name})",
            )
        except BaseException:
            self.stop()
            raise
        return base

    def stop(self) -> None:
        if self._container_name is None:
            return
        name = self._container_name
        self._container_name = None
        if self._run_dir is not None:
            log_path = self._run_dir / "llama-server.log"
            with open(log_path, "wb") as out:
                subprocess.run(
                    ["sudo", "-n", "docker", "logs", name],
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
        subprocess.run(
            ["sudo", "-n", "docker", "rm", "-f", name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )


class DockerVllmServer:
    """Manages one containerized `vllm serve` on loopback."""

    engine_key = "ref"
    api = "llmp"

    def __init__(
        self,
        *,
        image: str,
        checkpoint_dir: pathlib.Path,
        model: str,
        port: int,
        context: int,
        slots: int,
        gpu_memory_utilization: float = 0.45,
        load_format: str = "",
        cache_dir: pathlib.Path | None = None,
        kv_encoding: str = "f16",
        allow_kv_mismatch: bool = False,
        extra_args: Sequence[str] = (),
        ready_timeout_s: float = 900.0,
    ) -> None:
        self.image = image
        self.checkpoint_dir = checkpoint_dir
        self.model = model
        self.port = port
        self.context = context
        self.slots = slots
        self.gpu_memory_utilization = gpu_memory_utilization
        self.load_format = load_format
        self.cache_dir = cache_dir
        self.kv_encoding = kv_encoding
        self.allow_kv_mismatch = allow_kv_mismatch
        self.extra_args = list(extra_args)
        self.ready_timeout_s = ready_timeout_s
        self._kv_dtype = resolve_vllm_kv_dtype(
            kv_encoding, self.extra_args, allow_mismatch=allow_kv_mismatch
        )
        self._container_name: str | None = None
        self._run_dir: pathlib.Path | None = None

    def build_docker_cmd(self, name: str) -> list[str]:
        """Construct the `docker run` command for `vllm serve`."""
        docker_mounts: list[str] = []
        cache_env: list[str] = []
        if self.cache_dir is not None:
            docker_mounts.extend(["-v", f"{self.cache_dir}:/tmp/vllm:rw"])
            cache_env.extend([
                "-e",
                "TRITON_CACHE_DIR=/tmp/vllm/triton",
                "-e",
                "TORCHINDUCTOR_CACHE_DIR=/tmp/vllm/inductor",
                "-e",
                "FLASHINFER_WORKSPACE_BASE=/tmp/vllm/flashinfer",
            ])
        vllm_args: list[str] = []
        if self._kv_dtype is not None:
            vllm_args.extend(["--kv-cache-dtype", self._kv_dtype])
        if self.load_format:
            vllm_args.extend(["--load-format", self.load_format])
        return [
            "sudo",
            "-n",
            "docker",
            "run",
            "-d",
            "--name",
            name,
            "--read-only",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--tmpfs",
            "/tmp:rw,exec,size=16g",
            "--tmpfs",
            "/root:rw,exec,size=8g",
            "--network",
            "host",
            "--gpus",
            "all",
            "--shm-size",
            "8g",
            "-e",
            "HOME=/tmp",
            "-e",
            "VLLM_CACHE_ROOT=/tmp/vllm",
            *cache_env,
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-v",
            f"{self.checkpoint_dir}:/ckpt:ro",
            *docker_mounts,
            "--entrypoint",
            "",
            self.image,
            "vllm",
            "serve",
            "/ckpt",
            "--served-model-name",
            self.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--dtype",
            "bfloat16",
            "--gpu-memory-utilization",
            str(self.gpu_memory_utilization),
            "--max-model-len",
            str(self.context),
            "--max-num-seqs",
            str(self.slots),
            "--no-enable-prefix-caching",
            "--generation-config",
            "vllm",
            "--limit-mm-per-prompt",
            '{"image":0,"video":0}',
            *vllm_args,
            *self.extra_args,
        ]

    def start(self, run_dir: pathlib.Path) -> str:
        if _port_open(self.port):
            raise RuntimeError(f"port {self.port} is already in use")
        self._run_dir = run_dir
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        name = f"llmp-fast-abba-vllm-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self._container_name = name
        cmd = self.build_docker_cmd(name)
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        base = f"http://127.0.0.1:{self.port}"
        try:
            _wait_http_200(
                f"{base}/v1/models",
                timeout_s=self.ready_timeout_s,
                poll_alive=lambda: _docker_running(name),
                label=f"vllm ({name})",
            )
        except BaseException:
            self.stop()
            raise
        return base

    def stop(self) -> None:
        if self._container_name is None:
            return
        name = self._container_name
        self._container_name = None
        if self._run_dir is not None:
            log_path = self._run_dir / "vllm-server.log"
            with open(log_path, "wb") as out:
                subprocess.run(
                    ["sudo", "-n", "docker", "logs", name],
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
        subprocess.run(
            ["sudo", "-n", "docker", "rm", "-f", name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )


def _docker_running(name: str) -> bool:
    proc = subprocess.run(
        ["sudo", "-n", "docker", "inspect", "-f", "{{.State.Running}}", name],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and proc.stdout.strip() == "true"


def make_drop_caches_fn(cmd: Sequence[str]) -> Callable[[], None]:
    cmd_list = list(cmd)

    def _drop() -> None:
        subprocess.run(cmd_list, check=True)

    return _drop


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    s = raw.strip()
    if not s:
        return ()
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fast D-142 interleaved ABBA benchmark runner for llmp-runtime vs llama-server/vLLM."
    )
    parser.add_argument("--model", required=True, help="Model name / alias.")
    parser.add_argument("--ids", type=pathlib.Path, required=True, help="Token IDs (.i32) file.")
    parser.add_argument("--out", type=pathlib.Path, required=True, help="Output directory.")

    # Candidate (llmp-runtime)
    parser.add_argument("--runtime", type=pathlib.Path, required=True, help="Path to llmp-runtime.")
    parser.add_argument("--store", type=pathlib.Path, required=True, help="Artifact store directory.")
    parser.add_argument("--artifact", required=True, help="Artifact ID in store.")
    parser.add_argument("--llmp-port", type=int, default=18927, help="Loopback port for llmp-runtime.")
    parser.add_argument("--context", type=int, default=16384, help="Server context length (Phase 1 speed context when split).")
    parser.add_argument("--batch-context", type=int, default=DEFAULT_BATCH_CONTEXT,
                        help="Per-slot context for llmp-runtime in Phase 2 (batch) when split (default: 4096).")
    parser.add_argument("--slots", type=int, default=4, help="Concurrent slots (max_slots / -np / --max-num-seqs).")
    parser.add_argument("--chunk", type=int, default=0, help="Prefill chunk size (0 = default).")
    parser.add_argument("--kv-encoding", default="f16", help="KV cache encoding propagated to llmp and reference (default: f16).")
    parser.add_argument(
        "--allow-kv-mismatch",
        action="store_true",
        help="Allow comparing llmp and reference with different KV cache encodings (default: refuse).",
    )
    parser.add_argument("--runtime-env", action="append", default=[], help="Extra NAME=VALUE env for llmp-runtime.")

    # Reference server
    parser.add_argument("--ref-engine", choices=["llama", "vllm"], default=None,
                        help="Reference engine (required unless --llmp-only is set).")
    parser.add_argument("--ref-label", default="", help="Reference label for report (default: engine version).")
    parser.add_argument("--ref-image", default="", help="Docker image override for reference server.")
    parser.add_argument("--checkpoint", type=pathlib.Path, default=None,
                        help="GGUF file (llama) or HF dir (vllm) (required unless --llmp-only is set).")
    parser.add_argument("--ref-port", type=int, default=18928, help="Loopback port for reference server.")
    parser.add_argument("--ref-context", type=int, default=0, help="Reference context override (0 = --context).")
    parser.add_argument("--ref-batch-context", type=int, default=DEFAULT_REF_BATCH_CONTEXT,
                        help="Reference context (-c / --max-model-len) in Phase 2 (batch) when split (default: 6144).")
    parser.add_argument("--vllm-gpu-util", type=float, default=None, help="vLLM --gpu-memory-utilization.")
    parser.add_argument(
        "--vllm-load-format",
        default="instanttensor",
        help="vLLM --load-format (default: instanttensor; pass '' or auto to disable).",
    )
    parser.add_argument(
        "--vllm-cache-dir",
        type=pathlib.Path,
        default=None,
        help="Optional host directory mounted at /tmp/vllm (VLLM_CACHE_ROOT) to persist torch.compile cache.",
    )
    parser.add_argument("--ref-extra-arg", action="append", default=[], help="Extra argument for reference server.")

    # Screening & scheduling controls
    parser.add_argument("--llmp-only", action="store_true",
                        help="Lightweight single-engine screening pass (1 arm llmp_1, no reference, verdict=SCREEN_ONLY).")
    parser.add_argument("--skip-speed", action="store_true",
                        help="Skip single-stream speed depths (prefill/decode).")
    parser.add_argument("--skip-batch", action="store_true",
                        help="Skip concurrent batch cells.")
    parser.add_argument("--mode", choices=["auto", "dual", "swap"], default="auto",
                        help="Execution mode: auto (<= dual-limit-gib -> dual), dual, or swap.")
    parser.add_argument("--split-phases", choices=["auto", "always", "never"], default="auto",
                        help="Split dual-resident mode into speed (slots=1) and batch (slots=--slots) phases "
                             "(default: auto = split for llama, single for vllm).")
    parser.add_argument("--dual-limit-gib", type=float, default=DEFAULT_DUAL_LIMIT_GIB,
                        help="Per-engine size threshold in GiB for auto dual-resident mode (default: 45).")
    parser.add_argument("--model-size-gib", type=float, default=None,
                        help="Explicit model size in GiB for auto mode selection.")
    parser.add_argument("--blocks", type=int, default=3, help="Number of ABBA blocks (default: 3).")
    parser.add_argument(
        "--block-timeout",
        type=float,
        default=DEFAULT_BLOCK_TIMEOUT_S,
        help="Per-block wall-clock timeout in seconds (0 disables; default: 1800).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from persisted completed blocks in --out after strict provenance validation.",
    )
    parser.add_argument("--fail-fast", type=float, default=DEFAULT_FAIL_FAST,
                        help="Early-stop after Block 1 if any required cell ratio < value (0 disables; default: 0.96).")
    parser.add_argument("--drop-caches-cmd", default=" ".join(DEFAULT_DROP_CACHES_CMD),
                        help="Cache-drop command used in swap mode.")
    parser.add_argument("--no-drop-caches", action="store_true",
                        help="Disable cache drops in swap mode.")

    # Workload parameters
    parser.add_argument("--depths", default="8192", help="Comma-separated speed depths (default: 8192).")
    parser.add_argument("--max-context", type=int, default=None,
                        help="Auto-cap depths to max_context - max(gen_long, gen).")
    parser.add_argument("--cells", default="1,2,4", help="Comma-separated batch concurrencies (default: 1,2,4).")
    parser.add_argument("--prompt", type=int, default=1024, help="Batch prompt length (default: 1024).")
    parser.add_argument("--gen", type=int, default=128, help="Short generation length (default: 128).")
    parser.add_argument("--gen-long", type=int, default=256,
                        help="Long generation length for decode_slope_tok_s (default: 256; 0 disables slope).")
    parser.add_argument("--repeats", type=int, default=1, help="Speed repeats per arm (default: 1).")
    parser.add_argument("--near-tie-margin", type=float, default=DEFAULT_NEAR_TIE_MARGIN,
                        help="Near-tie logprob margin in nats for greedy_ok (default: 0.5).")
    parser.add_argument("--no-solo", action="store_true", help="Skip solo greedy cross-check in batch.")
    parser.add_argument(
        "--unique-prompts",
        action="store_true",
        help="Assign a unique token-0 nonce to every timed request and run solo checks after each cell to prevent in-slot prefix caching.",
    )
    parser.add_argument("--ignore-eos", action="store_true", help="Pass ignore_eos=true to engines.")

    # D-142 parity gate options
    parser.add_argument("--equiv-bound", type=float, default=0.01,
                        help="Predeclared equivalence bound in (0, 1) for parity_gate.py "
                             "(default: 0.01 per D-142 2026-11-26 amendment; <= 0 disables).")
    parser.add_argument("--confidence", type=float, default=0.95,
                        help="Confidence level for Student-t intervals (default: 0.95).")
    parser.add_argument(
        "--no-telemetry",
        action="store_true",
        help="Disable persistent nvidia-smi GPU telemetry sampling (default: enabled).",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON summary to stdout.")
    return parser


def _make_llmp_server_from_args(
    args: argparse.Namespace,
    *,
    context: int,
    slots: int,
) -> LlmpRuntimeServer:
    runtime_env = dict(item.split("=", 1) for item in args.runtime_env)
    return LlmpRuntimeServer(
        runtime=args.runtime.resolve(),
        store=args.store.resolve(),
        artifact=args.artifact,
        model=args.model,
        port=args.llmp_port,
        context=context,
        slots=slots,
        prefill_chunk=args.chunk,
        kv_encoding=args.kv_encoding,
        runtime_env=runtime_env,
    )


def build_llmp_server_from_args(args: argparse.Namespace) -> LlmpRuntimeServer:
    """Construct the single `LlmpRuntimeServer` handle used by `--llmp-only` mode."""
    ctx = (
        min(args.context, args.max_context)
        if args.max_context is not None
        else args.context
    )
    slots = 1 if args.skip_batch else args.slots
    return _make_llmp_server_from_args(args, context=ctx, slots=slots)


def build_servers_from_args(
    args: argparse.Namespace,
    *,
    resolved_mode: str,
    split_phases: bool,
) -> tuple[EngineServer, EngineServer, EngineServer | None, EngineServer | None]:
    """Construct primary (and optional Phase 2 batch) EngineServer handles from CLI args."""
    speed_ctx = (
        min(args.context, args.max_context)
        if args.max_context is not None
        else args.context
    )
    ref_speed_ctx = args.ref_context or speed_ctx
    vllm_util = (
        args.vllm_gpu_util
        if args.vllm_gpu_util is not None
        else (0.40 if resolved_mode == "dual" else 0.65)
    )

    def _make_llmp(context: int, slots: int) -> LlmpRuntimeServer:
        return _make_llmp_server_from_args(args, context=context, slots=slots)

    def _make_ref(context: int, slots: int) -> EngineServer:
        allow_kv_mismatch = bool(getattr(args, "allow_kv_mismatch", False))
        if args.ref_engine == "llama":
            return DockerLlamaServer(
                image=args.ref_image or DEFAULT_LLAMA_IMAGE,
                checkpoint=args.checkpoint.resolve(),
                model=args.model,
                port=args.ref_port,
                context=context,
                slots=slots,
                kv_encoding=args.kv_encoding,
                allow_kv_mismatch=allow_kv_mismatch,
                extra_args=args.ref_extra_arg,
            )
        return DockerVllmServer(
            image=args.ref_image or DEFAULT_VLLM_IMAGE,
            checkpoint_dir=args.checkpoint.resolve(),
            model=args.model,
            port=args.ref_port,
            context=context,
            slots=slots,
            gpu_memory_utilization=vllm_util,
            load_format=args.vllm_load_format,
            cache_dir=args.vllm_cache_dir.resolve() if args.vllm_cache_dir is not None else None,
            kv_encoding=args.kv_encoding,
            allow_kv_mismatch=allow_kv_mismatch,
            extra_args=args.ref_extra_arg,
        )

    if split_phases:
        batch_ctx = (
            min(args.batch_context, args.max_context)
            if args.max_context is not None
            else args.batch_context
        )
        ref_batch_ctx = (
            min(args.ref_batch_context, args.max_context)
            if (args.ref_engine == "vllm" and args.max_context is not None)
            else args.ref_batch_context
        )
        return (
            _make_llmp(speed_ctx, 1),
            _make_ref(ref_speed_ctx, 1),
            _make_llmp(batch_ctx, args.slots),
            _make_ref(ref_batch_ctx, args.slots),
        )

    return (
        _make_llmp(speed_ctx, args.slots),
        _make_ref(ref_speed_ctx, args.slots),
        None,
        None,
    )


def compute_artifact_seal(
    artifact_dir: pathlib.Path,
    store_dir: pathlib.Path | None = None,
    *,
    _visited: set[pathlib.Path] | None = None,
) -> str:
    """Compute a deterministic SHA-256 content seal for an artifact or composition.

    Captures `content.sha256`, `manifest.json`, `spec.json`, and `index.json`
    (if present) plus recursive seals for any composition `components` listed in
    `manifest.json`.
    """
    resolved = artifact_dir.resolve()
    visited = set() if _visited is None else _visited
    if resolved in visited:
        return "cycle:" + str(resolved)
    visited = visited | {resolved}

    record: dict[str, Any] = {"exists": resolved.is_dir()}
    if resolved.is_dir():
        for fname in ("content.sha256", "manifest.json", "spec.json", "index.json"):
            fpath = resolved / fname
            if fpath.is_file():
                record[fname] = sha256_file(fpath)
        manifest_path = resolved / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                manifest = None
            if isinstance(manifest, dict) and isinstance(manifest.get("components"), list):
                base_store = store_dir.resolve() if store_dir is not None else resolved.parent
                comp_seals: list[dict[str, Any]] = []
                for comp in manifest["components"]:
                    if not isinstance(comp, dict):
                        continue
                    comp_art = comp.get("artifact")
                    if not isinstance(comp_art, str) or not comp_art:
                        continue
                    comp_role = str(comp.get("role") or "")
                    comp_path = pathlib.Path(comp_art)
                    comp_dir = comp_path if comp_path.is_dir() else (base_store / comp_art)
                    comp_seals.append(
                        {
                            "role": comp_role,
                            "artifact": comp_art,
                            "seal": compute_artifact_seal(
                                comp_dir, base_store, _visited=visited
                            ),
                        }
                    )
                comp_seals.sort(key=lambda item: (item["role"], item["artifact"]))
                record["components"] = comp_seals

    canonical = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_cli_provenance(
    args: argparse.Namespace,
    *,
    resolved_mode: str,
    split_phases: bool,
) -> dict[str, Any]:
    """Build strict CLI-level provenance dictionary (including runtime binary & artifact seals)."""
    runtime_path = args.runtime.resolve()
    if not runtime_path.is_file():
        raise ResumeProvenanceError(
            f"candidate runtime binary does not exist: {runtime_path}"
        )
    ref_image = args.ref_image or (
        DEFAULT_LLAMA_IMAGE if args.ref_engine == "llama" else DEFAULT_VLLM_IMAGE
    )
    vllm_util = (
        args.vllm_gpu_util
        if args.vllm_gpu_util is not None
        else (0.40 if resolved_mode == "dual" else 0.65)
    )
    store_resolved = args.store.resolve()
    artifact_arg_path = pathlib.Path(args.artifact)
    artifact_dir = (
        artifact_arg_path if artifact_arg_path.is_dir() else (store_resolved / args.artifact)
    )
    return {
        "runtime_sha256": sha256_file(runtime_path),
        "artifact": args.artifact,
        "artifact_seal": compute_artifact_seal(artifact_dir, store_resolved),
        "store": str(store_resolved),
        "ref_engine": args.ref_engine,
        "ref_image": ref_image,
        "checkpoint": str(args.checkpoint.resolve()),
        "context": args.context,
        "batch_context": args.batch_context,
        "ref_context": args.ref_context,
        "ref_batch_context": args.ref_batch_context,
        "slots": args.slots,
        "chunk": args.chunk,
        "runtime_env": sorted(args.runtime_env),
        "ref_extra_arg": list(args.ref_extra_arg),
        "vllm_gpu_util": vllm_util if args.ref_engine == "vllm" else None,
        "vllm_load_format": args.vllm_load_format if args.ref_engine == "vllm" else "",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.skip_speed and args.skip_batch:
        parser.error("cannot combine --skip-speed and --skip-batch")
    if args.llmp_only and args.resume:
        parser.error("cannot combine --llmp-only and --resume")
    if not math.isfinite(args.block_timeout) or args.block_timeout < 0.0:
        parser.error("--block-timeout must be finite and >= 0")
    if not args.llmp_only:
        if not args.ref_engine:
            parser.error("--ref-engine is required unless --llmp-only is set")
        if args.checkpoint is None:
            parser.error("--checkpoint is required unless --llmp-only is set")

    ref_label = (
        "llmp-only"
        if args.llmp_only
        else (
            args.ref_label
            or ("llama.cpp v1.0.0" if args.ref_engine == "llama" else "vLLM v0.33.0")
        )
    )
    cfg = BenchConfig(
        model=args.model,
        reference=ref_label,
        mode=args.mode,
        split_phases=args.split_phases,
        dual_limit_gib=args.dual_limit_gib,
        blocks=1 if args.llmp_only else args.blocks,
        repeats=args.repeats,
        depths=_parse_int_csv(args.depths),
        max_context=args.max_context,
        cells=_parse_int_csv(args.cells),
        prompt=args.prompt,
        gen=args.gen,
        gen_long=args.gen_long,
        fail_fast=args.fail_fast,
        near_tie_margin=args.near_tie_margin,
        no_solo=args.no_solo,
        unique_prompts=args.unique_prompts,
        ignore_eos=args.ignore_eos,
        skip_speed=args.skip_speed,
        skip_batch=args.skip_batch,
        equiv_bound=args.equiv_bound if (args.equiv_bound is not None and args.equiv_bound > 0.0) else None,
        confidence=args.confidence,
        block_timeout_s=args.block_timeout,
        telemetry=not args.no_telemetry,
    )

    artifact_arg_path = pathlib.Path(args.artifact)
    artifact_dir = (
        artifact_arg_path if artifact_arg_path.is_dir() else (args.store / args.artifact)
    )

    ids = read_ids(args.ids)
    if args.llmp_only:
        llmp_srv = build_llmp_server_from_args(args)
        summary = run_llmp_only(
            cfg=cfg,
            ids=ids,
            llmp_server=llmp_srv,
            out_dir=args.out,
            artifact_dir=artifact_dir,
            kv_encoding=args.kv_encoding,
        )
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(format_screen_markdown_summary(summary))
        return 0

    model_size_gib = estimate_model_size_gib(
        [artifact_dir, args.checkpoint],
        override_gib=args.model_size_gib,
    )
    resolved_mode = resolve_mode(cfg.mode, model_size_gib, cfg.dual_limit_gib)
    ref_api = "llama" if args.ref_engine == "llama" else "llmp"
    split_phases = resolve_split_phases(cfg.split_phases, ref_api, resolved_mode)

    try:
        cli_provenance = build_cli_provenance(
            args, resolved_mode=resolved_mode, split_phases=split_phases
        )
        llmp_srv, ref_srv, llmp_batch_srv, ref_batch_srv = build_servers_from_args(
            args, resolved_mode=resolved_mode, split_phases=split_phases
        )
    except (ResumeProvenanceError, ValueError) as exc:
        print(f"[fast_abba] ERROR: {exc}", file=sys.stderr)
        return 2

    drop_fn = (
        None
        if args.no_drop_caches
        else make_drop_caches_fn(shlex.split(args.drop_caches_cmd))
    )
    try:
        summary = run_abba(
            cfg=cfg,
            ids=ids,
            llmp_server=llmp_srv,
            ref_server=ref_srv,
            llmp_batch_server=llmp_batch_srv,
            ref_batch_server=ref_batch_srv,
            out_dir=args.out,
            model_size_gib=model_size_gib,
            drop_caches_fn=drop_fn,
            artifact_dir=artifact_dir,
            kv_encoding=args.kv_encoding,
            resume=args.resume,
            provenance=cli_provenance,
        )
    except (ResumeProvenanceError, MeasurementValidityError) as exc:
        print(f"[fast_abba] ERROR: {exc}", file=sys.stderr)
        return 2
    except BlockTimeoutError as exc:
        print(f"[fast_abba] BLOCK TIMEOUT: {exc}", file=sys.stderr)
        return 124

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_markdown_summary(summary))
    return 0 if summary["verdict"] == "QUALIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
