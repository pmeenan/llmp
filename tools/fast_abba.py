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
import json
import math
import os
import pathlib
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
DEFAULT_DROP_CACHES_CMD = ("sudo", "-n", "/usr/local/sbin/llmp-drop-caches")
DEFAULT_LLAMA_IMAGE = (
    "ghcr.io/ggml-org/llama.cpp@sha256:"
    "e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2"
)
DEFAULT_VLLM_IMAGE = "llmp-vllm-reference:20261103"

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class CacheViolationError(RuntimeError):
    """Raised immediately when llama-server reports timings.cache_n != 0."""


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
    ignore_eos: bool = False
    skip_speed: bool = False
    skip_batch: bool = False
    equiv_bound: float | None = None
    confidence: float = 0.95
    request_timeout_s: float = 3600.0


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


def complete(
    api: str,
    base: str,
    model: str,
    prompt: list[int],
    gen: int,
    *,
    probs: bool = False,
    ignore_eos: bool = False,
    timeout_s: float = 3600.0,
    context_label: str = "",
) -> dict[str, Any]:
    """Send one greedy completion request and return wall time, count, tokens, margins."""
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
        if probs:
            body["logprobs"] = 2
        reply = post_json(
            base,
            "/v1/completions",
            body,
            timeout_s=timeout_s,
            extra_headers={"X-Request-Id": req_id},
        )
        wall = time.monotonic() - started
        choice = reply["choices"][0]
        tokens: list[int] | None = None
        margins: list[float] | None = None
        if probs:
            lp = choice["logprobs"]
            tokens = [int(str(t).removeprefix("token_id:")) for t in lp["tokens"]]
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
        if probs:
            body["n_probs"] = 2
        reply = post_json(base, "/completion", body, timeout_s=timeout_s)
        wall = time.monotonic() - started
        verify_llama_cache_n(reply, context=context_label or f"gen={gen}")
        tokens = reply.get("tokens")
        margins = None
        if probs:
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
    timeout_s: float = 3600.0,
) -> None:
    """Run one throwaway 1-token request per distinct depth (using trailing ID window)."""
    warm_lengths: list[int] = list(depths)
    if not warm_lengths and prompt_len > 0:
        warm_lengths.append(prompt_len)
    for length in warm_lengths:
        if len(ids) < length:
            raise ValueError(f"not enough token IDs ({len(ids)}) for warmup depth {length}")
        complete(
            api,
            base,
            model,
            ids[-length:],
            1,
            probs=False,
            timeout_s=timeout_s,
            context_label=f"warmup_{length}",
        )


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
) -> dict[str, Any]:
    """Execute speed and/or batch workloads for a single arm against one running server."""
    started = time.monotonic()
    speed_rows: list[dict[str, Any]] = []
    if run_speed:
        for depth in depths:
            for r in range(cfg.repeats):
                start_idx = r * STRIDE
                prompt = ids[start_idx : start_idx + depth]
                if len(prompt) != depth:
                    raise ValueError(
                        f"not enough token IDs ({len(ids)}) for depth={depth} repeat={r} "
                        f"(need {start_idx + depth})"
                    )
                one = complete(
                    api,
                    base,
                    model,
                    prompt,
                    1,
                    ignore_eos=cfg.ignore_eos,
                    timeout_s=cfg.request_timeout_s,
                    context_label=f"{arm_label}:speed_d{depth}_r{r}_1",
                )
                full = complete(
                    api,
                    base,
                    model,
                    prompt,
                    cfg.gen,
                    ignore_eos=cfg.ignore_eos,
                    timeout_s=cfg.request_timeout_s,
                    context_label=f"{arm_label}:speed_d{depth}_r{r}_gen{cfg.gen}",
                )
                denom = max(full["wall"] - one["wall"], 1e-9)
                decode_tok_s = max(full["count"] - 1, 1) / denom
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
                    longer = complete(
                        api,
                        base,
                        model,
                        prompt,
                        cfg.gen_long,
                        ignore_eos=cfg.ignore_eos,
                        timeout_s=cfg.request_timeout_s,
                        context_label=f"{arm_label}:speed_d{depth}_r{r}_gen{cfg.gen_long}",
                    )
                    slope_denom = max(longer["wall"] - full["wall"], 1e-9)
                    slope_tokens = max(longer["count"] - full["count"], 1)
                    row["decode_slope_tok_s"] = slope_tokens / slope_denom
                    row["gen_long_wall_s"] = longer["wall"]
                    row["tokens_long"] = longer["count"]
                speed_rows.append(row)

    batch_cells: list[dict[str, Any]] = []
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
            if cfg.no_solo
            else [
                complete(
                    api,
                    base,
                    model,
                    p,
                    cfg.gen,
                    probs=True,
                    ignore_eos=cfg.ignore_eos,
                    timeout_s=cfg.request_timeout_s,
                    context_label=f"{arm_label}:batch_solo_{i}",
                )
                for i, p in enumerate(prompts)
            ]
        )
        for cell in cfg.cells:
            wall1, _ = together(
                api,
                base,
                model,
                prompts[:cell],
                1,
                probs=False,
                ignore_eos=cfg.ignore_eos,
                timeout_s=cfg.request_timeout_s,
                context_label=f"{arm_label}:batch_c{cell}_1",
            )
            wall, results = together(
                api,
                base,
                model,
                prompts[:cell],
                cfg.gen,
                probs=not cfg.no_solo,
                ignore_eos=cfg.ignore_eos,
                timeout_s=cfg.request_timeout_s,
                context_label=f"{arm_label}:batch_c{cell}_gen{cfg.gen}",
            )
            decode_tokens = sum(max(r["count"] - 1, 0) for r in results)
            total_tokens = sum(r["count"] for r in results)
            decode_denom = max(wall - wall1, 1e-9)
            greedy: list[dict[str, Any]] = []
            if solo:
                for i, r in enumerate(results):
                    info = _check_parting(
                        r["tokens"] or [],
                        solo[i]["tokens"] or [],
                        solo[i]["margins"] or [],
                        cfg.near_tie_margin,
                    )
                    greedy.append({"request": i, **info})
            greedy_ok: bool | None = (
                all(g["equal"] or g["near_tie"] for g in greedy) if solo else None
            )
            batch_cells.append(
                {
                    "cell": cell,
                    "prefill_wall_s": wall1,
                    "wall_s": wall,
                    "tokens": decode_tokens,
                    "total_tokens": total_tokens,
                    "decode_tok_s": max(decode_tokens, 1) / decode_denom,
                    "wall_tok_s": max(total_tokens, 1) / max(wall, 1e-9),
                    "greedy_ok": greedy_ok,
                    "greedy": greedy,
                }
            )

    return {
        "arm_label": arm_label,
        "duration_s": time.monotonic() - started,
        "speed": speed_rows,
        "batch": batch_cells,
    }


def _extract_arm_metrics(arm: dict[str, Any], use_slope: bool) -> dict[str, list[float]]:
    """Extract cell_name -> list of observed metric values from one arm."""
    out: dict[str, list[float]] = {}
    for row in arm["speed"]:
        lbl = depth_label(int(row["depth"]))
        out.setdefault(f"prefill_{lbl}", []).append(float(row["prefill_tok_s"]))
        dec_key = "decode_slope_tok_s" if (use_slope and "decode_slope_tok_s" in row) else "decode_tok_s"
        out.setdefault(f"decode_{lbl}", []).append(float(row[dec_key]))
    for cell_row in arm["batch"]:
        c = int(cell_row["cell"])
        out.setdefault(f"c{c}_decode", []).append(float(cell_row["decode_tok_s"]))
        out.setdefault(f"c{c}_wall_tok_s", []).append(float(cell_row["wall_tok_s"]))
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


def _build_gate_payload(
    *,
    cfg: BenchConfig,
    depths: Sequence[int],
    completed_blocks: Sequence[dict[str, Any]],
    cells: Sequence[int] | None = None,
) -> tuple[dict[str, Any], dict[str, tuple[list[float], list[float]]]]:
    """Build parity_gate.py payload and raw value lists per cell."""
    use_slope = bool(cfg.gen_long and cfg.gen_long > cfg.gen)
    effective_cells = cfg.cells if cells is None else cells
    specs = _cell_specs(depths, effective_cells)
    raw_by_cell: dict[str, tuple[list[float], list[float]]] = {
        name: ([], []) for name, _, _, _ in specs
    }
    payload_cells: list[dict[str, Any]] = []
    for name, phase, metric, required in specs:
        blocks_json: list[dict[str, Any]] = []
        for blk in completed_blocks:
            llmp_vals: list[float] = []
            ref_vals: list[float] = []
            for arm in blk["llmp_arms"]:
                llmp_vals.extend(_extract_arm_metrics(arm, use_slope).get(name, ()))
            for arm in blk["ref_arms"]:
                ref_vals.extend(_extract_arm_metrics(arm, use_slope).get(name, ()))
            if llmp_vals and ref_vals:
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
    if summary["greedy_failures"]:
        lines.append("")
        lines.append("### Greedy batch failures")
        for fail in summary["greedy_failures"]:
            lines.append(f"- {fail}")
    return "\n".join(lines)


def run_llmp_only(
    *,
    cfg: BenchConfig,
    ids: list[int],
    llmp_server: EngineServer,
    out_dir: pathlib.Path,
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
        },
        "metrics": metrics_summary,
        "cells": screen_cells,
        "arms": [arm],
    }
    summary.update(metrics_summary)

    (out_dir / "screen_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "screen_summary.md").write_text(
        format_screen_markdown_summary(summary) + "\n", encoding="utf-8"
    )
    return summary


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
) -> dict[str, Any]:
    """Execute interleaved ABBA (A -> B -> B -> A x N) in dual or swap mode."""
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

    completed_blocks: list[dict[str, Any]] = []
    all_arms: list[dict[str, Any]] = []
    early_stopped = False
    early_stop_reasons: list[str] = []
    cache_n_violations = 0
    phase_blocks: dict[str, int] | None = None
    blocks_completed_override: int | None = None

    def _run_one_arm(
        engine_key: str,
        srv: EngineServer,
        base: str,
        label: str,
        *,
        run_speed: bool = run_speed,
        run_batch: bool = run_batch,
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
            )
            arm["engine"] = engine_key
            return arm
        except CacheViolationError:
            cache_n_violations += 1
            raise

    def _write_checkpoint(b_idx: int) -> None:
        """Persist completed blocks atomically after each block so timeouts never lose work."""
        if not completed_blocks:
            return
        cp_payload, cp_raw = _build_gate_payload(
            cfg=cfg, depths=depths, completed_blocks=completed_blocks, cells=eval_cells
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
        cp_summary: dict[str, Any] = {
            "model": cfg.model,
            "reference": cfg.reference,
            "mode": resolved_mode,
            "split_phases": split_phases,
            "model_size_gib": model_size_gib,
            "dual_limit_gib": cfg.dual_limit_gib,
            "blocks_planned": cfg.blocks,
            "blocks_completed": len(completed_blocks),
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
            "cells": cp_enriched,
            "parity_gate": cp_gate.to_dict(),
            "parity_gate_input": cp_payload,
            "arms": all_arms,
        }
        tmp_path = out_dir / "checkpoint.json.tmp"
        tmp_path.write_text(json.dumps(cp_summary, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, out_dir / "checkpoint.json")
        ratios = " ".join(f"{c['name']}={c['ratio']:.4f}x({c['status']})" for c in cp_enriched)
        print(
            f"[fast_abba] block {b_idx}/{cfg.blocks} done: verdict={cp_summary['verdict']} {ratios}",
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
    ) -> tuple[list[dict[str, Any]], bool, list[str]]:
        llmp_dir = out_dir / f"dual_{phase_name}_llmp"
        ref_dir = out_dir / f"dual_{phase_name}_ref"
        llmp_dir.mkdir(parents=True, exist_ok=True)
        ref_dir.mkdir(parents=True, exist_ok=True)
        llmp_started = False
        ref_started = False
        phase_completed: list[dict[str, Any]] = []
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
                timeout_s=cfg.request_timeout_s,
            )
            warmup_engine(
                phase_ref.api,
                ref_base,
                phase_ref.model,
                ids,
                warm_depths,
                warm_prompt,
                timeout_s=cfg.request_timeout_s,
            )

            for b_idx in range(1, cfg.blocks + 1):
                blk_llmp: list[dict[str, Any]] = []
                blk_ref: list[dict[str, Any]] = []
                for step_idx, engine_key in enumerate(("llmp", "ref", "ref", "llmp"), start=1):
                    label = f"{phase_name}_b{b_idx}_{engine_key}_{step_idx}"
                    if engine_key == "llmp":
                        arm = _run_one_arm(
                            "llmp",
                            phase_llmp,
                            llmp_base,
                            label,
                            run_speed=run_speed,
                            run_batch=run_batch,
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
                        )
                        arm["phase"] = phase_name
                        blk_ref.append(arm)
                    all_arms.append(arm)
                phase_completed.append(
                    {"block": b_idx, "llmp_arms": blk_llmp, "ref_arms": blk_ref}
                )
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
        speed_blocks: list[dict[str, Any]] = []
        batch_blocks: list[dict[str, Any]] = []

        if run_speed:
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
            )

        if not early_stopped and run_batch:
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
            )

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
            completed_blocks.append(
                {"block": i + 1, "llmp_arms": llmp_arms, "ref_arms": ref_arms}
            )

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
                timeout_s=cfg.request_timeout_s,
            )
            warmup_engine(
                ref_server.api,
                ref_base,
                ref_server.model,
                ids,
                depths if run_speed else (),
                cfg.prompt if run_batch else 0,
                timeout_s=cfg.request_timeout_s,
            )

            for b_idx in range(1, cfg.blocks + 1):
                blk_llmp: list[dict[str, Any]] = []
                blk_ref: list[dict[str, Any]] = []
                for step_idx, engine_key in enumerate(("llmp", "ref", "ref", "llmp"), start=1):
                    label = f"b{b_idx}_{engine_key}_{step_idx}"
                    if engine_key == "llmp":
                        arm = _run_one_arm("llmp", llmp_server, llmp_base, label)
                        blk_llmp.append(arm)
                    else:
                        arm = _run_one_arm("ref", ref_server, ref_base, label)
                        blk_ref.append(arm)
                    all_arms.append(arm)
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
            for b_idx in range(1, cfg.blocks + 1):
                blk_llmp = []
                blk_ref = []
                for step_idx, engine_key in enumerate(("llmp", "ref", "ref", "llmp"), start=1):
                    label = f"b{b_idx}_{engine_key}_{step_idx}"
                    if engine_key != active_engine:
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
                        warmup_engine(
                            srv.api,
                            active_base,
                            srv.model,
                            ids,
                            depths if run_speed else (),
                            cfg.prompt if run_batch else 0,
                            timeout_s=cfg.request_timeout_s,
                        )
                    assert active_srv is not None
                    arm = _run_one_arm(engine_key, active_srv, active_base, label)

                    if engine_key == "llmp":
                        blk_llmp.append(arm)
                    else:
                        blk_ref.append(arm)
                    all_arms.append(arm)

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
        "early_stopped": early_stopped,
        "early_stop_reasons": early_stop_reasons,
        "greedy_ok": greedy_ok,
        "greedy_failures": greedy_failures,
        "cache_n_violations": cache_n_violations,
        "verdict": verdict,
        "gate_verdict": gate_result.verdict,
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
        },
        "cells": enriched_cells,
        "parity_gate": gate_result.to_dict(),
        "parity_gate_input": payload,
        "arms": all_arms,
    }
    if phase_blocks is not None:
        summary["phase_blocks"] = phase_blocks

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
        extra_args: Sequence[str] = (),
        ready_timeout_s: float = 600.0,
    ) -> None:
        self.image = image
        self.checkpoint = checkpoint
        self.model = model
        self.port = port
        self.context = context
        self.slots = slots
        self.extra_args = list(extra_args)
        self.ready_timeout_s = ready_timeout_s
        self._container_name: str | None = None
        self._run_dir: pathlib.Path | None = None

    def start(self, run_dir: pathlib.Path) -> str:
        if _port_open(self.port):
            raise RuntimeError(f"port {self.port} is already in use")
        self._run_dir = run_dir
        name = f"llmp-fast-abba-llama-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self._container_name = name
        ckpt_dir = self.checkpoint.parent
        ckpt_file = self.checkpoint.name
        cmd = [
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
            "-ctk",
            "f16",
            "-ctv",
            "f16",
            "-c",
            str(self.context),
            "-np",
            str(self.slots),
            *self.extra_args,
        ]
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
        self.extra_args = list(extra_args)
        self.ready_timeout_s = ready_timeout_s
        self._container_name: str | None = None
        self._run_dir: pathlib.Path | None = None

    def build_docker_cmd(self, name: str) -> list[str]:
        """Construct the `docker run` command for `vllm serve`."""
        docker_mounts: list[str] = []
        if self.cache_dir is not None:
            docker_mounts.extend(["-v", f"{self.cache_dir}:/tmp/vllm:rw"])
        vllm_args: list[str] = []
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
            "--kv-cache-dtype",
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
    parser.add_argument("--kv-encoding", default="f16", help="llmp kv_cache_encoding (default: f16).")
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
        default="",
        help="Optional vLLM --load-format (e.g. fastsafetensors, instanttensor, auto).",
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
    parser.add_argument("--ignore-eos", action="store_true", help="Pass ignore_eos=true to engines.")

    # D-142 parity gate options
    parser.add_argument("--equiv-bound", type=float, default=0.01,
                        help="Predeclared equivalence bound in (0, 1) for parity_gate.py "
                             "(default: 0.01 per D-142 2026-11-26 amendment; <= 0 disables).")
    parser.add_argument("--confidence", type=float, default=0.95,
                        help="Confidence level for Student-t intervals (default: 0.95).")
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
        if args.ref_engine == "llama":
            return DockerLlamaServer(
                image=args.ref_image or DEFAULT_LLAMA_IMAGE,
                checkpoint=args.checkpoint.resolve(),
                model=args.model,
                port=args.ref_port,
                context=context,
                slots=slots,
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.skip_speed and args.skip_batch:
        parser.error("cannot combine --skip-speed and --skip-batch")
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
        ignore_eos=args.ignore_eos,
        skip_speed=args.skip_speed,
        skip_batch=args.skip_batch,
        equiv_bound=args.equiv_bound if (args.equiv_bound is not None and args.equiv_bound > 0.0) else None,
        confidence=args.confidence,
    )

    ids = read_ids(args.ids)
    if args.llmp_only:
        llmp_srv = build_llmp_server_from_args(args)
        summary = run_llmp_only(
            cfg=cfg,
            ids=ids,
            llmp_server=llmp_srv,
            out_dir=args.out,
        )
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(format_screen_markdown_summary(summary))
        return 0

    artifact_dir = args.store / args.artifact
    model_size_gib = estimate_model_size_gib(
        [artifact_dir, args.checkpoint],
        override_gib=args.model_size_gib,
    )
    resolved_mode = resolve_mode(cfg.mode, model_size_gib, cfg.dual_limit_gib)
    ref_api = "llama" if args.ref_engine == "llama" else "llmp"
    split_phases = resolve_split_phases(cfg.split_phases, ref_api, resolved_mode)

    llmp_srv, ref_srv, llmp_batch_srv, ref_batch_srv = build_servers_from_args(
        args, resolved_mode=resolved_mode, split_phases=split_phases
    )

    drop_fn = (
        None
        if args.no_drop_caches
        else make_drop_caches_fn(shlex.split(args.drop_caches_cmd))
    )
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
    )

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_markdown_summary(summary))
    return 0 if summary["verdict"] == "QUALIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
