#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Fast D-142-compliant interleaved ABBA (n=3 blocks) benchmark runner.

Runs paired ABBA blocks (A -> B -> B -> A x N) comparing `llmp-runtime` against
`llama-server` (llama.cpp v1.0.0) or `vLLM` (vLLM v0.33.0) on DGX Sparks with:

1. Dual-resident mode (`--mode auto|dual|swap`, `--dual-limit-gib 45`):
   When the model size fits twice in 128 GiB RAM (`<= dual_limit_gib`), starts
   both `llmp-runtime` and the reference server ONCE, warms each up once, and
   alternates arms strictly sequentially (`A -> B -> B -> A x N`), reducing
   server loads from 12-24 down to 2 with zero concurrent GPU overlap.
2. Sequential swap mode (`> dual_limit_gib` or `--mode swap`):
   Starts one engine at a time per arm (`A -> B -> B -> A x N`), running
   `sudo -n /usr/local/sbin/llmp-drop-caches` once before each engine switch
   while keeping page cache warm between `speed` and `batch` within an arm.
3. Fail-fast after Block 1 (`--fail-fast 0.96`, `0` disables):
   After Block 1 (`A1, B1, B2, A2`), if any required cell has ratio < fail_fast
   OR any native arm has `greedy_ok == False`, stops early and emits an honest
   `NOT_QUALIFIED (early_stop_block1)` report.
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
) -> dict[str, Any]:
    """Execute speed + batch workloads for a single arm against one running server."""
    started = time.monotonic()
    speed_rows: list[dict[str, Any]] = []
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
    if cfg.cells:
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
) -> tuple[dict[str, Any], dict[str, tuple[list[float], list[float]]]]:
    """Build parity_gate.py payload and raw value lists per cell."""
    use_slope = bool(cfg.gen_long and cfg.gen_long > cfg.gen)
    specs = _cell_specs(depths, cfg.cells)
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
    for arm in block1_llmp_arms:
        for bcell in arm["batch"]:
            if bcell["greedy_ok"] is False:
                reasons.append(
                    f"{arm['arm_label']} c{bcell['cell']} greedy_ok=false"
                )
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
    lines.append(
        f"- **Mode:** `{summary['mode']}` "
        f"(model size `{summary['model_size_gib']:.2f} GiB`, "
        f"dual limit `{summary['dual_limit_gib']:.1f} GiB`)"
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


def run_abba(
    *,
    cfg: BenchConfig,
    ids: list[int],
    llmp_server: EngineServer,
    ref_server: EngineServer,
    out_dir: pathlib.Path,
    model_size_gib: float,
    drop_caches_fn: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Execute interleaved ABBA (A -> B -> B -> A x N) in dual or swap mode."""
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_mode = resolve_mode(cfg.mode, model_size_gib, cfg.dual_limit_gib)
    depths = effective_depths(
        cfg.depths,
        max_context=cfg.max_context,
        gen=cfg.gen,
        gen_long=cfg.gen_long,
    )

    completed_blocks: list[dict[str, Any]] = []
    all_arms: list[dict[str, Any]] = []
    early_stopped = False
    early_stop_reasons: list[str] = []
    cache_n_violations = 0

    def _run_one_arm(engine_key: str, srv: EngineServer, base: str, label: str) -> dict[str, Any]:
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
            )
            arm["engine"] = engine_key
            return arm
        except CacheViolationError:
            cache_n_violations += 1
            raise

    if resolved_mode == "dual":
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
                depths,
                cfg.prompt,
                timeout_s=cfg.request_timeout_s,
            )
            warmup_engine(
                ref_server.api,
                ref_base,
                ref_server.model,
                ids,
                depths,
                cfg.prompt,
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
                if b_idx == 1 and cfg.blocks > 1 and cfg.fail_fast > 0.0:
                    payload_b1, _ = _build_gate_payload(
                        cfg=cfg, depths=depths, completed_blocks=completed_blocks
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
        # Sequential swap mode: one engine at a time per arm, dropping caches
        # once before each engine switch (keeping page cache warm between speed
        # and batch within the same arm, and between consecutive same-engine arms).
        prev_engine: str | None = None
        for b_idx in range(1, cfg.blocks + 1):
            blk_llmp = []
            blk_ref = []
            for step_idx, engine_key in enumerate(("llmp", "ref", "ref", "llmp"), start=1):
                label = f"b{b_idx}_{engine_key}_{step_idx}"
                if prev_engine is None or engine_key != prev_engine:
                    if drop_caches_fn is not None:
                        drop_caches_fn()
                prev_engine = engine_key

                srv = llmp_server if engine_key == "llmp" else ref_server
                arm_dir = out_dir / label
                arm_dir.mkdir(parents=True, exist_ok=True)
                base = srv.start(arm_dir)
                try:
                    warmup_engine(
                        srv.api,
                        base,
                        srv.model,
                        ids,
                        depths,
                        cfg.prompt,
                        timeout_s=cfg.request_timeout_s,
                    )
                    arm = _run_one_arm(engine_key, srv, base, label)
                finally:
                    srv.stop()

                if engine_key == "llmp":
                    blk_llmp.append(arm)
                else:
                    blk_ref.append(arm)
                all_arms.append(arm)

            completed_blocks.append(
                {"block": b_idx, "llmp_arms": blk_llmp, "ref_arms": blk_ref}
            )
            if b_idx == 1 and cfg.blocks > 1 and cfg.fail_fast > 0.0:
                payload_b1, _ = _build_gate_payload(
                    cfg=cfg, depths=depths, completed_blocks=completed_blocks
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

    payload, raw_by_cell = _build_gate_payload(
        cfg=cfg, depths=depths, completed_blocks=completed_blocks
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
    elif gate_result.verdict == "QUALIFIED" and greedy_ok and cache_n_violations == 0:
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
        "model_size_gib": model_size_gib,
        "dual_limit_gib": cfg.dual_limit_gib,
        "blocks_planned": cfg.blocks,
        "blocks_completed": len(completed_blocks),
        "early_stopped": early_stopped,
        "early_stop_reasons": early_stop_reasons,
        "greedy_ok": greedy_ok,
        "greedy_failures": greedy_failures,
        "cache_n_violations": cache_n_violations,
        "verdict": verdict,
        "gate_verdict": gate_result.verdict,
        "config": {
            "depths": list(depths),
            "cells": list(cfg.cells),
            "prompt": cfg.prompt,
            "gen": cfg.gen,
            "gen_long": cfg.gen_long,
            "repeats": cfg.repeats,
            "fail_fast": cfg.fail_fast,
            "equiv_bound": cfg.equiv_bound,
            "confidence": cfg.confidence,
        },
        "cells": enriched_cells,
        "parity_gate": gate_result.to_dict(),
        "parity_gate_input": payload,
        "arms": all_arms,
    }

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
        self.extra_args = list(extra_args)
        self.ready_timeout_s = ready_timeout_s
        self._container_name: str | None = None
        self._run_dir: pathlib.Path | None = None

    def start(self, run_dir: pathlib.Path) -> str:
        if _port_open(self.port):
            raise RuntimeError(f"port {self.port} is already in use")
        self._run_dir = run_dir
        name = f"llmp-fast-abba-vllm-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self._container_name = name
        cmd = [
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
            *self.extra_args,
        ]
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
    parser.add_argument("--context", type=int, default=16384, help="Server context length.")
    parser.add_argument("--slots", type=int, default=4, help="Concurrent slots (max_slots / -np / --max-num-seqs).")
    parser.add_argument("--chunk", type=int, default=0, help="Prefill chunk size (0 = default).")
    parser.add_argument("--kv-encoding", default="f16", help="llmp kv_cache_encoding (default: f16).")
    parser.add_argument("--runtime-env", action="append", default=[], help="Extra NAME=VALUE env for llmp-runtime.")

    # Reference server
    parser.add_argument("--ref-engine", choices=["llama", "vllm"], required=True, help="Reference engine.")
    parser.add_argument("--ref-label", default="", help="Reference label for report (default: engine version).")
    parser.add_argument("--ref-image", default="", help="Docker image override for reference server.")
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True, help="GGUF file (llama) or HF dir (vllm).")
    parser.add_argument("--ref-port", type=int, default=18928, help="Loopback port for reference server.")
    parser.add_argument("--ref-context", type=int, default=0, help="Reference context override (0 = --context).")
    parser.add_argument("--vllm-gpu-util", type=float, default=None, help="vLLM --gpu-memory-utilization.")
    parser.add_argument("--ref-extra-arg", action="append", default=[], help="Extra argument for reference server.")

    # Scheduling & fail-fast controls
    parser.add_argument("--mode", choices=["auto", "dual", "swap"], default="auto",
                        help="Execution mode: auto (<= dual-limit-gib -> dual), dual, or swap.")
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
    parser.add_argument("--equiv-bound", type=float, default=None,
                        help="Predeclared equivalence bound in (0, 1) for parity_gate.py.")
    parser.add_argument("--confidence", type=float, default=0.95,
                        help="Confidence level for Student-t intervals (default: 0.95).")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary to stdout.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    ref_label = args.ref_label or (
        "llama.cpp v1.0.0" if args.ref_engine == "llama" else "vLLM v0.33.0"
    )
    cfg = BenchConfig(
        model=args.model,
        reference=ref_label,
        mode=args.mode,
        dual_limit_gib=args.dual_limit_gib,
        blocks=args.blocks,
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
        equiv_bound=args.equiv_bound,
        confidence=args.confidence,
    )

    artifact_dir = args.store / args.artifact
    model_size_gib = estimate_model_size_gib(
        [artifact_dir, args.checkpoint],
        override_gib=args.model_size_gib,
    )
    resolved_mode = resolve_mode(cfg.mode, model_size_gib, cfg.dual_limit_gib)

    runtime_env = dict(item.split("=", 1) for item in args.runtime_env)
    llmp_srv = LlmpRuntimeServer(
        runtime=args.runtime.resolve(),
        store=args.store.resolve(),
        artifact=args.artifact,
        model=args.model,
        port=args.llmp_port,
        context=args.context,
        slots=args.slots,
        prefill_chunk=args.chunk,
        kv_encoding=args.kv_encoding,
        runtime_env=runtime_env,
    )

    ref_ctx = args.ref_context or args.context
    if args.ref_engine == "llama":
        ref_srv: EngineServer = DockerLlamaServer(
            image=args.ref_image or DEFAULT_LLAMA_IMAGE,
            checkpoint=args.checkpoint.resolve(),
            model=args.model,
            port=args.ref_port,
            context=ref_ctx,
            slots=args.slots,
            extra_args=args.ref_extra_arg,
        )
    else:
        vllm_util = (
            args.vllm_gpu_util
            if args.vllm_gpu_util is not None
            else (0.40 if resolved_mode == "dual" else 0.65)
        )
        ref_srv = DockerVllmServer(
            image=args.ref_image or DEFAULT_VLLM_IMAGE,
            checkpoint_dir=args.checkpoint.resolve(),
            model=args.model,
            port=args.ref_port,
            context=ref_ctx,
            slots=args.slots,
            gpu_memory_utilization=vllm_util,
            extra_args=args.ref_extra_arg,
        )

    drop_fn = (
        None
        if args.no_drop_caches
        else make_drop_caches_fn(shlex.split(args.drop_caches_cmd))
    )
    ids = read_ids(args.ids)
    summary = run_abba(
        cfg=cfg,
        ids=ids,
        llmp_server=llmp_srv,
        ref_server=ref_srv,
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
