# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/fast_abba.py (D-142 fast interleaved ABBA runner)."""

from __future__ import annotations

import http.server
import json
import pathlib
import struct
import sys
import tempfile
import threading
import time
import unittest
from typing import Any

sys.dont_write_bytecode = True

TOOLS_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import fast_abba as fa  # noqa: E402


class _OverlapTracker:
    """Thread-safe tracker asserting zero concurrent requests across engines."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active_by_engine: dict[str, int] = {"llmp": 0, "ref": 0}
        self.cross_engine_overlaps = 0
        self.engine_sequence: list[str] = []
        self.running_servers: set[str] = set()
        self.max_simultaneous_servers = 0

    def server_started(self, engine: str) -> None:
        with self._lock:
            self.running_servers.add(engine)
            self.max_simultaneous_servers = max(
                self.max_simultaneous_servers, len(self.running_servers)
            )

    def server_stopped(self, engine: str) -> None:
        with self._lock:
            self.running_servers.discard(engine)

    def enter_request(self, engine: str) -> None:
        other = "ref" if engine == "llmp" else "llmp"
        with self._lock:
            if self.active_by_engine[other] > 0:
                self.cross_engine_overlaps += 1
            self.active_by_engine[engine] += 1
            if not self.engine_sequence or self.engine_sequence[-1] != engine:
                self.engine_sequence.append(engine)

    def exit_request(self, engine: str) -> None:
        with self._lock:
            self.active_by_engine[engine] -= 1


class _MockEngineServer:
    """In-process ThreadingHTTPServer implementing llmp/vllm or llama-server API."""

    def __init__(
        self,
        *,
        engine_key: str,
        api: str,
        model: str,
        tracker: _OverlapTracker,
        prefill_s: float,
        tok_s: float,
        cache_n_override: int = 0,
        corrupt_concurrent_greedy: bool = False,
    ) -> None:
        self.engine_key = engine_key
        self.api = api
        self.model = model
        self.tracker = tracker
        self.prefill_s = prefill_s
        self.tok_s = tok_s
        self.cache_n_override = cache_n_override
        self.corrupt_concurrent_greedy = corrupt_concurrent_greedy

        self.start_count = 0
        self.stop_count = 0
        self.requests_seen: list[dict[str, Any]] = []
        self.request_ids: list[str] = []
        self._req_lock = threading.Lock()
        self._in_flight = 0
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self, run_dir: pathlib.Path) -> str:
        self.start_count += 1
        self.tracker.server_started(self.engine_key)
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D401
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path in ("/v1/models", "/health"):
                    body = json.dumps({"status": "ok"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                req_id = self.headers.get("X-Request-Id", "")

                outer.tracker.enter_request(outer.engine_key)
                with outer._req_lock:
                    outer._in_flight += 1
                    concurrent = outer._in_flight > 1
                    outer.requests_seen.append(payload)
                    if req_id:
                        outer.request_ids.append(req_id)
                try:
                    if outer.api == "llmp":
                        gen = int(payload["max_tokens"])
                        probs = bool(payload.get("logprobs"))
                    else:
                        gen = int(payload["n_predict"])
                        probs = bool(payload.get("n_probs"))

                    # Deterministic simulated wall time: prefill + decode.
                    sleep_s = outer.prefill_s + max(gen - 1, 0) / outer.tok_s
                    time.sleep(sleep_s)

                    prompt_first = int(payload["prompt"][0]) if payload["prompt"] else 1
                    tokens = [(prompt_first + k) % 1000 for k in range(gen)]
                    if outer.corrupt_concurrent_greedy and concurrent and gen > 1 and probs:
                        # Diverge on token 2 with a large solo margin (hard mismatch).
                        tokens[min(2, len(tokens) - 1)] = 999999

                    if outer.api == "llmp":
                        choice: dict[str, Any] = {"text": "", "finish_reason": "length"}
                        if probs:
                            choice["logprobs"] = {
                                "tokens": [f"token_id:{t}" for t in tokens],
                                "top_logprobs": [
                                    {f"token_id:{t}": -0.1, f"token_id:{t + 1}": -2.5}
                                    for t in tokens
                                ],
                            }
                        resp = {
                            "choices": [choice],
                            "usage": {
                                "prompt_tokens": len(payload["prompt"]),
                                "completion_tokens": gen,
                            },
                        }
                    else:
                        resp = {
                            "tokens_predicted": gen,
                            "tokens": tokens,
                            "stop_type": "limit",
                            "timings": {"cache_n": outer.cache_n_override},
                        }
                        if probs:
                            resp["completion_probabilities"] = [
                                {
                                    "top_logprobs": [
                                        {"id": t, "logprob": -0.1},
                                        {"id": t + 1, "logprob": -2.5},
                                    ]
                                }
                                for t in tokens
                            ]

                    raw = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                finally:
                    with outer._req_lock:
                        outer._in_flight -= 1
                    outer.tracker.exit_request(outer.engine_key)

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{port}"

    def stop(self) -> None:
        self.stop_count += 1
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self.tracker.server_stopped(self.engine_key)


def _make_ids(count: int = 8192) -> list[int]:
    return [(i * 7 + 3) % 32000 for i in range(count)]


class ModeAndConfigTests(unittest.TestCase):
    def test_auto_mode_selection_threshold(self) -> None:
        self.assertEqual(fa.resolve_mode("auto", 12.5, 45.0), "dual")
        self.assertEqual(fa.resolve_mode("auto", 45.0, 45.0), "dual")
        self.assertEqual(fa.resolve_mode("auto", 45.01, 45.0), "swap")
        self.assertEqual(fa.resolve_mode("dual", 80.0, 45.0), "dual")
        self.assertEqual(fa.resolve_mode("swap", 4.0, 45.0), "swap")

    def test_effective_depths_auto_cap(self) -> None:
        self.assertEqual(
            fa.effective_depths([8192], max_context=8192, gen=128, gen_long=512),
            (7680,),
        )
        self.assertEqual(
            fa.effective_depths([8192, 16384], max_context=16384, gen=128, gen_long=256),
            (8192, 16128),
        )
        self.assertEqual(
            fa.effective_depths([8192], max_context=None, gen=128, gen_long=256),
            (8192,),
        )

    def test_estimate_model_size_gib_and_read_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            f1 = root / "weights.bin"
            f1.write_bytes(b"\x00" * 1024 * 1024)  # 1 MiB
            gib = fa.estimate_model_size_gib([f1])
            self.assertAlmostEqual(gib, 1.0 / 1024.0, places=6)
            self.assertEqual(fa.estimate_model_size_gib([f1], override_gib=50.0), 50.0)

            ids_path = root / "ids.i32"
            ids_path.write_bytes(struct.pack("<4i", 10, 20, 30, 40))
            self.assertEqual(fa.read_ids(ids_path), [10, 20, 30, 40])


class FastAbbaExecutionTests(unittest.TestCase):
    def _small_cfg(self, **overrides: Any) -> fa.BenchConfig:
        base: dict[str, Any] = {
            "model": "test-model",
            "reference": "llama.cpp v1.0.0",
            "mode": "auto",
            "dual_limit_gib": 45.0,
            "blocks": 3,
            "repeats": 1,
            "depths": (64,),
            "cells": (1, 2),
            "prompt": 32,
            "gen": 4,
            "gen_long": 8,
            "fail_fast": 0.96,
        }
        base.update(overrides)
        return fa.BenchConfig(**base)

    def test_dual_resident_abba_sequencing_and_qualified_verdict(self) -> None:
        tracker = _OverlapTracker()
        # llmp is clearly faster than ref on both prefill and decode, with
        # decode spans large enough (>= 10ms) that OS sleep jitter stays small.
        llmp = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.006,
            tok_s=300.0,
        )
        ref = _MockEngineServer(
            engine_key="ref",
            api="llama",
            model="test-model",
            tracker=tracker,
            prefill_s=0.024,
            tok_s=80.0,
        )
        drops = 0

        def drop_caches() -> None:
            nonlocal drops
            drops += 1

        cfg = self._small_cfg(mode="auto")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp) / "dual_run"
            summary = fa.run_abba(
                cfg=cfg,
                ids=_make_ids(),
                llmp_server=llmp,
                ref_server=ref,
                out_dir=out_dir,
                model_size_gib=20.0,  # <= 45 GiB -> auto selects dual
                drop_caches_fn=drop_caches,
            )

            self.assertEqual(summary["mode"], "dual")
            self.assertEqual(summary["blocks_completed"], 3)
            self.assertFalse(summary["early_stopped"])
            self.assertTrue(summary["greedy_ok"])
            self.assertEqual(summary["cache_n_violations"], 0)
            self.assertEqual(summary["verdict"], "QUALIFIED")
            self.assertEqual(summary["gate_verdict"], "QUALIFIED")

            # Only 1 startup and 1 stop per engine; both resident concurrently.
            self.assertEqual(llmp.start_count, 1)
            self.assertEqual(ref.start_count, 1)
            self.assertEqual(llmp.stop_count, 1)
            self.assertEqual(ref.stop_count, 1)
            self.assertEqual(tracker.max_simultaneous_servers, 2)
            # Zero cache drops in dual mode.
            self.assertEqual(drops, 0)
            # Strict sequential request execution across engines (zero overlap).
            self.assertEqual(tracker.cross_engine_overlaps, 0)
            # Exact ABBA arm ordering across 3 blocks (12 arms).
            arm_engines = [a["engine"] for a in summary["arms"]]
            self.assertEqual(arm_engines, ["llmp", "ref", "ref", "llmp"] * 3)
            # Every llama-server request explicitly passed cache_prompt=False.
            self.assertTrue(ref.requests_seen)
            self.assertTrue(all(r.get("cache_prompt") is False for r in ref.requests_seen))
            # Every llmp-runtime request carried a fresh unique X-Request-Id.
            self.assertEqual(len(llmp.request_ids), len(set(llmp.request_ids)))
            self.assertEqual(len(llmp.request_ids), len(llmp.requests_seen))

            # Output files exist and match canonical schema.
            self.assertTrue((out_dir / "summary.json").is_file())
            self.assertTrue((out_dir / "summary.md").is_file())
            md = (out_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIn("QUALIFIED", md)
            self.assertIn("prefill_64", md)
            self.assertIn("decode_64", md)
            self.assertIn("c2_decode", md)

    def test_llama_cache_n_violation_fails_immediately(self) -> None:
        tracker = _OverlapTracker()
        llmp = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.005,
            tok_s=1000.0,
        )
        ref = _MockEngineServer(
            engine_key="ref",
            api="llama",
            model="test-model",
            tracker=tracker,
            prefill_s=0.010,
            tok_s=600.0,
            cache_n_override=64,  # violation!
        )
        cfg = self._small_cfg(mode="dual")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(fa.CacheViolationError):
                fa.run_abba(
                    cfg=cfg,
                    ids=_make_ids(),
                    llmp_server=llmp,
                    ref_server=ref,
                    out_dir=pathlib.Path(tmp) / "cache_fail",
                    model_size_gib=10.0,
                )
        # Servers must still be stopped cleanly even on immediate failure.
        self.assertEqual(llmp.stop_count, 1)
        self.assertEqual(ref.stop_count, 1)

    def test_sequential_swap_mode_single_cache_drop_per_switch(self) -> None:
        tracker = _OverlapTracker()
        llmp = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.006,
            tok_s=300.0,
        )
        ref = _MockEngineServer(
            engine_key="ref",
            api="llama",
            model="test-model",
            tracker=tracker,
            prefill_s=0.024,
            tok_s=80.0,
        )
        drop_events: list[int] = []

        def drop_caches() -> None:
            drop_events.append(llmp.start_count + ref.start_count)

        cfg = self._small_cfg(mode="auto", blocks=2)
        with tempfile.TemporaryDirectory() as tmp:
            summary = fa.run_abba(
                cfg=cfg,
                ids=_make_ids(),
                llmp_server=llmp,
                ref_server=ref,
                out_dir=pathlib.Path(tmp) / "swap_run",
                model_size_gib=60.0,  # > 45 GiB -> auto selects swap
                drop_caches_fn=drop_caches,
            )

        self.assertEqual(summary["mode"], "swap")
        self.assertEqual(summary["blocks_completed"], 2)
        self.assertEqual(summary["verdict"], "QUALIFIED")
        # Never more than 1 server running at a time in swap mode.
        self.assertEqual(tracker.max_simultaneous_servers, 1)
        self.assertEqual(tracker.cross_engine_overlaps, 0)
        # 2 blocks = 8 arms: A, B, B, A, A, B, B, A
        # Engine switches: None->A (0), A->B (1), B->A (3), A->B (5), B->A (7) => 5 drops!
        # No drop between B1->B2, A2->A3, or between speed and batch inside an arm.
        self.assertEqual(drop_events, [0, 1, 3, 5, 7])
        self.assertEqual(llmp.start_count, 4)
        self.assertEqual(ref.start_count, 4)
        self.assertEqual(llmp.stop_count, 4)
        self.assertEqual(ref.stop_count, 4)

    def test_fail_fast_block1_on_slow_ratio(self) -> None:
        tracker = _OverlapTracker()
        # Make llmp clearly slower than ref (~0.5x).
        llmp = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.025,
            tok_s=300.0,
        )
        ref = _MockEngineServer(
            engine_key="ref",
            api="llama",
            model="test-model",
            tracker=tracker,
            prefill_s=0.008,
            tok_s=1000.0,
        )
        cfg = self._small_cfg(mode="dual", blocks=3, fail_fast=0.96)
        with tempfile.TemporaryDirectory() as tmp:
            summary = fa.run_abba(
                cfg=cfg,
                ids=_make_ids(),
                llmp_server=llmp,
                ref_server=ref,
                out_dir=pathlib.Path(tmp) / "ff_slow",
                model_size_gib=15.0,
            )

        self.assertTrue(summary["early_stopped"])
        self.assertEqual(summary["blocks_completed"], 1)
        self.assertEqual(len(summary["arms"]), 4)  # Only Block 1 (A, B, B, A)
        self.assertEqual(summary["verdict"], "NOT_QUALIFIED (early_stop_block1)")
        self.assertTrue(
            any("fail_fast" in r for r in summary["early_stop_reasons"]),
            summary["early_stop_reasons"],
        )

    def test_fail_fast_block1_on_greedy_mismatch(self) -> None:
        tracker = _OverlapTracker()
        # llmp is faster than ref, but concurrent batch diverges from solo greedy!
        llmp = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.006,
            tok_s=300.0,
            corrupt_concurrent_greedy=True,
        )
        ref = _MockEngineServer(
            engine_key="ref",
            api="llama",
            model="test-model",
            tracker=tracker,
            prefill_s=0.024,
            tok_s=80.0,
        )
        cfg = self._small_cfg(mode="dual", blocks=3, fail_fast=0.96)
        with tempfile.TemporaryDirectory() as tmp:
            summary = fa.run_abba(
                cfg=cfg,
                ids=_make_ids(),
                llmp_server=llmp,
                ref_server=ref,
                out_dir=pathlib.Path(tmp) / "ff_greedy",
                model_size_gib=15.0,
            )

        self.assertTrue(summary["early_stopped"])
        self.assertEqual(summary["blocks_completed"], 1)
        self.assertFalse(summary["greedy_ok"])
        self.assertEqual(summary["verdict"], "NOT_QUALIFIED (early_stop_block1)")
        self.assertTrue(
            any("greedy_ok=false" in r for r in summary["early_stop_reasons"]),
            summary["early_stop_reasons"],
        )

    def test_fail_fast_disabled_runs_all_blocks(self) -> None:
        tracker = _OverlapTracker()
        llmp = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.020,
            tok_s=350.0,
        )
        ref = _MockEngineServer(
            engine_key="ref",
            api="llama",
            model="test-model",
            tracker=tracker,
            prefill_s=0.008,
            tok_s=1000.0,
        )
        cfg = self._small_cfg(mode="dual", blocks=2, fail_fast=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            summary = fa.run_abba(
                cfg=cfg,
                ids=_make_ids(),
                llmp_server=llmp,
                ref_server=ref,
                out_dir=pathlib.Path(tmp) / "ff_disabled",
                model_size_gib=15.0,
            )

        self.assertFalse(summary["early_stopped"])
        self.assertEqual(summary["blocks_completed"], 2)
        self.assertEqual(summary["verdict"], "NOT_QUALIFIED")

    def test_vllm_openai_reference_api_support(self) -> None:
        tracker = _OverlapTracker()
        llmp = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.006,
            tok_s=300.0,
        )
        vllm_ref = _MockEngineServer(
            engine_key="ref",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.024,
            tok_s=80.0,
        )
        cfg = self._small_cfg(mode="dual", reference="vLLM v0.33.0", blocks=2)
        with tempfile.TemporaryDirectory() as tmp:
            summary = fa.run_abba(
                cfg=cfg,
                ids=_make_ids(),
                llmp_server=llmp,
                ref_server=vllm_ref,
                out_dir=pathlib.Path(tmp) / "vllm_dual",
                model_size_gib=25.0,
            )

        self.assertEqual(summary["verdict"], "QUALIFIED")
        self.assertEqual(summary["reference"], "vLLM v0.33.0")
        self.assertEqual(tracker.cross_engine_overlaps, 0)


if __name__ == "__main__":
    unittest.main()
