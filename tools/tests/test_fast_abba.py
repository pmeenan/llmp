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

    def test_resolve_split_phases(self) -> None:
        self.assertTrue(fa.resolve_split_phases("auto", "llama", "dual"))
        self.assertFalse(fa.resolve_split_phases("auto", "llmp", "dual"))
        self.assertTrue(fa.resolve_split_phases("always", "llmp", "dual"))
        self.assertFalse(fa.resolve_split_phases("never", "llama", "dual"))
        self.assertFalse(fa.resolve_split_phases("auto", "llama", "swap"))
        self.assertFalse(fa.resolve_split_phases("always", "llama", "swap"))

    def test_build_servers_from_args_split_phases_llama_vs_vllm(self) -> None:
        parser = fa.build_parser()
        base_argv = [
            "--model",
            "gemma-4",
            "--ids",
            "/tmp/ids.i32",
            "--out",
            "/tmp/out",
            "--runtime",
            "/tmp/llmp-runtime",
            "--store",
            "/tmp/store",
            "--artifact",
            "art-1",
            "--checkpoint",
            "/tmp/model.gguf",
            "--slots",
            "4",
            "--context",
            "16384",
        ]

        # llama in dual mode (auto -> split_phases=True):
        # Phase 1: slots=1, context=16384; Phase 2: slots=4, llmp ctx=4096, llama -c 6144
        llama_args = parser.parse_args(base_argv + ["--ref-engine", "llama"])
        llmp_s, ref_s, llmp_b, ref_b = fa.build_servers_from_args(
            llama_args, resolved_mode="dual", split_phases=True
        )
        self.assertIsInstance(llmp_s, fa.LlmpRuntimeServer)
        self.assertIsInstance(ref_s, fa.DockerLlamaServer)
        self.assertIsInstance(llmp_b, fa.LlmpRuntimeServer)
        self.assertIsInstance(ref_b, fa.DockerLlamaServer)
        assert isinstance(llmp_s, fa.LlmpRuntimeServer)
        assert isinstance(ref_s, fa.DockerLlamaServer)
        assert isinstance(llmp_b, fa.LlmpRuntimeServer)
        assert isinstance(ref_b, fa.DockerLlamaServer)
        self.assertEqual((llmp_s.slots, llmp_s.context), (1, 16384))
        self.assertEqual((ref_s.slots, ref_s.context), (1, 16384))
        self.assertEqual((llmp_b.slots, llmp_b.context), (4, 4096))
        self.assertEqual((ref_b.slots, ref_b.context), (4, 6144))

        # max-context caps Phase 1 speed context cleanly.
        capped_args = parser.parse_args(
            base_argv + ["--ref-engine", "llama", "--max-context", "8192"]
        )
        llmp_s2, ref_s2, llmp_b2, ref_b2 = fa.build_servers_from_args(
            capped_args, resolved_mode="dual", split_phases=True
        )
        assert isinstance(llmp_s2, fa.LlmpRuntimeServer)
        assert isinstance(ref_s2, fa.DockerLlamaServer)
        assert isinstance(llmp_b2, fa.LlmpRuntimeServer)
        assert isinstance(ref_b2, fa.DockerLlamaServer)
        self.assertEqual((llmp_s2.slots, llmp_s2.context), (1, 8192))
        self.assertEqual((ref_s2.slots, ref_s2.context), (1, 8192))
        self.assertEqual((llmp_b2.slots, llmp_b2.context), (4, 4096))
        self.assertEqual((ref_b2.slots, ref_b2.context), (4, 6144))

        # vllm in dual mode (auto -> split_phases=False): single server pair, slots=4.
        vllm_args = parser.parse_args(base_argv + ["--ref-engine", "vllm"])
        llmp_v, ref_v, llmp_vb, ref_vb = fa.build_servers_from_args(
            vllm_args, resolved_mode="dual", split_phases=False
        )
        assert isinstance(llmp_v, fa.LlmpRuntimeServer)
        assert isinstance(ref_v, fa.DockerVllmServer)
        self.assertIsNone(llmp_vb)
        self.assertIsNone(ref_vb)
        self.assertEqual((llmp_v.slots, llmp_v.context), (4, 16384))
        self.assertEqual((ref_v.slots, ref_v.context), (4, 16384))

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
        # Phase 1 (speed, slots=1) and Phase 2 (batch, slots=4) use distinct servers.
        llmp_speed = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.006,
            tok_s=300.0,
        )
        ref_speed = _MockEngineServer(
            engine_key="ref",
            api="llama",
            model="test-model",
            tracker=tracker,
            prefill_s=0.024,
            tok_s=80.0,
        )
        llmp_batch = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.006,
            tok_s=300.0,
        )
        ref_batch = _MockEngineServer(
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
                llmp_server=llmp_speed,
                ref_server=ref_speed,
                llmp_batch_server=llmp_batch,
                ref_batch_server=ref_batch,
                out_dir=out_dir,
                model_size_gib=20.0,  # <= 45 GiB -> auto selects dual
                drop_caches_fn=drop_caches,
            )

            self.assertEqual(summary["mode"], "dual")
            self.assertTrue(summary["split_phases"])
            self.assertEqual(summary["blocks_completed"], 3)
            self.assertEqual(summary["phase_blocks"], {"speed": 3, "batch": 3})
            self.assertFalse(summary["early_stopped"])
            self.assertTrue(summary["greedy_ok"])
            self.assertEqual(summary["cache_n_violations"], 0)
            self.assertEqual(summary["verdict"], "QUALIFIED")
            self.assertEqual(summary["gate_verdict"], "QUALIFIED")

            # 4 loads total (Phase 1 speed pair + Phase 2 batch pair), each started/stopped once.
            self.assertEqual(llmp_speed.start_count, 1)
            self.assertEqual(ref_speed.start_count, 1)
            self.assertEqual(llmp_speed.stop_count, 1)
            self.assertEqual(ref_speed.stop_count, 1)
            self.assertEqual(llmp_batch.start_count, 1)
            self.assertEqual(ref_batch.start_count, 1)
            self.assertEqual(llmp_batch.stop_count, 1)
            self.assertEqual(ref_batch.stop_count, 1)
            # Phase 1 stopped before Phase 2 started: never more than 2 servers resident.
            self.assertEqual(tracker.max_simultaneous_servers, 2)
            # Zero cache drops in dual mode.
            self.assertEqual(drops, 0)
            # Strict sequential request execution across engines (zero overlap).
            self.assertEqual(tracker.cross_engine_overlaps, 0)

            # Phase 1 servers only saw speed prompts (len=64); Phase 2 only saw batch prompts (len=32).
            self.assertTrue(llmp_speed.requests_seen)
            self.assertTrue(all(len(r["prompt"]) == 64 for r in llmp_speed.requests_seen))
            self.assertTrue(all(len(r["prompt"]) == 64 for r in ref_speed.requests_seen))
            self.assertTrue(llmp_batch.requests_seen)
            self.assertTrue(all(len(r["prompt"]) == 32 for r in llmp_batch.requests_seen))
            self.assertTrue(all(len(r["prompt"]) == 32 for r in ref_batch.requests_seen))

            # Exact ABBA arm ordering across 3 blocks in Phase 1 (speed) then 3 blocks in Phase 2 (batch).
            speed_arms = [a for a in summary["arms"] if a.get("phase") == "speed"]
            batch_arms = [a for a in summary["arms"] if a.get("phase") == "batch"]
            self.assertEqual([a["engine"] for a in speed_arms], ["llmp", "ref", "ref", "llmp"] * 3)
            self.assertEqual([a["engine"] for a in batch_arms], ["llmp", "ref", "ref", "llmp"] * 3)

            # Every llama-server request in both phases explicitly passed cache_prompt=False.
            all_ref_reqs = ref_speed.requests_seen + ref_batch.requests_seen
            self.assertTrue(all_ref_reqs)
            self.assertTrue(all(r.get("cache_prompt") is False for r in all_ref_reqs))
            # Every llmp-runtime request in both phases carried a fresh unique X-Request-Id.
            all_llmp_ids = llmp_speed.request_ids + llmp_batch.request_ids
            all_llmp_reqs = llmp_speed.requests_seen + llmp_batch.requests_seen
            self.assertEqual(len(all_llmp_ids), len(set(all_llmp_ids)))
            self.assertEqual(len(all_llmp_ids), len(all_llmp_reqs))

            # Every cell in parity_gate_input has all 3 paired blocks.
            for cell in summary["parity_gate_input"]["cells"]:
                self.assertEqual(len(cell["blocks"]), 3, cell["name"])

            # Output files exist and match canonical schema.
            self.assertTrue((out_dir / "summary.json").is_file())
            self.assertTrue((out_dir / "summary.md").is_file())
            md = (out_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIn("QUALIFIED", md)
            self.assertIn("split_phases=true", md)
            self.assertIn("prefill_64", md)
            self.assertIn("decode_64", md)
            self.assertIn("c2_decode", md)

    def test_llama_cache_n_violation_fails_immediately_phase1_and_phase2(self) -> None:
        # Phase 1 violation: fails immediately, stops Phase 1 servers, never starts Phase 2.
        tracker1 = _OverlapTracker()
        llmp_s = _MockEngineServer(
            engine_key="llmp", api="llmp", model="test-model",
            tracker=tracker1, prefill_s=0.005, tok_s=1000.0,
        )
        ref_s = _MockEngineServer(
            engine_key="ref", api="llama", model="test-model",
            tracker=tracker1, prefill_s=0.010, tok_s=600.0, cache_n_override=64,
        )
        llmp_b = _MockEngineServer(
            engine_key="llmp", api="llmp", model="test-model",
            tracker=tracker1, prefill_s=0.005, tok_s=1000.0,
        )
        ref_b = _MockEngineServer(
            engine_key="ref", api="llama", model="test-model",
            tracker=tracker1, prefill_s=0.010, tok_s=600.0,
        )
        cfg = self._small_cfg(mode="dual")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(fa.CacheViolationError):
                fa.run_abba(
                    cfg=cfg,
                    ids=_make_ids(),
                    llmp_server=llmp_s,
                    ref_server=ref_s,
                    llmp_batch_server=llmp_b,
                    ref_batch_server=ref_b,
                    out_dir=pathlib.Path(tmp) / "cache_fail_p1",
                    model_size_gib=10.0,
                )
        self.assertEqual(llmp_s.stop_count, 1)
        self.assertEqual(ref_s.stop_count, 1)
        self.assertEqual(llmp_b.start_count, 0)
        self.assertEqual(ref_b.start_count, 0)

        # Phase 2 violation: Phase 1 succeeds and stops cleanly, Phase 2 fails immediately and stops.
        tracker2 = _OverlapTracker()
        llmp_s2 = _MockEngineServer(
            engine_key="llmp", api="llmp", model="test-model",
            tracker=tracker2, prefill_s=0.005, tok_s=300.0,
        )
        ref_s2 = _MockEngineServer(
            engine_key="ref", api="llama", model="test-model",
            tracker=tracker2, prefill_s=0.020, tok_s=80.0, cache_n_override=0,
        )
        llmp_b2 = _MockEngineServer(
            engine_key="llmp", api="llmp", model="test-model",
            tracker=tracker2, prefill_s=0.005, tok_s=300.0,
        )
        ref_b2 = _MockEngineServer(
            engine_key="ref", api="llama", model="test-model",
            tracker=tracker2, prefill_s=0.020, tok_s=80.0, cache_n_override=32,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(fa.CacheViolationError):
                fa.run_abba(
                    cfg=self._small_cfg(mode="dual", blocks=1),
                    ids=_make_ids(),
                    llmp_server=llmp_s2,
                    ref_server=ref_s2,
                    llmp_batch_server=llmp_b2,
                    ref_batch_server=ref_b2,
                    out_dir=pathlib.Path(tmp) / "cache_fail_p2",
                    model_size_gib=10.0,
                )
        self.assertEqual(llmp_s2.stop_count, 1)
        self.assertEqual(ref_s2.stop_count, 1)
        self.assertEqual(llmp_b2.stop_count, 1)
        self.assertEqual(ref_b2.stop_count, 1)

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

    def test_fail_fast_block1_on_slow_ratio_phase1_skips_phase2(self) -> None:
        tracker = _OverlapTracker()
        # Make llmp clearly slower than ref (~0.5x) in Phase 1 (speed).
        llmp_s = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.025,
            tok_s=300.0,
        )
        ref_s = _MockEngineServer(
            engine_key="ref",
            api="llama",
            model="test-model",
            tracker=tracker,
            prefill_s=0.008,
            tok_s=1000.0,
        )
        llmp_b = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.006,
            tok_s=300.0,
        )
        ref_b = _MockEngineServer(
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
                llmp_server=llmp_s,
                ref_server=ref_s,
                llmp_batch_server=llmp_b,
                ref_batch_server=ref_b,
                out_dir=pathlib.Path(tmp) / "ff_slow_p1",
                model_size_gib=15.0,
            )

        self.assertTrue(summary["early_stopped"])
        self.assertEqual(summary["blocks_completed"], 1)
        self.assertEqual(summary["phase_blocks"], {"speed": 1, "batch": 0})
        self.assertEqual(len(summary["arms"]), 4)  # Only Phase 1 Block 1 (A, B, B, A)
        self.assertEqual(llmp_b.start_count, 0)
        self.assertEqual(ref_b.start_count, 0)
        self.assertEqual(summary["verdict"], "NOT_QUALIFIED (early_stop_block1)")
        self.assertTrue(
            any("fail_fast" in r for r in summary["early_stop_reasons"]),
            summary["early_stop_reasons"],
        )

    def test_fail_fast_block1_on_slow_ratio_phase2(self) -> None:
        tracker = _OverlapTracker()
        # Phase 1 (speed): llmp is faster than ref -> completes all 3 blocks.
        llmp_s = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.006,
            tok_s=300.0,
        )
        ref_s = _MockEngineServer(
            engine_key="ref",
            api="llama",
            model="test-model",
            tracker=tracker,
            prefill_s=0.024,
            tok_s=80.0,
        )
        # Phase 2 (batch): llmp is slower than ref -> early-stops after Phase 2 Block 1.
        llmp_b = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.025,
            tok_s=80.0,
        )
        ref_b = _MockEngineServer(
            engine_key="ref",
            api="llama",
            model="test-model",
            tracker=tracker,
            prefill_s=0.006,
            tok_s=400.0,
        )
        cfg = self._small_cfg(mode="dual", blocks=3, fail_fast=0.96)
        with tempfile.TemporaryDirectory() as tmp:
            summary = fa.run_abba(
                cfg=cfg,
                ids=_make_ids(),
                llmp_server=llmp_s,
                ref_server=ref_s,
                llmp_batch_server=llmp_b,
                ref_batch_server=ref_b,
                out_dir=pathlib.Path(tmp) / "ff_slow_p2",
                model_size_gib=15.0,
            )

        self.assertTrue(summary["early_stopped"])
        self.assertEqual(summary["blocks_completed"], 1)
        self.assertEqual(summary["phase_blocks"], {"speed": 3, "batch": 1})
        self.assertEqual(summary["verdict"], "NOT_QUALIFIED (early_stop_block1)")
        self.assertEqual(tracker.cross_engine_overlaps, 0)
        self.assertTrue(
            any("c1_decode" in r or "c2_decode" in r for r in summary["early_stop_reasons"]),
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
        self.assertEqual(summary["phase_blocks"], {"speed": 3, "batch": 1})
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
        # vLLM uses single dual-resident startup under split_phases="auto" (2 loads total).
        self.assertFalse(summary["split_phases"])
        self.assertEqual(llmp.start_count, 1)
        self.assertEqual(vllm_ref.start_count, 1)
        self.assertEqual(tracker.cross_engine_overlaps, 0)

    def test_split_phases_never_uses_single_dual_startup_for_llama(self) -> None:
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
        cfg = self._small_cfg(mode="dual", split_phases="never", blocks=2)
        with tempfile.TemporaryDirectory() as tmp:
            summary = fa.run_abba(
                cfg=cfg,
                ids=_make_ids(),
                llmp_server=llmp,
                ref_server=ref,
                out_dir=pathlib.Path(tmp) / "llama_unsplit",
                model_size_gib=20.0,
            )

        self.assertEqual(summary["verdict"], "QUALIFIED")
        self.assertFalse(summary["split_phases"])
        self.assertEqual(llmp.start_count, 1)
        self.assertEqual(ref.start_count, 1)
        self.assertEqual(tracker.cross_engine_overlaps, 0)


if __name__ == "__main__":
    unittest.main()
