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
import types
import unittest
import unittest.mock
from typing import Any

sys.dont_write_bytecode = True

TOOLS_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import fast_abba as fa  # noqa: E402


class _VirtualClock:
    """fast_abba's `time.monotonic` in tests: only mock-engine replies advance it.

    fast_abba derives decode rates by subtracting the walls of separate
    requests, so real sleeps a few milliseconds apart go non-positive as soon
    as the host is loaded. Requests inside `together` overlap: each worker
    thread keeps its own offset and the batch costs the longest one.
    `sleep` stays real and does not advance the clock: no wait-loops under it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._now = 1000.0
        self._batch_size = 1
        self._batch_elapsed = 0.0
        self._local = threading.local()

    def monotonic(self) -> float:
        with self._lock:
            if threading.current_thread() is threading.main_thread():
                return self._now + self._batch_elapsed
            return self._now + getattr(self._local, "elapsed", 0.0)

    def post_json(self, real: Any, base: str, path: str, body: dict[str, Any], **kwargs: Any) -> Any:
        server = _MockEngineServer.by_base[base]
        server.tracker.enter_request(server.engine_key)
        try:
            reply = real(base, path, {**body, "_mock_batch": self._batch_size}, **kwargs)
        finally:
            server.tracker.exit_request(server.engine_key)
        wall = reply.pop("_mock_wall_s")
        with self._lock:
            if threading.current_thread() is threading.main_thread():
                self._now += wall
            else:
                self._local.elapsed = getattr(self._local, "elapsed", 0.0) + wall
                self._batch_elapsed = max(self._batch_elapsed, self._local.elapsed)
        return reply

    def together(self, real: Any, api: str, base: str, model: str, prompts: Any,
                 *args: Any, **kwargs: Any) -> Any:
        self._close_batch()  # warmup_engine's thread pool runs outside `together`
        self._batch_size = len(prompts)
        try:
            return real(api, base, model, prompts, *args, **kwargs)
        finally:
            self._close_batch()
            self._batch_size = 1

    def _close_batch(self) -> None:
        with self._lock:
            self._now += self._batch_elapsed
            self._batch_elapsed = 0.0


class _VirtualTimeTestCase(unittest.TestCase):
    """Base for tests that time `_MockEngineServer` requests through fast_abba."""

    def setUp(self) -> None:
        clock = _VirtualClock()
        real_post, real_together = fa.post_json, fa.together
        fake_time = types.SimpleNamespace(monotonic=clock.monotonic, sleep=time.sleep)
        for name, value in (
            ("time", fake_time),
            ("post_json", lambda *a, **kw: clock.post_json(real_post, *a, **kw)),
            ("together", lambda *a, **kw: clock.together(real_together, *a, **kw)),
        ):
            patcher = unittest.mock.patch.object(fa, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)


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

    by_base: dict[str, _MockEngineServer] = {}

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
        self.start_run_dirs: list[pathlib.Path] = []
        self.requests_seen: list[dict[str, Any]] = []
        self.request_ids: list[str] = []
        self._req_lock = threading.Lock()
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self, run_dir: pathlib.Path) -> str:
        self.start_count += 1
        self.start_run_dirs.append(run_dir)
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
                concurrent = payload.pop("_mock_batch", 1) > 1

                with outer._req_lock:
                    outer.requests_seen.append(payload)
                    if req_id:
                        outer.request_ids.append(req_id)

                if outer.api == "llmp":
                    gen = int(payload["max_tokens"])
                    probs = bool(payload.get("logprobs"))
                else:
                    gen = int(payload["n_predict"])
                    probs = bool(payload.get("n_probs"))

                # Simulated wall time (prefill + decode), applied to the
                # client's _VirtualClock instead of slept.
                wall_s = outer.prefill_s + max(gen - 1, 0) / outer.tok_s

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

                resp["_mock_wall_s"] = wall_s
                raw = json.dumps(resp).encode("utf-8")

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self._httpd.server_address[1]
        self._base = f"http://127.0.0.1:{port}"
        self.by_base[self._base] = self
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self._base

    def stop(self) -> None:
        self.stop_count += 1
        if self._httpd is not None:
            del self.by_base[self._base]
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
        assert isinstance(ref_v, fa.DockerVllmServer)
        default_cmd = ref_v.build_docker_cmd("test-vllm")
        lf_default_idx = default_cmd.index("--load-format")
        self.assertEqual(default_cmd[lf_default_idx + 1], "instanttensor")
        self.assertNotIn("/tmp/vllm:rw", " ".join(default_cmd))

        # vllm fast-load and persistent compile cache flags propagate cleanly.
        with tempfile.TemporaryDirectory() as cache_tmp:
            vllm_fast_args = parser.parse_args(
                base_argv
                + [
                    "--ref-engine",
                    "vllm",
                    "--vllm-load-format",
                    "fastsafetensors",
                    "--vllm-cache-dir",
                    cache_tmp,
                ]
            )
            _, ref_fast, _, _ = fa.build_servers_from_args(
                vllm_fast_args, resolved_mode="swap", split_phases=False
            )
            assert isinstance(ref_fast, fa.DockerVllmServer)
            self.assertEqual(ref_fast.load_format, "fastsafetensors")
            self.assertEqual(ref_fast.cache_dir, pathlib.Path(cache_tmp).resolve())
            fast_cmd = ref_fast.build_docker_cmd("test-vllm-fast")
            lf_idx = fast_cmd.index("--load-format")
            self.assertEqual(fast_cmd[lf_idx + 1], "fastsafetensors")
            self.assertIn(f"{pathlib.Path(cache_tmp).resolve()}:/tmp/vllm:rw", fast_cmd)
            self.assertIn("VLLM_CACHE_ROOT=/tmp/vllm", fast_cmd)
            self.assertIn("TRITON_CACHE_DIR=/tmp/vllm/triton", fast_cmd)
            self.assertIn("TORCHINDUCTOR_CACHE_DIR=/tmp/vllm/inductor", fast_cmd)
            self.assertIn("FLASHINFER_WORKSPACE_BASE=/tmp/vllm/flashinfer", fast_cmd)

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


class FastAbbaExecutionTests(_VirtualTimeTestCase):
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
            "telemetry": False,
        }
        base.update(overrides)
        return fa.BenchConfig(**base)

    def test_dual_resident_abba_sequencing_and_qualified_verdict(self) -> None:
        tracker = _OverlapTracker()
        # llmp is clearly faster than ref on both prefill and decode.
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
            out_dir = pathlib.Path(tmp) / "swap_run"
            summary = fa.run_abba(
                cfg=cfg,
                ids=_make_ids(),
                llmp_server=llmp,
                ref_server=ref,
                out_dir=out_dir,
                model_size_gib=60.0,  # > 45 GiB -> auto selects swap
                drop_caches_fn=drop_caches,
            )

        self.assertEqual(summary["mode"], "swap")
        self.assertEqual(summary["blocks_completed"], 2)
        self.assertEqual(summary["verdict"], "QUALIFIED")
        # Never more than 1 server running at a time in swap mode.
        self.assertEqual(tracker.max_simultaneous_servers, 1)
        self.assertEqual(tracker.cross_engine_overlaps, 0)
        self.assertEqual(tracker.running_servers, set())
        # 2 blocks = 8 arms: A, B, B, A, A, B, B, A
        # Consecutive same-engine arms (B1->B2, A2->A3) reuse the already-started server!
        # Engine switches: None->A (0), A->B (1), B->A (2), A->B (3), B->A (4) => 5 drops.
        self.assertEqual(drop_events, [0, 1, 2, 3, 4])
        self.assertEqual(llmp.start_count, 3)
        self.assertEqual(ref.start_count, 2)
        self.assertEqual(llmp.stop_count, 3)
        self.assertEqual(ref.stop_count, 2)
        self.assertEqual(
            llmp.start_run_dirs,
            [out_dir / "b1_llmp_1", out_dir / "b1_llmp_4", out_dir / "b2_llmp_4"],
        )
        self.assertEqual(
            ref.start_run_dirs,
            [out_dir / "b1_ref_2", out_dir / "b2_ref_2"],
        )

    def test_swap_mode_reuses_consecutive_same_engine_blocks3(self) -> None:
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

        cfg = self._small_cfg(mode="swap", blocks=3)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp) / "swap_b3"
            summary = fa.run_abba(
                cfg=cfg,
                ids=_make_ids(),
                llmp_server=llmp,
                ref_server=ref,
                out_dir=out_dir,
                model_size_gib=60.0,
                drop_caches_fn=drop_caches,
            )

        self.assertEqual(summary["mode"], "swap")
        self.assertEqual(summary["blocks_completed"], 3)
        self.assertEqual(summary["verdict"], "QUALIFIED")
        self.assertEqual(tracker.max_simultaneous_servers, 1)
        self.assertEqual(tracker.cross_engine_overlaps, 0)
        self.assertEqual(tracker.running_servers, set())
        # 3 blocks = 12 arms: A, B, B, A | A, B, B, A | A, B, B, A
        # -> llmp starts 4 times (b1_1, b1_4, b2_4, b3_4), ref starts 3 times (b1_2, b2_2, b3_2).
        self.assertEqual(llmp.start_count, 4)
        self.assertEqual(ref.start_count, 3)
        self.assertEqual(llmp.stop_count, 4)
        self.assertEqual(ref.stop_count, 3)
        self.assertEqual(drop_events, [0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(
            llmp.start_run_dirs,
            [
                out_dir / "b1_llmp_1",
                out_dir / "b1_llmp_4",
                out_dir / "b2_llmp_4",
                out_dir / "b3_llmp_4",
            ],
        )
        self.assertEqual(
            ref.start_run_dirs,
            [out_dir / "b1_ref_2", out_dir / "b2_ref_2", out_dir / "b3_ref_2"],
        )

    def test_swap_mode_cleanup_on_early_stop_and_exception(self) -> None:
        # Case 1: early-stop after Block 1 cleanly stops the active server.
        tracker1 = _OverlapTracker()
        llmp_slow = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker1,
            prefill_s=0.025,
            tok_s=80.0,
        )
        ref_fast = _MockEngineServer(
            engine_key="ref",
            api="llama",
            model="test-model",
            tracker=tracker1,
            prefill_s=0.006,
            tok_s=400.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            summary = fa.run_abba(
                cfg=self._small_cfg(mode="swap", blocks=3, fail_fast=0.96),
                ids=_make_ids(),
                llmp_server=llmp_slow,
                ref_server=ref_fast,
                out_dir=pathlib.Path(tmp) / "swap_early_stop",
                model_size_gib=60.0,
            )
        self.assertTrue(summary["early_stopped"])
        self.assertEqual(summary["blocks_completed"], 1)
        self.assertEqual(llmp_slow.start_count, 2)
        self.assertEqual(llmp_slow.stop_count, 2)
        self.assertEqual(ref_fast.start_count, 1)
        self.assertEqual(ref_fast.stop_count, 1)
        self.assertEqual(tracker1.running_servers, set())

        # Case 2: exception raised mid-run on a reused arm cleanly stops the active server.
        tracker2 = _OverlapTracker()
        llmp2 = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker2,
            prefill_s=0.006,
            tok_s=300.0,
        )
        ref2 = _MockEngineServer(
            engine_key="ref",
            api="llama",
            model="test-model",
            tracker=tracker2,
            prefill_s=0.024,
            tok_s=80.0,
        )
        orig_run = fa.run_arm_workload
        calls = 0

        def failing_workload(**kwargs: Any) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            if kwargs["arm_label"] == "b1_ref_3":
                raise RuntimeError("boom on reused ref arm")
            return orig_run(**kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            with unittest.mock.patch.object(fa, "run_arm_workload", side_effect=failing_workload):
                with self.assertRaisesRegex(RuntimeError, "boom on reused ref arm"):
                    fa.run_abba(
                        cfg=self._small_cfg(mode="swap", blocks=3),
                        ids=_make_ids(),
                        llmp_server=llmp2,
                        ref_server=ref2,
                        out_dir=pathlib.Path(tmp) / "swap_exc",
                        model_size_gib=60.0,
                    )
        self.assertEqual(calls, 3)  # b1_llmp_1, b1_ref_2, b1_ref_3
        self.assertEqual(llmp2.start_count, 1)
        self.assertEqual(llmp2.stop_count, 1)
        self.assertEqual(ref2.start_count, 1)
        self.assertEqual(ref2.stop_count, 1)
        self.assertEqual(tracker2.running_servers, set())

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

        self.assertFalse(summary["early_stopped"])
        self.assertEqual(summary["blocks_completed"], 3)
        self.assertEqual(summary["phase_blocks"], {"speed": 3, "batch": 3})
        self.assertFalse(summary["greedy_ok"])
        self.assertTrue(len(summary["greedy_failures"]) > 0)
        self.assertEqual(summary["verdict"], "QUALIFIED")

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
            prefill_s=0.008,
            tok_s=150.0,
        )
        vllm_ref = _MockEngineServer(
            engine_key="ref",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.030,
            tok_s=50.0,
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


class TogetherConcurrencyTests(unittest.TestCase):
    def test_all_requests_are_in_flight_before_any_returns(self) -> None:
        # The mock engines take concurrency from the batch size, so this is
        # what catches a `together` that serializes its requests.
        for n in (2, 4):
            with self.subTest(cell=n):
                barrier = threading.Barrier(n, timeout=10.0)

                def post(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
                    barrier.wait()  # BrokenBarrierError unless all n callers arrive
                    return {"choices": [{}], "usage": {"completion_tokens": 1}}

                with unittest.mock.patch.object(fa, "post_json", side_effect=post):
                    _, results = fa.together("llmp", "http://unused", "m", [[1]] * n, 1)
                self.assertEqual(len(results), n)


class LlmpOnlyScreenTests(_VirtualTimeTestCase):
    def test_parser_defaults_and_llmp_only_optional_ref_flags(self) -> None:
        parser = fa.build_parser()
        args = parser.parse_args(
            [
                "--llmp-only",
                "--model",
                "test-model",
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
            ]
        )
        self.assertTrue(args.llmp_only)
        self.assertFalse(args.skip_speed)
        self.assertFalse(args.skip_batch)
        self.assertIsNone(args.ref_engine)
        self.assertIsNone(args.checkpoint)
        self.assertEqual(args.ref_image, "")

        srv_full = fa.build_llmp_server_from_args(args)
        self.assertEqual((srv_full.slots, srv_full.context), (4, 16384))

        args_skip_batch = parser.parse_args(
            [
                "--llmp-only",
                "--skip-batch",
                "--model",
                "test-model",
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
                "--max-context",
                "8192",
            ]
        )
        srv_speed = fa.build_llmp_server_from_args(args_skip_batch)
        self.assertEqual((srv_speed.slots, srv_speed.context), (1, 8192))

        args_skip_speed = parser.parse_args(
            [
                "--llmp-only",
                "--skip-speed",
                "--cells",
                "4",
                "--model",
                "test-model",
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
            ]
        )
        srv_batch = fa.build_llmp_server_from_args(args_skip_speed)
        self.assertEqual((srv_batch.slots, srv_batch.context), (4, 16384))

    def test_llmp_only_full_screen_cli_and_schema(self) -> None:
        tracker = _OverlapTracker()
        llmp = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.005,
            tok_s=120.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            ids_path = root / "ids.i32"
            ids = _make_ids(16384)
            ids_path.write_bytes(struct.pack(f"<{len(ids)}i", *ids))
            out_dir = root / "screen_full"

            with (
                unittest.mock.patch.object(fa, "LlmpRuntimeServer", return_value=llmp) as llmp_cls,
                unittest.mock.patch.object(fa, "DockerLlamaServer") as llama_cls,
                unittest.mock.patch.object(fa, "DockerVllmServer") as vllm_cls,
            ):
                rc = fa.main(
                    [
                        "--llmp-only",
                        "--model",
                        "test-model",
                        "--ids",
                        str(ids_path),
                        "--out",
                        str(out_dir),
                        "--runtime",
                        str(root / "llmp-runtime"),
                        "--store",
                        str(root / "store"),
                        "--artifact",
                        "art-1",
                        "--depths",
                        "8192",
                        "--cells",
                        "1,2,4",
                        "--prompt",
                        "32",
                        "--gen",
                        "4",
                        "--gen-long",
                        "8",
                        "--no-telemetry",
                    ]
                )

            self.assertEqual(rc, 0)
            llmp_cls.assert_called_once()
            llama_cls.assert_not_called()
            vllm_cls.assert_not_called()
            self.assertEqual(llmp.start_count, 1)
            self.assertEqual(llmp.stop_count, 1)
            self.assertEqual(llmp.start_run_dirs, [out_dir / "llmp_1"])
            self.assertEqual(tracker.running_servers, set())

            summary_path = out_dir / "screen_summary.json"
            md_path = out_dir / "screen_summary.md"
            self.assertTrue(summary_path.is_file())
            self.assertTrue(md_path.is_file())
            self.assertFalse((out_dir / "summary.json").exists())

            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            md = md_path.read_text(encoding="utf-8")
            self.assertEqual(summary["verdict"], "SCREEN_ONLY")
            self.assertNotIn("QUALIFIED", summary_path.read_text(encoding="utf-8"))
            self.assertNotIn("QUALIFIED", md)
            self.assertEqual(summary["blocks_planned"], 1)
            self.assertEqual(summary["blocks_completed"], 1)
            self.assertEqual(len(summary["arms"]), 1)
            self.assertEqual(summary["arms"][0]["arm_label"], "llmp_1")
            self.assertTrue(summary["greedy_ok"])
            for key in (
                "prefill_8k",
                "decode_8k",
                "c1_decode",
                "c2_decode",
                "c4_decode",
                "c1_wall_tok_s",
                "c2_wall_tok_s",
                "c4_wall_tok_s",
            ):
                self.assertIn(key, summary)
                self.assertGreater(summary[key], 0.0)
                self.assertIn(key, md)

    def test_llmp_only_skip_batch_runs_only_speed(self) -> None:
        tracker = _OverlapTracker()
        llmp = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.005,
            tok_s=120.0,
        )
        cfg = fa.BenchConfig(
            model="test-model",
            reference="llmp-only",
            depths=(8192,),
            cells=(1, 2, 4),
            prompt=32,
            gen=4,
            gen_long=8,
            skip_batch=True,
            telemetry=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp) / "screen_speed_only"
            summary = fa.run_llmp_only(
                cfg=cfg,
                ids=_make_ids(16384),
                llmp_server=llmp,
                out_dir=out_dir,
            )
            self.assertEqual(llmp.start_count, 1)
            self.assertEqual(llmp.stop_count, 1)
            self.assertEqual(summary["verdict"], "SCREEN_ONLY")
            self.assertIsNone(summary["greedy_ok"])
            self.assertEqual(summary["arms"][0]["batch"], [])
            self.assertEqual(len(summary["arms"][0]["speed"]), 1)
            # Warmup(8192) + gen=1, gen=4, gen=8 at depth=8192 -> 4 requests total.
            self.assertEqual([len(r["prompt"]) for r in llmp.requests_seen], [8192, 8192, 8192, 8192])
            self.assertIn("prefill_8k", summary)
            self.assertIn("decode_8k", summary)
            self.assertNotIn("c1_decode", summary)
            self.assertNotIn("c4_wall_tok_s", summary)

    def test_llmp_only_skip_speed_with_specific_cell(self) -> None:
        tracker = _OverlapTracker()
        llmp = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.005,
            tok_s=120.0,
        )
        cfg = fa.BenchConfig(
            model="test-model",
            reference="llmp-only",
            depths=(8192,),
            cells=(4,),
            prompt=32,
            gen=4,
            gen_long=8,
            skip_speed=True,
            telemetry=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp) / "screen_c4_only"
            summary = fa.run_llmp_only(
                cfg=cfg,
                ids=_make_ids(16384),
                llmp_server=llmp,
                out_dir=out_dir,
            )
            self.assertEqual(llmp.start_count, 1)
            self.assertEqual(llmp.stop_count, 1)
            self.assertEqual(summary["verdict"], "SCREEN_ONLY")
            self.assertTrue(summary["greedy_ok"])
            self.assertEqual(summary["arms"][0]["speed"], [])
            self.assertEqual([c["cell"] for c in summary["arms"][0]["batch"]], [4])
            # All requests (warmup + solo + c4) used prompt len 32, never 8192.
            self.assertTrue(all(len(r["prompt"]) == 32 for r in llmp.requests_seen))
            self.assertIn("c4_decode", summary)
            self.assertIn("c4_wall_tok_s", summary)
            self.assertNotIn("prefill_8k", summary)
            self.assertNotIn("decode_8k", summary)
            self.assertNotIn("c1_decode", summary)
            self.assertNotIn("c2_decode", summary)

    def test_main_requires_ref_without_llmp_only_and_rejects_skip_both(self) -> None:
        base_args = [
            "--model",
            "test-model",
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
        ]
        with self.assertRaises(SystemExit) as cm1:
            fa.main(base_args)
        self.assertEqual(cm1.exception.code, 2)

        with self.assertRaises(SystemExit) as cm2:
            fa.main(base_args + ["--llmp-only", "--skip-speed", "--skip-batch"])
        self.assertEqual(cm2.exception.code, 2)

    def test_llmp_only_stops_server_on_exception(self) -> None:
        tracker = _OverlapTracker()
        llmp = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.002,
            tok_s=500.0,
        )
        cfg = fa.BenchConfig(
            model="test-model",
            reference="llmp-only",
            depths=(64,),
            cells=(1,),
            prompt=32,
            gen=4,
            gen_long=8,
            telemetry=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with unittest.mock.patch.object(
                fa, "run_arm_workload", side_effect=RuntimeError("screen boom")
            ):
                with self.assertRaisesRegex(RuntimeError, "screen boom"):
                    fa.run_llmp_only(
                        cfg=cfg,
                        ids=_make_ids(1024),
                        llmp_server=llmp,
                        out_dir=pathlib.Path(tmp) / "screen_err",
                    )
        self.assertEqual(llmp.start_count, 1)
        self.assertEqual(llmp.stop_count, 1)
        self.assertEqual(tracker.running_servers, set())


def _write_mock_dense_artifact(artifact_dir: pathlib.Path, *, fp8_inputs: bool = False) -> None:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": "llmp-artifact",
        "format_version": 1,
        "model": {"architecture": "qwen2", "container": "safetensors", "expert_count": 0},
    }
    fmt_params = {"fp8_inputs": True, "block_rows": 128, "block_cols": 128} if fp8_inputs else {}
    enc = "fp8_scaled" if fp8_inputs else "q4_k"
    index = {
        "format": "llmp-index",
        "format_version": 1,
        "resources": [
            {
                "name": "token_embd.weight",
                "bytes": 200_000_000,
                "access": "rows",
                "part": "data",
                "format": {"encoding": "bf16", "layout": "dense", "ne": [4096, 25000], "params": {}, "stacked": 1},
            },
            {
                "name": "blk.0.attn_q.weight",
                "bytes": 1_000_000_000,
                "part": "codes",
                "format": {"encoding": enc, "layout": "split", "ne": [4096, 250_000], "params": fmt_params, "stacked": 1},
            },
            {
                "name": "blk.0.attn_q.weight_scale",
                "bytes": 50_000_000,
                "part": "block_scales",
                "format": {"encoding": enc, "layout": "split", "ne": [4096, 250_000], "params": fmt_params, "stacked": 1},
            },
            {
                "name": "output.weight",
                "bytes": 950_000_000,
                "part": "data",
                "format": {"encoding": "bf16", "layout": "dense", "ne": [4096, 125_000], "params": {}, "stacked": 1},
            },
        ],
        "expert_arrays": [],
    }
    spec = {
        "pipeline": "llm",
        "stages": [
            {
                "role": "target",
                "layers": [
                    [
                        {
                            "kind": "attention.dense",
                            "params": {
                                "heads": 32,
                                "kv_heads": 8,
                                "key_dim": 128,
                                "value_dim": 128,
                                "window": 0,
                            },
                        }
                    ]
                    for _ in range(32)
                ],
            }
        ],
    }
    (artifact_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifact_dir / "index.json").write_text(json.dumps(index), encoding="utf-8")
    (artifact_dir / "spec.json").write_text(json.dumps(spec), encoding="utf-8")


def _write_mock_moe_artifact(artifact_dir: pathlib.Path) -> None:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": "llmp-artifact",
        "format_version": 1,
        "model": {"architecture": "qwen4exp", "container": "safetensors", "expert_count": 64},
    }
    index = {
        "format": "llmp-index",
        "format_version": 1,
        "resources": [
            {
                "name": "per_layer_token_embd.weight",
                "bytes": 28_800_000_000,
                "access": "rows",
                "part": "data",
                "format": {"encoding": "u8", "layout": "dense", "ne": [90, 320_000_000], "params": {}, "stacked": 1},
            },
            {
                "name": "blk.0.attn_q.weight",
                "bytes": 1_000_000_000,
                "part": "codes",
                "format": {"encoding": "nvfp4", "layout": "split", "ne": [2000, 500_000], "params": {"fp4_inputs": True}, "stacked": 1},
            },
        ],
        "expert_arrays": [
            {
                "name": "blk.0.ffn_gate_up_exps.codes",
                "layer": 0,
                "count": 64,
                "slice_bytes": 200_000_000,
                "part": "codes",
                "format": {"encoding": "nvfp4", "layout": "scale_atoms", "ne": [2000, 100_000], "params": {"fp4_inputs": True}, "stacked": 2},
            },
            {
                "name": "blk.0.ffn_gate_up_exps.scales",
                "layer": 0,
                "count": 64,
                "slice_bytes": 50_000_000,
                "part": "block_scales",
                "format": {"encoding": "nvfp4", "layout": "scale_atoms", "ne": [2000, 100_000], "params": {"fp4_inputs": True}, "stacked": 2},
            },
        ],
    }
    # Hybrid: 4 full KV-cache layers + 12 recurrent GDN layers + MoE (E=64, top_k=8)
    layers: list[list[dict[str, Any]]] = []
    for i in range(16):
        attn = (
            {
                "kind": "attention.dense",
                "params": {"heads": 16, "kv_heads": 4, "key_dim": 128, "value_dim": 128, "window": 0},
            }
            if i % 4 == 3
            else {"kind": "attention.gdn", "params": {"k_heads": 16, "v_heads": 32}}
        )
        moe = {"kind": "ffn.moe", "params": {"experts": 64, "used": 8}}
        layers.append([attn, moe])
    spec = {"pipeline": "llm", "stages": [{"role": "target", "layers": layers}]}
    (artifact_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifact_dir / "index.json").write_text(json.dumps(index), encoding="utf-8")
    (artifact_dir / "spec.json").write_text(json.dumps(spec), encoding="utf-8")


class RooflineAndTelemetryTests(_VirtualTimeTestCase):
    def test_dense_manifest_parsing_and_roofline_math(self) -> None:
        hw = fa.HardwareCeilings()  # GB10 default: 273.0 peak, 242.0 sustained, 100 BF16
        with tempfile.TemporaryDirectory() as tmp:
            art = pathlib.Path(tmp) / "dense_art"
            _write_mock_dense_artifact(art, fp8_inputs=False)

            geom = fa.inspect_artifact_geometry(art, kv_encoding="f16")
            assert geom is not None
            self.assertFalse(geom.is_moe)
            self.assertEqual(geom.architecture, "qwen2")
            # Shared weights = 1.0G + 0.05G + 0.95G = 2.0 GB (row table 200M excluded from active shared)
            self.assertEqual(geom.shared_weight_bytes, 2_000_000_000)
            self.assertEqual(geom.row_table_bytes, 200_000_000)
            self.assertEqual(geom.weight_bytes, 2_200_000_000)
            # Multi-part block_scales must NOT double-count params:
            # 4096*250_000 (codes) + 4096*125_000 (data) = 1_536_000_000
            self.assertEqual(geom.active_params, 1_536_000_000.0)
            self.assertEqual(geom.compute_precision, "bf16")
            # 32 layers * 2 * 8 kv_heads * 128 head_dim * 2B = 131,072 B/tok
            self.assertEqual(geom.n_kv_layers, 32)
            self.assertAlmostEqual(geom.kv_bytes_per_tok, 131_072.0, places=3)

            # Decode at C=1, depth=8192, 50 tok/s:
            # bytes = 2.0e9 + 131072 * 8192 = 3,073,741,824 B -> * 50 / 1e9 = 153.6870912 GB/s
            d8k = fa.compute_decode_roofline(
                geom=geom, hw=hw, decode_tok_s=50.0, concurrency=1, depth=8192
            )
            expected_8k_bw = (2_000_000_000.0 + 131_072.0 * 8192.0) * 50.0 / 1e9
            self.assertAlmostEqual(d8k["eff_bw_gb_s"], expected_8k_bw, places=6)
            self.assertAlmostEqual(d8k["bw_pct_peak"], 100.0 * expected_8k_bw / 273.0, places=4)
            self.assertAlmostEqual(
                d8k["bw_pct_sustained"], 100.0 * expected_8k_bw / 242.0, places=4
            )

            # Dense C=4 decode at depth=1088 (1024 + 128/2), total decode_tok_s=160 (step_rate=40):
            # Weights read ONCE per step (2.0e9), KV read for 4 seqs (4 * 131072 * 1088)
            dc4 = fa.compute_decode_roofline(
                geom=geom, hw=hw, decode_tok_s=160.0, concurrency=4, depth=1088.0
            )
            expected_c4_bw = (2_000_000_000.0 + 4.0 * 131_072.0 * 1088.0) * (160.0 / 4.0) / 1e9
            self.assertAlmostEqual(dc4["eff_bw_gb_s"], expected_c4_bw, places=6)

            # Prefill at depth=8192, 2000 tok/s:
            # 2 * active_params + 32 * 32 * (128 + 128) * 8192
            p8k = fa.compute_prefill_roofline(
                geom=geom, hw=hw, prefill_tok_s=2000.0, depth=8192.0
            )
            expected_attn_flops = 32.0 * 32.0 * 256.0 * 8192.0
            expected_tflops = (2.0 * 1_536_000_000.0 + expected_attn_flops) * 2000.0 / 1e12
            self.assertAlmostEqual(p8k["eff_tflops"], expected_tflops, places=6)
            self.assertAlmostEqual(p8k["tflops_pct_peak"], expected_tflops, places=4)  # 100 TFLOPS peak

            # kv_encoding=fp8 halves KV bytes per token
            geom_fp8_kv = fa.inspect_artifact_geometry(art, kv_encoding="fp8")
            assert geom_fp8_kv is not None
            self.assertAlmostEqual(geom_fp8_kv.kv_bytes_per_tok, 65_536.0, places=3)

            # Declared fp8_inputs selects FP8 ceiling (200 TFLOPS)
            art_fp8 = pathlib.Path(tmp) / "dense_fp8"
            _write_mock_dense_artifact(art_fp8, fp8_inputs=True)
            geom_fp8 = fa.inspect_artifact_geometry(art_fp8, kv_encoding="f16")
            assert geom_fp8 is not None
            self.assertEqual(geom_fp8.compute_precision, "fp8")
            p_fp8 = fa.compute_prefill_roofline(
                geom=geom_fp8, hw=hw, prefill_tok_s=2000.0, depth=8192.0
            )
            self.assertEqual(p_fp8["peak_tflops"], 200.0)
            self.assertAlmostEqual(p_fp8["tflops_pct_peak"], 100.0 * p_fp8["eff_tflops"] / 200.0, places=4)

    def test_moe_manifest_parsing_and_expected_unique_experts_math(self) -> None:
        hw = fa.HardwareCeilings()
        with tempfile.TemporaryDirectory() as tmp:
            art = pathlib.Path(tmp) / "moe_art"
            _write_mock_moe_artifact(art)
            geom = fa.inspect_artifact_geometry(art, kv_encoding="f16")
            assert geom is not None
            self.assertTrue(geom.is_moe)
            self.assertEqual(geom.num_experts, 64)
            self.assertEqual(geom.top_k, 8)
            self.assertEqual(geom.shared_weight_bytes, 1_000_000_000)
            # 64 * (200M + 50M) = 16.0 GB expert weights
            self.assertEqual(geom.expert_weight_bytes_total, 16_000_000_000)
            self.assertEqual(geom.row_table_bytes, 28_800_000_000)
            # Hybrid: only 4 KV layers counted, 12 GDN recurrent layers excluded from KV bytes
            self.assertEqual(geom.n_kv_layers, 4)
            self.assertEqual(geom.n_recurrent_layers, 12)
            # 4 * 2 * 4 * 128 * 2B = 8192 B/tok
            self.assertAlmostEqual(geom.kv_bytes_per_tok, 8192.0, places=3)
            self.assertEqual(geom.compute_precision, "fp4")

            # Active weights at C=1: shared (1G) + (8/64) * 16G = 3.0 GB
            self.assertAlmostEqual(geom.active_weight_bytes_at_concurrency(1), 3_000_000_000.0, places=2)
            # Active weights at C=2: unique = 64 * (1 - (56/64)^2) = 15.0 experts -> 1G + (15/64)*16G = 4.75 GB
            expected_c2_w = 1_000_000_000.0 + (64.0 * (1.0 - (56.0 / 64.0) ** 2) / 64.0) * 16_000_000_000.0
            self.assertAlmostEqual(geom.active_weight_bytes_at_concurrency(2), expected_c2_w, places=2)
            # Active weights at C=4: unique = 64 * (1 - (56/64)^4)
            expected_c4_w = 1_000_000_000.0 + (64.0 * (1.0 - (56.0 / 64.0) ** 4) / 64.0) * 16_000_000_000.0
            self.assertAlmostEqual(geom.active_weight_bytes_at_concurrency(4), expected_c4_w, places=2)

            # Decode roofline at C=4
            dc4 = fa.compute_decode_roofline(
                geom=geom, hw=hw, decode_tok_s=100.0, concurrency=4, depth=1088.0
            )
            expected_bw = (expected_c4_w + 4.0 * 8192.0 * 1088.0) * (100.0 / 4.0) / 1e9
            self.assertAlmostEqual(dc4["eff_bw_gb_s"], expected_bw, places=6)

            # Prefill uses FP4 ceiling (400 TFLOPS) and active_params = shared + (8/64)*expert_params
            expected_active_params = 2000 * 500_000 + (8.0 / 64.0) * (64 * 2000 * 100_000)
            self.assertAlmostEqual(geom.active_params, expected_active_params, places=2)
            p = fa.compute_prefill_roofline(geom=geom, hw=hw, prefill_tok_s=5000.0, depth=1024.0)
            self.assertEqual(p["peak_tflops"], 400.0)
            self.assertEqual(p["compute_precision"], "fp4")

    def test_artifact_geometry_graceful_degradation(self) -> None:
        self.assertIsNone(fa.inspect_artifact_geometry(None))
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self.assertIsNone(fa.inspect_artifact_geometry(root / "does_not_exist"))

            # Artifact without spec.json still parses weight_bytes and notes KV=0
            no_spec = root / "no_spec"
            no_spec.mkdir()
            (no_spec / "manifest.json").write_text(
                json.dumps({"model": {"architecture": "dense", "expert_count": 0}}),
                encoding="utf-8",
            )
            (no_spec / "index.json").write_text(
                json.dumps(
                    {
                        "resources": [
                            {
                                "name": "w",
                                "bytes": 4_000_000_000,
                                "part": "data",
                                "format": {"encoding": "bf16", "ne": [2000, 1_000_000], "params": {}},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            geom = fa.inspect_artifact_geometry(no_spec)
            assert geom is not None
            self.assertEqual(geom.weight_bytes, 4_000_000_000)
            self.assertEqual(geom.kv_bytes_per_tok, 0.0)
            self.assertTrue(any("spec.json absent" in n for n in geom.notes))

    def test_nvidia_smi_csv_parsing_na_fields_and_window_slicing(self) -> None:
        lines = [
            "2026/11/28 11:12:30.000, 95, 2400, 52.5, 61",
            "2026/11/28 11:12:30.500, [N/A], 2415, [Not Supported], 62",
            "2026/11/28 11:12:31.000, 99, 2430, 55.5, 63",
            "2026/11/28 11:12:31.500, 10, 1200, 15.0, 55",
            "malformed line",
            "",
        ]
        samples = [
            s
            for s in (fa.parse_nvidia_smi_csv_line(line) for line in lines)
            if s is not None
        ]
        self.assertEqual(len(samples), 4)
        self.assertEqual(samples[0].gpu_util_pct, 95.0)
        self.assertIsNone(samples[1].gpu_util_pct)
        self.assertEqual(samples[1].sm_clock_mhz, 2415.0)
        self.assertIsNone(samples[1].power_w)
        self.assertEqual(samples[1].temp_c, 62.0)

        t0 = fa.parse_nvidia_smi_timestamp("2026/11/28 11:12:30.000")
        t1 = fa.parse_nvidia_smi_timestamp("2026/11/28 11:12:31.000")
        assert t0 is not None and t1 is not None
        sliced = fa.slice_telemetry_samples(samples, t0, t1)
        self.assertEqual(len(sliced), 3)

        agg = fa.summarize_telemetry_samples(sliced)
        self.assertEqual(agg["sample_count"], 3)
        self.assertAlmostEqual(agg["gpu_util_pct"]["mean"], 97.0, places=4)
        self.assertEqual(agg["gpu_util_pct"]["min"], 95.0)
        self.assertEqual(agg["gpu_util_pct"]["max"], 99.0)
        self.assertAlmostEqual(agg["sm_clock_mhz"]["mean"], 2415.0, places=4)
        self.assertAlmostEqual(agg["power_w"]["mean"], 54.0, places=4)
        self.assertAlmostEqual(agg["temp_c"]["mean"], 62.0, places=4)

    def test_hardware_ceilings_gpu_name_resolution(self) -> None:
        gb10 = fa.hardware_ceilings_for_gpu_name("NVIDIA GB10")
        self.assertEqual(gb10.bw_peak_gb_s, 273.0)
        self.assertEqual(gb10.bw_sustained_gb_s, 242.0)
        self.assertEqual(gb10.fp4_tflops, 400.0)

        rtx = fa.hardware_ceilings_for_gpu_name("NVIDIA GeForce RTX 3080 Ti")
        self.assertEqual(rtx.bw_peak_gb_s, 912.4)

        default = fa.hardware_ceilings_for_gpu_name(None)
        self.assertEqual(default.gpu_name, "NVIDIA GB10")

    def test_llmp_only_and_abba_emit_roofline_and_telemetry_in_json_and_md(self) -> None:
        class _FakeSampler(fa.GpuTelemetrySampler):
            def __init__(self) -> None:
                super().__init__(interval_ms=500)
                self.started = False
                self.stopped = False

            def start(self) -> bool:
                self.started = True
                return True

            def stop(self) -> list[fa.TelemetrySample]:
                self.stopped = True
                now = fa.time.monotonic()
                # Emit samples densely across the last 2 seconds so every cell window hits.
                return [
                    fa.TelemetrySample(
                        ts=now - i * 0.002,
                        gpu_util_pct=96.0,
                        sm_clock_mhz=2410.0,
                        power_w=51.5,
                        temp_c=60.0,
                    )
                    for i in range(1000)
                ]

        created_samplers: list[_FakeSampler] = []

        def _factory() -> fa.GpuTelemetrySampler:
            s = _FakeSampler()
            created_samplers.append(s)
            return s

        tracker = _OverlapTracker()
        llmp = _MockEngineServer(
            engine_key="llmp",
            api="llmp",
            model="test-model",
            tracker=tracker,
            prefill_s=0.005,
            tok_s=300.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            art = root / "dense_art"
            _write_mock_dense_artifact(art)
            cfg = fa.BenchConfig(
                model="test-model",
                reference="llmp-only",
                depths=(64,),
                cells=(1, 2),
                prompt=32,
                gen=4,
                gen_long=8,
                telemetry=True,
            )
            out_dir = root / "screen_roofline"
            summary = fa.run_llmp_only(
                cfg=cfg,
                ids=_make_ids(4096),
                llmp_server=llmp,
                out_dir=out_dir,
                artifact_dir=art,
                kv_encoding="f16",
                hardware_ceilings=fa.HardwareCeilings(),
                telemetry_factory=_factory,
            )
            self.assertEqual(len(created_samplers), 1)
            self.assertTrue(created_samplers[0].started)
            self.assertTrue(created_samplers[0].stopped)

            self.assertIn("roofline", summary)
            self.assertIn("prefill_64", summary["roofline"]["cells"])
            self.assertIn("decode_64", summary["roofline"]["cells"])
            self.assertIn("c2_decode", summary["roofline"]["cells"])
            self.assertIn("telemetry", summary)
            self.assertIn("decode_64", summary["telemetry"]["cells"])

            md = (out_dir / "screen_summary.md").read_text(encoding="utf-8")
            self.assertIn("### Roofline & Telemetry", md)
            self.assertIn("GB/s", md)
            self.assertIn("TFLOPS", md)
            self.assertIn("2410 MHz", md)

            # Full ABBA run emits both llmp and ref roofline + telemetry in summary.json & summary.md.
            ref = _MockEngineServer(
                engine_key="ref",
                api="llmp",
                model="test-model",
                tracker=tracker,
                prefill_s=0.020,
                tok_s=100.0,
            )
            abba_dir = root / "abba_roofline"
            abba_cfg = fa.BenchConfig(
                model="test-model",
                reference="vLLM v0.33.0",
                mode="dual",
                blocks=1,
                depths=(64,),
                cells=(1, 2),
                prompt=32,
                gen=4,
                gen_long=8,
                fail_fast=0.0,
                telemetry=True,
            )
            abba_summary = fa.run_abba(
                cfg=abba_cfg,
                ids=_make_ids(4096),
                llmp_server=llmp,
                ref_server=ref,
                out_dir=abba_dir,
                model_size_gib=10.0,
                artifact_dir=art,
                kv_encoding="f16",
                hardware_ceilings=fa.HardwareCeilings(),
                telemetry_factory=_factory,
            )
            self.assertEqual(len(created_samplers), 5)  # 1 screen + 4 ABBA arms
            self.assertTrue(all(s.stopped for s in created_samplers))
            self.assertIn("roofline", abba_summary)
            self.assertIn("llmp", abba_summary["roofline"]["cells"]["decode_64"])
            self.assertIn("ref", abba_summary["roofline"]["cells"]["decode_64"])
            self.assertIn("telemetry", abba_summary)
            self.assertIn("llmp", abba_summary["telemetry"]["cells"]["decode_64"])
            self.assertIn("ref", abba_summary["telemetry"]["cells"]["decode_64"])
            abba_md = (abba_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIn("### Roofline & Telemetry", abba_md)
            self.assertIn("| `decode_64` | `llmp` |", abba_md)
            self.assertIn("| `decode_64` | `ref` |", abba_md)

    def test_telemetry_sampler_degrades_when_nvidia_smi_missing(self) -> None:
        sampler = fa.GpuTelemetrySampler()
        with unittest.mock.patch("subprocess.Popen", side_effect=FileNotFoundError("no nvidia-smi")):
            self.assertFalse(sampler.start())
        self.assertEqual(sampler.stop(), [])

    def test_no_telemetry_flag_in_parser(self) -> None:
        parser = fa.build_parser()
        base = [
            "--llmp-only",
            "--model", "m",
            "--ids", "/tmp/ids.i32",
            "--out", "/tmp/out",
            "--runtime", "/tmp/rt",
            "--store", "/tmp/store",
            "--artifact", "art",
        ]
        args_default = parser.parse_args(base)
        self.assertFalse(args_default.no_telemetry)
        args_disabled = parser.parse_args(base + ["--no-telemetry"])
        self.assertTrue(args_disabled.no_telemetry)


class ResumeAndBlockTimeoutTests(_VirtualTimeTestCase):
    def _small_cfg(self, **overrides: Any) -> fa.BenchConfig:
        base: dict[str, Any] = {
            "model": "test-model",
            "reference": "llama.cpp v1.0.0",
            "mode": "swap",
            "dual_limit_gib": 45.0,
            "blocks": 3,
            "repeats": 1,
            "depths": (64,),
            "cells": (1, 2),
            "prompt": 32,
            "gen": 4,
            "gen_long": 8,
            "fail_fast": 0.0,
            "block_timeout_s": 60.0,
            "telemetry": False,
        }
        base.update(overrides)
        return fa.BenchConfig(**base)

    def _make_pair(
        self,
        tracker: _OverlapTracker,
        *,
        ref_api: str = "llama",
        llmp_prefill_s: float = 0.008,
        llmp_tok_s: float = 150.0,
        ref_prefill_s: float = 0.030,
        ref_tok_s: float = 50.0,
    ) -> tuple[_MockEngineServer, _MockEngineServer]:
        return (
            _MockEngineServer(
                engine_key="llmp",
                api="llmp",
                model="test-model",
                tracker=tracker,
                prefill_s=llmp_prefill_s,
                tok_s=llmp_tok_s,
            ),
            _MockEngineServer(
                engine_key="ref",
                api=ref_api,
                model="test-model",
                tracker=tracker,
                prefill_s=ref_prefill_s,
                tok_s=ref_tok_s,
            ),
        )

    def test_parser_resume_and_block_timeout_flags(self) -> None:
        parser = fa.build_parser()
        base = [
            "--model", "m",
            "--ids", "/tmp/ids.i32",
            "--out", "/tmp/out",
            "--runtime", "/tmp/rt",
            "--store", "/tmp/store",
            "--artifact", "art",
            "--ref-engine", "llama",
            "--checkpoint", "/tmp/model.gguf",
        ]
        defaults = parser.parse_args(base)
        self.assertFalse(defaults.resume)
        self.assertEqual(defaults.block_timeout, fa.DEFAULT_BLOCK_TIMEOUT_S)

        custom = parser.parse_args(base + ["--resume", "--block-timeout", "0"])
        self.assertTrue(custom.resume)
        self.assertEqual(custom.block_timeout, 0.0)

        with self.assertRaises(SystemExit):
            fa.main(base + ["--block-timeout", "-5"])
        with self.assertRaises(SystemExit):
            fa.main(base + ["--llmp-only", "--resume"])

    def test_resume_provenance_mismatch_rejected(self) -> None:
        tracker = _OverlapTracker()
        ids = _make_ids()
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            out_dir = root / "run_prov"
            llmp1, ref1 = self._make_pair(tracker)
            prov1 = {
                "runtime_sha256": "aaa111",
                "artifact": "art-v1",
                "ref_engine": "llama",
                "checkpoint": "/models/m.gguf",
                "context": 16384,
                "slots": 4,
            }
            fa.run_abba(
                cfg=self._small_cfg(blocks=1),
                ids=ids,
                llmp_server=llmp1,
                ref_server=ref1,
                out_dir=out_dir,
                model_size_gib=60.0,
                provenance=prov1,
            )

            # 1. Different runtime binary SHA-256 -> refused, no servers started.
            llmp2, ref2 = self._make_pair(tracker)
            prov_bad_bin = dict(prov1, runtime_sha256="bbb222")
            with self.assertRaisesRegex(fa.ResumeProvenanceError, "runtime_sha256"):
                fa.run_abba(
                    cfg=self._small_cfg(blocks=3),
                    ids=ids,
                    llmp_server=llmp2,
                    ref_server=ref2,
                    out_dir=out_dir,
                    model_size_gib=60.0,
                    resume=True,
                    provenance=prov_bad_bin,
                )
            self.assertEqual(llmp2.start_count, 0)
            self.assertEqual(ref2.start_count, 0)

            # 2. Different --prompt -> refused, no servers started.
            with self.assertRaisesRegex(fa.ResumeProvenanceError, "prompt"):
                fa.run_abba(
                    cfg=self._small_cfg(blocks=3, prompt=64),
                    ids=ids,
                    llmp_server=llmp2,
                    ref_server=ref2,
                    out_dir=out_dir,
                    model_size_gib=60.0,
                    resume=True,
                    provenance=prov1,
                )
            self.assertEqual(llmp2.start_count, 0)
            self.assertEqual(ref2.start_count, 0)

            # 3. Different ids.i32 content -> refused via ids_sha256.
            other_ids = list(ids)
            other_ids[0] ^= 1
            with self.assertRaisesRegex(fa.ResumeProvenanceError, "ids_sha256"):
                fa.run_abba(
                    cfg=self._small_cfg(blocks=3),
                    ids=other_ids,
                    llmp_server=llmp2,
                    ref_server=ref2,
                    out_dir=out_dir,
                    model_size_gib=60.0,
                    resume=True,
                    provenance=prov1,
                )
            self.assertEqual(llmp2.start_count, 0)

            # 4. Different equiv_bound -> refused.
            with self.assertRaisesRegex(fa.ResumeProvenanceError, "equiv_bound"):
                fa.run_abba(
                    cfg=self._small_cfg(blocks=3, equiv_bound=0.05),
                    ids=ids,
                    llmp_server=llmp2,
                    ref_server=ref2,
                    out_dir=out_dir,
                    model_size_gib=60.0,
                    resume=True,
                    provenance=prov1,
                )
            self.assertEqual(llmp2.start_count, 0)

            # 5. Legacy checkpoint without provenance -> refused.
            cp_path = out_dir / "checkpoint.json"
            cp_data = json.loads(cp_path.read_text(encoding="utf-8"))
            cp_data.pop("provenance", None)
            cp_path.write_text(json.dumps(cp_data), encoding="utf-8")
            (out_dir / "summary.json").unlink()
            with self.assertRaisesRegex(fa.ResumeProvenanceError, "no provenance"):
                fa.run_abba(
                    cfg=self._small_cfg(blocks=3),
                    ids=ids,
                    llmp_server=llmp2,
                    ref_server=ref2,
                    out_dir=out_dir,
                    model_size_gib=60.0,
                    resume=True,
                    provenance=prov1,
                )

    def test_resume_happy_path_swap_and_already_complete(self) -> None:
        tracker = _OverlapTracker()
        ids = _make_ids()
        prov = {
            "runtime_sha256": "deadbeef",
            "artifact": "art-1",
            "ref_engine": "llama",
            "checkpoint": "/models/m.gguf",
            "context": 16384,
            "slots": 4,
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp) / "resume_swap"
            # Initial run: complete Block 1 only.
            llmp1, ref1 = self._make_pair(tracker)
            s1 = fa.run_abba(
                cfg=self._small_cfg(blocks=1),
                ids=ids,
                llmp_server=llmp1,
                ref_server=ref1,
                out_dir=out_dir,
                model_size_gib=60.0,
                provenance=prov,
            )
            self.assertEqual(s1["blocks_completed"], 1)
            self.assertTrue((out_dir / "checkpoint.json").is_file())

            # Resume to N=3: must run ONLY blocks 2 and 3, preserving ABBA order.
            llmp2, ref2 = self._make_pair(tracker)
            s3 = fa.run_abba(
                cfg=self._small_cfg(blocks=3),
                ids=ids,
                llmp_server=llmp2,
                ref_server=ref2,
                out_dir=out_dir,
                model_size_gib=60.0,
                resume=True,
                provenance=prov,
            )
            self.assertEqual(s3["blocks_completed"], 3)
            self.assertEqual(s3["resumed_from_blocks"], 1)
            self.assertEqual(s3["verdict"], "QUALIFIED")
            self.assertEqual([a["engine"] for a in s3["arms"]], ["llmp", "ref", "ref", "llmp"] * 3)
            self.assertEqual(
                [a["arm_label"] for a in s3["arms"]],
                [
                    "b1_llmp_1", "b1_ref_2", "b1_ref_3", "b1_llmp_4",
                    "b2_llmp_1", "b2_ref_2", "b2_ref_3", "b2_llmp_4",
                    "b3_llmp_1", "b3_ref_2", "b3_ref_3", "b3_llmp_4",
                ],
            )
            # Block 1 was NOT re-run in the resumed invocation.
            self.assertTrue(all("b1_" not in d.name for d in llmp2.start_run_dirs))
            self.assertTrue(all("b1_" not in d.name for d in ref2.start_run_dirs))
            for cell in s3["parity_gate_input"]["cells"]:
                self.assertEqual(len(cell["blocks"]), 3, cell["name"])

            # k >= N: resuming with blocks=3 (or blocks=2) starts ZERO servers and recomputes verdict.
            llmp3, ref3 = self._make_pair(tracker)
            s_done = fa.run_abba(
                cfg=self._small_cfg(blocks=3),
                ids=ids,
                llmp_server=llmp3,
                ref_server=ref3,
                out_dir=out_dir,
                model_size_gib=60.0,
                resume=True,
                provenance=prov,
            )
            self.assertEqual(llmp3.start_count, 0)
            self.assertEqual(ref3.start_count, 0)
            self.assertEqual(s_done["blocks_completed"], 3)
            self.assertEqual(s_done["verdict"], "QUALIFIED")

    def test_resume_split_phases_dual_mode(self) -> None:
        tracker = _OverlapTracker()
        ids = _make_ids()
        prov = {"runtime_sha256": "cafebabe", "artifact": "art-dual"}
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp) / "resume_dual_split"
            llmp_s1, ref_s1 = self._make_pair(tracker, ref_api="llama")
            llmp_b1, ref_b1 = self._make_pair(tracker, ref_api="llama")
            s1 = fa.run_abba(
                cfg=self._small_cfg(mode="dual", blocks=1),
                ids=ids,
                llmp_server=llmp_s1,
                ref_server=ref_s1,
                llmp_batch_server=llmp_b1,
                ref_batch_server=ref_b1,
                out_dir=out_dir,
                model_size_gib=10.0,
                provenance=prov,
            )
            self.assertTrue(s1["split_phases"])
            self.assertEqual(s1["phase_blocks"], {"speed": 1, "batch": 1})

            llmp_s2, ref_s2 = self._make_pair(tracker, ref_api="llama")
            llmp_b2, ref_b2 = self._make_pair(tracker, ref_api="llama")
            s3 = fa.run_abba(
                cfg=self._small_cfg(mode="dual", blocks=3),
                ids=ids,
                llmp_server=llmp_s2,
                ref_server=ref_s2,
                llmp_batch_server=llmp_b2,
                ref_batch_server=ref_b2,
                out_dir=out_dir,
                model_size_gib=10.0,
                resume=True,
                provenance=prov,
            )
            self.assertEqual(s3["blocks_completed"], 3)
            self.assertEqual(s3["resumed_from_blocks"], 1)
            self.assertEqual(s3["phase_blocks"], {"speed": 3, "batch": 3})
            self.assertEqual(s3["verdict"], "QUALIFIED")
            speed_arms = [a for a in s3["arms"] if a.get("phase") == "speed"]
            batch_arms = [a for a in s3["arms"] if a.get("phase") == "batch"]
            self.assertEqual([a["engine"] for a in speed_arms], ["llmp", "ref", "ref", "llmp"] * 3)
            self.assertEqual([a["engine"] for a in batch_arms], ["llmp", "ref", "ref", "llmp"] * 3)

    def test_block_timeout_stops_servers_preserves_completed_blocks_and_resumes(self) -> None:
        tracker = _OverlapTracker()
        ids = _make_ids()
        prov = {"runtime_sha256": "12345678", "artifact": "art-timeout"}

        # Use a mock ref server that stalls on block 2 until the per-block timeout fires.
        llmp, ref = self._make_pair(tracker)
        orig_complete = fa.complete

        def slow_on_block2(*args: Any, **kwargs: Any) -> dict[str, Any]:
            label = kwargs.get("context_label", "")
            if label.startswith("b2_ref_2"):
                # Simulate a wedged server hitting the remaining block timeout.
                timeout_s = float(kwargs.get("timeout_s", 10.0))
                self.assertLessEqual(timeout_s, 1.5)
                time.sleep(min(timeout_s, 0.1))
                raise TimeoutError("timed out")
            return orig_complete(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp) / "timeout_run"
            with unittest.mock.patch.object(fa, "complete", side_effect=slow_on_block2):
                with self.assertRaises(fa.BlockTimeoutError) as ctx:
                    fa.run_abba(
                        cfg=self._small_cfg(
                            mode="dual",
                            split_phases="never",
                            blocks=3,
                            cells=(1,),
                            no_solo=True,
                            block_timeout_s=1.5,
                        ),
                        ids=ids,
                        llmp_server=llmp,
                        ref_server=ref,
                        out_dir=out_dir,
                        model_size_gib=10.0,
                        provenance=prov,
                    )
            self.assertEqual(ctx.exception.block_idx, 2)
            self.assertEqual(ctx.exception.blocks_completed, 1)
            # Both servers MUST be cleanly terminated on block timeout.
            self.assertEqual(llmp.start_count, 1)
            self.assertEqual(llmp.stop_count, 1)
            self.assertEqual(ref.start_count, 1)
            self.assertEqual(ref.stop_count, 1)
            self.assertEqual(tracker.running_servers, set())

            # Block 1 must be atomically persisted in checkpoint.json with no partial Block 2 arms.
            cp_path = out_dir / "checkpoint.json"
            self.assertTrue(cp_path.is_file())
            cp = json.loads(cp_path.read_text(encoding="utf-8"))
            self.assertEqual(cp["blocks_completed"], 1)
            self.assertEqual(len(cp["completed_blocks"]), 1)
            self.assertEqual(len(cp["arms"]), 4)
            self.assertEqual(cp["provenance"]["runtime_sha256"], "12345678")

            # Resuming after fixing the wedge finishes blocks 2..3 and qualifies!
            llmp_ok, ref_ok = self._make_pair(tracker)
            resumed = fa.run_abba(
                cfg=self._small_cfg(
                    mode="dual",
                    split_phases="never",
                    blocks=3,
                    cells=(1,),
                    no_solo=True,
                    block_timeout_s=60.0,
                ),
                ids=ids,
                llmp_server=llmp_ok,
                ref_server=ref_ok,
                out_dir=out_dir,
                model_size_gib=10.0,
                resume=True,
                provenance=prov,
            )
            self.assertEqual(resumed["blocks_completed"], 3)
            self.assertEqual(resumed["resumed_from_blocks"], 1)
            self.assertEqual(resumed["verdict"], "QUALIFIED")

    def test_cli_main_resume_provenance_sha256_and_block_timeout_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            ids_path = root / "ids.i32"
            ids = _make_ids(512)
            ids_path.write_bytes(struct.pack(f"<{len(ids)}i", *ids))
            runtime_path = root / "llmp-runtime"
            runtime_path.write_bytes(b"binary-v1")
            ckpt_path = root / "model.gguf"
            ckpt_path.write_bytes(b"gguf-v1")
            store_dir = root / "store"
            (store_dir / "art-1").mkdir(parents=True)
            out_dir = root / "out"

            base_argv = [
                "--model", "test-model",
                "--ids", str(ids_path),
                "--out", str(out_dir),
                "--runtime", str(runtime_path),
                "--store", str(store_dir),
                "--artifact", "art-1",
                "--ref-engine", "llama",
                "--checkpoint", str(ckpt_path),
                "--mode", "swap",
                "--blocks", "1",
                "--depths", "64",
                "--cells", "1",
                "--prompt", "32",
                "--gen", "4",
                "--gen-long", "8",
                "--fail-fast", "0",
                "--no-drop-caches",
                "--no-telemetry",
            ]
            tracker = _OverlapTracker()
            llmp1, ref1 = self._make_pair(tracker)
            with unittest.mock.patch.object(
                fa, "build_servers_from_args", return_value=(llmp1, ref1, None, None)
            ):
                rc1 = fa.main(base_argv)
            # 1 block is unresolved -> exit code 1, checkpoint persisted with runtime_sha256.
            self.assertEqual(rc1, 1)
            cp = json.loads((out_dir / "checkpoint.json").read_text(encoding="utf-8"))
            self.assertEqual(cp["provenance"]["runtime_sha256"], fa.sha256_file(runtime_path))

            # Modify candidate binary -> --resume returns exit code 2 (provenance mismatch).
            runtime_path.write_bytes(b"binary-v2-different")
            llmp2, ref2 = self._make_pair(tracker)
            with unittest.mock.patch.object(
                fa, "build_servers_from_args", return_value=(llmp2, ref2, None, None)
            ):
                rc_mismatch = fa.main(base_argv + ["--resume"])
            self.assertEqual(rc_mismatch, 2)
            self.assertEqual(llmp2.start_count, 0)

            # Restore candidate binary and simulate BlockTimeoutError -> exit code 124.
            runtime_path.write_bytes(b"binary-v1")
            with unittest.mock.patch.object(
                fa,
                "run_abba",
                side_effect=fa.BlockTimeoutError("timeout", block_idx=2, blocks_completed=1),
            ):
                rc_timeout = fa.main(base_argv + ["--resume"])
            self.assertEqual(rc_timeout, 124)

    def test_zero_additional_tokens_marks_slope_invalid_not_1e9(self) -> None:
        self.assertIsNone(fa._safe_rate(0, 0.0))
        self.assertIsNone(fa._safe_rate(0, 0.5))
        self.assertIsNone(fa._safe_rate(10, 0.0))
        self.assertIsNone(fa._safe_rate(10, -0.1))
        self.assertAlmostEqual(fa._safe_rate(10, 0.5), 20.0)

        def fake_complete(api, base, model, prompt_ids, max_tokens, **_kwargs):
            if max_tokens == 1:
                return {"wall": 0.10, "count": 1, "tokens": [1], "margins": [1.0]}
            if max_tokens == 16:
                return {"wall": 0.50, "count": 8, "tokens": [1] * 8, "margins": [1.0] * 8}
            # gen_long hits same EOS (0 additional tokens) and finishes slightly faster (delta_t <= 0).
            return {"wall": 0.49, "count": 8, "tokens": [1] * 8, "margins": [1.0] * 8}

        cfg = fa.BenchConfig(
            model="eos-test",
            reference="ref",
            depths=[32],
            cells=[],
            prompt=32,
            gen=16,
            gen_long=64,
            repeats=1,
            skip_batch=True,
            telemetry=False,
        )
        ids = _make_ids(128)
        with unittest.mock.patch.object(fa, "complete", side_effect=fake_complete):
            arm = fa.run_arm_workload(
                api="llmp",
                base="http://127.0.0.1:18080",
                model="eos-test",
                ids=ids,
                cfg=cfg,
                depths=[32],
                arm_label="llmp_b1",
                run_speed=True,
                run_batch=False,
            )
        row = arm["speed"][0]
        self.assertIsNone(row["decode_slope_tok_s"])
        self.assertIn("decode_slope_invalid_reason", row)
        metrics = fa._extract_arm_metrics(arm, use_slope=True)
        self.assertNotIn("decode_32", metrics)
        self.assertIn("prefill_32", metrics)

    def test_resume_rejects_modified_artifact_and_composition_component(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            ids_path = root / "ids.i32"
            ids = _make_ids(512)
            ids_path.write_bytes(struct.pack(f"<{len(ids)}i", *ids))
            runtime_path = root / "llmp-runtime"
            runtime_path.write_bytes(b"binary-v1")
            ckpt_path = root / "model.gguf"
            ckpt_path.write_bytes(b"gguf-v1")
            store_dir = root / "store"
            comp_dir = store_dir / "comp-a"
            comp_dir.mkdir(parents=True)
            (comp_dir / "manifest.json").write_text('{"format":"llmp-artifact","v":1}\n', encoding="utf-8")
            (comp_dir / "spec.json").write_text('{"spec":"v1"}\n', encoding="utf-8")
            art_dir = store_dir / "art-comp"
            art_dir.mkdir(parents=True)
            (art_dir / "manifest.json").write_text(
                json.dumps({"format": "llmp-composition", "components": [{"role": "target", "artifact": "comp-a"}]}),
                encoding="utf-8",
            )
            out_dir = root / "out"

            base_argv = [
                "--model", "test-model",
                "--ids", str(ids_path),
                "--out", str(out_dir),
                "--runtime", str(runtime_path),
                "--store", str(store_dir),
                "--artifact", "art-comp",
                "--ref-engine", "llama",
                "--checkpoint", str(ckpt_path),
                "--mode", "swap",
                "--blocks", "1",
                "--depths", "64",
                "--cells", "1",
                "--prompt", "32",
                "--gen", "4",
                "--gen-long", "8",
                "--fail-fast", "0",
                "--no-drop-caches",
                "--no-telemetry",
            ]
            tracker = _OverlapTracker()
            llmp1, ref1 = self._make_pair(tracker)
            with unittest.mock.patch.object(
                fa, "build_servers_from_args", return_value=(llmp1, ref1, None, None)
            ):
                rc1 = fa.main(base_argv)
            self.assertEqual(rc1, 1)
            cp = json.loads((out_dir / "checkpoint.json").read_text(encoding="utf-8"))
            orig_seal = cp["provenance"]["artifact_seal"]
            self.assertEqual(orig_seal, fa.compute_artifact_seal(art_dir, store_dir))

            # Modify component spec.json -> composition seal changes -> --resume returns 2.
            (comp_dir / "spec.json").write_text('{"spec":"v2-changed"}\n', encoding="utf-8")
            self.assertNotEqual(orig_seal, fa.compute_artifact_seal(art_dir, store_dir))
            llmp2, ref2 = self._make_pair(tracker)
            with unittest.mock.patch.object(
                fa, "build_servers_from_args", return_value=(llmp2, ref2, None, None)
            ):
                rc_comp_mismatch = fa.main(base_argv + ["--resume"])
            self.assertEqual(rc_comp_mismatch, 2)
            self.assertEqual(llmp2.start_count, 0)

            # Restore component, modify top-level manifest.json -> --resume returns 2.
            (comp_dir / "spec.json").write_text('{"spec":"v1"}\n', encoding="utf-8")
            (art_dir / "manifest.json").write_text(
                json.dumps({"format": "llmp-composition", "rev": 2, "components": [{"role": "target", "artifact": "comp-a"}]}),
                encoding="utf-8",
            )
            llmp3, ref3 = self._make_pair(tracker)
            with unittest.mock.patch.object(
                fa, "build_servers_from_args", return_value=(llmp3, ref3, None, None)
            ):
                rc_art_mismatch = fa.main(base_argv + ["--resume"])
            self.assertEqual(rc_art_mismatch, 2)
            self.assertEqual(llmp3.start_count, 0)

    def test_build_gate_payload_rejects_none_unbalanced_and_token_mismatch(self) -> None:
        cfg = fa.BenchConfig(
            model="validity-test",
            reference="ref",
            depths=(64,),
            cells=(2,),
            prompt=32,
            gen=16,
            gen_long=32,
            repeats=1,
            telemetry=False,
        )

        def make_arm(
            label: str,
            *,
            slope: float | None = 100.0,
            tokens: int = 16,
            tokens_long: int = 32,
            batch_dec: float | None = 180.0,
            batch_tokens: int = 30,
            batch_total: int = 32,
        ) -> dict[str, Any]:
            return {
                "arm_label": label,
                "speed": [
                    {
                        "depth": 64,
                        "repeat": 0,
                        "prefill_tok_s": 500.0,
                        "decode_tok_s": 95.0,
                        "decode_slope_tok_s": slope,
                        "tokens": tokens,
                        "tokens_long": tokens_long,
                    }
                ],
                "batch": [
                    {
                        "cell": 2,
                        "decode_tok_s": batch_dec,
                        "wall_tok_s": 150.0,
                        "tokens": batch_tokens,
                        "total_tokens": batch_total,
                    }
                ],
            }

        # Valid balanced block succeeds.
        good_blk = {
            "block": 1,
            "llmp_arms": [make_arm("a1"), make_arm("a2")],
            "ref_arms": [make_arm("b1"), make_arm("b2")],
        }
        payload, _ = fa._build_gate_payload(cfg=cfg, depths=(64,), completed_blocks=[good_blk], cells=(2,))
        self.assertEqual(len(payload["cells"][1]["blocks"]), 1)

        # Single None sample in one arm must fail (never emit unbalanced [A1] vs [B1, B2]).
        unbalanced_blk = {
            "block": 1,
            "llmp_arms": [make_arm("a1"), make_arm("a2", slope=None)],
            "ref_arms": [make_arm("b1"), make_arm("b2")],
        }
        with self.assertRaises(fa.MeasurementValidityError):
            fa._build_gate_payload(cfg=cfg, depths=(64,), completed_blocks=[unbalanced_blk], cells=(2,))

        # All None samples in a block must fail (never silently drop failed blocks).
        failed_blk = {
            "block": 1,
            "llmp_arms": [make_arm("a1", slope=None), make_arm("a2", slope=None)],
            "ref_arms": [make_arm("b1", slope=None), make_arm("b2", slope=None)],
        }
        with self.assertRaises(fa.MeasurementValidityError):
            fa._build_gate_payload(cfg=cfg, depths=(64,), completed_blocks=[failed_blk], cells=(2,))

        # Token count mismatch in speed decode cell must fail.
        tok_mismatch_speed = {
            "block": 1,
            "llmp_arms": [make_arm("a1", tokens_long=20), make_arm("a2", tokens_long=20)],
            "ref_arms": [make_arm("b1", tokens_long=32), make_arm("b2", tokens_long=32)],
        }
        with self.assertRaisesRegex(fa.MeasurementValidityError, "token count mismatch"):
            fa._build_gate_payload(cfg=cfg, depths=(64,), completed_blocks=[tok_mismatch_speed], cells=(2,))

        # Token count mismatch in batch cell must fail.
        tok_mismatch_batch = {
            "block": 1,
            "llmp_arms": [make_arm("a1", batch_tokens=10, batch_total=12), make_arm("a2", batch_tokens=10, batch_total=12)],
            "ref_arms": [make_arm("b1", batch_tokens=30, batch_total=32), make_arm("b2", batch_tokens=30, batch_total=32)],
        }
        with self.assertRaisesRegex(fa.MeasurementValidityError, "token count mismatch"):
            fa._build_gate_payload(cfg=cfg, depths=(64,), completed_blocks=[tok_mismatch_batch], cells=(2,))

    def test_llama_batch_cells_never_request_n_probs_only_solo_does(self) -> None:
        llama_payloads: list[dict[str, Any]] = []
        llmp_payloads: list[dict[str, Any]] = []

        def fake_post(base: str, path: str, body: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
            if path == "/completion":
                llama_payloads.append(dict(body))
                gen = int(body["n_predict"])
                resp: dict[str, Any] = {
                    "tokens_predicted": gen,
                    "tokens": list(range(1, gen + 1)),
                    "stop_type": "limit",
                    "timings": {"cache_n": 0},
                }
                if body.get("n_probs"):
                    resp["completion_probabilities"] = [
                        {"top_logprobs": [{"logprob": -0.1}, {"logprob": -2.0}]}
                        for _ in range(gen)
                    ]
                return resp
            llmp_payloads.append(dict(body))
            gen = int(body["max_tokens"])
            choice: dict[str, Any] = {"text": "", "finish_reason": "length"}
            if body.get("logprobs"):
                choice["logprobs"] = {
                    "tokens": [f"token_id:{k}" for k in range(1, gen + 1)],
                    "top_logprobs": [
                        {f"token_id:{k}": -0.1, f"token_id:{k + 1}": -2.0}
                        for k in range(1, gen + 1)
                    ],
                }
            return {
                "choices": [choice],
                "usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": gen},
            }

        cfg = fa.BenchConfig(
            model="probs-test",
            reference="ref",
            depths=(),
            cells=(2,),
            prompt=16,
            gen=4,
            gen_long=0,
            repeats=1,
            no_solo=False,
            telemetry=False,
        )
        ids = _make_ids(2048)
        with unittest.mock.patch.object(fa, "post_json", side_effect=fake_post):
            fa.run_arm_workload(
                api="llama",
                base="http://127.0.0.1:18081",
                model="probs-test",
                ids=ids,
                cfg=cfg,
                depths=(),
                arm_label="ref_b1",
                run_speed=False,
                run_batch=True,
            )
            fa.run_arm_workload(
                api="llmp",
                base="http://127.0.0.1:18080",
                model="probs-test",
                ids=ids,
                cfg=cfg,
                depths=(),
                arm_label="llmp_b1",
                run_speed=False,
                run_batch=True,
            )
        # llama: 2 solo requests have n_probs=2; 2 gen=1 + 2 timed batch gen=4 have NO n_probs!
        solo_llama = [p for p in llama_payloads if p.get("n_probs")]
        timed_llama_gen = [p for p in llama_payloads if not p.get("n_probs") and p["n_predict"] == 4]
        self.assertEqual(len(solo_llama), 2)
        self.assertEqual(len(timed_llama_gen), 2)
        # llmp: 2 solo requests have logprobs=2; 2 timed batch gen=4 have logprobs=1.
        self.assertEqual(sum(1 for p in llmp_payloads if p.get("logprobs") == 2), 2)
        self.assertEqual(sum(1 for p in llmp_payloads if p.get("logprobs") == 1), 2)

    def test_kv_encoding_propagation_and_mismatch_refusal(self) -> None:
        ckpt = pathlib.Path("/tmp/model.gguf")
        llama_q8 = fa.DockerLlamaServer(
            image="llama:test",
            checkpoint=ckpt,
            model="m",
            port=18928,
            context=4096,
            slots=2,
            kv_encoding="q8_0",
        )
        cmd_q8 = llama_q8.build_docker_cmd("c-q8")
        self.assertEqual(cmd_q8[cmd_q8.index("-ctk") + 1], "q8_0")
        self.assertEqual(cmd_q8[cmd_q8.index("-ctv") + 1], "q8_0")

        # Unsupported encoding on llama (fp8) is refused by default, allowed with opt-in.
        with self.assertRaisesRegex(ValueError, "allow-kv-mismatch"):
            fa.DockerLlamaServer(
                image="llama:test",
                checkpoint=ckpt,
                model="m",
                port=18928,
                context=4096,
                slots=2,
                kv_encoding="fp8",
            )
        llama_opt = fa.DockerLlamaServer(
            image="llama:test",
            checkpoint=ckpt,
            model="m",
            port=18928,
            context=4096,
            slots=2,
            kv_encoding="fp8",
            allow_kv_mismatch=True,
        )
        cmd_opt = llama_opt.build_docker_cmd("c-opt")
        self.assertEqual(cmd_opt[cmd_opt.index("-ctk") + 1], "f16")

        # vLLM propagates fp8 to --kv-cache-dtype fp8, refuses q8_0 unless opted in.
        vllm_fp8 = fa.DockerVllmServer(
            image="vllm:test",
            checkpoint_dir=pathlib.Path("/tmp/ckpt"),
            model="m",
            port=18928,
            context=4096,
            slots=2,
            kv_encoding="fp8",
        )
        vcmd = vllm_fp8.build_docker_cmd("v-fp8")
        self.assertEqual(vcmd[vcmd.index("--kv-cache-dtype") + 1], "fp8")

        with self.assertRaisesRegex(ValueError, "allow-kv-mismatch"):
            fa.DockerVllmServer(
                image="vllm:test",
                checkpoint_dir=pathlib.Path("/tmp/ckpt"),
                model="m",
                port=18928,
                context=4096,
                slots=2,
                kv_encoding="q8_0",
            )

    def test_resolve_llama_kv_types_empty_and_partial_overrides(self) -> None:
        ckpt = pathlib.Path("/tmp/model.gguf")
        # Empty override values must be refused as mismatches, never skipped as falsy.
        for bad_args in (
            ["-ctk", ""],
            ["--cache-type-k="],
            ["-ctv", ""],
            ["--cache-type-v=   "],
        ):
            with self.assertRaisesRegex(ValueError, "allow-kv-mismatch"):
                fa.resolve_llama_kv_types("q8_0", bad_args)

        # Partial matching override emits only the missing side from mapped.
        self.assertEqual(fa.resolve_llama_kv_types("q8_0", ["-ctk", "q8_0"]), (None, "q8_0"))
        self.assertEqual(
            fa.resolve_llama_kv_types("q8_0", ["--cache-type-v=Q8_0"]), ("q8_0", None)
        )
        self.assertEqual(
            fa.resolve_llama_kv_types("q8_0", ["-ctk", "q8_0", "-ctv", "q8_0"]), (None, None)
        )

        # build_docker_cmd emits only the missing side when a partial override is given.
        llama_partial_k = fa.DockerLlamaServer(
            image="llama:test",
            checkpoint=ckpt,
            model="m",
            port=18928,
            context=4096,
            slots=2,
            kv_encoding="q8_0",
            extra_args=["-ctk", "q8_0"],
        )
        cmd_pk = llama_partial_k.build_docker_cmd("c-pk")
        self.assertEqual(cmd_pk.count("-ctk"), 1)
        self.assertEqual(cmd_pk.count("-ctv"), 1)
        self.assertEqual(cmd_pk[cmd_pk.index("-ctv") + 1], "q8_0")

        llama_partial_v = fa.DockerLlamaServer(
            image="llama:test",
            checkpoint=ckpt,
            model="m",
            port=18928,
            context=4096,
            slots=2,
            kv_encoding="q8_0",
            extra_args=["--cache-type-v=q8_0"],
        )
        cmd_pv = llama_partial_v.build_docker_cmd("c-pv")
        self.assertEqual(cmd_pv.count("-ctk"), 1)
        self.assertEqual(cmd_pv[cmd_pv.index("-ctk") + 1], "q8_0")
        self.assertNotIn("-ctv", cmd_pv)
        self.assertIn("--cache-type-v=q8_0", cmd_pv)

        # With allow_mismatch=True, explicit overrides suppress auto-emission.
        self.assertIsNone(
            fa.resolve_llama_kv_types("q8_0", ["-ctk", "f16"], allow_mismatch=True)
        )

    def test_unique_prompts_paired_between_engines_and_unique_across_arms(self) -> None:
        """--unique-prompts must give identical prompts to ref & cand in paired arms while defeating caches."""
        tracker = _OverlapTracker()
        ids = _make_ids(4096)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp) / "unique_paired"
            llmp_srv, ref_srv = self._make_pair(tracker)
            cfg = self._small_cfg(
                blocks=2,
                depths=(64,),
                cells=(1, 2),
                repeats=2,
                gen=8,
                prompt=32,
                mode="dual",
                split_phases="never",
                unique_prompts=True,
                no_solo=True,
            )
            summary = fa.run_abba(
                cfg=cfg,
                ids=ids,
                llmp_server=llmp_srv,
                ref_server=ref_srv,
                out_dir=out_dir,
                model_size_gib=10.0,
            )
            self.assertTrue(summary["provenance"]["unique_prompts"])
            self.assertEqual(summary["provenance"]["prompt_schedule"], "shared_paired_v4")

            # Warmup sends identical prompts to both engines; compare full prompt
            # sequences (sorting concurrent C2 requests within each batch by
            # first token since thread arrival order is non-deterministic).
            def _measured_prompts(srv: _MockEngineServer) -> list[tuple[int, tuple[int, ...]]]:
                # Exclude warmup (max_tokens/n_predict == 4; measured requests use 1 or 8).
                out: list[tuple[int, tuple[int, ...]]] = []
                for req in srv.requests_seen:
                    gen_n = int(req.get("max_tokens", req.get("n_predict", 0)))
                    if gen_n == 4:
                        continue
                    out.append((gen_n, tuple(req["prompt"])))
                return out

            llmp_prompts = _measured_prompts(llmp_srv)
            ref_prompts = _measured_prompts(ref_srv)
            self.assertGreater(len(llmp_prompts), 0)
            self.assertEqual(len(llmp_prompts), len(ref_prompts))
            # Exact paired multiset match: ref and cand saw identical prompts!
            self.assertEqual(sorted(llmp_prompts), sorted(ref_prompts))
            # Every measured prompt within an engine is unique (no prefix cache reuse).
            self.assertEqual(len(set(p for _, p in llmp_prompts)), len(llmp_prompts))

    def test_unique_prompts_zero_collisions_multi_block_c1_c2_c4(self) -> None:
        """Multi-block C1/C2/C4 workload with --unique-prompts must have zero prompt collisions."""
        tracker = _OverlapTracker()
        ids = _make_ids(8192)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp) / "unique_c1_c2_c4"
            llmp_srv, ref_srv = self._make_pair(tracker)
            cfg = self._small_cfg(
                blocks=4,
                depths=(64,),
                cells=(1, 2, 4),
                repeats=2,
                gen=8,
                prompt=64,
                mode="dual",
                split_phases="never",
                unique_prompts=True,
                no_solo=True,
            )
            fa.run_abba(
                cfg=cfg,
                ids=ids,
                llmp_server=llmp_srv,
                ref_server=ref_srv,
                out_dir=out_dir,
                model_size_gib=10.0,
            )

            def _measured(srv: _MockEngineServer) -> list[tuple[int, tuple[int, ...]]]:
                return [
                    (int(req.get("max_tokens", req.get("n_predict", 0))), tuple(req["prompt"]))
                    for req in srv.requests_seen
                    if int(req.get("max_tokens", req.get("n_predict", 0))) != 4
                ]

            llmp_prompts = _measured(llmp_srv)
            ref_prompts = _measured(ref_srv)
            # 4 blocks * 2 arm_reps * (2 repeats * 2 speed + (1+2+4)*2 batch) = 8 * 18 = 144.
            self.assertEqual(len(llmp_prompts), 144)
            self.assertEqual(sorted(llmp_prompts), sorted(ref_prompts))
            self.assertEqual(len(set(p for _, p in llmp_prompts)), len(llmp_prompts))

        # Also exercise PromptNonceAllocator directly across 10 blocks of C1/C2/C4
        # including the exact (b=1, rep=1, c4_gen_0) vs (b=2, rep=0, c1_gen_0) case.
        alloc = fa.PromptNonceAllocator.from_ids(ids)
        base_prompt = ids[:1024]
        seen_prompts: dict[tuple[int, ...], tuple[int, int, str]] = {}
        for b in range(10):
            for rep in (0, 1):
                for cell in (1, 2, 4):
                    for i in range(cell):
                        for kind in ("1", "gen"):
                            tag = f"c{cell}_{kind}_{i}"
                            p_ref = tuple(alloc.apply(base_prompt, block_idx=b, arm_rep=rep, tag=tag))
                            p_cand = tuple(alloc.apply(base_prompt, block_idx=b, arm_rep=rep, tag=tag))
                            self.assertEqual(p_ref, p_cand)
                            self.assertNotIn(
                                p_ref,
                                seen_prompts,
                                f"collision between {(b, rep, tag)} and {seen_prompts.get(p_ref)}",
                            )
                            seen_prompts[p_ref] = (b, rep, tag)

    def test_unique_prompts_resume_matches_uninterrupted_and_zero_collisions(self) -> None:
        """Resuming at block 1 must emit byte-identical prompts to block 1 of an uninterrupted run and zero collisions with block 0."""
        tracker = _OverlapTracker()
        ids = _make_ids(8192)
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Uninterrupted 2-block run
            out_full = pathlib.Path(tmp) / "full"
            llmp_full, ref_full = self._make_pair(tracker)
            cfg_full = self._small_cfg(
                blocks=2,
                depths=(64,),
                cells=(1, 2),
                repeats=2,
                gen=8,
                prompt=64,
                mode="dual",
                split_phases="never",
                unique_prompts=True,
                no_solo=True,
            )
            fa.run_abba(
                cfg=cfg_full,
                ids=ids,
                llmp_server=llmp_full,
                ref_server=ref_full,
                out_dir=out_full,
                model_size_gib=10.0,
            )

            # 2. Split run: block 0 only, then --resume for blocks=2 (executes block 1)
            out_res = pathlib.Path(tmp) / "resumed"
            llmp_b0, ref_b0 = self._make_pair(tracker)
            cfg_b0 = self._small_cfg(
                blocks=1,
                depths=(64,),
                cells=(1, 2),
                repeats=2,
                gen=8,
                prompt=64,
                mode="dual",
                split_phases="never",
                unique_prompts=True,
                no_solo=True,
            )
            fa.run_abba(
                cfg=cfg_b0,
                ids=ids,
                llmp_server=llmp_b0,
                ref_server=ref_b0,
                out_dir=out_res,
                model_size_gib=10.0,
            )
            llmp_b1, ref_b1 = self._make_pair(tracker)
            cfg_b1 = self._small_cfg(
                blocks=2,
                depths=(64,),
                cells=(1, 2),
                repeats=2,
                gen=8,
                prompt=64,
                mode="dual",
                split_phases="never",
                unique_prompts=True,
                no_solo=True,
            )
            fa.run_abba(
                cfg=cfg_b1,
                ids=ids,
                llmp_server=llmp_b1,
                ref_server=ref_b1,
                out_dir=out_res,
                model_size_gib=10.0,
                resume=True,
            )

            def _measured(srv: _MockEngineServer) -> list[tuple[int, tuple[int, ...]]]:
                return [
                    (int(req.get("max_tokens", req.get("n_predict", 0))), tuple(req["prompt"]))
                    for req in srv.requests_seen
                    if int(req.get("max_tokens", req.get("n_predict", 0))) != 4
                ]

            full_llmp = _measured(llmp_full)
            b0_llmp = _measured(llmp_b0)
            b1_llmp = _measured(llmp_b1)
            b1_ref = _measured(ref_b1)
            # Resumed block 1 must be byte-identical to block 1 of uninterrupted run!
            self.assertEqual(sorted(b0_llmp + b1_llmp), sorted(full_llmp))
            # Block 1 ref/cand pairing intact:
            self.assertEqual(sorted(b1_llmp), sorted(b1_ref))
            # Zero collisions between block 0 and resumed block 1!
            b0_set = {p for _, p in b0_llmp}
            b1_set = {p for _, p in b1_llmp}
            self.assertEqual(len(b0_set), len(b0_llmp))
            self.assertEqual(len(b1_set), len(b1_llmp))
            self.assertTrue(b0_set.isdisjoint(b1_set))

    def test_resume_rejects_mismatched_unique_prompts_and_schedule(self) -> None:
        """--resume must reject checkpoints whose unique_prompts or prompt_schedule differs."""
        tracker = _OverlapTracker()
        ids = _make_ids()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp) / "resume_unique"
            llmp1, ref1 = self._make_pair(tracker)
            fa.run_abba(
                cfg=self._small_cfg(blocks=1, unique_prompts=True, no_solo=True),
                ids=ids,
                llmp_server=llmp1,
                ref_server=ref1,
                out_dir=out_dir,
                model_size_gib=60.0,
            )

            # 1. Resuming with unique_prompts=False must be refused without starting servers.
            llmp2, ref2 = self._make_pair(tracker)
            with self.assertRaisesRegex(fa.ResumeProvenanceError, "unique_prompts"):
                fa.run_abba(
                    cfg=self._small_cfg(blocks=2, unique_prompts=False, no_solo=True),
                    ids=ids,
                    llmp_server=llmp2,
                    ref_server=ref2,
                    out_dir=out_dir,
                    model_size_gib=60.0,
                    resume=True,
                )
            self.assertEqual(llmp2.start_count, 0)
            self.assertEqual(ref2.start_count, 0)

            # 2. Tampering prompt_schedule to legacy v1 or v2 in persisted provenance must be refused.
            for legacy_schedule in ("shared_paired_v1", "shared_paired_v2"):
                for fname in ("checkpoint.json", "summary.json"):
                    p = out_dir / fname
                    if p.exists():
                        d = json.loads(p.read_text(encoding="utf-8"))
                        d["provenance"]["prompt_schedule"] = legacy_schedule
                        p.write_text(json.dumps(d), encoding="utf-8")
                with self.assertRaisesRegex(fa.ResumeProvenanceError, "prompt_schedule"):
                    fa.run_abba(
                        cfg=self._small_cfg(blocks=2, unique_prompts=True, no_solo=True),
                        ids=ids,
                        llmp_server=llmp2,
                        ref_server=ref2,
                        out_dir=out_dir,
                        model_size_gib=60.0,
                        resume=True,
                    )
                self.assertEqual(llmp2.start_count, 0)
                self.assertEqual(ref2.start_count, 0)

    def test_nonce_allocator_short_prompt_and_small_corpus(self) -> None:
        """Dense nonce encoding fits 4-tok/256-ID and 2-tok/4096-ID prompts and separates C1/C4 early on 2-ID corpus."""
        # 1. 4-token prompt with 256 distinct corpus IDs (0 collisions, succeeds).
        ids_256 = list(range(100, 100 + 256))
        alloc_256 = fa.PromptNonceAllocator.from_ids(ids_256)
        short4 = [100, 101, 102, 103]
        seen_256: set[tuple[int, ...]] = set()
        for b in range(4):
            for rep in (0, 1):
                for tag in (
                    "d64_r0_1",
                    "d64_r0_gen16",
                    "d16384_r1_gen128",
                    "c1_1_0",
                    "c4_gen_3",
                    "custom_ext_tag",
                ):
                    p = tuple(alloc_256.apply(short4, block_idx=b, arm_rep=rep, tag=tag))
                    self.assertEqual(len(p), 4)
                    self.assertNotIn(p, seen_256)
                    seen_256.add(p)

        # 2. 2-token prompt with 4,096 distinct corpus IDs (0 collisions, succeeds).
        ids_4096 = list(range(100, 100 + 4096))
        alloc_4096 = fa.PromptNonceAllocator.from_ids(ids_4096)
        short2 = [100, 101]
        seen_4096: set[tuple[int, ...]] = set()
        for b in range(4):
            for rep in (0, 1):
                for tag in (
                    "d64_r0_1",
                    "d64_r0_gen16",
                    "d16384_r1_gen128",
                    "c1_1_0",
                    "c1_gen_0",
                    "c2_gen_1",
                    "c4_1_2",
                    "c4_gen_3",
                ):
                    p = tuple(alloc_4096.apply(short2, block_idx=b, arm_rep=rep, tag=tag))
                    self.assertEqual(len(p), 2)
                    self.assertNotIn(p, seen_4096)
                    seen_4096.add(p)

        # Also verify schedule-derived mode with non-power-of-two depth/gen on 2-token prompt.
        alloc_sched = fa.PromptNonceAllocator.from_ids(
            ids_4096, depths=(100, 300), cells=(1, 2, 4), repeats=2, gen=12
        )
        seen_sched: set[tuple[int, ...]] = set()
        for b in range(4):
            for rep in (0, 1):
                for tag in ("d100_r0_1", "d100_r0_gen12", "d300_r1_gen12", "c1_gen_0", "c4_gen_3"):
                    p = tuple(alloc_sched.apply(short2, block_idx=b, arm_rep=rep, tag=tag))
                    self.assertEqual(len(p), 2)
                    self.assertNotIn(p, seen_sched)
                    seen_sched.add(p)

        # 3. 2-ID corpus: C1 and C4 requests differ in their very first tokens
        # (NOT sharing 32 identical prefix tokens!).
        base_64 = [7, 13] * 32
        alloc_2 = fa.PromptNonceAllocator.from_ids([7, 13])
        p_c1 = alloc_2.apply(base_64, block_idx=0, arm_rep=0, tag="c1_gen_0")
        p_c4 = alloc_2.apply(base_64, block_idx=0, arm_rep=0, tag="c4_gen_0")
        self.assertNotEqual(p_c1[0], p_c4[0])

        alloc_2_sched = fa.PromptNonceAllocator.from_ids(
            [7, 13], depths=(64,), cells=(1, 2, 4), repeats=1, gen=8
        )
        p_c1_s = alloc_2_sched.apply(base_64, block_idx=0, arm_rep=0, tag="c1_gen_0")
        p_c4_s = alloc_2_sched.apply(base_64, block_idx=0, arm_rep=0, tag="c4_gen_0")
        self.assertNotEqual(p_c1_s[:2], p_c4_s[:2])

        # 4. 1-token corpus (or empty corpus) is explicitly rejected instead of silently repeating.
        with self.assertRaisesRegex(ValueError, "at least 2 distinct"):
            fa.PromptNonceAllocator.from_ids([42] * 128)
        with self.assertRaisesRegex(ValueError, "at least 2 distinct"):
            fa.PromptNonceAllocator([])

    def test_one_block_one_token_prompt_five_ids_zero_overflow(self) -> None:
        """1-block ABBA with 1-token prompts and 5 corpus IDs zero-bases block 1 to index 0."""
        tracker = _OverlapTracker()
        with tempfile.TemporaryDirectory() as td:
            out_dir = pathlib.Path(td) / "abba_1tok_5ids"
            ids = [10, 20, 30, 40, 50]
            llmp_srv, ref_srv = self._make_pair(tracker)
            cfg = self._small_cfg(
                blocks=1,
                depths=(1,),
                cells=(),
                repeats=1,
                gen=8,
                prompt=1,
                mode="dual",
                split_phases="never",
                unique_prompts=True,
                skip_batch=True,
                no_solo=True,
            )
            summary = fa.run_abba(
                cfg=cfg,
                ids=ids,
                llmp_server=llmp_srv,
                ref_server=ref_srv,
                out_dir=out_dir,
                model_size_gib=10.0,
            )
            self.assertEqual(summary["provenance"]["prompt_schedule"], "shared_paired_v4")
            self.assertEqual(summary["blocks_completed"], 1)

    def test_llmp_only_skip_batch_default_cells_one_token_prompt_five_ids(self) -> None:
        """--llmp-only --skip-batch with default C1/C2/C4 cells and 5 IDs only allocates speed tags."""
        tracker = _OverlapTracker()
        with tempfile.TemporaryDirectory() as td:
            out_dir = pathlib.Path(td) / "llmp_only_skip_batch"
            ids = [10, 20, 30, 40, 50]
            llmp_srv, _ = self._make_pair(tracker)
            cfg = self._small_cfg(
                blocks=1,
                depths=(1,),
                cells=(1, 2, 4),
                repeats=1,
                gen=8,
                prompt=1,
                mode="dual",
                split_phases="never",
                unique_prompts=True,
                skip_batch=True,
                no_solo=True,
            )
            summary = fa.run_llmp_only(
                cfg=cfg,
                ids=ids,
                llmp_server=llmp_srv,
                out_dir=out_dir,
            )
            self.assertEqual(summary.get("mode"), "llmp_only")
            self.assertGreater(len(llmp_srv.requests_seen), 0)

    def test_resume_rejects_shared_paired_v3_under_v4(self) -> None:
        """--resume refuses a checkpoint written under shared_paired_v3 now that schedule is v4."""
        tracker = _OverlapTracker()
        with tempfile.TemporaryDirectory() as td:
            out_dir = pathlib.Path(td) / "resume_v3_reject"
            ids = list(range(100, 356))
            llmp_srv, ref_srv = self._make_pair(tracker)
            cfg = self._small_cfg(
                blocks=2,
                depths=(64,),
                cells=(1,),
                repeats=1,
                gen=8,
                prompt=32,
                mode="dual",
                split_phases="never",
                unique_prompts=True,
                no_solo=True,
            )
            fa.run_abba(
                cfg=cfg,
                ids=ids,
                llmp_server=llmp_srv,
                ref_server=ref_srv,
                out_dir=out_dir,
                model_size_gib=10.0,
            )
            ckpt_path = out_dir / "checkpoint.json"
            self.assertTrue(ckpt_path.exists())
            ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            ckpt["provenance"]["prompt_schedule"] = "shared_paired_v3"
            ckpt_path.write_text(json.dumps(ckpt), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "prompt_schedule"):
                fa.run_abba(
                    cfg=cfg,
                    ids=ids,
                    llmp_server=llmp_srv,
                    ref_server=ref_srv,
                    out_dir=out_dir,
                    model_size_gib=10.0,
                    resume=True,
                )


if __name__ == "__main__":
    unittest.main()
