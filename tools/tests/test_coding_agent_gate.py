# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/clients/coding_agent_gate.py (M3.5 slice A2)."""

from __future__ import annotations

import http.server
import json
import pathlib
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "clients"))
import coding_agent_gate as gate  # noqa: E402


def _messages_sse(blocks: list[dict]) -> bytes:
    lines: list[str] = [
        'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1"}}\n\n'
    ]
    for idx, b in enumerate(blocks):
        if b["type"] == "text":
            lines.append(
                f'event: content_block_start\ndata: {json.dumps({"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}})}\n\n'
            )
            lines.append(
                f'event: content_block_delta\ndata: {json.dumps({"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": b["text"]}})}\n\n'
            )
        elif b["type"] == "tool_use":
            lines.append(
                f'event: content_block_start\ndata: {json.dumps({"type": "content_block_start", "index": idx, "content_block": {"type": "tool_use", "id": b["id"], "name": b["name"], "input": {}}})}\n\n'
            )
            lines.append(
                f'event: content_block_delta\ndata: {json.dumps({"type": "content_block_delta", "index": idx, "delta": {"type": "input_json_delta", "partial_json": b["partial_json"]}})}\n\n'
            )
        lines.append(
            f'event: content_block_stop\ndata: {json.dumps({"type": "content_block_stop", "index": idx})}\n\n'
        )
    lines.append(
        'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"tool_use"}}\n\n'
    )
    lines.append('event: message_stop\ndata: {"type":"message_stop"}\n\n')
    return "".join(lines).encode("utf-8")


def _chat_sse(content: str | None = None, tool_calls: list[dict] | None = None) -> bytes:
    lines: list[str] = []
    if content is not None:
        lines.append(
            f'data: {json.dumps({"choices": [{"delta": {"content": content}}]})}\n\n'
        )
    if tool_calls:
        for idx, tc in enumerate(tool_calls):
            lines.append(
                f'data: {json.dumps({"choices": [{"delta": {"tool_calls": [{"index": idx, "id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}}]}}]})}\n\n'
            )
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


class CodingAgentGateTests(unittest.TestCase):
    def test_validate_rejects_undeclared_tool_and_malformed_json(self) -> None:
        req = json.dumps(
            {
                "model": "m",
                "tools": [{"name": "read_file", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "hi"}],
            }
        ).encode("utf-8")
        bad_name = gate.RecordedExchange(
            method="POST",
            path="/v1/messages",
            request_body=req,
            status=200,
            response_content_type="text/event-stream",
            response_body=_messages_sse(
                [{"type": "tool_use", "id": "tu_1", "name": "hallucinated", "partial_json": "{}"}]
            ),
            elapsed_ms=10.0,
        )
        v = gate.validate_transcript([bad_name])
        self.assertFalse(v.ok)
        self.assertEqual(v.invalid_tool_calls, 1)

        bad_json = gate.RecordedExchange(
            method="POST",
            path="/v1/messages",
            request_body=req,
            status=200,
            response_content_type="text/event-stream",
            response_body=_messages_sse(
                [{"type": "tool_use", "id": "tu_2", "name": "read_file", "partial_json": "{bad"}]
            ),
            elapsed_ms=10.0,
        )
        v2 = gate.validate_transcript([bad_json])
        self.assertFalse(v2.ok)
        self.assertEqual(v2.invalid_tool_calls, 1)

    def test_validate_rejects_raw_markup_leak_in_text(self) -> None:
        req = json.dumps(
            {
                "model": "m",
                "tools": [{"type": "function", "function": {"name": "read_file"}}],
                "messages": [{"role": "user", "content": "hi"}],
            }
        ).encode("utf-8")
        leaked = gate.RecordedExchange(
            method="POST",
            path="/v1/chat/completions",
            request_body=req,
            status=200,
            response_content_type="text/event-stream",
            response_body=_chat_sse(content="oops <tool_call><function=read_file>"),
            elapsed_ms=5.0,
        )
        v = gate.validate_transcript([leaked])
        self.assertFalse(v.ok)
        self.assertGreater(v.raw_markup_leaks, 0)

    def test_end_to_end_messages_driver_with_failing_tool_recovery_and_terminal_lf(self) -> None:
        # Scripted mock /v1/messages server:
        # Turn 0: run_tests (fails -> is_error: true)
        # Turn 1: read_file clamp.py
        # Turn 2: edit_file clamp.py (exact bytes with terminal LF)
        # Turn 3: run_tests (passes -> is_error: false)
        # Turn 4: final text
        turns = [
            _messages_sse(
                [{"type": "tool_use", "id": "tu_1", "name": "run_tests", "partial_json": "{}"}]
            ),
            _messages_sse(
                [
                    {
                        "type": "tool_use",
                        "id": "tu_2",
                        "name": "read_file",
                        "partial_json": '{"path":"clamp.py"}',
                    }
                ]
            ),
            _messages_sse(
                [
                    {
                        "type": "tool_use",
                        "id": "tu_3",
                        "name": "edit_file",
                        "partial_json": json.dumps(
                            {
                                "path": "clamp.py",
                                "old_string": "    if value < low:\n        return high\n    if value > high:\n        return low\n",
                                "new_string": "    if value < low:\n        return low\n    if value > high:\n        return high\n",
                            }
                        ),
                    }
                ]
            ),
            _messages_sse(
                [{"type": "tool_use", "id": "tu_4", "name": "run_tests", "partial_json": "{}"}]
            ),
            _messages_sse([{"type": "text", "text": "Fixed clamp.py and all tests pass."}]),
        ]
        state = {"i": 0}

        class MockHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:  # noqa: ARG002
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                body = turns[state["i"]]
                state["i"] += 1
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.HTTPServer(("127.0.0.1", 0), MockHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        proxy = gate.RecordingProxy(f"http://127.0.0.1:{srv.server_address[1]}")
        proxy.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                repo = pathlib.Path(tmp) / "repo"
                test_sha = gate.seed_repo(repo)
                initial = gate.run_unittest(repo)
                self.assertNotEqual(initial.returncode, 0)
                driver_res = gate.run_builtin_messages_driver(proxy.base_url, "test-model", repo)
                validation = gate.validate_transcript(proxy.exchanges)
                report = gate.evaluate_gate(repo, initial.returncode, test_sha, validation, driver_res)
                self.assertTrue(report["pass"], report)
                self.assertTrue(report["checks"]["exact_bytes_match"])
                self.assertTrue(report["checks"]["terminal_lf"])
                self.assertTrue(report["checks"]["failing_tool_recovered"])
                self.assertTrue(report["checks"]["zero_invalid_tool_calls"])
                self.assertEqual(report["transcript"]["tool_calls"], 4)
                self.assertGreaterEqual(report["transcript"]["error_tool_results_sent"], 1)
        finally:
            proxy.stop()
            srv.shutdown()
            srv.server_close()

    def test_gate_fails_when_terminal_lf_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp) / "repo"
            test_sha = gate.seed_repo(repo)
            # Write correct logic but strip terminal LF!
            (repo / "clamp.py").write_bytes(gate.EXPECTED_CLAMP_BYTES.rstrip(b"\n"))
            v = gate.TranscriptValidation(
                ok=True,
                exchanges=2,
                inference_exchanges=2,
                tool_calls=2,
                invalid_tool_calls=0,
                sse_errors=0,
                http_errors=0,
                raw_markup_leaks=0,
                error_tool_results_sent=1,
            )
            report = gate.evaluate_gate(repo, 1, test_sha, v, {"ok": True})
            self.assertFalse(report["pass"])
            self.assertFalse(report["checks"]["terminal_lf"])
            self.assertFalse(report["checks"]["exact_bytes_match"])
            self.assertTrue(report["checks"]["final_tests_passed"])


if __name__ == "__main__":
    unittest.main()
