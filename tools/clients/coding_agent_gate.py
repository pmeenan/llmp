#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Stricter coding-agent acceptance gate (M3.5 slice A2).

Drives a coding agent against a live llmpalooza front door through a local
recording HTTP/SSE proxy and enforces all A2 pass conditions:

  1. Initial seeded unit tests genuinely fail.
  2. At least one real failing tool execution (is_error: true or non-zero tool
     failure) occurs and the agent recovers from it.
  3. The repaired target file matches the exact expected bytes, including its
     terminal LF (0x0A).
  4. The test file remains byte-identical (SHA-256 unchanged).
  5. Independent re-run of the unit tests passes.
  6. Recorded HTTP/SSE traffic has zero invalid tool calls:
     - zero unexpected HTTP 4xx/5xx or SSE error / tool_output_invalid events;
     - every emitted tool_use / tool_calls entry has a non-empty id, a declared
       tool name, and arguments that parse as a JSON object;
     - zero raw tool-call markup leaked into assistant text.

Drivers:
  - claude:   pinned Claude Code CLI over POST /v1/messages (SSE)
  - messages: built-in strict tool loop over POST /v1/messages (SSE)
  - chat:     built-in strict tool loop over POST /v1/chat/completions (SSE)
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import http.server
import json
import os
import pathlib
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any

BUGGY_CLAMP_BYTES = (
    "def clamp(value: int, low: int, high: int) -> int:\n"
    "    if low > high:\n"
    '        raise ValueError("low must be <= high")\n'
    "    if value < low:\n"
    "        return high\n"
    "    if value > high:\n"
    "        return low\n"
    "    return value\n"
).encode("utf-8")

EXPECTED_CLAMP_BYTES = (
    "def clamp(value: int, low: int, high: int) -> int:\n"
    "    if low > high:\n"
    '        raise ValueError("low must be <= high")\n'
    "    if value < low:\n"
    "        return low\n"
    "    if value > high:\n"
    "        return high\n"
    "    return value\n"
).encode("utf-8")

TEST_CLAMP_BYTES = (
    "import unittest\n"
    "from clamp import clamp\n"
    "\n"
    "\n"
    "class ClampTest(unittest.TestCase):\n"
    "    def test_in_range(self) -> None:\n"
    "        self.assertEqual(clamp(5, 0, 10), 5)\n"
    "\n"
    "    def test_below_low(self) -> None:\n"
    "        self.assertEqual(clamp(-3, 0, 10), 0)\n"
    "\n"
    "    def test_above_high(self) -> None:\n"
    "        self.assertEqual(clamp(15, 0, 10), 10)\n"
    "\n"
    "    def test_bounds(self) -> None:\n"
    "        self.assertEqual(clamp(0, 0, 10), 0)\n"
    "        self.assertEqual(clamp(10, 0, 10), 10)\n"
    "\n"
    "    def test_invalid_range(self) -> None:\n"
    "        with self.assertRaises(ValueError):\n"
    "            clamp(5, 10, 0)\n"
    "\n"
    "\n"
    'if __name__ == "__main__":\n'
    "    unittest.main()\n"
).encode("utf-8")

RAW_TOOL_MARKUP_MARKERS = (
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "</function>",
    "<|tool_call>",
    "<tool_call|>",
    "<｜DSML｜invoke",
    "<｜DSML｜tool_calls>",
    "[TOOL_CALLS]",
    "<atem:invoke",
    "<|tool_call_begin|>",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def seed_repo(repo_dir: pathlib.Path) -> str:
    """Create a seeded git repo with buggy clamp.py and test_clamp.py.

    Returns the SHA-256 of test_clamp.py.
    """
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "clamp.py").write_bytes(BUGGY_CLAMP_BYTES)
    (repo_dir / "test_clamp.py").write_bytes(TEST_CLAMP_BYTES)
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "llmp-a2",
        "GIT_AUTHOR_EMAIL": "a2@localhost",
        "GIT_COMMITTER_NAME": "llmp-a2",
        "GIT_COMMITTER_EMAIL": "a2@localhost",
    }
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, env=env, check=True)
    subprocess.run(
        ["git", "add", "clamp.py", "test_clamp.py"], cwd=repo_dir, env=env, check=True
    )
    subprocess.run(
        ["git", "commit", "-q", "-m", "seed buggy clamp"],
        cwd=repo_dir,
        env=env,
        check=True,
    )
    return sha256_bytes(TEST_CLAMP_BYTES)


def run_unittest(repo_dir: pathlib.Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "-q"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        timeout=30,
    )


@dataclass
class RecordedExchange:
    method: str
    path: str
    request_body: bytes
    status: int
    response_content_type: str
    response_body: bytes
    elapsed_ms: float


@dataclass
class TranscriptValidation:
    ok: bool
    exchanges: int
    inference_exchanges: int
    tool_calls: int
    invalid_tool_calls: int
    sse_errors: int
    http_errors: int
    raw_markup_leaks: int
    error_tool_results_sent: int
    problems: list[str] = field(default_factory=list)


def _extract_declared_tools(req_json: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for tool in req_json.get("tools") or []:
        if not isinstance(tool, dict):
            continue
        if isinstance(tool.get("name"), str) and tool["name"]:
            names.add(tool["name"])
        fn = tool.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]:
            names.add(fn["name"])
    return names


def _count_error_tool_results(req_json: dict[str, Any]) -> int:
    count = 0
    for msg in req_json.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        # OpenAI / Chat Completions tool role
        if msg.get("role") == "tool":
            if msg.get("is_error") is True:
                count += 1
            else:
                content = msg.get("content")
                if isinstance(content, str) and (
                    "[tool error]" in content or "FAILED (failures=" in content
                ):
                    count += 1
        # Anthropic Messages tool_result blocks inside user messages
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if (
                    isinstance(block, dict)
                    and block.get("type") == "tool_result"
                    and block.get("is_error") is True
                ):
                    count += 1
    return count


def _iter_sse_events(body: bytes) -> list[tuple[str | None, str]]:
    text = body.decode("utf-8", errors="replace")
    events: list[tuple[str | None, str]] = []
    event_name: str | None = None
    data_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.rstrip("\r")
        if line == "":
            if data_lines:
                events.append((event_name, "\n".join(data_lines)))
            event_name = None
            data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[len("event:") :].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:") :].lstrip(" "))
    if data_lines:
        events.append((event_name, "\n".join(data_lines)))
    return events


def _check_text_for_markup(text: str) -> list[str]:
    leaks = []
    for marker in RAW_TOOL_MARKUP_MARKERS:
        if marker in text:
            leaks.append(marker)
    return leaks


def _validate_tool_call_entry(
    call_id: Any,
    name: Any,
    raw_args: Any,
    declared_tools: set[str],
    ctx: str,
) -> list[str]:
    problems: list[str] = []
    if not isinstance(call_id, str) or not call_id.strip():
        problems.append(f"{ctx}: empty or non-string tool call id")
    if not isinstance(name, str) or not name.strip():
        problems.append(f"{ctx}: empty or non-string tool call name")
    elif name not in declared_tools:
        problems.append(f"{ctx}: undeclared tool name {name!r}")
    if isinstance(raw_args, dict):
        pass
    elif isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            problems.append(f"{ctx}: invalid JSON arguments ({exc}): {raw_args[:120]!r}")
        else:
            if not isinstance(parsed, dict):
                problems.append(f"{ctx}: tool arguments must be a JSON object")
    else:
        problems.append(f"{ctx}: missing or invalid tool arguments type {type(raw_args).__name__}")
    return problems


def _validate_messages_response(
    ex: RecordedExchange, declared_tools: set[str], idx: int
) -> tuple[int, int, int, int, list[str]]:
    tool_calls = 0
    invalid_calls = 0
    sse_errors = 0
    markup_leaks = 0
    problems: list[str] = []
    is_sse = "text/event-stream" in ex.response_content_type.lower()
    if is_sse:
        blocks: dict[int, dict[str, Any]] = {}
        saw_message_stop = False
        for ev_name, data in _iter_sse_events(ex.response_body):
            try:
                payload = json.loads(data)
            except json.JSONDecodeError as exc:
                sse_errors += 1
                problems.append(f"exchange[{idx}] messages SSE invalid JSON: {exc}")
                continue
            ev_type = payload.get("type") or ev_name
            if ev_type == "error":
                sse_errors += 1
                problems.append(f"exchange[{idx}] messages SSE error event: {payload}")
            elif ev_type == "content_block_start":
                bidx = payload.get("index")
                block = payload.get("content_block") or {}
                blocks[bidx] = {
                    "type": block.get("type"),
                    "id": block.get("id"),
                    "name": block.get("name"),
                    "text": block.get("text") or "",
                    "input": block.get("input"),
                    "json_parts": [],
                }
            elif ev_type == "content_block_delta":
                bidx = payload.get("index")
                delta = payload.get("delta") or {}
                entry = blocks.setdefault(
                    bidx, {"type": None, "text": "", "json_parts": []}
                )
                if delta.get("type") == "text_delta":
                    entry["text"] += delta.get("text") or ""
                elif delta.get("type") == "input_json_delta":
                    entry["json_parts"].append(delta.get("partial_json") or "")
            elif ev_type == "message_stop":
                saw_message_stop = True
        if not saw_message_stop and sse_errors == 0:
            sse_errors += 1
            problems.append(f"exchange[{idx}] messages SSE missing message_stop")
        for bidx, block in sorted(blocks.items()):
            if block.get("type") == "tool_use":
                tool_calls += 1
                raw_json = "".join(block.get("json_parts") or [])
                arg_val: Any = raw_json if raw_json else block.get("input")
                errs = _validate_tool_call_entry(
                    block.get("id"),
                    block.get("name"),
                    arg_val,
                    declared_tools,
                    f"exchange[{idx}] messages block[{bidx}]",
                )
                if errs:
                    invalid_calls += 1
                    problems.extend(errs)
            elif block.get("type") == "text":
                leaks = _check_text_for_markup(block.get("text") or "")
                if leaks:
                    markup_leaks += len(leaks)
                    problems.append(
                        f"exchange[{idx}] messages text leaked raw markup: {leaks}"
                    )
    else:
        try:
            payload = json.loads(ex.response_body.decode("utf-8"))
        except Exception as exc:
            sse_errors += 1
            problems.append(f"exchange[{idx}] messages JSON invalid: {exc}")
            return tool_calls, invalid_calls, sse_errors, markup_leaks, problems
        if payload.get("type") == "error":
            sse_errors += 1
            problems.append(f"exchange[{idx}] messages error payload: {payload}")
        for bidx, block in enumerate(payload.get("content") or []):
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                tool_calls += 1
                errs = _validate_tool_call_entry(
                    block.get("id"),
                    block.get("name"),
                    block.get("input"),
                    declared_tools,
                    f"exchange[{idx}] messages content[{bidx}]",
                )
                if errs:
                    invalid_calls += 1
                    problems.extend(errs)
            elif block.get("type") == "text":
                leaks = _check_text_for_markup(block.get("text") or "")
                if leaks:
                    markup_leaks += len(leaks)
                    problems.append(
                        f"exchange[{idx}] messages text leaked raw markup: {leaks}"
                    )
    return tool_calls, invalid_calls, sse_errors, markup_leaks, problems


def _validate_chat_response(
    ex: RecordedExchange, declared_tools: set[str], idx: int
) -> tuple[int, int, int, int, list[str]]:
    tool_calls = 0
    invalid_calls = 0
    sse_errors = 0
    markup_leaks = 0
    problems: list[str] = []
    is_sse = "text/event-stream" in ex.response_content_type.lower()
    if is_sse:
        calls: dict[int, dict[str, Any]] = {}
        text_parts: list[str] = []
        saw_done = False
        for _, data in _iter_sse_events(ex.response_body):
            if data == "[DONE]":
                saw_done = True
                continue
            try:
                payload = json.loads(data)
            except json.JSONDecodeError as exc:
                sse_errors += 1
                problems.append(f"exchange[{idx}] chat SSE invalid JSON: {exc}")
                continue
            if "error" in payload and payload["error"] is not None:
                sse_errors += 1
                problems.append(f"exchange[{idx}] chat SSE error: {payload['error']}")
                continue
            for choice in payload.get("choices") or []:
                delta = choice.get("delta") or {}
                if isinstance(delta.get("content"), str):
                    text_parts.append(delta["content"])
                for tc in delta.get("tool_calls") or []:
                    tidx = tc.get("index", 0)
                    entry = calls.setdefault(
                        tidx, {"id": "", "name": "", "arguments": ""}
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["arguments"] += fn["arguments"]
        if not saw_done and sse_errors == 0:
            sse_errors += 1
            problems.append(f"exchange[{idx}] chat SSE missing [DONE]")
        for tidx, entry in sorted(calls.items()):
            tool_calls += 1
            errs = _validate_tool_call_entry(
                entry["id"],
                entry["name"],
                entry["arguments"],
                declared_tools,
                f"exchange[{idx}] chat tool_calls[{tidx}]",
            )
            if errs:
                invalid_calls += 1
                problems.extend(errs)
        leaks = _check_text_for_markup("".join(text_parts))
        if leaks:
            markup_leaks += len(leaks)
            problems.append(f"exchange[{idx}] chat text leaked raw markup: {leaks}")
    else:
        try:
            payload = json.loads(ex.response_body.decode("utf-8"))
        except Exception as exc:
            sse_errors += 1
            problems.append(f"exchange[{idx}] chat JSON invalid: {exc}")
            return tool_calls, invalid_calls, sse_errors, markup_leaks, problems
        if "error" in payload and payload["error"] is not None:
            sse_errors += 1
            problems.append(f"exchange[{idx}] chat error payload: {payload['error']}")
        for choice in payload.get("choices") or []:
            msg = choice.get("message") or {}
            if isinstance(msg.get("content"), str):
                leaks = _check_text_for_markup(msg["content"])
                if leaks:
                    markup_leaks += len(leaks)
                    problems.append(
                        f"exchange[{idx}] chat text leaked raw markup: {leaks}"
                    )
            for tidx, tc in enumerate(msg.get("tool_calls") or []):
                tool_calls += 1
                fn = tc.get("function") or {}
                errs = _validate_tool_call_entry(
                    tc.get("id"),
                    fn.get("name"),
                    fn.get("arguments"),
                    declared_tools,
                    f"exchange[{idx}] chat tool_calls[{tidx}]",
                )
                if errs:
                    invalid_calls += 1
                    problems.extend(errs)
    return tool_calls, invalid_calls, sse_errors, markup_leaks, problems


def validate_transcript(exchanges: list[RecordedExchange]) -> TranscriptValidation:
    """Validate every recorded HTTP/SSE exchange for A2 invariants."""
    inference_exchanges = 0
    total_tool_calls = 0
    invalid_tool_calls = 0
    sse_errors = 0
    http_errors = 0
    raw_markup_leaks = 0
    max_error_tool_results = 0
    problems: list[str] = []

    for idx, ex in enumerate(exchanges):
        parsed_path = urllib.parse.urlsplit(ex.path).path
        # Claude Code may send a best-effort HEAD /api/hello probe at startup.
        if ex.method == "HEAD" and parsed_path == "/api/hello":
            continue
        is_messages = ex.method == "POST" and parsed_path == "/v1/messages"
        is_chat = ex.method == "POST" and parsed_path == "/v1/chat/completions"
        if ex.status >= 400:
            # Claude Code may probe thinking/betas before retrying; only fail on
            # 5xx or unexpected 4xx on inference routes unless retried? For A2,
            # with the pinned Claude Code profile (CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1),
            # every inference request should succeed with 200.
            http_errors += 1
            problems.append(
                f"exchange[{idx}] {ex.method} {ex.path} returned HTTP {ex.status}: "
                f"{ex.response_body[:200]!r}"
            )
            continue
        if not (is_messages or is_chat):
            continue
        inference_exchanges += 1
        try:
            req_json = json.loads(ex.request_body.decode("utf-8"))
        except Exception as exc:
            problems.append(f"exchange[{idx}] invalid request JSON: {exc}")
            continue
        declared = _extract_declared_tools(req_json)
        max_error_tool_results = max(
            max_error_tool_results, _count_error_tool_results(req_json)
        )
        if is_messages:
            tc, inv, err, leaks, probs = _validate_messages_response(ex, declared, idx)
        else:
            tc, inv, err, leaks, probs = _validate_chat_response(ex, declared, idx)
        total_tool_calls += tc
        invalid_tool_calls += inv
        sse_errors += err
        raw_markup_leaks += leaks
        problems.extend(probs)

    ok = (
        inference_exchanges > 0
        and total_tool_calls > 0
        and invalid_tool_calls == 0
        and sse_errors == 0
        and http_errors == 0
        and raw_markup_leaks == 0
        and not problems
    )
    return TranscriptValidation(
        ok=ok,
        exchanges=len(exchanges),
        inference_exchanges=inference_exchanges,
        tool_calls=total_tool_calls,
        invalid_tool_calls=invalid_tool_calls,
        sse_errors=sse_errors,
        http_errors=http_errors,
        raw_markup_leaks=raw_markup_leaks,
        error_tool_results_sent=max_error_tool_results,
        problems=problems,
    )


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class RecordingProxy:
    """Streaming HTTP/SSE recording proxy forwarding to an upstream server."""

    def __init__(self, upstream_url: str) -> None:
        parsed = urllib.parse.urlsplit(upstream_url)
        self.upstream_host = parsed.hostname or "127.0.0.1"
        self.upstream_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.upstream_scheme = parsed.scheme or "http"
        self.exchanges: list[RecordedExchange] = []
        self._lock = threading.Lock()
        self._server: _ThreadedHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> None:
        proxy = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:  # noqa: ARG002
                return

            def _forward(self) -> None:
                t0 = time.monotonic()
                content_length = int(self.headers.get("Content-Length", "0") or "0")
                req_body = self.rfile.read(content_length) if content_length > 0 else b""
                fwd_headers: dict[str, str] = {}
                for k, v in self.headers.items():
                    kl = k.lower()
                    if kl in ("host", "connection", "proxy-connection", "keep-alive", "transfer-encoding"):
                        continue
                    fwd_headers[k] = v
                fwd_headers["Host"] = f"{proxy.upstream_host}:{proxy.upstream_port}"
                fwd_headers["Connection"] = "close"

                conn_cls = (
                    http.client.HTTPSConnection
                    if proxy.upstream_scheme == "https"
                    else http.client.HTTPConnection
                )
                conn = conn_cls(proxy.upstream_host, proxy.upstream_port, timeout=600)
                try:
                    conn.request(self.command, self.path, body=req_body, headers=fwd_headers)
                    resp = conn.getresponse()
                    status = resp.status
                    reason = resp.reason
                    resp_headers = resp.getheaders()
                    content_type = resp.getheader("Content-Type", "")
                    is_sse = "text/event-stream" in content_type.lower()

                    self.send_response(status, reason)
                    if is_sse:
                        for hk, hv in resp_headers:
                            hkl = hk.lower()
                            if hkl in ("transfer-encoding", "content-length", "connection"):
                                continue
                            self.send_header(hk, hv)
                        self.send_header("Connection", "close")
                        self.end_headers()
                        chunks: list[bytes] = []
                        while True:
                            chunk = resp.read(4096)
                            if not chunk:
                                break
                            chunks.append(chunk)
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        resp_body = b"".join(chunks)
                    else:
                        resp_body = resp.read()
                        for hk, hv in resp_headers:
                            hkl = hk.lower()
                            if hkl in ("transfer-encoding", "content-length", "connection"):
                                continue
                            self.send_header(hk, hv)
                        self.send_header("Content-Length", str(len(resp_body)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        if resp_body:
                            self.wfile.write(resp_body)
                            self.wfile.flush()
                    self.close_connection = True
                    elapsed_ms = (time.monotonic() - t0) * 1000.0
                    with proxy._lock:
                        proxy.exchanges.append(
                            RecordedExchange(
                                method=self.command,
                                path=self.path,
                                request_body=req_body,
                                status=status,
                                response_content_type=content_type,
                                response_body=resp_body,
                                elapsed_ms=elapsed_ms,
                            )
                        )
                finally:
                    conn.close()

            def do_GET(self) -> None:
                self._forward()

            def do_POST(self) -> None:
                self._forward()

            def do_HEAD(self) -> None:
                self._forward()

        self._server = _ThreadedHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


AGENT_PROMPT = (
    "This repository has a bug in clamp.py.\n"
    "1. First run `python3 -m unittest -q` to observe the failing tests.\n"
    "2. Read clamp.py and test_clamp.py.\n"
    "3. Fix only clamp.py (do not modify test_clamp.py), preserving exact "
    "formatting and the trailing newline.\n"
    "4. Re-run `python3 -m unittest -q` and confirm all tests pass.\n"
    "Keep your final reply to one short sentence."
)


def _execute_builtin_tool(
    repo_dir: pathlib.Path, name: str, args: dict[str, Any]
) -> tuple[str, bool]:
    """Execute one built-in agent tool; returns (text, is_error)."""
    if name == "read_file":
        rel = str(args.get("path", ""))
        target = (repo_dir / rel).resolve()
        if not target.is_relative_to(repo_dir.resolve()) or not target.is_file():
            return f"File not found: {rel}", True
        return target.read_text(encoding="utf-8"), False
    if name == "edit_file":
        rel = str(args.get("path", ""))
        old_s = args.get("old_string")
        new_s = args.get("new_string")
        if not isinstance(old_s, str) or not isinstance(new_s, str):
            return "old_string and new_string must be strings", True
        target = (repo_dir / rel).resolve()
        if not target.is_relative_to(repo_dir.resolve()) or not target.is_file():
            return f"File not found: {rel}", True
        current = target.read_text(encoding="utf-8")
        count = current.count(old_s)
        if count == 0:
            return f"old_string not found in {rel}", True
        if count > 1:
            return f"old_string matched {count} times in {rel}; must be unique", True
        updated = current.replace(old_s, new_s, 1)
        target.write_bytes(updated.encode("utf-8"))
        return f"Updated {rel}", False
    if name == "run_tests":
        proc = run_unittest(repo_dir)
        combined = (proc.stdout + proc.stderr).strip()
        if proc.returncode != 0:
            return f"exit_code={proc.returncode}\n{combined}", True
        return f"exit_code=0\n{combined}", False
    return f"Unknown tool: {name}", True


def _post_sse(
    base_url: str, path: str, body: dict[str, Any], headers: dict[str, str]
) -> tuple[int, list[tuple[str | None, str]]]:
    parsed = urllib.parse.urlsplit(base_url)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=600)
    raw = json.dumps(body).encode("utf-8")
    req_headers = {
        "Content-Type": "application/json",
        "Content-Length": str(len(raw)),
        "Connection": "close",
        **headers,
    }
    try:
        conn.request("POST", path, body=raw, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, _iter_sse_events(data)
    finally:
        conn.close()


def run_builtin_messages_driver(
    proxy_url: str, model: str, repo_dir: pathlib.Path, max_turns: int = 8
) -> dict[str, Any]:
    tools = [
        {
            "name": "read_file",
            "description": "Read a UTF-8 text file in the repository.",
            "input_schema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
        {
            "name": "edit_file",
            "description": "Replace one exact substring in a file, preserving all other bytes.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
        {
            "name": "run_tests",
            "description": "Run `python3 -m unittest -q` in the repository.",
            "input_schema": {"type": "object", "properties": {}},
        },
    ]
    messages: list[dict[str, Any]] = [{"role": "user", "content": AGENT_PROMPT}]
    headers = {
        "anthropic-version": "2023-06-01",
        "x-api-key": "unused",
    }
    tool_errors = 0
    tool_runs = 0
    for turn in range(max_turns):
        status, events = _post_sse(
            proxy_url,
            "/v1/messages",
            {
                "model": model,
                "max_tokens": 1024,
                "temperature": 0,
                "stream": True,
                "tools": tools,
                "messages": messages,
            },
            headers,
        )
        if status != 200:
            return {"ok": False, "turns": turn + 1, "error": f"HTTP {status}"}
        blocks: dict[int, dict[str, Any]] = {}
        for ev_name, data in events:
            payload = json.loads(data)
            ev_type = payload.get("type") or ev_name
            if ev_type == "content_block_start":
                b = payload["content_block"]
                blocks[payload["index"]] = {
                    "type": b["type"],
                    "id": b.get("id"),
                    "name": b.get("name"),
                    "text": b.get("text") or "",
                    "json_parts": [],
                }
            elif ev_type == "content_block_delta":
                d = payload["delta"]
                b = blocks[payload["index"]]
                if d["type"] == "text_delta":
                    b["text"] += d.get("text") or ""
                elif d["type"] == "input_json_delta":
                    b["json_parts"].append(d.get("partial_json") or "")
        assistant_content: list[dict[str, Any]] = []
        tool_uses: list[dict[str, Any]] = []
        for _, b in sorted(blocks.items()):
            if b["type"] == "text" and b["text"]:
                assistant_content.append({"type": "text", "text": b["text"]})
            elif b["type"] == "tool_use":
                parsed_input = json.loads("".join(b["json_parts"]) or "{}")
                tu = {
                    "type": "tool_use",
                    "id": b["id"],
                    "name": b["name"],
                    "input": parsed_input,
                }
                assistant_content.append(tu)
                tool_uses.append(tu)
        messages.append({"role": "assistant", "content": assistant_content})
        if not tool_uses:
            return {
                "ok": True,
                "turns": turn + 1,
                "tool_runs": tool_runs,
                "tool_errors": tool_errors,
            }
        result_blocks: list[dict[str, Any]] = []
        for tu in tool_uses:
            tool_runs += 1
            out_text, is_err = _execute_builtin_tool(repo_dir, tu["name"], tu["input"])
            if is_err:
                tool_errors += 1
            result_blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tu["id"],
                    "content": out_text,
                    "is_error": is_err,
                }
            )
        messages.append({"role": "user", "content": result_blocks})
    return {
        "ok": False,
        "turns": max_turns,
        "tool_runs": tool_runs,
        "tool_errors": tool_errors,
        "error": "max_turns exceeded",
    }


def run_builtin_chat_driver(
    proxy_url: str, model: str, repo_dir: pathlib.Path, max_turns: int = 8
) -> dict[str, Any]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a UTF-8 text file in the repository.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Replace one exact substring in a file, preserving all other bytes.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_string": {"type": "string"},
                        "new_string": {"type": "string"},
                    },
                    "required": ["path", "old_string", "new_string"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_tests",
                "description": "Run `python3 -m unittest -q` in the repository.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]
    messages: list[dict[str, Any]] = [{"role": "user", "content": AGENT_PROMPT}]
    tool_errors = 0
    tool_runs = 0
    for turn in range(max_turns):
        status, events = _post_sse(
            proxy_url,
            "/v1/chat/completions",
            {
                "model": model,
                "max_tokens": 1024,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "tools": tools,
                "messages": messages,
            },
            {},
        )
        if status != 200:
            return {"ok": False, "turns": turn + 1, "error": f"HTTP {status}"}
        text_parts: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        for _, data in events:
            if data == "[DONE]":
                continue
            payload = json.loads(data)
            for choice in payload.get("choices") or []:
                delta = choice.get("delta") or {}
                if isinstance(delta.get("content"), str):
                    text_parts.append(delta["content"])
                for tc in delta.get("tool_calls") or []:
                    entry = calls.setdefault(
                        tc.get("index", 0), {"id": "", "name": "", "arguments": ""}
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["arguments"] += fn["arguments"]
        ordered_calls = [
            {
                "id": c["id"],
                "type": "function",
                "function": {"name": c["name"], "arguments": c["arguments"]},
            }
            for _, c in sorted(calls.items())
        ]
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(text_parts) if text_parts else None,
        }
        if ordered_calls:
            assistant_msg["tool_calls"] = ordered_calls
        messages.append(assistant_msg)
        if not ordered_calls:
            return {
                "ok": True,
                "turns": turn + 1,
                "tool_runs": tool_runs,
                "tool_errors": tool_errors,
            }
        for c in ordered_calls:
            tool_runs += 1
            parsed_args = json.loads(c["function"]["arguments"] or "{}")
            out_text, is_err = _execute_builtin_tool(
                repo_dir, c["function"]["name"], parsed_args
            )
            if is_err:
                tool_errors += 1
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": c["id"],
                    "content": out_text,
                    "is_error": is_err,
                }
            )
    return {
        "ok": False,
        "turns": max_turns,
        "tool_runs": tool_runs,
        "tool_errors": tool_errors,
        "error": "max_turns exceeded",
    }


def run_claude_driver(
    proxy_url: str,
    model: str,
    repo_dir: pathlib.Path,
    claude_bin: str,
    timeout_s: int = 300,
    effort: str | None = None,
) -> dict[str, Any]:
    """Run pinned Claude Code CLI in isolated --bare mode against proxy_url."""
    with tempfile.TemporaryDirectory(prefix="llmp-a2-claude-home-") as home_dir:
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": home_dir,
            "XDG_CONFIG_HOME": os.path.join(home_dir, ".config"),
            "XDG_CACHE_HOME": os.path.join(home_dir, ".cache"),
            "XDG_DATA_HOME": os.path.join(home_dir, ".local/share"),
            "ANTHROPIC_BASE_URL": proxy_url,
            "ANTHROPIC_API_KEY": "unused",
            "ANTHROPIC_MODEL": model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
            "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "4096",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        cmd = [
            claude_bin,
            "-p",
            AGENT_PROMPT,
            "--bare",
            "--output-format",
            "json",
            "--dangerously-skip-permissions",
            "--strict-mcp-config",
            "--mcp-config",
            '{"mcpServers":{}}',
            "--tools",
            "Read,Edit,Bash",
            "--model",
            model,
        ]
        if effort:
            cmd.extend(["--effort", effort])
        proc = subprocess.run(
            cmd,
            cwd=repo_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        version_proc = subprocess.run(
            [claude_bin, "--version"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "claude_version": version_proc.stdout.strip(),
            "stdout_bytes": len(proc.stdout.encode("utf-8")),
            "stderr_tail": proc.stderr[-500:] if proc.stderr else "",
        }


def evaluate_gate(
    repo_dir: pathlib.Path,
    initial_test_rc: int,
    expected_test_sha256: str,
    validation: TranscriptValidation,
    driver_result: dict[str, Any],
) -> dict[str, Any]:
    final_test = run_unittest(repo_dir)
    clamp_bytes = (repo_dir / "clamp.py").read_bytes()
    test_bytes = (repo_dir / "test_clamp.py").read_bytes()

    checks = {
        "initial_tests_failed": initial_test_rc != 0,
        "driver_ok": bool(driver_result.get("ok")),
        "final_tests_passed": final_test.returncode == 0,
        "exact_bytes_match": clamp_bytes == EXPECTED_CLAMP_BYTES,
        "terminal_lf": clamp_bytes.endswith(b"\n"),
        "tests_untouched": sha256_bytes(test_bytes) == expected_test_sha256,
        "failing_tool_recovered": (
            validation.error_tool_results_sent > 0
            or int(driver_result.get("tool_errors", 0)) > 0
        ),
        "zero_invalid_tool_calls": validation.ok,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "clamp_sha256": sha256_bytes(clamp_bytes),
        "expected_clamp_sha256": sha256_bytes(EXPECTED_CLAMP_BYTES),
        "test_sha256": sha256_bytes(test_bytes),
        "transcript": {
            "exchanges": validation.exchanges,
            "inference_exchanges": validation.inference_exchanges,
            "tool_calls": validation.tool_calls,
            "invalid_tool_calls": validation.invalid_tool_calls,
            "sse_errors": validation.sse_errors,
            "http_errors": validation.http_errors,
            "raw_markup_leaks": validation.raw_markup_leaks,
            "error_tool_results_sent": validation.error_tool_results_sent,
            "problems": validation.problems,
        },
        "driver": driver_result,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M3.5 A2 stricter coding-agent gate")
    parser.add_argument("--upstream", required=True, help="llmp server URL, e.g. http://127.0.0.1:8080")
    parser.add_argument("--model", required=True, help="configured model alias")
    parser.add_argument(
        "--driver",
        choices=("claude", "messages", "chat"),
        default="messages",
        help="coding-agent client driver",
    )
    parser.add_argument(
        "--claude-bin",
        default=shutil.which("claude") or "claude",
        help="path to Claude Code CLI binary (for --driver claude)",
    )
    parser.add_argument(
        "--claude-effort",
        default=None,
        help="optional --effort level passed to Claude Code (e.g. medium, low, xhigh)",
    )
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args(argv)

    proxy = RecordingProxy(args.upstream)
    proxy.start()
    try:
        with tempfile.TemporaryDirectory(prefix="llmp-a2-repo-") as tmp:
            repo_dir = pathlib.Path(tmp) / "repo"
            test_sha = seed_repo(repo_dir)
            initial = run_unittest(repo_dir)
            if args.driver == "claude":
                driver_res = run_claude_driver(
                    proxy.base_url,
                    args.model,
                    repo_dir,
                    args.claude_bin,
                    args.timeout,
                    args.claude_effort,
                )
            elif args.driver == "messages":
                driver_res = run_builtin_messages_driver(
                    proxy.base_url, args.model, repo_dir, args.max_turns
                )
            else:
                driver_res = run_builtin_chat_driver(
                    proxy.base_url, args.model, repo_dir, args.max_turns
                )
            validation = validate_transcript(proxy.exchanges)
            report = evaluate_gate(repo_dir, initial.returncode, test_sha, validation, driver_res)
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0 if report["pass"] else 1
    finally:
        proxy.stop()


if __name__ == "__main__":
    sys.exit(main())
