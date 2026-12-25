# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

import base64
import io
import json
import os
import socket
import sys
import threading
import unittest
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import comfyui_llmp as nodes
import llmp_wyoming as wy


class MockHttp(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.reply({"data": self.server.models} if self.path == "/v1/models" else {}, None)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        result = {
            "/v1/chat/completions": {"choices": [{"message": {"content": "hello"}}]},
            "/v1/images/generations": {"data": [{"b64_json": "cG5n"}]},
            "/v1/images/edits": {"data": [{"b64_json": "ZWRpdA=="}]},
            "/v1/audio/transcriptions": {"text": "speech"},
            "/v1/audio/speech": b"\x01\x02" * 5000,
        }
        self.reply(result.get(self.path, {}), body)

    def reply(self, result, body):
        self.server.calls.append((self.path, body))
        if self.headers.get("Authorization") != "Bearer local":
            self.send_response(401)
            result = {"error": {"message": "key required"}}
        else:
            self.send_response(200)
        self.server.headers = self.headers
        if isinstance(result, bytes):
            self.send_header("Content-Type", self.server.media)
            self.send_header("Content-Length", str(len(result) + self.server.extra))
        self.end_headers()
        self.wfile.write(result if isinstance(result, bytes) else json.dumps(result).encode())


class Bridges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.http = HTTPServer(("127.0.0.1", 0), MockHttp)
        cls.server = wy.Server(("127.0.0.1", 0), wy.Handler)
        for server in (cls.http, cls.server):
            thread = threading.Thread(target=server.serve_forever, args=(0.02,))
            thread.start()
            cls.addClassCleanup(server.server_close)
            cls.addClassCleanup(thread.join)
            cls.addClassCleanup(server.shutdown)
        cls.enterClassContext(patch.dict(os.environ, LLMP_API_KEY="local",
            LLMP_BASE_URL=f"http://127.0.0.1:{cls.http.server_port}/v1"))

    def setUp(self):
        self.http.calls = []
        self.http.media = "audio/pcm"
        self.http.extra = 0
        self.http.models = [
            {"id": "stt", "capabilities": {"endpoints": ["/v1/audio/transcriptions"]}},
            {"id": "tts", "capabilities": {"endpoints": ["/v1/audio/speech"]},
             "llmp": {"speech_sample_rate": 22050, "speech_voices": ["one"]}},
        ]
        sock = self.enterContext(socket.create_connection(self.server.server_address, timeout=3))
        self.stream = self.enterContext(sock.makefile("rwb", buffering=0))

    def read(self, kind):
        event, data, payload = wy.receive(self.stream, wy.MAX_AUDIO)
        self.assertEqual(event, kind)
        return data, payload

    def test_proxy_ignored(self):
        proxy = self.enterContext(HTTPServer(("127.0.0.1", 0), MockHttp))
        proxy.calls = []
        thread = threading.Thread(target=proxy.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(proxy.shutdown)
        url = f"http://127.0.0.1:{proxy.server_port}"
        with patch.dict(os.environ, http_proxy=url, no_proxy="", NO_PROXY=""):
            self.assertEqual(wy.Client().models(), self.http.models)
        self.assertEqual(proxy.calls, [])
        self.assertNotIn("Content-Type", self.http.headers)

    def test_invalid_key(self):
        for key in ("local\n", "local\r\n injected", "a\tb"):
            with patch.dict(os.environ, LLMP_API_KEY=key):
                with self.assertRaisesRegex(ValueError, "^Invalid LLMP_API_KEY$"):
                    wy.Client()

    def test_url_and_timeout(self):
        for suffix in ("?secret", "#fragment"):
            with patch.dict(os.environ, LLMP_BASE_URL="http://localhost/v1" + suffix):
                with self.assertRaises(ValueError):
                    wy.Client()
        with patch.dict(os.environ, LLMP_TIMEOUT="123.5"):
            self.assertEqual(wy.Client().timeout, 123.5)
            self.assertEqual(wy.Client(timeout=1).timeout, 1)

    def test_pcm_truncated(self):
        self.http.extra = 2
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            wy.Client().request("/audio/speech", {}, pcm_limit=20000)

    def test_pcm_wrong_type(self):
        self.http.media = "audio/wav"
        with self.assertRaisesRegex(RuntimeError, "audio/pcm"):
            wy.Client().request("/audio/speech", {}, pcm_limit=20000)

    def test_json_limit(self):
        with patch.object(nodes.client, "MAX_JSON", 10):
            with self.assertRaisesRegex(RuntimeError, "oversized"):
                wy.Client().models()

    def test_short_reads(self):
        class Short(io.BytesIO):
            def read(self, size):
                return super().read(min(size, 2))

        stream = Short()
        wy.send(stream, "audio-chunk", {"width": 2}, b"abcdef")
        self.assertEqual(wy.receive(Short(stream.getvalue()), 6),
                         ("audio-chunk", {"width": 2}, b"abcdef"))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            wy.receive(Short(stream.getvalue()[:-1]), 6)

    def test_connection_limits_and_shutdown(self):
        for cap, budget in ((1, 8), (8, 2)):
            with patch.object(wy, "MAX_CONNECTIONS", cap), \
                    patch.object(wy, "PCM_BUDGET", budget * wy.MAX_AUDIO), \
                    wy.Server(("127.0.0.1", 0), wy.Handler) as server:
                with socket.create_connection(server.server_address, timeout=2) as first:
                    server.handle_request()
                    with socket.create_connection(server.server_address, timeout=2) as second:
                        server.handle_request()
                        self.assertEqual(second.recv(1), b"")
                    server.server_close()
                    self.assertEqual(first.recv(1), b"")

    def test_idle_timeout(self):
        class Quick(wy.Handler):
            timeout = 0.05

        with wy.Server(("127.0.0.1", 0), Quick) as server:
            with socket.create_connection(server.server_address, timeout=2) as sock:
                server.handle_request()
                self.assertEqual(sock.recv(1), b"")

    def test_ssml(self):
        wy.send(self.stream, "synthesize", {"text": "hi", "text_format": "ssml"})
        self.assertIn("Unsupported", self.read("error")[0]["text"])

    def test_speaker(self):
        wy.send(self.stream, "synthesize", {"text": "hi", "voice": {"speaker": "missing"}})
        self.assertIn("speaker", self.read("error")[0]["text"])

    def test_list(self):
        self.assertEqual(nodes.LlmpListModelsNode().run(), ("stt\ntts",))
        self.assertEqual(self.http.calls, [("/v1/models", None)])

    def test_chat(self):
        self.assertEqual(nodes.LlmpChatNode().run("a", "hi"), ("hello",))
        self.assertEqual(self.http.calls[0][1], {"model": "a",
            "messages": [{"role": "user", "content": "hi"}]})

    def test_null_chat(self):
        result = {"choices": [{"message": {"content": None}}]}
        with patch.object(wy.Client, "request", return_value=result):
            self.assertEqual(nodes.LlmpChatNode().run("a", "hi"), ("",))

    def test_transport_error_sanitized(self):
        client = wy.Client()
        with patch.object(client.http, "open", side_effect=OSError("Bearer local")):
            with self.assertRaisesRegex(RuntimeError, "^HTTP request failed$"):
                client.models()

    def test_images(self):
        with patch.object(nodes, "decode_image", side_effect=lambda raw: raw), \
                patch.object(nodes, "encode_image", return_value="encoded"):
            self.assertEqual(nodes.LlmpImageGenerateNode().run("b", "draw"), (b"png",))
            self.assertEqual(nodes.LlmpImageEditNode().run("c", "edit", object()), (b"edit",))
        self.assertEqual(self.http.calls[1][1]["image"], "encoded")
        self.assertEqual(self.http.calls[0][1]["response_format"], "b64_json")

    def test_error(self):
        with patch.dict(os.environ, LLMP_API_KEY=""):
            with self.assertRaisesRegex(RuntimeError, "^HTTP 401$"):
                nodes.LlmpListModelsNode().run()

    def test_describe(self):
        wy.send(self.stream, "describe", {})
        data, _ = self.read("info")
        self.assertEqual(data["asr"][0]["models"][0]["name"], "stt")
        self.assertEqual(data["tts"][0]["voices"][0]["name"], "tts/one")
        self.http.models = [{"id": "tts", "capabilities": {"audio": True}}]
        wy.send(self.stream, "describe", {})
        self.assertEqual(self.read("info")[0], {"asr": [], "tts": []})

    def test_missing_speech_metadata(self):
        self.http.models[1]["llmp"] = {}
        wy.send(self.stream, "describe", {})
        data, _ = self.read("info")
        self.assertEqual(data["tts"], [])
        self.assertTrue(data["asr"])

    def test_unknown_voice(self):
        wy.send(self.stream, "synthesize", {"text": "hi", "voice": {"name": "missing"}})
        self.assertIn("No matching", self.read("error")[0]["text"])
        self.assertEqual(self.http.calls, [("/v1/models", None)])

    def test_transcribe(self):
        self.stream.write(b'{"type":"transcribe","data":{"language":"en"}}\n')
        fmt = dict(rate=16000, channels=1, width=2)
        wy.send(self.stream, "audio-start", fmt)
        for chunk in (b"ab", b"cd"):
            wy.send(self.stream, "audio-chunk", fmt, chunk)
        wy.send(self.stream, "audio-stop", {})
        self.assertEqual(self.read("transcript")[0]["text"], "speech")
        body = self.http.calls[-1][1]
        self.assertEqual((body["model"], body["language"]), ("stt", "en"))
        with wave.open(io.BytesIO(base64.b64decode(body["file"].split(",")[1]))) as wav:
            self.assertEqual(wav.getparams()[:3], (1, 2, 16000))
            self.assertEqual(wav.readframes(2), b"abcd")

    def test_synthesize(self):
        wy.send(self.stream, "synthesize", {"text": "hi", "speed": 1.5, "voice": {"name": "tts/one"}})
        fmt, _ = self.read("audio-start")
        self.assertEqual(fmt, dict(rate=22050, channels=1, width=2))
        self.assertEqual(self.read("audio-chunk")[1] + self.read("audio-chunk")[1], b"\x01\x02"*5000)
        self.read("audio-stop")
        self.assertEqual(self.http.calls[-1][1], {"model": "tts", "voice": "one", "input": "hi",
                                               "response_format": "pcm", "speed": 1.5})

    def test_cumulative_limit_before_read(self):
        wy.send(self.stream, "transcribe", {})
        wy.send(self.stream, "audio-start", dict(rate=16000, channels=1, width=2))
        wy.send(self.stream, "audio-chunk", {}, b"12")
        self.stream.write(json.dumps(dict(type="audio-chunk", payload_length=wy.MAX_AUDIO)).encode()+b"\n")
        self.assertIn("oversized", self.read("error")[0]["text"])
        self.assertEqual(self.http.calls, [("/v1/models", None)])


if __name__ == "__main__":
    unittest.main()
