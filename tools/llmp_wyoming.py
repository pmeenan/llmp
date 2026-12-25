#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Separate Wyoming TCP adapter for llmpalooza's local speech endpoints."""

import argparse
import base64
import io
import json
import signal
import socket
import socketserver
import threading
import wave

if __package__:
    from .comfyui_llmp.client import Client
else:
    from comfyui_llmp.client import Client

MAX_JSON = 65536
MAX_AUDIO = 32 * 1024 * 1024
PCM_BUDGET = 256 * 1024 * 1024
MAX_CONNECTIONS = 8


class ProtocolError(ValueError):
    pass


def receive(stream, remaining):
    line = stream.readline(MAX_JSON + 1)
    if not line:
        return None
    if len(line) > MAX_JSON or not line.endswith(b"\n"):
        raise ProtocolError("Invalid event header")
    header = json.loads(line)
    if not isinstance(header, dict):
        raise ProtocolError("Expected event object")

    def block(key, limit):
        size = header.get(key, 0)
        if type(size) is not int or not 0 <= size <= limit:
            raise ProtocolError(f"Invalid or oversized {key}")
        raw = stream.read(size)
        if len(raw) == size:
            return raw
        raw = bytearray(raw)
        while len(raw) < size:
            chunk = stream.read(size - len(raw))
            if not chunk:
                raise ProtocolError("Incomplete event")
            raw.extend(chunk)
        return raw

    data = header.get("data", {})
    extra = json.loads(block("data_length", MAX_JSON) or b"{}")
    if not isinstance(data, dict) or not isinstance(extra, dict):
        raise ProtocolError("Expected event data object")
    return header["type"], data | extra, block("payload_length", remaining)


def send(stream, kind, data, payload=b""):
    raw = json.dumps(data).encode()
    header = {"type": kind, "data_length": len(raw), "payload_length": len(payload)}
    stream.write(json.dumps(header).encode() + b"\n" + raw + payload)


def catalog(client):
    asr, voices = [], {}
    for model in client.models():
        name = model["id"]
        endpoints = model.get("capabilities", {}).get("endpoints", [])
        meta = model.get("llmp", {})
        if not isinstance(endpoints, list):
            continue
        if "/v1/audio/transcriptions" in endpoints:
            asr.append(name)
        if "/v1/audio/speech" in endpoints:
            rate = meta.get("speech_sample_rate")
            speakers = meta.get("speech_voices", [])
            if type(rate) is int and rate > 0 and isinstance(speakers, list):
                for speaker in speakers:
                    if isinstance(speaker, str) and speaker:
                        voices[f"{name}/{speaker}"] = (name, speaker, rate)
    return asr, voices


def info(asr, voices, languages):
    def artifact(name):
        return dict(name=name, installed=True, description=name, version=None,
                    attribution=dict(name="llmpalooza", url=""))

    def program(key, names):
        if not names:
            return []
        entries = [dict(artifact(name), languages=languages) for name in names]
        return [artifact("llmpalooza") | {key: entries}]

    return {"asr": program("models", asr), "tts": program("voices", voices)}


class Handler(socketserver.StreamRequestHandler):
    timeout = 30

    def handle(self):
        try:
            self.session(Client())
        except TimeoutError:
            return
        except (ValueError, RuntimeError, KeyError, TypeError, AttributeError, OSError) as exc:
            message = str(exc) if isinstance(exc, ProtocolError) else "Request failed"
            try:
                send(self.wfile, "error", {"text": message, "code": "request_failed"})
            except OSError:
                pass

    def session(self, client):
        pcm = bytearray()
        request = fmt = None
        while event := receive(self.rfile, MAX_AUDIO - len(pcm)):
            kind, data, payload = event
            if payload and kind != "audio-chunk":
                raise ProtocolError("Unexpected audio payload")
            if kind == "describe":
                send(self.wfile, "info", info(*catalog(client), self.server.languages))
            elif kind == "transcribe":
                models, _ = catalog(client)
                model = data.get("name") or next(iter(models), None)
                if model not in models:
                    raise ProtocolError("No matching transcription model")
                pcm.clear()
                fmt = None
                request = {"model": model}
                if data.get("language"):
                    request["language"] = data["language"]
            elif kind == "audio-start" and request is not None and fmt is None:
                fmt = {key: data[key] for key in ("rate", "channels", "width")}
                if (any(type(v) is not int for v in fmt.values()) or fmt["width"] != 2
                        or not 1 <= fmt["channels"] <= 2 or not 1 <= fmt["rate"] <= 384000):
                    raise ProtocolError("Expected mono or stereo PCM16")
            elif kind == "audio-chunk" and fmt:
                if any(data.get(k, v) != v for k, v in fmt.items()) or len(payload) % (2 * fmt["channels"]):
                    raise ProtocolError("Inconsistent PCM format or frame size")
                pcm.extend(payload)
                del payload, event
            elif kind == "audio-stop" and fmt and pcm:
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wav:
                    wav.setparams((fmt["channels"], 2, fmt["rate"], 0, "NONE", ""))
                    wav.writeframes(pcm)
                request["file"] = "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()
                result = client.request("/audio/transcriptions", request)
                send(self.wfile, "transcript", {"text": result["text"]})
                request = fmt = None
                pcm.clear()
                buf.close()
            elif kind == "synthesize":
                if data.get("text_format") not in (None, "text", "plain"):
                    raise ProtocolError("Unsupported text format")
                if request is not None:
                    raise ProtocolError("Transcription in progress")
                _, voices = catalog(client)
                selection = data.get("voice") or {}
                voice = selection.get("name") or next(iter(voices), None)
                if voice not in voices:
                    raise ProtocolError("No matching speech voice")
                model, speaker, rate = voices[voice]
                if selection.get("speaker") not in (None, speaker):
                    raise ProtocolError("Unknown voice speaker")
                audio = client.request("/audio/speech", {
                    "model": model, "voice": speaker, "input": data["text"],
                    "response_format": "pcm", "speed": data.get("speed", 1.0)},
                    pcm_limit=MAX_AUDIO)
                output = {"rate": rate, "width": 2, "channels": 1}
                send(self.wfile, "audio-start", output)
                for start in range(0, len(audio), 8192):
                    send(self.wfile, "audio-chunk", output, audio[start:start + 8192])
                send(self.wfile, "audio-stop", {})
                del audio
            elif kind in ("audio-start", "audio-chunk", "audio-stop"):
                raise ProtocolError("Empty or out-of-order audio")


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    languages = ()

    def __init__(self, *args, **kwargs):
        # Reserve space for the utterance and a second copy (chunk or WAV)
        # before creating a thread, so stalled clients cannot overcommit PCM.
        slots = min(MAX_CONNECTIONS, PCM_BUDGET // (2 * MAX_AUDIO))
        self.slots = threading.BoundedSemaphore(slots)
        self.active = set()
        self.lock = threading.Lock()
        super().__init__(*args, **kwargs)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        with self.lock:
            self.active.add(request)
        try:
            super().process_request(request, client_address)
        except Exception:
            self.release(request)
            raise

    def release(self, request):
        with self.lock:
            self.active.remove(request)
        self.slots.release()

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.release(request)

    def server_close(self):
        super().server_close()
        with self.lock:
            for request in self.active:
                try:
                    request.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                request.close()


def main():
    parser = argparse.ArgumentParser(prog="llmp-wyoming", description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10300)
    parser.add_argument("--language", action="append", help="supported language, repeatable")
    args = parser.parse_args()
    with Server((args.host, args.port), Handler) as server:
        server.languages = args.language or []
        server.timeout = 0.25
        stopping = False

        def stop(*_):
            nonlocal stopping
            stopping = True

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        while not stopping:
            server.handle_request()


if __name__ == "__main__":
    main()
