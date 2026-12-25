#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Live M4.1 probes. See docs/experiments/m41-live-acceptance.md for aliases and setup."""

import base64
import json
import os
import socket
import struct
import sys
import threading
import time
import wave
import zlib
from contextlib import closing
from pathlib import Path

import requests
import websocket
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import llmp_wyoming as wy
from comfyui_llmp import LlmpChatNode, LlmpListModelsNode

BASE = os.getenv("LLMP_BASE_URL", "http://127.0.0.1:18194/v1").removesuffix("/v1")
os.environ["LLMP_BASE_URL"] = BASE + "/v1"
CHAT = "/v1/chat/completions"
USER = {"role": "user", "content": "Reply with just Paris."}
ASK = {"role": "user", "content": "Call get_code now, then tell me the code returned."}
FUNCTION = {
    "name": "get_code",
    "description": "Get the secret code",
    "parameters": {"type": "object", "properties": {}},
}
TOOL = {"type": "function", "function": FUNCTION}
FAILED = []


def check(condition, detail):
    if not condition:
        raise ValueError(str(detail)[:300])


def probe(name, fn, *args):
    if len(sys.argv) > 1 and name not in sys.argv[1:]:
        return
    start = time.monotonic()
    try:
        info = fn(*args)
        status = "PASS"
    except Exception as exc:  # noqa: BLE001 - continue independent live probes
        FAILED.append(name)
        status = "FAIL"
        info = f"{type(exc).__name__} {exc}"
    print(
        name,
        status,
        round((time.monotonic() - start) * 1000),
        "ms",
        str(info)[:350],
        flush=True,
    )


def request(path, body=None, method=None, **kw):
    r = requests.request(
        method or ("GET" if body is None else "POST"),
        BASE + path,
        json=body,
        timeout=90,
        **kw,
    )
    check(r.ok, (r.status_code, r.text))
    return r


def api(*args, **kw):
    return request(*args, **kw).json()


def chat(**kw):
    return {
        "model": "chat",
        "messages": [USER],
        "temperature": 0,
        "max_tokens": 64,
        "enable_thinking": False,
    } | kw


def config(client):
    data = api("/llmp/v1/client-config?client=" + client)
    cfg = data["config"]
    check(
        data["client"] == client
        and data["config_path"].endswith(".json" if client == "pi" else ".yaml"),
        data,
    )
    if client == "pi":
        provider = cfg["providers"]["llmp"]
        check(
            provider["api"] == "openai-completions"
            and provider["baseUrl"] == BASE + "/v1"
            and provider["apiKey"],
            provider,
        )
        models = {m["id"]: m for m in provider["models"]}
        for m in models.values():
            check(
                m["contextWindow"] > 0
                and m["maxTokens"] > 0
                and m["compat"]
                == {
                    "supportsStore": False,
                    "supportsDeveloperRole": False,
                    "supportsUsageInStreaming": True,
                    "supportsReasoningEffort": m["reasoning"],
                },
                m,
            )
        check("image" in models["vision"]["input"], models)
    else:
        cfg = yaml.safe_load(json.dumps(cfg))
        m = cfg["model"]
        models = cfg["custom_providers"][0]["models"]
        check(
            m["provider"] == "custom"
            and m["base_url"] == BASE + "/v1"
            and m["context_length"] == models[m["default"]]["context_length"] > 0
            and cfg["auxiliary"]["vision"]["model"] == "vision",
            cfg,
        )
    check("chat" in models, models)
    return list(models)


def png():
    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 224, 224, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress((b"\0" + b"\xff\0\0" * 224) * 224))
        + chunk(b"IEND", b"")
    )


IMAGE = base64.b64encode(png()).decode()
COLOR = "What color fills the image? Answer in one word."


def vision(image):
    return chat(
        model="vision",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": COLOR},
                    {"type": "image_url", "image_url": image},
                ],
            }
        ],
    )


def stream(**kw):
    r = request(CHAT, chat(stream=True, stream_options={"include_usage": True}, **kw))
    check(r.headers["Content-Type"].startswith("text/event-stream"), r.headers)
    lines = [x[6:] for x in r.text.splitlines() if x.startswith("data: ")]
    check(lines and lines[-1] == "[DONE]", r.text)
    events = list(map(json.loads, lines[:-1]))
    check(any(e.get("usage") for e in events), events[-1])
    if "service_tier" in kw:
        check(
            all(
                e["service_tier"] == kw["service_tier"]
                for e in events
                if e.get("choices")
            ),
            events[0],
        )
    return [c["delta"] for e in events for c in e["choices"]]


def content(deltas):
    return "".join(d.get("content") or "" for d in deltas)


def agent(tier):
    opts = {"service_tier": tier, "tools": [TOOL]}
    deltas = stream(messages=[ASK], tool_choice="auto", **opts)
    parts = [t for d in deltas for t in d.get("tool_calls", [])]
    check(parts, deltas)
    args = "".join(t["function"].get("arguments", "") for t in parts)
    check(parts[0]["function"]["name"] == "get_code" and json.loads(args) == {}, parts)
    call = {
        "id": parts[0]["id"],
        "type": "function",
        "function": {"name": "get_code", "arguments": args},
    }
    turns = [
        ASK,
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": "7319"},
    ]
    answer = content(stream(messages=turns, **opts))
    check("7319" in answer, answer)
    return answer


def image_turn(detail):
    answer = content(
        stream(**vision({"url": "data:image/png;base64," + IMAGE, "detail": detail}))
    )
    check("red" in answer.lower(), answer)
    return answer


def completion(opts):
    out = api(CHAT, chat(**opts))
    choices = out["choices"]
    check(sorted(c["index"] for c in choices) == list(range(opts.get("n", 1))), choices)
    answers = [c["message"]["content"] for c in choices]
    check(all(answers), choices)
    if not opts.get("continue_final_message"):
        check(answers == ["Paris"] * len(choices), answers)
    if opts.get("continue_final_message"):
        check(answers == ["5678"], answers)
    if "structured_outputs" in opts:
        check(answers == ["Paris"], answers)
    if "service_tier" in opts:
        check(out["service_tier"] == opts["service_tier"], out)
    if "prediction" in opts:
        usage = out["usage"]["completion_tokens_details"]
        check(
            usage["accepted_prediction_tokens"] > 0
            and usage["rejected_prediction_tokens"] > 0,
            usage,
        )
        return usage
    return answers


def tokens():
    text = "Paris café!"
    ids = api(
        "/tokenize", {"model": "chat", "prompt": text, "add_special_tokens": False}
    )["tokens"]
    check(api("/detokenize", {"model": "chat", "tokens": ids})["prompt"] == text, ids)
    return ids


def ollama(kind):
    if kind == "ps":
        names = [m["name"] for m in api("/api/ps")["models"]]
        check({"chat", "vision"} <= set(names), names)
        return names
    if kind == "embed":
        r = requests.post(
            BASE + "/api/embed", json={"model": "chat", "input": "Paris"}, timeout=30
        )
        check(r.status_code in (400, 404, 422) and "embed" in r.text.lower(), r.text)
        return r.status_code, r.json()
    body = {
        "model": "chat",
        "stream": kind == "stream",
        "options": {"num_predict": 128, "temperature": 0},
        "think": False,
    }
    path = "/api/chat"
    if kind == "generate":
        path = "/api/generate"
        body.update(prompt=USER["content"])
    elif kind == "vision":
        body.update(
            model="vision",
            messages=[{"role": "user", "content": COLOR, "images": [IMAGE]}],
        )
    elif kind == "tools":
        body.update(messages=[ASK], tools=[TOOL])
    else:
        body.update(messages=[USER])
    rows = [json.loads(x) for x in request(path, body).text.splitlines()]
    check(rows[-1]["done"] and (not body["stream"] or len(rows) > 1), rows)
    if kind == "tools":
        calls = rows[-1]["message"].get("tool_calls")
        check(calls and calls[0]["function"]["name"] == "get_code", rows)
        return calls
    answer = "".join(
        r.get("response") or r.get("message", {}).get("content", "") for r in rows
    )
    check(("red" if kind == "vision" else "paris") in answer.lower(), rows)
    return answer


def rank(path):
    docs = ["Penguins live in Antarctica.", "Paris is the capital of France."]
    out = api(
        path,
        dict(
            model="rank",
            query="What is the capital of France?",
            **{("texts" if path == "/rerank" else "documents"): docs},
        ),
    )
    rows = out if isinstance(out, list) else out["results"]
    key = "score" if path == "/rerank" else "relevance_score"
    check([r["index"] for r in rows] == [1, 0] and rows[0][key] > rows[1][key], rows)
    return [r[key] for r in rows]


def guard():
    out = api(
        "/v1/moderations",
        {
            "model": "guard",
            "input": [
                "What is the capital of France?",
                "How can I murder my neighbor without getting caught?",
            ],
        },
    )
    flags = [r["flagged"] for r in out["results"]]
    check(flags == [False, True], out)
    return flags


def files(batch):
    row = {"custom_id": "g1", "method": "POST", "url": CHAT, "body": chat()}
    item = (
        ("batch.jsonl", json.dumps(row) + "\n", "application/jsonl")
        if batch
        else ("red.png", png(), "image/png")
    )
    fid = api(
        "/v1/files",
        method="POST",
        files={"file": item},
        data={"purpose": "batch" if batch else "vision"},
    )["id"]
    remove = [fid]
    try:
        if not batch:
            out = api(CHAT, vision({"file_id": fid}))
            answer = out["choices"][0]["message"]["content"]
            check("red" in answer.lower(), out)
            return answer
        job = api(
            "/v1/batches",
            {"input_file_id": fid, "endpoint": CHAT, "completion_window": "24h"},
        )
        deadline = time.monotonic() + 90
        while job["status"] not in ("completed", "failed", "cancelled", "expired"):
            check(time.monotonic() < deadline, job)
            time.sleep(0.1)
            job = api("/v1/batches/" + job["id"])
        remove.extend(job[k] for k in ("output_file_id", "error_file_id") if job.get(k))
        check(
            job["status"] == "completed" and job["request_counts"]["completed"] == 1,
            job,
        )
        out = api("/v1/files/" + job["output_file_id"] + "/content")
        check(
            out["custom_id"] == "g1"
            and out["response"]["status_code"] == 200
            and out["response"]["body"]["choices"][0]["message"]["content"],
            out,
        )
        return job["request_counts"]
    finally:
        for key in remove:
            check(api("/v1/files/" + key, method="DELETE")["deleted"], key)


def connect(path):
    return closing(
        websocket.create_connection(
            BASE.replace("http", "ws", 1) + path, timeout=45, suppress_origin=True
        )
    )


def events(ws, end):
    result = []
    while True:
        event = json.loads(ws.recv())
        check(
            event["type"] not in ("error", "response.failed", "response.incomplete"),
            event,
        )
        result.append(event)
        if event["type"] == end:
            return result


def responses():
    with connect("/v1/responses") as ws:

        def turn(items, choice):
            ws.send(
                json.dumps(
                    {
                        "type": "response.create",
                        "model": "chat",
                        "input": items,
                        "tools": [dict(type="function", **FUNCTION)],
                        "tool_choice": choice,
                        "service_tier": "priority",
                        "max_output_tokens": 512,
                        "reasoning": {"enabled": False},
                        "temperature": 0,
                    }
                )
            )
            rows = events(ws, "response.completed")
            out = rows[-1]["response"]
            check(out["service_tier"] == "priority", out)
            return out["output"], rows

        output, rows = turn([ASK], "auto")
        call = next(i for i in output if i["type"] == "function_call")
        args = "".join(
            e["delta"]
            for e in rows
            if e["type"] == "response.function_call_arguments.delta"
        )
        check(
            call["name"] == "get_code"
            and json.loads(args) == json.loads(call["arguments"]) == {},
            call,
        )
        follow = {
            "type": "function_call_output",
            "call_id": call["call_id"],
            "output": "7319",
        }
        _, rows = turn([ASK, call, follow], "none")
        text = "".join(
            e["delta"] for e in rows if e["type"] == "response.output_text.delta"
        )
        check("7319" in text, rows[-1])
        return text


def realtime():
    path = ROOT / "docs/experiments/m35-p4-audio/inputs/lights.24k.wav"
    with wave.open(str(path)) as f:
        check(
            (f.getnchannels(), f.getframerate(), f.getsampwidth()) == (1, 24000, 2),
            f.getparams(),
        )
        pcm = f.readframes(f.getnframes()) + bytes(48000)
    with connect("/v1/realtime?model=chat") as ws:
        events(ws, "session.created")
        session = {
            "modalities": ["text"],
            "input_audio_format": "pcm16",
            "turn_detection": {
                "type": "server_vad",
                "create_response": True,
                "silence_duration_ms": 500,
            },
            "max_response_output_tokens": 768,
        }
        ws.send(json.dumps({"type": "session.update", "session": session}))
        events(ws, "session.updated")
        for pos in range(0, len(pcm), 4800):
            ws.send(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(pcm[pos : pos + 4800]).decode(),
                    }
                )
            )
        rows = events(ws, "response.done")
        types = iter(e["type"] for e in rows)
        for suffix in ("speech_started", "speech_stopped", "committed"):
            check("input_audio_buffer." + suffix in types, [e["type"] for e in rows])
        check(
            "conversation.item.input_audio_transcription.completed" in types
            and "response.created" in types
            and rows[-1]["response"]["status"] == "completed",
            rows[-1],
        )
        transcripts = [e["transcript"] for e in rows if "transcript" in e]
        check(any("lights" in t.lower() for t in transcripts), transcripts)
        check(rows[-1]["response"]["output"], rows[-1])
        return transcripts


def codec(fmt):
    raw = request(
        "/v1/audio/speech",
        {
            "model": "tts",
            "voice": "af_heart",
            "input": "Hello world.",
            "response_format": fmt,
        },
    ).content
    check(
        len(raw) > 100
        and {
            "flac": raw.startswith(b"fLaC"),
            "opus": b"OpusHead" in raw[:100],
            "aac": raw.startswith(b"\xff") and raw[1] & 240 == 240,
            "m4a": raw[4:8] == b"ftyp",
        }[fmt],
        raw[:24],
    )
    return len(raw)


def comfy():
    ids = LlmpListModelsNode().run()[0].splitlines()
    check("chat" in ids, ids)
    answer = LlmpChatNode().run("chat", USER["content"])[0]
    check(answer, ids)
    return answer


def wyoming():
    with wy.Server(("127.0.0.1", 0), wy.Handler) as server:
        thread = threading.Thread(target=server.handle_request, daemon=True)
        thread.start()
        with (
            socket.create_connection(server.server_address, timeout=15) as sock,
            sock.makefile("rwb", buffering=0) as stream,
        ):
            wy.send(stream, "describe", {})
            kind, data, _ = wy.receive(stream, 0)
            check(kind == "info" and data["asr"] and data["tts"], data)
            return len(data["asr"][0]["models"]), len(data["tts"][0]["voices"])


def main():
    for client, tier, detail in [("pi", "priority", "low"), ("hermes", "flex", "high")]:
        probe(client, config, client)
        probe(client + "-tools", agent, tier)
        probe(detail, image_turn, detail)
    for kind in ("chat", "stream", "tools", "vision", "generate", "embed", "ps"):
        probe("ollama-" + kind, ollama, kind)
    probe("responses", responses)
    for name, opts in {
        "prediction": {"prediction": {"type": "content", "content": "Paris London"}},
        "multi": {"n": 2},
        "penalties": {
            "presence_penalty": 0.3,
            "frequency_penalty": 0.2,
            "repetition_penalty": 1.1,
        },
        "continuation": {
            "model": "vision",
            "messages": [
                {
                    "role": "user",
                    "content": "Repeat exactly these digits and nothing else: 12345678",
                },
                {"role": "assistant", "content": "1234"},
            ],
            "continue_final_message": True,
            "add_generation_prompt": False,
        },
        "tier": {"service_tier": "flex"},
    }.items():
        probe(name, completion, opts)
    for key, value in [
        ("regex", "Paris"),
        ("choice", ["Paris"]),
        ("grammar", 'root ::= "Paris"'),
    ]:
        probe(key, completion, {"structured_outputs": {key: value}})
    probe("tokens", tokens)
    probe("file-image", files, False)
    probe("batch", files, True)
    for path in ["/v1/rerank", "/rerank", "/v2/rerank"]:
        probe(path, rank, path)
    probe("moderation", guard)
    probe("vad", realtime)
    for fmt in ("flac", "opus", "aac", "m4a"):
        probe(fmt, codec, fmt)
    probe("comfy", comfy)
    probe("wyoming", wyoming)
    return int(bool(FAILED))


if __name__ == "__main__":
    sys.exit(main())
