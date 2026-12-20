#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference arms of the M6 acceptance (docs/retention-policy.md "Arms",
"Timing protocol"), run on a Spark. llama.cpp runs the FP16 GGUF through its
native router (one child process per load, slot files for restore);
ExLlamaV3 runs EXL3 in one persistent process (tools/reference/m6_exl3_worker.py,
upstream's disk page cache for restore). One model is loaded at a time.

    m6_reference.py trace  --work DIR --fp16 GGUF --exl3 DIR --render BIN
                           --fp16-artifact DIR --exl3-artifact DIR --out TRACE.json
        fits and freezes the trace: sizes against the llama.cpp tokenizer, then
        every request rendered by llmpalooza (llmp_chat_render on both artifacts),
        llama.cpp (/apply-template, /tokenize) and transformers (EXL3 checkpoint);
        ours must equal the references' arrays exactly
    m6_reference.py smoke  --work DIR --fp16 GGUF --exl3 DIR --trace TRACE.json --out FILE
        validates each engine's state paths (restore = live continuation,
        recompute = a fresh-context run, every response at its cap), then runs
        one trial of every reference arm per orientation (functional, cold); the
        report records the trace's identity
    every response must reach its cap: one that stops early stops the command
    (the trace needs a new identity), it is never a rejection
    m6_reference.py run    --work DIR [--fp16 GGUF --exl3 DIR --controls SMOKE.json]
                           [--runtime BIN --budgets JSON | --b-all B --b-half B]
                           [--installed DIR --fp16-artifact ID --exl3-artifact ID]
                           [--arms A,...] [--orientations O,...] [--repetitions N]
                           --trace TRACE.json --trace-dir DIR --schedule FILE --out RESULTS.jsonl
        executes a recorded schedule (m6_abba.py schedule) into a new results file;
        refuses pending arms, and controls that are invalid or from another trace
        (controls are required when any scheduled arm is a reference arm; runtime
        and budgets are required when any scheduled arm is an llmp arm)

Images and pins come from tools/reference/images/images.json (`llamacpp`,
`exl3`, `hf`); each image's ID is checked before use. Everything this writes
goes under --work (outside Git): states, logs, raw records.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import http.client
import json
import mmap
import os
import pathlib
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import m6_abba  # noqa: E402
import m6_trace  # noqa: E402

IMAGES = HERE / "reference" / "images" / "images.json"
WORKER = HERE / "reference" / "m6_exl3_worker.py"
HF_RENDER = HERE / "reference" / "m6_hf_render.py"
LIBC = ctypes.CDLL(None, use_errno=True)
LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
LIBC.mincore.restype = ctypes.c_int
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
DOCKER = shlex.split(os.environ.get("DOCKER", "docker"))

# Engine configurations by view. llama.cpp's matched view is the M0 reference
# cycle's (no RAM prompt cache, f16 K/V, Flash Attention, one slot, 512-token
# batches); its normal view keeps upstream defaults. ExLlamaV3's defaults are
# already the matched settings for this pair, so its two views coincide.
LLAMA_VIEWS = {
    "matched": ["cache-ram = 0", "cache-type-k = f16", "cache-type-v = f16", "flash-attn = on",
                "batch-size = 512", "ubatch-size = 512", "threads = 8", "threads-batch = 8"],
    "normal": [],
}
EXL3_CHUNK = 2048  # Generator's default max_chunk_size
EXL3_CPU_CACHE_BYTES = 1 << 30  # the CPU tier the disk tier writes through (upstream requires one)
DEFAULT_INSTALLED = pathlib.Path.home() / ".local" / "share" / "llmp" / "selfart-v1-artifacts"
DEFAULT_ARTIFACTS = {
    "fp16": "2a061cb5a6460ddf6f65fc36fd2c6abae026944cb84d14de652773dfbb4077ff",
    "exl3": "cc8cd68227f00ab6a633b23f24a27a969b5ef8b1f0909f65f52a70fdf157f04f",
}
LLMP_DEFAULT_RETAINED_STATE_GIB = 16
LLMP_DEFAULT_SPILL_BUDGET_GIB = 128
LLMP_MAX_SLOTS = 4


class Failure(RuntimeError):
    """A harness or engine failure: the trial's repetition is rejected and rerun."""


class Rejection(Failure):
    """A timing-blind condition outside llmpalooza not met (a cache condition)."""


class EarlyStop(RuntimeError):
    """A response ended before its cap: the trace needs a new identity. Never a
    rejection, so it stops the run instead of being retried."""


def capped(stream, cap: int, what: str):
    if len(stream.ids) != cap:
        raise EarlyStop(f"{what} stopped at {len(stream.ids)} of {cap} tokens: {stream.stop}")
    return stream


def check(ok: bool, message: str) -> None:
    if not ok:
        raise Failure(message)


def image(name: str) -> str:
    """The registered image's tag, after checking the local image ID against images.json."""
    entry = json.loads(IMAGES.read_text())[name]
    got = subprocess.run(DOCKER + ["image", "inspect", "--format", "{{.Id}}", entry["tag"]],
                         check=True, capture_output=True, text=True).stdout.strip()
    check(got == entry["image_id"], f"{entry['tag']} is {got}, registered {entry['image_id']}")
    return entry["tag"]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ------------------------------------------------------------ host conditions


def residency(path: pathlib.Path) -> float:
    """The fraction of a non-empty file's pages resident in the page cache (mincore)."""
    size = path.stat().st_size
    check(size > 0, f"{path} is empty")
    pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    # A private mapping exports a writable buffer for its address; nothing is touched.
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
        view = (ctypes.c_char * size).from_buffer(mapping)
        flags = (ctypes.c_ubyte * pages)()
        rc = LIBC.mincore(ctypes.addressof(view), size, flags)
        del view
        check(rc == 0, f"mincore failed: errno {ctypes.get_errno()}")
    return sum(f & 1 for f in flags) / pages


def write_back(paths: list[pathlib.Path]) -> None:
    """Write-back of saved state that is restored cold: dirty pages cannot be
    evicted, so cold conditioning needs them clean (inside the timer)."""
    for p in paths:
        with p.open("rb") as stream:
            os.fsync(stream.fileno())


def condition(paths: list[pathlib.Path], kind: str) -> dict:
    """Cold: no page resident (mincore); warm: at least 99.9%. Outside the timer.
    An empty file has no pages and meets either condition."""
    out = {}
    for p in paths:
        if p.stat().st_size == 0:
            out[str(p)] = None
            continue
        with p.open("rb") as stream:
            if kind == "warm":
                while stream.read(8 << 20):
                    pass
            else:
                os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        fraction = residency(p)
        if not (fraction >= 0.999 if kind == "warm" else fraction == 0.0):
            raise Rejection(f"cannot establish {kind} cache for {p}: {fraction:.6f} resident")
        out[str(p)] = fraction
    return out


def counters(device: str) -> dict:
    fields = [int(n) for n in (pathlib.Path("/sys/class/block") / device / "stat").read_text().split()]
    vm = dict(line.split() for line in pathlib.Path("/proc/vmstat").read_text().splitlines())
    return {"read_bytes": fields[2] * 512, "write_bytes": fields[6] * 512,
            "pswpin": int(vm["pswpin"]), "pswpout": int(vm["pswpout"]), "oom_kill": int(vm["oom_kill"])}


class MemorySampler:
    """Sampled node memory (MemTotal - MemAvailable) every 50 ms while running."""

    def __init__(self) -> None:
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            info = {k.rstrip(":"): int(v) * 1024 for k, v, *_ in
                    (line.split() for line in pathlib.Path("/proc/meminfo").read_text().splitlines())}
            self.peak = max(self.peak, info["MemTotal"] - info["MemAvailable"])
            self._stop.wait(0.05)

    def __enter__(self) -> "MemorySampler":
        self._thread.start()
        return self

    def __exit__(self, *_) -> None:
        self._stop.set()
        self._thread.join()


# ------------------------------------------------------------------ engines


class Stream:
    """A generation's client-side timeline: arrival time of every token batch."""

    def __init__(self) -> None:
        self.ids: list[int] = []
        self.arrivals: list[int] = []  # monotonic ns of each nonempty token event
        self.reused = None
        self.stop = None

    def add(self, ids: list[int]) -> None:
        if ids:
            self.ids.extend(ids)
            self.arrivals.append(time.monotonic_ns())

    def first_ns(self) -> int:
        check(bool(self.arrivals), "no token arrived")
        return self.arrivals[0]


class LlamaRouter:
    """llama.cpp's native router serving the FP16 GGUF as model `m` (no model at start)."""

    name = "llama.cpp"

    def __init__(self, gguf: pathlib.Path, work: pathlib.Path, view: str, context: int,
                 kernel_cache: pathlib.Path) -> None:
        self.gguf, self.work, self.view, self.kernel_cache = gguf, work, view, kernel_cache
        kernel_cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.container = "llmp-m6-llama-" + uuid.uuid4().hex[:12]
        self.key = uuid.uuid4().hex
        self.port = free_port()
        self.states = work / "llama-states"
        self.states.mkdir(mode=0o700)
        ini = ["version = 1", "[*]", "n-gpu-layers = 999", "parallel = 1", "slot-save-path = /states",
               "slots = true", "load-on-startup = false", "stop-timeout = 60", *LLAMA_VIEWS[view],
               "[m]", f"model = /models/{gguf.name}", f"ctx-size = {context}"]
        (work / "models.ini").write_text("\n".join(ini) + "\n")
        self.created = False

    def model_files(self) -> list[pathlib.Path]:
        return [self.gguf]

    def state_files(self) -> list[pathlib.Path]:
        return sorted(p for p in self.states.iterdir() if p.is_file())

    def _request(self, endpoint: str, payload: dict | None = None, timeout: float = 600) -> dict:
        body = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{endpoint}", data=body,
                                     headers={"Content-Type": "application/json",
                                              "Authorization": "Bearer " + self.key})
        with OPENER.open(req, timeout=timeout) as response:
            return json.load(response)

    def start(self) -> None:
        argv = ["create", "--name", self.container, "--pull", "never", "--device", "nvidia.com/gpu=all",
                "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--user", f"{os.getuid()}:{os.getgid()}", "--tmpfs", "/tmp:rw,nosuid,nodev,size=256m",
                "--publish", f"127.0.0.1:{self.port}:8080",
                "--mount", f"type=bind,src={self.gguf.parent},dst=/models,readonly",
                "--mount", f"type=bind,src={self.work / 'models.ini'},dst=/models.ini,readonly",
                "--mount", f"type=bind,src={self.states},dst=/states",
                # This build JIT-compiles some kernels' PTX on GB10: its CUDA JIT cache is a
                # kernel cache populated before timing (not state), shared across trials.
                "--mount", f"type=bind,src={self.kernel_cache},dst=/kernel-cache",
                "--env", "CUDA_CACHE_PATH=/kernel-cache", "--env", "CUDA_CACHE_MAXSIZE=4294967296",
                "--entrypoint", "/app/llama-server", image("llamacpp"),
                "--models-preset", "/models.ini", "--models-max", "1", "--host", "0.0.0.0",
                "--port", "8080", "--no-webui", "--api-key", self.key]
        subprocess.run(DOCKER + argv, check=True, stdout=subprocess.DEVNULL)
        self.created = True
        subprocess.run(DOCKER + ["start", self.container], check=True, stdout=subprocess.DEVNULL)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            try:
                if {m["id"] for m in self._request("/models", timeout=2)["data"]} == {"m"}:
                    return
            except (urllib.error.URLError, ConnectionError, TimeoutError, KeyError):
                pass
            time.sleep(0.1)
        raise Failure("llama.cpp router did not start")

    def stop(self) -> None:
        if not self.created:
            return
        try:
            subprocess.run(DOCKER + ["stop", "--time", "60", self.container], stdout=subprocess.DEVNULL)
            with (self.work / "llama-server.log").open("w") as log:
                subprocess.run(DOCKER + ["logs", self.container], stdout=log, stderr=subprocess.STDOUT)
        finally:
            subprocess.run(DOCKER + ["rm", "--force", self.container], stdout=subprocess.DEVNULL)
            self.created = False

    def _status(self) -> dict:
        return {m["id"]: m["status"] for m in self._request("/models")["data"]}["m"]

    def _wait(self, value: str) -> None:
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            state = self._status()
            check(not state.get("failed"), f"llama.cpp model failed: {state}")
            if state["value"] == value:
                return
            time.sleep(0.01)
        raise Failure(f"llama.cpp model did not become {value}")

    def load(self) -> None:
        self._request("/models/load", {"model": "m"})
        self._wait("loaded")

    def unload(self) -> None:
        self._request("/models/unload", {"model": "m"})
        self._wait("unloaded")

    def save(self) -> dict:
        result = self._request("/slots/0?action=save", {"model": "m", "filename": "m.bin"})
        file = self.states / "m.bin"
        check(result["n_saved"] > 0 and result["n_written"] == file.stat().st_size, "slot save size mismatch")
        self._saved = result
        return {"tokens": result["n_saved"], "bytes": result["n_written"]}

    def restore(self) -> dict:
        result = self._request("/slots/0?action=restore", {"model": "m", "filename": "m.bin"})
        check(result["n_restored"] == self._saved["n_saved"], "slot restore token mismatch")
        check(result["n_read"] == self._saved["n_written"], "slot restore byte mismatch")
        return {"tokens": result["n_restored"], "bytes": result["n_read"]}

    def generate(self, ids: list[int], cap: int, seed: int) -> Stream:
        payload = {"model": "m", "prompt": ids, "n_predict": cap, "temperature": 0, "seed": seed,
                   "cache_prompt": True, "id_slot": 0, "return_tokens": True, "stream": True}
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/completion",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": "Bearer " + self.key})
        out = Stream()
        final = None
        with OPENER.open(req, timeout=600) as response:
            for raw in response:
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                check("error" not in event, f"llama.cpp stream error: {event}")
                out.add(event.get("tokens") or [])
                if event.get("stop"):
                    final = event
        check(final is not None, "incomplete llama.cpp stream")
        timings = final.get("timings", {})
        out.reused = timings.get("cache_n")
        out.stop = final.get("stop_type")
        return out

    def render(self, conversations: list[dict]) -> dict[str, list[int]]:
        out = {}
        for item in conversations:
            rendered = self._request("/apply-template", {
                "model": "m", "messages": item["messages"],
                "add_generation_prompt": item["add_generation_prompt"]})["prompt"]
            out[item["name"]] = self._request("/tokenize", {
                "model": "m", "content": rendered, "add_special": False, "parse_special": True})["tokens"]
        return out


class Exl3Process:
    """The persistent ExLlamaV3 process serving one EXL3 directory."""

    name = "ExLlamaV3"

    def __init__(self, model: pathlib.Path, work: pathlib.Path, view: str, context: int,
                 restore: bool, kernel_cache: pathlib.Path) -> None:
        self.model, self.work, self.view, self.context = model, work, view, context
        self.kernel_cache = kernel_cache
        kernel_cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.disk = work / "exl3-disk-cache"
        self.disk.mkdir(mode=0o700)
        self.restore_path = restore
        self.container = "llmp-m6-exl3-" + uuid.uuid4().hex[:12]
        self.proc: subprocess.Popen | None = None
        self.log = None

    def model_files(self) -> list[pathlib.Path]:
        return sorted(self.model.glob("*.safetensors"))

    def state_files(self) -> list[pathlib.Path]:
        return sorted(p for p in self.disk.rglob("*") if p.is_file())

    def start(self) -> None:
        argv = ["run", "-i", "--rm", "--name", self.container, "--pull", "never", "--network", "none",
                "--device", "nvidia.com/gpu=all", "--read-only", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges", "--user", f"{os.getuid()}:{os.getgid()}",
                "--tmpfs", "/tmp:rw,nosuid,nodev,size=1g", "--env", "HOME=/tmp",
                "--mount", f"type=bind,src={self.model},dst=/model,readonly",
                "--mount", f"type=bind,src={WORKER},dst=/llmp/m6_exl3_worker.py,readonly",
                "--mount", f"type=bind,src={self.disk},dst=/disk-cache",
                # Triton's compiled kernels: a kernel cache populated before timing, not state.
                "--mount", f"type=bind,src={self.kernel_cache},dst=/kernel-cache",
                "--env", "TRITON_CACHE_DIR=/kernel-cache/triton",
                "--entrypoint", "python", image("exl3"), "-B", "/llmp/m6_exl3_worker.py"]
        self.log = (self.work / "exl3-worker.log").open("w")
        self.proc = subprocess.Popen(DOCKER + argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.log, text=True, bufsize=1)
        ready = self._read()
        check(ready.get("ev") == "ready", f"ExLlamaV3 worker did not start: {ready}")
        self.versions = ready

    def _send(self, request: dict) -> None:
        self.proc.stdin.write(json.dumps(request) + "\n")
        self.proc.stdin.flush()

    def _read(self) -> dict:
        line = self.proc.stdout.readline()
        check(bool(line), "ExLlamaV3 worker exited (see exl3-worker.log)")
        reply = json.loads(line)
        check(reply.get("ev") != "error", f"ExLlamaV3 worker: {reply}")
        return reply

    def stop(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                self._send({"op": "exit"})
                self.proc.wait(timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            subprocess.run(DOCKER + ["rm", "--force", self.container], stdout=subprocess.DEVNULL)
        finally:
            self.proc = None
            self.log.close()

    def load(self) -> None:
        self._send({"op": "load", "model": "/model", "cache_tokens": self.context, "chunk": EXL3_CHUNK,
                    "disk_cache_dir": "/disk-cache" if self.restore_path else None,
                    "cpu_cache_bytes": EXL3_CPU_CACHE_BYTES})
        check(self._read()["ev"] == "loaded", "ExLlamaV3 load failed")

    def unload(self) -> None:
        self._send({"op": "unload"})
        check(self._read()["ev"] == "unloaded", "ExLlamaV3 unload failed")

    def save(self) -> dict:
        self._send({"op": "save"})
        reply = self._read()
        files = self.state_files()
        return {"pages": reply["pages"], "bytes": sum(p.stat().st_size for p in files)}

    def restore(self) -> dict:
        return {}  # pages come back from the disk tier as the next prompt reaches them

    def generate(self, ids: list[int], cap: int, seed: int) -> Stream:
        self._send({"op": "generate", "ids": ids, "max_new_tokens": cap, "seed": seed})
        out = Stream()
        while True:
            reply = self._read()
            if reply["ev"] == "tokens":
                out.add(reply["ids"])
            elif reply["ev"] == "done":
                out.reused, out.stop = reply["cached_tokens"], reply["eos_reason"]
                return out


class LlmpStream:
    """One streamed /v1/chat/completions response from llmp-runtime."""

    def __init__(self) -> None:
        self.text_parts: list[str] = []
        self.arrivals: list[int] = []  # monotonic ns of each nonempty token event
        self.send_ns: int = 0
        self.terminal_ns: int = 0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.reused: int = 0
        self.stop: str | None = None

    @property
    def text(self) -> str:
        return "".join(self.text_parts)

    def first_ns(self) -> int:
        check(bool(self.arrivals), "no token arrived from llmp-runtime")
        return self.arrivals[0]


def _llmp_http(port: int, method: str, path: str, body: dict | None = None,
               timeout: float = 120) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        headers = {}
        payload = None
        if body is not None:
            payload = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        conn.request(method, path, payload, headers)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


class LlmpProcess:
    """One fresh llmp-runtime process configured for one M6 acceptance arm."""

    name = "llmp-runtime"

    def __init__(self, binary: pathlib.Path, installed: pathlib.Path,
                 artifacts: dict[str, str], work: pathlib.Path, *,
                 context: int, budget_bytes: int, retained_state_gib: int,
                 spill_budget_gib: int, whole_model_control: bool,
                 startup_host_bytes: str = "auto",
                 max_slots: int = LLMP_MAX_SLOTS) -> None:
        self.binary = binary
        self.installed = installed
        self.artifacts = dict(artifacts)
        self.work = work
        self.context = context
        self.budget_bytes = int(budget_bytes)
        self.retained_state_gib = int(retained_state_gib)
        self.spill_budget_gib = int(spill_budget_gib)
        self.whole_model_control = bool(whole_model_control)
        self.startup_host_bytes = str(startup_host_bytes)
        self.max_slots = int(max_slots)
        self.data_dir = work / "llmp-data"
        self.data_dir.mkdir(mode=0o700, parents=True)
        self.cport = free_port()
        self.mport = free_port()
        while self.mport == self.cport:
            self.mport = free_port()
        self.config_path = work / "node.toml"
        lines = [
            "schema_version = 2",
            "[storage]",
            f"data_dir = {json.dumps(str(self.data_dir))}",
            f"installed = {json.dumps(str(self.installed))}",
            "[client]",
            'bind = ["loopback"]',
            f"port = {self.cport}",
            "[management]",
            'bind = ["loopback"]',
            f"port = {self.mport}",
            "[memory]",
            "keep_across_restart = false",
            f"spill_budget_gib = {self.spill_budget_gib}",
            f"retained_state_gib = {self.retained_state_gib}",
        ]
        for alias in ("a", "b"):
            lines += [
                f"[models.{alias}]",
                f"artifact = {json.dumps(self.artifacts[alias])}",
                f"context = {self.context}",
                f"max_slots = {self.max_slots}",
            ]
        self.config_path.write_text("\n".join(lines) + "\n")
        self.proc: subprocess.Popen | None = None
        self.log = None

    def model_files(self, alias: str) -> list[pathlib.Path]:
        data_dir = self.installed / self.artifacts[alias] / "data"
        files = sorted(p for p in data_dir.iterdir() if p.is_file())
        check(bool(files), f"no shard files under {data_dir}")
        return files

    def start(self) -> None:
        env = os.environ.copy()
        env["LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES"] = self.startup_host_bytes
        env["LLMP_DIAGNOSTIC_NODE_CAP_BYTES"] = str(self.budget_bytes)
        env["LLMP_DIAGNOSTIC_WHOLE_MODEL_CONTROL"] = "1" if self.whole_model_control else "0"
        self.log_path = self.work / "llmp-runtime.log"
        self.log = self.log_path.open("w")
        self.proc = subprocess.Popen(
            [str(self.binary), "--config", str(self.config_path),
             "--anchor", str(self.work / "enrollment")],
            stdout=self.log, stderr=subprocess.STDOUT, env=env,
        )
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self.log.flush()
                tail = self.log_path.read_text(errors="replace")[-1200:]
                raise Failure(f"llmp-runtime exited early ({self.proc.returncode}): {tail}")
            try:
                code, _ = _llmp_http(self.cport, "GET", "/readyz", timeout=2)
                if code == 200:
                    return
            except OSError:
                pass
            time.sleep(0.1)
        raise Failure("llmp-runtime did not become ready within 180 s")

    def stop(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                self.proc.send_signal(signal.SIGTERM)
                try:
                    self.proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=10)
        finally:
            self.proc = None
            if self.log is not None:
                self.log.close()
                self.log = None

    def status(self) -> dict:
        code, raw = _llmp_http(self.mport, "GET", "/llmp/v1/node/status", timeout=30)
        check(code == 200, f"node status HTTP {code}: {raw[:300]!r}")
        return json.loads(raw)

    def evictions(self) -> dict:
        code, raw = _llmp_http(self.mport, "GET", "/llmp/v1/node/evictions", timeout=30)
        check(code == 200, f"node evictions HTTP {code}: {raw[:300]!r}")
        return json.loads(raw)

    def trace_start(self) -> None:
        code, raw = _llmp_http(self.mport, "POST", "/llmp/v1/trace/start", {}, timeout=30)
        check(code == 200, f"trace start HTTP {code}: {raw[:300]!r}")

    def trace_stop(self) -> dict:
        code, raw = _llmp_http(self.mport, "POST", "/llmp/v1/trace/stop", {}, timeout=60)
        check(code == 200, f"trace stop HTTP {code}: {raw[:300]!r}")
        meta = json.loads(raw)
        name = meta.get("file") or meta.get("name") or pathlib.Path(meta.get("path", "")).name
        check(bool(name), f"trace stop returned no file name: {raw[:300]!r}")
        code, data = _llmp_http(self.mport, "GET", f"/llmp/v1/trace/files/{name}", timeout=120)
        check(code == 200, f"trace fetch HTTP {code}")
        _llmp_http(self.mport, "DELETE", f"/llmp/v1/trace/files/{name}", {}, timeout=30)
        return json.loads(data)

    def chat(self, model_alias: str, messages: list[dict], cap: int, seed: int,
             timeout: float = 600) -> LlmpStream:
        payload = json.dumps({
            "model": model_alias,
            "messages": messages,
            "max_tokens": cap,
            "temperature": 0,
            "seed": seed,
            "stream": True,
            "stream_options": {"include_usage": True},
        }).encode()
        conn = http.client.HTTPConnection("127.0.0.1", self.cport, timeout=timeout)
        out = LlmpStream()
        try:
            out.send_ns = time.monotonic_ns()
            conn.request("POST", "/v1/chat/completions", payload,
                         {"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                body = resp.read()
                raise Failure(f"chat {model_alias} HTTP {resp.status}: {body[:400]!r}")
            while True:
                raw = resp.readline()
                if not raw:
                    break
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    out.terminal_ns = time.monotonic_ns()
                    break
                event = json.loads(data)
                check("error" not in event, f"llmp stream error: {event}")
                choices = event.get("choices") or []
                if choices:
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                    if piece:
                        out.text_parts.append(piece)
                        out.arrivals.append(time.monotonic_ns())
                    if choice.get("finish_reason"):
                        out.stop = choice["finish_reason"]
                usage = event.get("usage")
                if usage:
                    out.prompt_tokens = int(usage.get("prompt_tokens") or 0)
                    out.completion_tokens = int(usage.get("completion_tokens") or 0)
                    details = usage.get("prompt_tokens_details") or {}
                    out.reused = int(details.get("cached_tokens") or 0)
            if out.terminal_ns == 0:
                out.terminal_ns = time.monotonic_ns()
        finally:
            conn.close()
        return out

    def __enter__(self) -> "LlmpProcess":
        try:
            self.start()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, *_) -> None:
        self.stop()


# ------------------------------------------------------------------ the cycle


class Pair:
    """Both engines of one trial, fresh: neither holds a model or state from earlier work."""

    def __init__(self, args, work: pathlib.Path, view: str, restore: bool,
                 models: tuple[str, ...] = ("fp16", "exl3")) -> None:
        make = {"fp16": lambda: LlamaRouter(args.fp16, work, view, m6_trace.CONTEXT, args.kernel_cache),
                "exl3": lambda: Exl3Process(args.exl3, work, view, m6_trace.CONTEXT, restore,
                                            args.kernel_cache)}
        self.engines = {m: make[m]() for m in models}

    def __enter__(self) -> dict:
        try:
            for e in self.engines.values():
                e.start()
        except BaseException:
            self.__exit__()
            raise
        return self.engines

    def __exit__(self, *_) -> None:
        for e in self.engines.values():
            e.stop()


def load_ids(trace_dir: pathlib.Path) -> dict[str, dict[str, list[int]]]:
    return json.loads((trace_dir / "token-arrays.json").read_text())


def run_trial(args, ids: dict, orientation: str, cache: str, arm_name: str, work: pathlib.Path) -> dict:
    """One reference trial: history (untimed), outward and return switches (timed)."""
    arm = m6_abba.arm(arm_name)
    check(arm.engine == "reference", f"{arm_name} is not a reference arm")
    restore = "restore" in arm_name
    view = "matched" if arm_name.endswith("matched") else "normal"
    roles = m6_abba.ORIENTATIONS[orientation]
    caps, seed = m6_trace.CAPS, m6_trace.SEED
    record = {"orientation": orientation, "cache": cache, "arm": arm_name, "view": view,
              "status": "accepted", "reason": ""}
    with Pair(args, work, view, restore) as engines, MemorySampler() as memory:
        a, b = engines[roles["A"]], engines[roles["B"]]
        a_ids, b_ids = ids[roles["A"]], ids[roles["B"]]
        a.load()
        history = [capped(a.generate(a_ids[r], caps["A"], seed), caps["A"], f"history {r}")
                   for r in ("A1", "A2", "A3")]
        record["history"] = [{"ids": s.ids, "stop": s.stop, "reused": s.reused} for s in history]

        def switch(outgoing, incoming, prompt, cap, reload_state, what):
            phase = {"condition": condition(incoming.model_files(), cache)}
            if reload_state:
                phase["state_condition"] = condition(incoming.state_files(), cache)
            before = counters(args.device)
            start = time.monotonic_ns()
            if restore:
                phase["save"] = outgoing.save()
                if cache == "cold" and outgoing is a:  # only A's state is restored cold
                    write_back(outgoing.state_files())
            outgoing.unload()
            incoming.load()
            if reload_state:
                phase["restore"] = incoming.restore()
            stream = capped(incoming.generate(prompt, cap, seed), cap, what)
            first = stream.first_ns()
            phase.update({"first_token_s": (first - start) / 1e9,
                          "gaps_s": [(t - u) / 1e9 for u, t in zip(stream.arrivals, stream.arrivals[1:])],
                          "ids": stream.ids, "stop": stream.stop, "reused": stream.reused,
                          "io": {k: v - before[k] for k, v in counters(args.device).items()}})
            return phase

        record["outward"] = switch(a, b, b_ids["B"], caps["B"], False, "outward B")
        record["return"] = switch(b, a, a_ids["R"], caps["A"], restore, "return R")
        a.unload()
    record["peak_used_bytes"] = memory.peak
    return record


def load_budgets(args) -> dict[str, int]:
    """Resolve B_all / B_half from --budgets JSON and/or --b-all / --b-half."""
    out: dict[str, int] = {}
    if getattr(args, "budgets", None):
        raw = json.loads(args.budgets.read_text())
        for key, aliases in (("B_all", ("B_all", "b_all")), ("B_half", ("B_half", "b_half"))):
            for alias in aliases:
                if alias in raw:
                    out[key] = int(raw[alias])
                    break
        if getattr(args, "startup_host_bytes", "auto") == "auto" and "startup_host_bytes" in raw:
            args.startup_host_bytes = str(raw["startup_host_bytes"])
    if getattr(args, "b_all", None) is not None:
        out["B_all"] = int(args.b_all)
    if getattr(args, "b_half", None) is not None:
        out["B_half"] = int(args.b_half)
    return out


def _model_status(status: dict, alias: str) -> dict:
    for m in status.get("models", []):
        if m.get("model") == alias:
            return m
    return {}


def _llmp_arm_params(arm_name: str, budgets: dict[str, int]) -> dict:
    spec = m6_abba.arm(arm_name)
    check(spec.engine == "llmp", f"{arm_name} is not an llmp arm")
    check(spec.runnable, f"{arm_name} is pending: {spec.pending}")
    check(spec.budget in budgets, f"missing budget {spec.budget} for arm {arm_name}")
    return {
        "budget_bytes": int(budgets[spec.budget]),
        "retained_state_gib": 0 if arm_name in ("J-spill", "J-whole-spill")
        else LLMP_DEFAULT_RETAINED_STATE_GIB,
        "spill_budget_gib": LLMP_DEFAULT_SPILL_BUDGET_GIB,
        "whole_model_control": arm_name in ("J-whole", "J-whole-spill"),
    }


def _recheck_cache(paths: list[pathlib.Path], kind: str) -> dict:
    out = {}
    for p in paths:
        out[str(p)] = None if p.stat().st_size == 0 else residency(p)
    return out


def _summarize_trace(trace: dict) -> dict:
    events = trace.get("traceEvents", [])
    swaps = [e for e in events if e.get("ph") == "X" and e.get("cat") == "swap"]
    breakdowns = [e for e in events if e.get("ph") == "X" and e.get("cat") == "breakdown"]
    spills = [e for e in events if e.get("cat") in ("spill", "retention") or "spill" in e.get("name", "")]
    return {
        "event_count": len(events),
        "dropped": int(trace.get("otherData", {}).get("dropped", 0)),
        "swap_count": len(swaps),
        "breakdown_count": len(breakdowns),
        "spill_events": len(spills),
    }


def run_llmp_trial(args, trace: dict, budgets: dict[str, int], orientation: str,
                   cache: str, arm_name: str, work: pathlib.Path) -> dict:
    """One llmp-runtime trial: history (untimed), outward and return (timed)."""
    params = _llmp_arm_params(arm_name, budgets)
    roles = m6_abba.ORIENTATIONS[orientation]
    artifacts = {"a": args.fp16_artifact if roles["A"] == "fp16" else args.exl3_artifact,
                 "b": args.fp16_artifact if roles["B"] == "fp16" else args.exl3_artifact}
    sizes = m6_trace.check_record(trace)
    msgs = m6_trace.messages(sizes)
    caps, seed = m6_trace.CAPS, m6_trace.SEED
    record: dict = {
        "orientation": orientation, "cache": cache, "arm": arm_name,
        "budget_bytes": params["budget_bytes"],
        "retained_state_gib": params["retained_state_gib"],
        "whole_model_control": params["whole_model_control"],
        "status": "accepted", "reason": "",
    }
    proc = LlmpProcess(
        args.runtime, args.installed, artifacts, work,
        context=m6_trace.CONTEXT,
        budget_bytes=params["budget_bytes"],
        retained_state_gib=params["retained_state_gib"],
        spill_budget_gib=params["spill_budget_gib"],
        whole_model_control=params["whole_model_control"],
        startup_host_bytes=getattr(args, "startup_host_bytes", "auto"),
    )
    # Condition both model shard sets before the cycle (Direct I/O keeps cold files cold).
    cond_before = {
        "a": condition(proc.model_files("a"), cache),
        "b": condition(proc.model_files("b"), cache),
    }
    record["condition_before"] = cond_before
    cache_defect = False
    with proc, MemorySampler() as memory:
        # Startup reads the safetensors JSON header (a few KiB at byte 0). Snapshot
        # residency after /readyz so Direct I/O checks detect any page gained during
        # request execution or weight paging while recording the exact startup fraction.
        after_readyz = {
            "a": _recheck_cache(proc.model_files("a"), cache),
            "b": _recheck_cache(proc.model_files("b"), cache),
        }
        record["condition_after_readyz"] = after_readyz
        trace_active = False
        try:
            proc.trace_start()
            trace_active = True
        except Failure as e:
            record["trace_error"] = str(e)
        status_start = proc.status()
        history = []
        last_terminal_ns = 0
        for name in ("A1", "A2", "A3"):
            s = proc.chat("a", msgs[name], caps["A"], seed)
            if s.completion_tokens != caps["A"]:
                raise EarlyStop(f"llmp history {name} stopped at {s.completion_tokens} of {caps['A']}")
            last_terminal_ns = s.terminal_ns
            history.append({"request": name, "prompt_tokens": s.prompt_tokens,
                            "completion_tokens": s.completion_tokens,
                            "reused": s.reused, "stop": s.stop})
        record["history"] = history
        status_after_history = proc.status()

        def timed_switch(alias: str, prompt_name: str, cap: int, prev_term_ns: int):
            nonlocal cache_defect
            files = proc.model_files(alias)
            at_start = _recheck_cache(files, cache)
            if cache == "cold":
                baseline = after_readyz[alias]
                for p, v in at_start.items():
                    frac = v or 0.0
                    base = baseline.get(p) or 0.0
                    if frac > base or frac >= 0.001:
                        cache_defect = True
            elif cache == "warm":
                for p, v in at_start.items():
                    if (v or 0.0) < 0.999:
                        raise Rejection(f"warm cache dropped before {prompt_name}: {p}={v}")
            io_before = counters(args.device)
            s = proc.chat(alias, msgs[prompt_name], cap, seed)
            if s.completion_tokens != cap:
                raise EarlyStop(f"llmp {prompt_name} stopped at {s.completion_tokens} of {cap}")
            first_ns = s.first_ns()
            io_after = counters(args.device)
            phase = {
                "condition_at_start": at_start,
                "first_token_s": (first_ns - s.send_ns) / 1e9,
                "from_prev_terminal_s": (first_ns - (min(prev_term_ns, s.send_ns) if prev_term_ns else s.send_ns)) / 1e9,
                "send_to_first_token_s": (first_ns - s.send_ns) / 1e9,
                "gaps_s": [(t - u) / 1e9 for u, t in zip(s.arrivals, s.arrivals[1:])],
                "prompt_tokens": s.prompt_tokens,
                "completion_tokens": s.completion_tokens,
                "reused": s.reused,
                "stop": s.stop,
                "io": {k: io_after[k] - io_before[k] for k in io_before},
            }
            return phase, s.terminal_ns

        record["outward"], b_term_ns = timed_switch("b", "B", caps["B"], last_terminal_ns)
        status_after_outward = proc.status()
        record["return"], _ = timed_switch("a", "R", caps["A"], b_term_ns)
        status_after_return = proc.status()
        record["evictions"] = len(proc.evictions().get("reclaims", []))
        if trace_active:
            try:
                record["trace_summary"] = _summarize_trace(proc.trace_stop())
            except Failure as e:
                record["trace_error"] = str(e)
    record["peak_used_bytes"] = memory.peak
    a_hist = _model_status(status_after_history, "a")
    a_out = _model_status(status_after_outward, "a")
    record["node_summary"] = {
        "budget_bytes": status_start.get("node", {}).get("budget_bytes"),
        "fixed_bytes": status_start.get("node", {}).get("charged", {}).get("fixed_bytes"),
        "workspace_bytes": status_start.get("node", {}).get("charged", {}).get("workspace_bytes"),
        "plan_floor_bytes": status_start.get("node", {}).get("charged", {}).get("plan_floor_bytes"),
        "retained_cap_bytes": status_after_history.get("retention", {}).get("cap_bytes"),
        "retained_bytes_after_history": status_after_history.get("retention", {}).get("retained_bytes"),
        "a_weight_bytes": a_hist.get("weight_bytes"),
        "a_weight_resident_after_history": a_hist.get("weight_resident_bytes"),
        "a_weight_resident_after_outward": a_out.get("weight_resident_bytes"),
        "a_displaced_bytes": max(0, (a_hist.get("weight_resident_bytes") or 0) -
                                 (a_out.get("weight_resident_bytes") or 0)),
        "a_state_resident_after_outward": a_out.get("state_resident_bytes"),
        "a_state_spilled_after_outward": a_out.get("state_spilled_bytes"),
        "written_bytes_total": status_after_return.get("write_budget", {}).get("written_bytes"),
        "entry_store_used_after_outward": (
            (status_after_outward.get("spill", {}).get("entry_store") or {}).get("used_bytes", 0)),
        "entry_store_used_after_return": (
            (status_after_return.get("spill", {}).get("entry_store") or {}).get("used_bytes", 0)),
    }
    displaced = record["node_summary"]["a_displaced_bytes"]
    a_weight_bytes = record["node_summary"]["a_weight_bytes"] or 0
    if arm_name == "J-all":
        displacement_ok = displaced == 0
    elif arm_name in ("J-partial", "J-spill"):
        displacement_ok = 0 < displaced < a_weight_bytes
    elif arm_name in ("J-whole", "J-whole-spill"):
        displacement_ok = displaced == a_weight_bytes
    else:
        displacement_ok = True
    spill_ok = True
    if arm_name in ("J-spill", "J-whole-spill"):
        spill_ok = (record["node_summary"]["a_state_resident_after_outward"] == 0 and
                    (record["node_summary"]["entry_store_used_after_outward"] or 0) > 0)
    record["checks"] = {
        "outward_zero_reuse": record["outward"]["reused"] == 0,
        "return_reused": record["return"]["reused"] > 0,
        "cold_files_stayed_cold": not cache_defect,
        "history_caps_ok": all(h["completion_tokens"] == caps["A"] for h in record["history"]),
        "outward_cap_ok": record["outward"]["completion_tokens"] == caps["B"],
        "return_cap_ok": record["return"]["completion_tokens"] == caps["A"],
        "displacement_ok": displacement_ok,
        "spill_ok": spill_ok,
    }
    record["valid"] = all(record["checks"].values())
    if not record["valid"]:
        record["status"] = "correctness_failure"
        bad = [k for k, ok in record["checks"].items() if not ok]
        record["reason"] = "correctness failure: " + ", ".join(bad)
    return record


VIEWS = {"fp16": ("matched", "normal"), "exl3": ("matched",)}  # ExLlamaV3's views coincide


def control_view(model: str, view: str) -> str:
    return view if view in VIEWS[model] else "matched"


def controls(args, ids: dict, work: pathlib.Path) -> dict:
    """Each engine's own frozen-output controls, per view, each in a fresh process:
    `live` (A's history then the return prompt on live state), `restore` (the same
    across a save, unload, reload and restore), `fresh` (the return prompt alone)
    and `B` (B's request alone). Restore must equal live and reuse saved state;
    every response must reach its cap (a short one needs a new trace identity)."""
    caps, seed = m6_trace.CAPS, m6_trace.SEED
    out: dict = {}
    for model in ("fp16", "exl3"):
        for view in VIEWS[model]:
            r: dict = {}
            for mode in ("live", "restore", "fresh", "B"):
                sub = work / f"controls-{model}-{view}-{mode}"
                sub.mkdir()
                with Pair(args, sub, view, restore=mode == "restore", models=(model,)) as engines:
                    e = engines[model]
                    e.load()
                    if mode in ("live", "restore"):
                        for name in ("A1", "A2", "A3"):
                            capped(e.generate(ids[model][name], caps["A"], seed), caps["A"],
                                   f"{model} {view} {mode} {name}")
                    if mode == "restore":
                        r["save"] = e.save()
                        e.unload()
                        e.load()
                        r["restore_receipt"] = e.restore()
                    name, cap = ("B", caps["B"]) if mode == "B" else ("R", caps["A"])
                    s = capped(e.generate(ids[model][name], cap, seed), cap, f"{model} {view} {mode} {name}")
                    r[mode] = {"ids": s.ids, "reused": s.reused, "stop": s.stop}
                    e.unload()
            r["restore_matches_live"] = r["restore"]["ids"] == r["live"]["ids"]
            r["restore_reused_tokens"] = r["restore"]["reused"] or 0
            out.setdefault(model, {})[view] = r
    return out


def control_problems(control: dict) -> list[str]:
    """What keeps a controls report from admitting reference arms: every model and
    view present with all four controls, and restore equal to the live
    continuation while reusing saved state (caps were enforced when it ran)."""
    problems = []
    for model, views in VIEWS.items():
        for view in views:
            c = control.get(model, {}).get(view)
            if c is None or any(m not in c for m in ("live", "restore", "fresh", "B")):
                problems.append(f"{model}/{view}: missing controls")
            elif not (c["restore"]["ids"] == c["live"]["ids"] and (c["restore"]["reused"] or 0) > 0):
                problems.append(f"{model}/{view}: restore does not continue live state")
    return problems


def trace_identity(trace: dict) -> str:
    """The frozen trace record's identity: SHA-256 of its canonical JSON."""
    return hashlib.sha256(m6_trace.canonical(trace)).hexdigest()


def judge(trial: dict, control: dict) -> None:
    """A reference trial's validity against its engines' own controls: outputs equal
    (restore to live continuation, recompute to the fresh-context run, B to B's
    control), and a restore reuses saved state while a recompute reuses none."""
    roles = m6_abba.ORIENTATIONS[trial["orientation"]]
    restore = "restore" in trial["arm"]
    a = control[roles["A"]][control_view(roles["A"], trial["view"])]
    b = control[roles["B"]][control_view(roles["B"], trial["view"])]
    reused = trial["return"]["reused"] or 0
    trial["checks"] = {
        "controls_valid": not control_problems(control),
        "outward_matches_control": trial["outward"]["ids"] == b["B"]["ids"],
        "return_matches_control": trial["return"]["ids"] == a["live" if restore else "fresh"]["ids"],
        "reuse": reused > 0 if restore else reused == 0,
    }
    trial["valid"] = all(trial["checks"].values())


# ------------------------------------------------------------------ commands


def ours(binary: pathlib.Path, artifact: pathlib.Path, conversations: list[dict],
         work: pathlib.Path, name: str) -> tuple[dict, str]:
    src, dst = work / f"{name}-conversations.json", work / f"{name}-ours.json"
    src.write_text(json.dumps({"conversations": conversations}))
    subprocess.run([str(binary), str(artifact), str(src), str(dst)], check=True)
    result = json.loads(dst.read_text())
    return {r["name"]: r["ids"] for r in result["renders"]}, \
        f"llmp_chat_render, artifact {result['artifact']}, template {result['template_sha256'][:12]} ({result['how']})"


def hf(exl3: pathlib.Path, conversations: list[dict], work: pathlib.Path) -> tuple[dict, str]:
    src, dst = work / "hf-conversations.json", work / "hf-renders.json"
    src.write_text(json.dumps({"conversations": conversations}))
    tag = image("hf")
    subprocess.run(DOCKER + ["run", "--rm", "--network", "none", "--read-only", "--user",
                             f"{os.getuid()}:{os.getgid()}", "--tmpfs", "/tmp:rw,size=256m", "--env", "HOME=/tmp",
                             "--env", "HF_HUB_OFFLINE=1",
                             "--mount", f"type=bind,src={exl3},dst=/model,readonly",
                             "--mount", f"type=bind,src={HF_RENDER},dst=/llmp/m6_hf_render.py,readonly",
                             "--mount", f"type=bind,src={work},dst=/work",
                             "--entrypoint", "python", tag, "-B", "/llmp/m6_hf_render.py", "/model",
                             f"/work/{src.name}", f"/work/{dst.name}"], check=True)
    result = json.loads(dst.read_text())
    return {r["name"]: r["ids"] for r in result["renders"]}, f"transformers {result['transformers']} ({tag})"


def command_trace(args) -> int:
    args.work.mkdir(parents=True, exist_ok=False)
    router = LlamaRouter(args.fp16, args.work, "matched", m6_trace.CONTEXT, args.kernel_cache)
    try:
        router.start()
        router.load()
        sizes = m6_trace.fit(lambda s: {k: len(v) for k, v in router.render(m6_trace.conversations(s)).items()})
        conversations = m6_trace.conversations(sizes)
        llama = router.render(conversations)
    finally:
        router.stop()
    exl3_ref, exl3_how = hf(args.exl3, conversations, args.work)
    fp16_ours, fp16_how = ours(args.render, args.fp16_artifact, conversations, args.work, "fp16")
    exl3_ours, exl3_how_ours = ours(args.render, args.exl3_artifact, conversations, args.work, "exl3")
    mismatches = {}
    for model, mine, ref in (("fp16", fp16_ours, llama), ("exl3", exl3_ours, exl3_ref)):
        for name, arr in ref.items():
            if mine.get(name) != arr:
                mismatches[f"{model}/{name}"] = m6_trace.common_prefix(mine.get(name, []), arr)
    record = m6_trace.build_record(
        sizes, {"fp16": m6_trace.record_model("fp16", fp16_ours),
                "exl3": m6_trace.record_model("exl3", exl3_ours)},
        {"fp16": f"ours: {fp16_how}; reference: llama.cpp /apply-template + /tokenize ({image('llamacpp')})",
         "exl3": f"ours: {exl3_how_ours}; reference: {exl3_how}"})
    record["reference_agreement"] = "exact" if not mismatches else {"mismatch_common_prefix": mismatches}
    (args.work / "token-arrays.json").write_text(json.dumps({"fp16": fp16_ours, "exl3": exl3_ours}))
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({"sizes": sizes.as_dict(), "agreement": record["reference_agreement"],
                      "lengths": {m: {r: v["tokens"] for r, v in record["models"][m]["requests"].items()}
                                  for m in record["models"]}}, indent=1))
    return 0 if not mismatches else 1


def command_smoke(args) -> int:
    trace, ids = verified_ids(args)
    orientations = ([o for o in args.orientations.split(",") if o]
                    if args.orientations else list(m6_abba.ORIENTATIONS))
    if args.arms:
        arm_names = [a for a in args.arms.split(",") if a]
    else:
        arm_names = [a.name for a in m6_abba.ARMS if a.engine == "reference"]
    unknown = sorted(set(arm_names) - set(m6_abba.ARM_NAMES))
    check(not unknown, f"unknown arms: {unknown}")
    unknown_o = sorted(set(orientations) - set(m6_abba.ORIENTATIONS))
    check(not unknown_o, f"unknown orientations: {unknown_o}")
    needs_ref = any(m6_abba.arm(a).engine == "reference" for a in arm_names)
    needs_llmp = any(m6_abba.arm(a).engine == "llmp" for a in arm_names)
    budgets = load_budgets(args) if needs_llmp else {}
    if needs_ref:
        check(args.fp16 is not None and args.exl3 is not None,
              "reference arms require --fp16 and --exl3")
    if needs_llmp:
        check(args.runtime is not None, "llmp arms require --runtime")
        for a in arm_names:
            if m6_abba.arm(a).engine == "llmp":
                _llmp_arm_params(a, budgets)
    args.work.mkdir(parents=True, exist_ok=False)
    report: dict = {"trace_identity": trace_identity(trace), "trials": []}
    if needs_ref:
        report["images"] = {n: image(n) for n in ("llamacpp", "exl3")}
        report["controls"] = controls(args, ids, args.work)
    if needs_llmp:
        report["budgets"] = budgets
    for orientation in orientations:
        for arm in arm_names:
            sub = args.work / f"trial-{orientation}-{arm}"
            sub.mkdir()
            if m6_abba.arm(arm).engine == "reference":
                t = run_trial(args, ids, orientation, args.cache, arm, sub)
                judge(t, report["controls"])
            else:
                t = run_llmp_trial(args, trace, budgets, orientation, args.cache, arm, sub)
            report["trials"].append(t)
            print(f"{orientation} {arm}: outward {t['outward']['first_token_s']:.3f} s, return "
                  f"{t['return']['first_token_s']:.3f} s, reused {t['return']['reused']}, "
                  f"checks {t['checks']}", flush=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    problems = control_problems(report["controls"]) if needs_ref else []
    for p in problems:
        print(f"controls: {p}", flush=True)
    return 0 if not problems and all(t["valid"] for t in report["trials"]) else 1


def _filter_schedule_order(schedule: dict, args) -> list[list[list[str]]]:
    order = schedule["order"]
    if getattr(args, "repetitions", None) is not None:
        check(args.repetitions > 0, "--repetitions must be positive")
        check(args.repetitions <= len(order),
              f"--repetitions {args.repetitions} exceeds schedule length {len(order)}")
        order = order[:args.repetitions]
    arm_filter = {a for a in (args.arms or "").split(",") if a} if getattr(args, "arms", None) else None
    ori_filter = {o for o in (args.orientations or "").split(",") if o} if getattr(args, "orientations", None) else None
    if arm_filter is not None:
        unknown = sorted(arm_filter - set(m6_abba.ARM_NAMES))
        check(not unknown, f"unknown arms: {unknown}")
    if ori_filter is not None:
        unknown_o = sorted(ori_filter - set(m6_abba.ORIENTATIONS))
        check(not unknown_o, f"unknown orientations: {unknown_o}")
    if arm_filter is None and ori_filter is None:
        return order
    filtered = []
    for rep_order in order:
        cells = [c for c in rep_order
                 if (arm_filter is None or c[2] in arm_filter)
                 and (ori_filter is None or c[0] in ori_filter)]
        check(bool(cells), "arm/orientation filter left a repetition empty")
        filtered.append(cells)
    return filtered


def command_run(args) -> int:
    """Execute a recorded schedule (m6_abba.py schedule): every cell a fresh trial,
    written to a new --out as JSON lines (`m6_abba.py analyze --schedule` checks
    them against the schedule). A rejection rejects the repetition attempt,
    which reruns in the same order (at most --max-reruns times, then the run stops
    with the cause: a deterministic harness failure is fixed, not retried)."""
    schedule = json.loads(args.schedule.read_text())
    order_list = _filter_schedule_order(schedule, args)
    used_arms = sorted({c[2] for rep in order_list for c in rep})
    pending = sorted({a for a in used_arms if not m6_abba.arm(a).runnable})
    check(not pending, "arms not runnable yet: " + "; ".join(
        f"{a} ({m6_abba.arm(a).pending})" for a in pending))
    needs_ref = any(m6_abba.arm(a).engine == "reference" for a in used_arms)
    needs_llmp = any(m6_abba.arm(a).engine == "llmp" for a in used_arms)
    budgets = load_budgets(args) if needs_llmp else {}
    if needs_ref:
        check(getattr(args, "controls", None) is not None, "reference arms require --controls")
    if needs_llmp:
        check(getattr(args, "runtime", None) is not None, "llmp arms require --runtime")
        for a in used_arms:
            if m6_abba.arm(a).engine == "llmp":
                _llmp_arm_params(a, budgets)
    trace, ids = verified_ids(args)
    control = None
    if needs_ref:
        smoke = json.loads(args.controls.read_text())
        check(smoke.get("trace_identity") == trace_identity(trace),
              f"{args.controls} holds controls for another trace")
        control = smoke["controls"]
        problems = control_problems(control)
        check(not problems, "controls do not admit the reference arms: " + "; ".join(problems))
    check(not args.out.exists() or args.out.stat().st_size == 0,
          f"{args.out} already holds results: a run starts a new results file")
    if needs_ref:
        check(getattr(args, "fp16", None) is not None and getattr(args, "exl3", None) is not None,
              "reference arms require --fp16 and --exl3")
    args.work.mkdir(parents=True, exist_ok=False)
    with args.out.open("w") as results:
        for repetition, order in enumerate(order_list):
            for attempt in range(args.max_reruns + 1):
                records, rejected = [], ""
                for slot, (orientation, cache, arm) in enumerate(order):
                    sub = args.work / f"r{repetition}-a{attempt}-s{slot}"
                    sub.mkdir()
                    try:
                        if m6_abba.arm(arm).engine == "reference":
                            t = run_trial(args, ids, orientation, cache, arm, sub)
                        else:
                            t = run_llmp_trial(args, trace, budgets, orientation, cache, arm, sub)
                    except Rejection as e:
                        rejected = str(e)
                    except Failure as e:
                        rejected = f"harness failure: {e}"
                    if rejected:
                        records.append({"orientation": orientation, "cache": cache, "arm": arm,
                                        "status": "rejected", "reason": rejected})
                        break
                    if m6_abba.arm(arm).engine == "reference":
                        judge(t, control)
                    records.append(t)
                for slot, t in enumerate(records):
                    results.write(json.dumps({"repetition": repetition, "attempt": attempt,
                                              "slot": slot, **t}) + "\n")
                results.flush()
                if not rejected:
                    break
                print(f"repetition {repetition} attempt {attempt} rejected: {rejected}", flush=True)
            else:
                raise Failure(f"repetition {repetition} rejected {args.max_reruns + 1} times: {rejected}")
    return 0


def verified_ids(args) -> dict:
    """The frozen trace record and the trace run's token arrays, checked against
    the record's hashes for every model and request it names."""
    trace = json.loads(args.trace.read_text())
    m6_trace.check_record(trace)
    ids = load_ids(args.trace_dir)
    for model, record in trace["models"].items():
        check(model in ids, f"{args.trace_dir} has no token arrays for {model}")
        for name, meta in record["requests"].items():
            check(name in ids[model] and m6_trace.ids_sha256(ids[model][name]) == meta["ids_sha256"],
                  f"{model}/{name} differs from the trace")
    return trace, ids


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("trace", "smoke", "run"):
        p = sub.add_parser(name)
        p.add_argument("--work", type=pathlib.Path, required=True)
        p.add_argument("--fp16", type=pathlib.Path, required=name == "trace",
                       help="the FP16 GGUF file (required for reference arms and trace)")
        p.add_argument("--exl3", type=pathlib.Path, required=name == "trace",
                       help="the EXL3 4.0 bpw directory (required for reference arms and trace)")
        p.add_argument("--out", type=pathlib.Path, required=True)
        p.add_argument("--device", default="nvme0n1")
        p.add_argument("--kernel-cache", type=pathlib.Path,
                       default=pathlib.Path.home() / ".cache" / "llmp" / "m6-kernel-cache",
                       help="the references' kernel caches (llama.cpp's CUDA JIT cache, ExLlamaV3's "
                       "Triton cache), populated before timing and kept across trials")
    t = sub.choices["trace"]
    t.add_argument("--render", type=pathlib.Path, required=True, help="llmp_chat_render")
    t.add_argument("--fp16-artifact", type=pathlib.Path, required=True)
    t.add_argument("--exl3-artifact", type=pathlib.Path, required=True)
    for name in ("smoke", "run"):
        p = sub.choices[name]
        p.add_argument("--runtime", type=pathlib.Path, help="path to llmp-runtime (for llmp arms)")
        p.add_argument("--installed", type=pathlib.Path, default=DEFAULT_INSTALLED,
                       help="artifact store directory (for llmp arms)")
        p.add_argument("--fp16-artifact", default=DEFAULT_ARTIFACTS["fp16"],
                       help="prepared FP16 artifact ID")
        p.add_argument("--exl3-artifact", default=DEFAULT_ARTIFACTS["exl3"],
                       help="prepared EXL3 4.0 bpw artifact ID")
        p.add_argument("--budgets", type=pathlib.Path,
                       help="JSON file holding B_all and B_half in bytes")
        p.add_argument("--b-all", type=int, help="B_all budget in bytes (overrides --budgets)")
        p.add_argument("--b-half", type=int, help="B_half budget in bytes (overrides --budgets)")
        p.add_argument("--startup-host-bytes", default="auto",
                       help="LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES value ('auto' or 2 MiB-aligned bytes)")
        p.add_argument("--arms", help="comma-separated arm filter")
        p.add_argument("--orientations", help="comma-separated orientation filter (e.g. o1,o2)")
    s = sub.choices["smoke"]
    s.add_argument("--trace", type=pathlib.Path, required=True)
    s.add_argument("--trace-dir", type=pathlib.Path, required=True, help="the trace run's --work")
    s.add_argument("--cache", choices=m6_abba.CACHES, default="cold")
    r = sub.choices["run"]
    r.add_argument("--trace", type=pathlib.Path, required=True)
    r.add_argument("--trace-dir", type=pathlib.Path, required=True, help="the trace run's --work")
    r.add_argument("--schedule", type=pathlib.Path, required=True, help="m6_abba.py schedule's output")
    r.add_argument("--controls", type=pathlib.Path,
                   help="a smoke report holding the reference controls (required for reference arms)")
    r.add_argument("--repetitions", type=int, help="run only the first N repetitions of the schedule")
    r.add_argument("--max-reruns", type=int, default=3)
    args = parser.parse_args(argv)
    for p in ("fp16", "exl3"):
        val = getattr(args, p)
        if val is not None:
            setattr(args, p, val.resolve())
    return {"trace": command_trace, "smoke": command_smoke, "run": command_run}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
