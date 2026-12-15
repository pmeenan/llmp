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
    m6_reference.py run    --work DIR --fp16 GGUF --exl3 DIR --trace TRACE.json --trace-dir DIR
                           --schedule FILE --controls SMOKE.json --out RESULTS.jsonl
        executes a recorded schedule (m6_abba.py schedule) into a new results file;
        refuses pending arms, and controls that are invalid or from another trace

Images and pins come from tools/reference/images/images.json (`llamacpp`,
`exl3`, `hf`); each image's ID is checked before use. Everything this writes
goes under --work (outside Git): states, logs, raw records.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import mmap
import os
import pathlib
import shlex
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
    args.work.mkdir(parents=True, exist_ok=False)
    report = {"trace_identity": trace_identity(trace), "images": {n: image(n) for n in ("llamacpp", "exl3")},
              "controls": controls(args, ids, args.work), "trials": []}
    for orientation in m6_abba.ORIENTATIONS:
        for arm in (a.name for a in m6_abba.ARMS if a.engine == "reference"):
            sub = args.work / f"trial-{orientation}-{arm}"
            sub.mkdir()
            t = run_trial(args, ids, orientation, args.cache, arm, sub)
            judge(t, report["controls"])
            report["trials"].append(t)
            print(f"{orientation} {arm}: outward {t['outward']['first_token_s']:.3f} s, return "
                  f"{t['return']['first_token_s']:.3f} s, reused {t['return']['reused']}, "
                  f"checks {t['checks']}", flush=True)
    args.out.write_text(json.dumps(report) + "\n")
    problems = control_problems(report["controls"])
    for p in problems:
        print(f"controls: {p}", flush=True)
    return 0 if not problems and all(t["valid"] for t in report["trials"]) else 1


def command_run(args) -> int:
    """Execute a recorded schedule (m6_abba.py schedule): every cell a fresh trial,
    written to a new --out as JSON lines (`m6_abba.py analyze --schedule` checks
    them against the schedule). A rejection rejects the repetition attempt,
    which reruns in the same order (at most --max-reruns times, then the run stops
    with the cause: a deterministic harness failure is fixed, not retried)."""
    schedule = json.loads(args.schedule.read_text())
    pending = sorted({a for a in schedule["arms"] if not m6_abba.arm(a).runnable})
    check(not pending, "arms not runnable yet: " + "; ".join(
        f"{a} ({m6_abba.arm(a).pending})" for a in pending))
    trace, ids = verified_ids(args)
    smoke = json.loads(args.controls.read_text())
    check(smoke.get("trace_identity") == trace_identity(trace),
          f"{args.controls} holds controls for another trace")
    control = smoke["controls"]
    problems = control_problems(control)
    check(not problems, "controls do not admit the reference arms: " + "; ".join(problems))
    check(not args.out.exists() or args.out.stat().st_size == 0,
          f"{args.out} already holds results: a run starts a new results file")
    args.work.mkdir(parents=True, exist_ok=False)
    with args.out.open("w") as results:
        for repetition, order in enumerate(schedule["order"]):
            for attempt in range(args.max_reruns + 1):
                records, rejected = [], ""
                for slot, (orientation, cache, arm) in enumerate(order):
                    sub = args.work / f"r{repetition}-a{attempt}-s{slot}"
                    sub.mkdir()
                    try:
                        t = run_trial(args, ids, orientation, cache, arm, sub)
                    except Rejection as e:
                        rejected = str(e)
                    except Failure as e:
                        rejected = f"harness failure: {e}"
                    if rejected:
                        records.append({"orientation": orientation, "cache": cache, "arm": arm,
                                        "status": "rejected", "reason": rejected})
                        break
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
        p.add_argument("--fp16", type=pathlib.Path, required=True, help="the FP16 GGUF file")
        p.add_argument("--exl3", type=pathlib.Path, required=True, help="the EXL3 4.0 bpw directory")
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
    s = sub.choices["smoke"]
    s.add_argument("--trace", type=pathlib.Path, required=True)
    s.add_argument("--trace-dir", type=pathlib.Path, required=True, help="the trace run's --work")
    s.add_argument("--cache", choices=m6_abba.CACHES, default="cold")
    r = sub.choices["run"]
    r.add_argument("--trace", type=pathlib.Path, required=True)
    r.add_argument("--trace-dir", type=pathlib.Path, required=True, help="the trace run's --work")
    r.add_argument("--schedule", type=pathlib.Path, required=True, help="m6_abba.py schedule's output")
    r.add_argument("--controls", type=pathlib.Path, required=True, help="a smoke report holding the controls")
    r.add_argument("--max-reruns", type=int, default=3)
    args = parser.parse_args(argv)
    for p in ("fp16", "exl3"):
        setattr(args, p, getattr(args, p).resolve())
    return {"trace": command_trace, "smoke": command_smoke, "run": command_run}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
