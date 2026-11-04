#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Smoke inference of each pinned reference image on small archived checkpoints.

    smoke.py llm   --out DIR [--corpus FILE]   llama.cpp and HF on Qwen2.5-0.5B F16 GGUF,
                                               compared under smoke/qwen25-f16-bounds.json
    smoke.py vllm  --out DIR [--corpus FILE]   vLLM and HF on Gemma 4 E2B-it BF16, compared
                                               under smoke/gemma4-e2b-bounds.json
    smoke.py exl3  --out DIR [--corpus FILE]   ExLlamaV3 on Qwen2.5-0.5B EXL3 4.0bpw (PPL
                                               against the F16 HF dump, for information)
    smoke.py tts   --out DIR                   Kokoro-82M, Qwen3-TTS 0.6B and Breeze-TTS-2
                                               synthesize one sentence each

Each runs inside a ``spark-job --gpu`` job on a Spark, every container
offline (``--network none``), read-only, with the archive mounted read-only
and Python writing no bytecode; the only writable mounts are DIR and a
tmpfs. The prompt is the corpus passage ``passage(corpus, 100003, 4000)`` of
tools/speed_gate.py (the pinned corpus, ~1K tokens), tokenized once by the
reference's tokenizer. The bounds files are fixed before the run they govern.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import socket
import subprocess
import sys
import time

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
ARCHIVE = pathlib.Path("/mnt/llm/checkpoints/hf")
DOCKER = ["sudo", "-n", "docker"]
IMAGES = json.loads((HERE / "images" / "images.json").read_text())

QWEN_F16 = "Qwen/Qwen2.5-0.5B-Instruct-GGUF@9217f5db79a29953eb74d5343926648285ec7e67"
QWEN_F16_FILE = "qwen2.5-0.5b-instruct-fp16.gguf"
QWEN_EXL3 = "blockblockblock/Qwen2.5-0.5B-Instruct-exl3-4.0bpw@7009334dc77ad71f6a98d942d6df3ec64017f565"
GEMMA_E2B = "google/gemma-4-E2B-it@3e22461f65e89153144f8adb70e3b8c2cc9845a7"
KOKORO = "hexgrad/Kokoro-82M@f3ff3571791e39611d31c381e3a41a3af07b4987"
QWEN_TTS = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice@85e237c12c027371202489a0ec509ded67b5e4b5"
BREEZE = "BreezeBlue/Breeze-TTS-2@3e28c5151381a722f1d8661b4118c298caa77aa4"


def image(name: str) -> str:
    entry = IMAGES[name]
    return f"{entry['tag']}@{entry['image_id']}" if entry.get("image_id") else entry["tag"]


def docker(name: str, out: pathlib.Path, command: list[str], *, gpu: bool = True,
           ckpts: list[str] = (), extra: list[str] = (), network_none: bool = True) -> None:
    entry = IMAGES[name]
    args = [*DOCKER, "run", "--rm", "--read-only", "--tmpfs", "/tmp:rw,exec,size=8g",
            "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
            "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", f"LLMP_REFERENCE_HOST={socket.gethostname()}",
            "--shm-size", "4g", "-v", f"{out}:/out", "-v", f"{HERE}:/llmp:ro"]
    if network_none:
        args += ["--network", "none"]
    if gpu:
        args += ["--gpus", "all"]
    for ckpt in ckpts:
        args += ["-v", f"{ARCHIVE / ckpt}:/ckpt/{ckpt}:ro"]
    args += [*extra, entry["image_id"] or entry["tag"], *command]
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True)


def passage_text(out: pathlib.Path, corpus: str) -> pathlib.Path:
    spec = importlib.util.spec_from_file_location("llmp_speed_gate", REPO / "tools/speed_gate.py")
    sg = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = sg  # its dataclasses look their module up by name
    spec.loader.exec_module(sg)
    text = sg.passage(sg.load_corpus(pathlib.Path(corpus).expanduser()), 100003, 4000)
    path = out / "passage.txt"
    path.write_text(text)
    return path


def compare(out: pathlib.Path, candidate: str, reference: str, bounds: str, report: str) -> int:
    command = [sys.executable, "-B", str(HERE / "logits.py"), "compare", "--candidate",
               str(out / candidate), "--reference", str(out / reference), "--bounds",
               str(HERE / "smoke" / bounds), "--report", str(out / report)]
    print("+", " ".join(command), flush=True)
    return subprocess.run(command).returncode


def smoke_llm(out: pathlib.Path, corpus: str) -> int:
    passage_text(out, corpus)
    gguf = f"/ckpt/{QWEN_F16}/{QWEN_F16_FILE}"
    docker("hf", out, ["python3", "-I", "-B", "/llmp/logits_hf.py", "--tokenize", "--model",
                       f"/ckpt/{QWEN_F16}", "--gguf", QWEN_F16_FILE, "--text-file", "/out/passage.txt",
                       "--id", "passage-100003-4000", "--out", "/out/prompts.json"],
           gpu=False, ckpts=[QWEN_F16])
    docker("llamacpp", out, ["python3", "-I", "-B", "/llmp/logits.py", "llamacpp", "--binary",
                             "/opt/llmp-reference/llamacpp_logits", "--model", gguf,
                             "--prompts", "/out/prompts.json", "--top-k", "20",
                             "--engine-pin", IMAGES["llamacpp"]["source_pin"],
                             "--checkpoint", f"{QWEN_F16}/{QWEN_F16_FILE}",
                             "--image", image("llamacpp"), "--out", "/out/llamacpp.jsonl"],
           ckpts=[QWEN_F16])
    docker("hf", out, ["python3", "-I", "-B", "/llmp/logits_hf.py", "--model", f"/ckpt/{QWEN_F16}",
                       "--gguf", QWEN_F16_FILE, "--prompts", "/out/prompts.json", "--dtype",
                       "float32", "--checkpoint", f"{QWEN_F16}/{QWEN_F16_FILE}", "--image",
                       image("hf"), "--out", "/out/hf.jsonl"],
           ckpts=[QWEN_F16])
    return compare(out, "llamacpp.jsonl", "hf.jsonl", "qwen25-f16-bounds.json",
                   "llamacpp-vs-hf.json")


def smoke_vllm(out: pathlib.Path, corpus: str) -> int:
    if (out / "prompts.json").exists() and (out / "vllm.jsonl").exists():
        return hf_then_compare(out, f"/ckpt/{GEMMA_E2B}")
    passage_text(out, corpus)
    model = f"/ckpt/{GEMMA_E2B}"
    # Gemma's tokenizer leaves BOS to the chat template; without it the model
    # is out of distribution (the first run, 2026-11-03, scored PPL ~4,000).
    docker("hf", out, ["python3", "-I", "-B", "/llmp/logits_hf.py", "--tokenize", "--model", model,
                       "--text-file", "/out/passage.txt", "--id", "passage-100003-4000",
                       "--ensure-bos", "--out", "/out/prompts.json"], gpu=False, ckpts=[GEMMA_E2B])
    docker("vllm", out, ["sh", "-c", "python3 -I -B /llmp/images/vllm/probe.py > /out/vllm-probe.json"])
    port = 18731
    name = f"llmp-r0-vllm-{os.getpid()}"
    # Offline like every other run: the server and its client share the
    # container's own loopback (--network none; the client runs by docker exec).
    # vLLM's compile caches live on the container's tmpfs.
    server_args = ["--served-model-name", "gemma4-e2b", "--host", "127.0.0.1",
                   "--port", str(port), "--dtype", "bfloat16", "--max-model-len", "4096",
                   "--gpu-memory-utilization", "0.35", "--max-num-seqs", "1", "--max-logprobs",
                   "20", "--logprobs-mode", "raw_logprobs", "--no-enable-prefix-caching",
                   "--generation-config", "vllm"]
    server = [*DOCKER, "run", "-d", "--name", name, "--read-only",
              "--user", f"{os.getuid()}:{os.getgid()}",
              "--tmpfs", "/tmp:rw,exec,size=16g", "--tmpfs", "/root:rw,exec,size=8g",
              "--network", "none", "--gpus", "all", "--shm-size", "8g", "-e", "HOME=/tmp",
              "-e", "VLLM_CACHE_ROOT=/tmp/vllm", "-e", "PYTHONDONTWRITEBYTECODE=1",
              "-v", f"{out}:/out", "-v", f"{HERE}:/llmp:ro",
              "-v", f"{ARCHIVE / GEMMA_E2B}:{model}:ro", IMAGES["vllm"]["image_id"],
              "vllm", "serve", model, *server_args]
    print("+", " ".join(server), flush=True)
    subprocess.run(server, check=True)
    try:
        deadline = time.monotonic() + 480
        probe = ("import urllib.request,sys; "
                 f"sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:{port}/v1/models',"
                 "timeout=5).status == 200 else 1)")
        while subprocess.run([*DOCKER, "exec", name, "python3", "-c", probe],
                             capture_output=True).returncode:
            if time.monotonic() > deadline:
                raise SystemExit("vLLM did not become ready in 480 s")
            state = subprocess.run([*DOCKER, "inspect", "-f", "{{.State.Running}}", name],
                                   capture_output=True, text=True).stdout.strip()
            if state != "true":
                raise SystemExit("the vLLM server exited; see vllm-server.log")
            time.sleep(5)
        rc = subprocess.run([*DOCKER, "exec", name, "python3", "-I", "-B", "/llmp/logits.py",
                             "openai", "--base", f"http://127.0.0.1:{port}", "--model",
                             "gemma4-e2b", "--prompts", "/out/prompts.json", "--top-k", "20",
                             "--engine", "vllm", "--engine-pin", IMAGES["vllm"]["source_pin"],
                             "--checkpoint", GEMMA_E2B, "--image", image("vllm"),
                             "--server-args", " ".join(["vllm", "serve", model, *server_args]),
                             "--out", "/out/vllm.jsonl"]).returncode
        if rc:
            return rc
    finally:
        with open(out / "vllm-server.log", "wb") as log:
            subprocess.run([*DOCKER, "logs", name], stdout=log, stderr=subprocess.STDOUT)
        subprocess.run([*DOCKER, "stop", "-t", "20", name], check=False)
        subprocess.run([*DOCKER, "rm", "-f", name], check=False, capture_output=True)
    return hf_then_compare(out, model)


def hf_then_compare(out: pathlib.Path, model: str) -> int:
    # transformers' default attention: its SDPA path refuses Gemma 4's audio tower.
    docker("hf", out, ["python3", "-I", "-B", "/llmp/logits_hf.py", "--model", model, "--prompts",
                       "/out/prompts.json", "--dtype", "bfloat16", "--attn", "default",
                       "--checkpoint", GEMMA_E2B, "--image", image("hf"), "--out", "/out/hf.jsonl"],
           ckpts=[GEMMA_E2B])
    return compare(out, "vllm.jsonl", "hf.jsonl", "gemma4-e2b-bounds.json", "vllm-vs-hf.json")


def smoke_exl3(out: pathlib.Path, corpus: str) -> int:
    passage_text(out, corpus)
    model = f"/ckpt/{QWEN_EXL3}"
    docker("hf", out, ["python3", "-I", "-B", "/llmp/logits_hf.py", "--tokenize", "--model", model,
                       "--text-file", "/out/passage.txt", "--id", "passage-100003-4000",
                       "--out", "/out/prompts.json"], gpu=False, ckpts=[QWEN_EXL3])
    docker("exl3", out, ["python3", "-I", "-B", "/llmp/logits_exl3.py", "--model", model,
                         "--prompts", "/out/prompts.json", "--checkpoint", QWEN_EXL3,
                         "--image", image("exl3"), "--out", "/out/exl3.jsonl"], ckpts=[QWEN_EXL3])
    return subprocess.run([sys.executable, "-B", str(HERE / "logits.py"), "ppl",
                           str(out / "exl3.jsonl")]).returncode


def smoke_tts(out: pathlib.Path, _corpus: str) -> int:
    docker("tts", out, ["python3", "-I", "-B", "/llmp/tts_smoke.py", "--out", "/out",
                        "--kokoro", f"/ckpt/{KOKORO}", "--qwen-tts", f"/ckpt/{QWEN_TTS}",
                        "--breeze", f"/ckpt/{BREEZE}"],
           ckpts=[KOKORO, QWEN_TTS, BREEZE])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("which", choices=("llm", "vllm", "exl3", "tts"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume", action="store_true",
                        help="reuse DIR and skip the arms whose dumps exist")
    parser.add_argument("--corpus", default="~/.local/share/llmp/m36-baselines/inputs/"
                                            "corpus-1facc957.md")
    args = parser.parse_args()
    out = pathlib.Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=args.resume)
    return {"llm": smoke_llm, "vllm": smoke_vllm, "exl3": smoke_exl3,
            "tts": smoke_tts}[args.which](out, args.corpus)


if __name__ == "__main__":
    raise SystemExit(main())
