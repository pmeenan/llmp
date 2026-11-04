#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Smoke synthesis in llmp-tts-reference: one sentence from each upstream TTS.

    tts_smoke.py --out DIR --kokoro DIR --qwen-tts DIR --breeze DIR

Runs Kokoro-82M (KModel and KPipeline with misaki's English G2P, voice
af_heart), Qwen3-TTS CustomVoice (Qwen3TTSModel.generate_custom_voice) and
Breeze-TTS-2 (upstream infer.py, voice design), offline, and writes each
waveform with a summary (sample rate, seconds, RMS, every sample finite) to
DIR/tts-smoke.json. A smoke shows the upstream code runs here; it is not a
golden.
"""

import argparse
import json
import math
import pathlib
import subprocess
import sys
import time

sys.dont_write_bytecode = True

TEXT = "The quick brown fox jumps over the lazy dog."


def summary(name, audio, rate, started):
    import numpy as np
    audio = np.asarray(audio, dtype=np.float64).reshape(-1)
    return {"model": name, "sample_rate": int(rate), "samples": int(audio.size),
            "seconds": audio.size / rate, "rms": float(math.sqrt(float((audio ** 2).mean()))),
            "finite": bool(np.isfinite(audio).all()), "elapsed_s": time.monotonic() - started}


def kokoro(path, out):
    import soundfile as sf
    import torch
    from kokoro import KModel, KPipeline
    started = time.monotonic()
    model = KModel(repo_id="hexgrad/Kokoro-82M", config=str(path / "config.json"),
                   model=str(path / "kokoro-v1_0.pth")).to("cuda").eval()
    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=model, device="cuda")
    chunks = [r.audio for r in pipeline(TEXT, voice=str(path / "voices" / "af_heart.pt"))]
    audio = torch.cat(chunks).cpu().numpy()
    sf.write(out / "kokoro.wav", audio, 24000)
    return summary("Kokoro-82M", audio, 24000, started)


def qwen_tts(path, out):
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel
    started = time.monotonic()
    model = Qwen3TTSModel.from_pretrained(str(path), device_map="cuda:0", dtype=torch.bfloat16,
                                          attn_implementation="sdpa")
    speakers = model.get_supported_speakers() if hasattr(model, "get_supported_speakers") else None
    speaker = sorted(speakers)[0] if speakers else "Ryan"
    torch.manual_seed(0)
    wavs, rate = model.generate_custom_voice(text=TEXT, speaker=speaker, language="English")
    sf.write(out / "qwen-tts.wav", wavs[0], rate)
    result = summary("Qwen3-TTS-12Hz-0.6B-CustomVoice", wavs[0], rate, started)
    result["speaker"] = speaker
    return result


def breeze(path, out):
    import soundfile as sf
    started = time.monotonic()
    subprocess.run([sys.executable, "-B", "/opt/breeze-tts/infer.py", str(path), "--text", TEXT,
                    "--instruction", "A calm adult narrator with a clear, even voice.",
                    "--output", str(out / "breeze.wav"), "--seed", "42"],
                   check=True, cwd="/opt/breeze-tts")
    audio, rate = sf.read(out / "breeze.wav")
    return summary("Breeze-TTS-2", audio, rate, started)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=pathlib.Path)
    parser.add_argument("--kokoro", required=True, type=pathlib.Path)
    parser.add_argument("--qwen-tts", required=True, type=pathlib.Path)
    parser.add_argument("--breeze", required=True, type=pathlib.Path)
    args = parser.parse_args()
    results = []
    for name, fn, path in (("kokoro", kokoro, args.kokoro), ("qwen-tts", qwen_tts, args.qwen_tts),
                           ("breeze", breeze, args.breeze)):
        try:
            results.append(fn(path, args.out))
        except Exception as e:  # recorded per model; the others still run
            results.append({"model": name, "error": f"{type(e).__name__}: {e}"})
        print(json.dumps(results[-1]), flush=True)
    (args.out / "tts-smoke.json").write_text(json.dumps(results, indent=1) + "\n")
    return 0 if all("error" not in r and r["finite"] and r["seconds"] > 0.5 for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
