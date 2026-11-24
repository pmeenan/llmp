#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference HF transformers run for openai/whisper-large-v3-turbo (slice WH)."""

import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def read_wav_mono_f32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width {sw} in {path}")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return data, sr


def resample_linear_or_fft(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return wav
    try:
        import scipy.signal

        return scipy.signal.resample_poly(wav, dst_sr, src_sr).astype(np.float32)
    except ImportError:
        n_out = int(round(len(wav) * dst_sr / src_sr))
        x_old = np.linspace(0.0, 1.0, len(wav), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.interp(x_new, x_old, wav).astype(np.float32)


def main() -> None:
    model_dir = "/model"
    inputs_dir = Path("/inputs")
    proc = WhisperProcessor.from_pretrained(model_dir)
    model = (
        WhisperForConditionalGeneration.from_pretrained(
            model_dir, torch_dtype=torch.float16
        )
        .cuda()
        .eval()
    )
    print(f"transformers={transformers.__version__} torch={torch.__version__}")

    clips = [
        "lights.wav",
        "library.wav",
        "library.48k.wav",
        "forecast.wav",
        "garden.wav",
        "garden+forecast.wav",
    ]
    if "--warmup" in sys.argv:
        w0, sr0 = read_wav_mono_f32(inputs_dir / clips[0])
        w0 = resample_linear_or_fft(w0, sr0, 16000)
        f0 = proc(w0, sampling_rate=16000, return_tensors="pt").input_features.to(
            "cuda", dtype=torch.float16
        )
        with torch.no_grad():
            _ = model.generate(
                f0, language="en", task="transcribe", do_sample=False, num_beams=1
            )
        torch.cuda.synchronize()
    results = []
    for name in clips:
        wav, sr = read_wav_mono_f32(inputs_dir / name)
        t0 = time.perf_counter()
        wav = resample_linear_or_fft(wav, sr, 16000)
        texts = []
        for start in range(0, len(wav), 480000):
            chunk = wav[start : start + 480000]
            feats = proc(
                chunk, sampling_rate=16000, return_tensors="pt"
            ).input_features.to("cuda", dtype=torch.float16)
            with torch.no_grad():
                ids = model.generate(
                    feats,
                    language="en",
                    task="transcribe",
                    do_sample=False,
                    num_beams=1,
                )
            texts.append(proc.batch_decode(ids, skip_special_tokens=True)[0].strip())
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        full = " ".join(texts)
        print(f"HF_REF {name} ({dt:.3f}s): {full}")
        results.append({"file": name, "seconds": round(dt, 4), "text": full})
    if "--c2" in sys.argv:
        c2_names = ["lights.wav", "library.wav"]
        c2_raw = [read_wav_mono_f32(inputs_dir / n) for n in c2_names]
        # Warm C2 batch shape once.
        w_chunks = [resample_linear_or_fft(w, sr, 16000)[:480000] for w, sr in c2_raw]
        w_feats = proc(w_chunks, sampling_rate=16000, return_tensors="pt").input_features.to(
            "cuda", dtype=torch.float16
        )
        with torch.no_grad():
            _ = model.generate(
                w_feats, language="en", task="transcribe", do_sample=False, num_beams=1
            )
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        chunks = [resample_linear_or_fft(w, sr, 16000)[:480000] for w, sr in c2_raw]
        feats = proc(chunks, sampling_rate=16000, return_tensors="pt").input_features.to(
            "cuda", dtype=torch.float16
        )
        with torch.no_grad():
            ids = model.generate(
                feats, language="en", task="transcribe", do_sample=False, num_beams=1
            )
        decoded = [s.strip() for s in proc.batch_decode(ids, skip_special_tokens=True)]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        print(f"HF_REF c2_lights+library ({dt:.3f}s): [0]={decoded[0]} | [1]={decoded[1]}")
        results.append({"file": "c2_lights+library", "seconds": round(dt, 4), "text": " | ".join(decoded)})
    print("JSON:" + json.dumps(results))


if __name__ == "__main__":
    main()
