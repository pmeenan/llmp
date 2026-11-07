#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice P4's pre-registered bounds, from the references alone.

    bounds_audio.py --f32 DIR --bf16 DIR --cpu DIR --resample DIR [--mtmd LABEL=DIR]...
                    --out FILE

Written before any native run, from the references' own runs
(tools/reference/audio_gemma4_golden.py):

- encoder: the truth is transformers' audio tower and embedder in F32 on
  the release's weights (--f32, the golden); the bound on each clip's
  window is that truth's own precision spread there, its BF16 forward
  (--bf16, the same features) against its F32 one: relative RMS over the
  window's rows and the least row cosine, once. A native run feeds the
  tower the golden's features, so the gate compares the towers alone; the
  served path (our WAV decode and log-mel features, and for the 24 kHz
  clips our resampler as well) is held to the same bound.
- features: our log-mel front end against transformers'
  Gemma4AudioFeatureExtractor (F64 numpy arithmetic, F32 output): the same
  frames, and every value within 1e-4 (a judgment bound: the values lie in
  about [-7, 6], an F32 ulp there is under 5e-7, and both compute in F64).
- resampler: ours against soxr (VHQ) on each source, within soxr's own
  distance to a second reference resampler (scipy's resample_poly), the
  relative RMS over the whole output, once; the same sample count as soxr.
- Printed beside (not gating): transformers' CPU F32 run against its CUDA
  F32 run, and llama.cpp mtmd's rows against the truth.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    """a against the reference b, [rows, width] each."""
    if a.shape != b.shape:
        raise SystemExit(f"shapes differ: {a.shape} {b.shape}")
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    rel = math.sqrt(float(((a - b) ** 2).sum()) / float((b ** 2).sum()))
    cos = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return {"rel_rms": rel, "min_row_cosine": float(cos.min()), "rows": int(a.shape[0])}


def encode_rows(run: Path):
    s = json.loads((run / "settings.json").read_text())
    out = {}
    for i, clip in enumerate(s["clips"]):
        for w, window in enumerate(clip["windows"]):
            data = np.frombuffer((run / f"embd.{i}.{w}.f32").read_bytes(), "<f4")
            out[f"{clip['clip']}#{w}"] = data.reshape(window["tokens"], s["n_embd"])
    return s, out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--f32", required=True)
    p.add_argument("--bf16", required=True)
    p.add_argument("--cpu", required=True)
    p.add_argument("--resample", required=True)
    p.add_argument("--mtmd", action="append", default=[])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    s32, f32 = encode_rows(Path(a.f32))
    s16, bf16 = encode_rows(Path(a.bf16))
    _, cpu = encode_rows(Path(a.cpu))
    if s32["dtype"] != "float32" or s16["dtype"] != "bfloat16":
        raise SystemExit("the runs are not F32 and BF16")
    for i, clip in enumerate(s32["clips"]):
        for w, _ in enumerate(clip["windows"]):
            if (Path(a.f32) / f"features.{i}.{w}.f32").read_bytes() != (
                    Path(a.bf16) / f"features.{i}.{w}.f32").read_bytes():
                raise SystemExit(f"clip {i} window {w}: the runs fed other features")
    encoder = {key: compare(bf16[key], f32[key]) for key in f32}
    beside = {"hf_cpu_vs_cuda": {key: compare(cpu[key], f32[key]) for key in f32}}
    for spec in a.mtmd:
        label, run = spec.split("=", 1)
        s = json.loads((Path(run) / "settings.json").read_text().strip().splitlines()[-1])
        media = [c for c in s["chunks"] if c.get("type") != "text"]
        rows = {}
        for k, chunk in enumerate(media):
            data = np.frombuffer((Path(run) / f"embd.{k}.f32").read_bytes(), "<f4")
            rows[k] = data.reshape(-1, s["n_embd"])
        record = {}
        # One chunk a clip when mtmd does not split; compare where it lines up.
        keys = [k for k in f32 if k.endswith("#0") and "+" not in k]
        for k, key in enumerate(keys):
            if k in rows and rows[k].shape == f32[key].shape:
                record[key] = compare(rows[k], f32[key])
            elif k in rows:
                record[key] = {"rows": int(rows[k].shape[0]), "truth_rows": int(f32[key].shape[0])}
        beside[f"mtmd_{label}"] = record
    rs = json.loads((Path(a.resample) / "settings.json").read_text())
    resampler = {}
    for source in rs["sources"]:
        i = source["index"]
        soxr = np.frombuffer((Path(a.resample) / f"{i}.soxr.f64").read_bytes(), "<f8")
        poly = np.frombuffer((Path(a.resample) / f"{i}.poly.f64").read_bytes(), "<f8")
        n = min(len(soxr), len(poly))
        rel = math.sqrt(float(((poly[:n] - soxr[:n]) ** 2).sum()) / float((soxr[:n] ** 2).sum()))
        resampler[source["name"]] = {"rate": source["rate"], "samples": int(len(soxr)),
                                     "max_rel_rms": rel}
    out = {
        "format": "llmp-p4-bounds/1",
        "rule": "Written before" + __doc__.split("Written before", 1)[1].rstrip(),
        "encoder": {"experiment": "m35-p4-audio-hf", "file": "audio_hf.safetensors",
                    "truth": "f32", "windows": encoder},
        "features": {"max_abs": 1e-4},
        "resampler": resampler,
        "beside": beside,
    }
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
