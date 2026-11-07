#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice P4's audio references: clips, a reference resampler and Gemma 4's audio tower.

Every mode runs offline inside a pinned reference image
(audio_gemma4_golden.sh is the driver that starts them):

    audio_gemma4_golden.py clips --kokoro DIR --out-dir DIR
        (llmp-tts-reference) Kokoro-82M (voice af_heart) speaks each text of
        CLIPS; each clip is written at Kokoro's 24 kHz as <name>.24k.wav and
        resampled to 16 kHz by soxr (VHQ) as <name>.wav, both 16-bit PCM
        mono, with transcripts.json (each clip's text, its ground truth).

    audio_gemma4_golden.py resample --input WAV... --out-dir DIR
        (llmp-tts-reference) the reference resampler: each input (any rate,
        any channel count) read by soundfile as float64, downmixed by the
        mean of its channels (librosa.to_mono's), and resampled to 16 kHz
        by soxr.resample(..., quality="VHQ") and by scipy.signal.
        resample_poly (a Kaiser-windowed polyphase filter); also four
        synthetic signals (SIGNALS: sine sweeps and tones at 8, 22.05,
        44.1 and 48 kHz) written as their own source F64 and resampled.
        Writes <i>.source.f64 / <i>.soxr.f64 / <i>.poly.f64 and
        settings.json.

    audio_gemma4_golden.py resample16 --input WAV... --out-dir DIR
        (llmp-tts-reference) each 24 kHz clip at 16 kHz by three reference
        resamplers (soxr VHQ and HQ, scipy's resample_poly), F32 samples
        <clip>.<resampler>.f32 (the resampler gate's v2 truth spread).

    audio_gemma4_golden.py encode --model-dir DIR --input WAV[+WAV]... --out-dir DIR
                                  [--device cuda|cpu] [--dtype float32|bfloat16]
        (llmp-hf-reference) transformers' Gemma4AudioFeatureExtractor on each
        clip's 16 kHz samples (soundfile's int16 / 32768), each clip split
        into 30 s windows (480,000 samples, the extractor's max_length) the
        way llmpalooza windows long audio, each window its own call; then
        Gemma4AudioModel and the audio Gemma4MultimodalEmbedder
        (models/gemma4/modeling_gemma4.py) on the archived release's
        model.audio_tower.* and model.embed_audio.* weights (BF16 read as
        F32, or kept BF16 with --dtype bfloat16, its own precision spread).
        Writes features.<i>.<w>.f32 (F32 [frames, 128], the valid frames),
        embd.<i>.<w>.f32 (F32 [tokens, 2560], the rows the encoder's mask
        keeps) and settings.json.

    audio_gemma4_golden.py pack --run DIR [--run DIR]... --out-dir DIR ...
        A golden (safetensors, F32) of runs' arrays with provenance.json
        (tools/reference/golden.py).
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True

RATE = 16000
WINDOW = 480000  # 30 s: Gemma4AudioFeatureExtractor's max_length, the encoder's window

# The clips' texts (written for this slice; their ground-truth transcripts).
CLIPS = [
    ("lights", "Please turn off the kitchen lights before you go to bed tonight."),
    ("library", "The library opens at nine in the morning on weekdays. Visitors can borrow "
                "up to five books at a time, and returns are due within three weeks."),
    ("forecast", "Tomorrow will start cloudy with a light breeze from the west. By the "
                 "afternoon the sun should break through, and temperatures will reach "
                 "about twenty two degrees. Expect a few showers in the evening, so keep "
                 "an umbrella close if you plan to walk home."),
    ("garden", "Every spring my grandmother planted tomatoes, beans and sunflowers along "
               "the back fence. She kept a small notebook where she wrote down the date "
               "of each planting, how much rain had fallen that week, and which seeds "
               "had come up first. Years later, when we found the notebook in a drawer, "
               "it read like a diary of the weather and of her patience. We still plant "
               "the same three crops in the same order, and we still argue about whether "
               "the sunflowers should go on the left or the right of the gate."),
]

# Synthetic resampler inputs: (name, rate, seconds, kind).
SIGNALS = [
    ("sweep8k", 8000, 2.0, "sweep"),
    ("sweep22k", 22050, 2.0, "sweep"),
    ("tones44k", 44100, 2.0, "tones"),
    ("sweep48k", 48000, 2.0, "sweep"),
]


def write_wav16(path: Path, samples, rate: int) -> None:
    import numpy as np
    pcm = np.clip(np.round(np.asarray(samples, dtype=np.float64) * 32767.0), -32768, 32767)
    data = pcm.astype("<i2").tobytes()
    header = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack(
        "<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) + b"data" + struct.pack("<I", len(data))
    path.write_bytes(header + data)


def run_clips(args) -> int:
    import numpy as np
    import soxr
    import torch
    from kokoro import KModel, KPipeline
    path = Path(args.kokoro)
    torch.manual_seed(0)
    model = KModel(repo_id="hexgrad/Kokoro-82M", config=str(path / "config.json"),
                   model=str(path / "kokoro-v1_0.pth")).to(args.device).eval()
    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=model,
                         device=args.device)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for name, text in CLIPS:
        chunks = [r.audio for r in pipeline(text, voice=str(path / "voices" / "af_heart.pt"))]
        audio = torch.cat(chunks).cpu().numpy().astype(np.float64)
        peak = float(np.abs(audio).max())
        if peak > 0.95:  # headroom for the 16-bit files
            audio *= 0.95 / peak
        write_wav16(out / f"{name}.24k.wav", audio, 24000)
        # The 16 kHz clip from the 24 kHz file's own 16-bit samples.
        pcm = np.frombuffer((out / f"{name}.24k.wav").read_bytes()[44:], dtype="<i2")
        down = soxr.resample(pcm.astype(np.float64) / 32768.0, 24000, RATE, quality="VHQ")
        write_wav16(out / f"{name}.wav", down, RATE)
        records.append({"name": name, "text": text, "seconds_24k": len(pcm) / 24000,
                        "samples_16k": int(len(down))})
    (out / "transcripts.json").write_text(json.dumps(
        {"voice": "af_heart", "model": "hexgrad/Kokoro-82M", "clips": records},
        indent=1, sort_keys=True) + "\n")
    print(json.dumps(records))
    return 0


def synthetic(kind: str, rate: int, seconds: float):
    import numpy as np
    t = np.arange(int(round(rate * seconds)), dtype=np.float64) / rate
    if kind == "sweep":
        # A logarithmic sweep from 50 Hz to just under the source's Nyquist.
        f0, f1 = 50.0, 0.45 * rate
        k = np.log(f1 / f0) / seconds
        return 0.5 * np.sin(2 * np.pi * f0 * (np.exp(k * t) - 1) / k)
    # Tones inside and above the 8 kHz target band.
    return sum(0.15 * np.sin(2 * np.pi * f * t) for f in (440.0, 3000.0, 7500.0, 9000.0, 15000.0))


def run_resample(args) -> int:
    import math
    import numpy as np
    import scipy
    import scipy.signal
    import soundfile as sf
    import soxr
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    sources = []
    for path in args.input:
        data, rate = sf.read(path, dtype="float64", always_2d=True)
        sources.append((Path(path).name, data.mean(axis=1), int(rate)))
    for name, rate, seconds, kind in SIGNALS:
        sources.append((name, synthetic(kind, rate, seconds), rate))
    for i, (name, x, rate) in enumerate(sources):
        x = np.ascontiguousarray(x, dtype=np.float64)
        ref = soxr.resample(x, rate, RATE, quality="VHQ")
        g = math.gcd(rate, RATE)
        poly = scipy.signal.resample_poly(x, RATE // g, rate // g)
        (out / f"{i}.source.f64").write_bytes(x.astype("<f8").tobytes())
        (out / f"{i}.soxr.f64").write_bytes(np.asarray(ref, "<f8").tobytes())
        (out / f"{i}.poly.f64").write_bytes(np.asarray(poly, "<f8").tobytes())
        records.append({"index": i, "name": name, "rate": rate, "samples": int(x.size),
                        "soxr_samples": int(len(ref)), "poly_samples": int(len(poly))})
    settings = {"generator": "tools/reference/audio_gemma4_golden.py", "mode": "resample",
                "soxr": soxr.__version__, "scipy": scipy.__version__,
                "soundfile": sf.__version__, "target_rate": RATE, "sources": records}
    (out / "settings.json").write_text(json.dumps(settings, sort_keys=True) + "\n")
    print(json.dumps(settings, sort_keys=True))
    return 0


def run_resample16(args) -> int:
    """Each 24 kHz clip at 16 kHz by three reference resamplers, F32 samples."""
    import math
    import numpy as np
    import scipy.signal
    import soundfile as sf
    import soxr
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for path in args.input:
        x, rate = sf.read(path, dtype="float64", always_2d=True)
        x = x.mean(axis=1)
        g = math.gcd(int(rate), RATE)
        name = Path(path).name.replace(".24k.wav", "")
        for kind, y in (("soxr_vhq", soxr.resample(x, rate, RATE, quality="VHQ")),
                        ("soxr_hq", soxr.resample(x, rate, RATE, quality="HQ")),
                        ("poly", scipy.signal.resample_poly(x, RATE // g, int(rate) // g))):
            np.asarray(y, "<f4").tofile(out / f"{name}.{kind}.f32")
            records.append({"clip": name, "resampler": kind, "samples": int(len(y))})
    (out / "settings.json").write_text(json.dumps({"mode": "resample16", "soxr": soxr.__version__,
                                                   "outputs": records}, sort_keys=True) + "\n")
    print(json.dumps(records))
    return 0


def load_tower(model_dir: Path, device: str, dtype: str):
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.gemma4 import modeling_gemma4 as m
    config = AutoConfig.from_pretrained(model_dir)
    audio_config = config.audio_config
    audio_config._attn_implementation = "eager"
    tower = m.Gemma4AudioModel(audio_config)
    embed = m.Gemma4MultimodalEmbedder(audio_config, config.text_config)
    state_t, state_e = {}, {}
    with safe_open(model_dir / "model.safetensors", framework="pt") as f:
        for name in f.keys():
            for prefix, into in (("model.audio_tower.", state_t), ("model.embed_audio.", state_e)):
                if name.startswith(prefix):
                    into[name[len(prefix):]] = f.get_tensor(name).float()
    for module, state in ((tower, state_t), (embed, state_e)):
        missing, unexpected = module.load_state_dict(state, strict=False)
        missing = [k for k in missing if "inv_timescales" not in k and "softcap" not in k]
        if missing or unexpected:
            raise SystemExit(f"weights differ: missing {missing}, unexpected {unexpected}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    kind = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
    return torch, tower.to(kind).to(device).eval(), embed.to(kind).to(device).eval(), kind


def run_encode(args) -> int:
    import wave
    import numpy as np
    from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
    model_dir = Path(args.model_dir)
    processor = json.loads((model_dir / "processor_config.json").read_text())
    fe_config = dict(processor["feature_extractor"])
    fe_config.pop("feature_extractor_type", None)
    extractor = Gemma4AudioFeatureExtractor(**fe_config)
    torch, tower, embed, kind = load_tower(model_dir, args.device, args.dtype)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for i, path in enumerate(args.input):
        # A path "A+B" is clip A, half a second of silence and clip B (a clip
        # longer than one window without another file).
        parts = []
        for k, part in enumerate(path.split("+")):
            if part.endswith(".f32"):  # 16 kHz F32 samples (resample16's)
                parts.append(np.fromfile(part, dtype="<f4").astype(np.float64))
                continue
            with wave.open(part, "rb") as w:
                if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
                    raise SystemExit(f"{part}: not 16 kHz 16-bit mono")
                pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
            if k:
                parts.append(np.zeros(RATE // 2))
            parts.append(pcm.astype(np.float64) / 32768.0)
        samples = np.concatenate(parts).astype(np.float32)
        windows = []
        for w, start in enumerate(range(0, len(samples), WINDOW)):
            piece = samples[start:start + WINDOW]
            batch = extractor([piece], return_tensors="pt")
            features = batch["input_features"]
            mask = batch["input_features_mask"]
            valid = int(mask[0].sum())
            (out / f"features.{i}.{w}.f32").write_bytes(
                features[0, :valid].numpy().astype("<f4").tobytes())
            with torch.no_grad():
                encoded = tower(features.to(args.device, kind), mask.to(args.device),
                                return_dict=True)
                rows = embed(inputs_embeds=encoded.last_hidden_state)
                keep = encoded.attention_mask[0].to(rows.device)
                rows = rows[0][keep].float().cpu().contiguous()
            (out / f"embd.{i}.{w}.f32").write_bytes(rows.numpy().astype("<f4").tobytes())
            windows.append({"start": start, "samples": int(len(piece)), "frames": valid,
                            "padded_frames": int(features.shape[1]),
                            "tokens": int(rows.shape[0])})
        records.append({"clip": "+".join(Path(p).name for p in path.split("+")), "samples": int(len(samples)), "windows": windows})
    import transformers
    settings = {"generator": "tools/reference/audio_gemma4_golden.py", "mode": "encode",
                "transformers": transformers.__version__, "torch": torch.__version__,
                "device": args.device, "dtype": args.dtype, "n_embd": embed.text_hidden_size,
                "feature_extractor": fe_config, "window_samples": WINDOW, "clips": records}
    (out / "settings.json").write_text(json.dumps(settings, sort_keys=True) + "\n")
    print(json.dumps(settings, sort_keys=True))
    return 0


def write_safetensors(path: Path, tensors: dict) -> None:
    header, blobs, offset = {}, [], 0
    for name in sorted(tensors):
        shape, data = tensors[name]
        header[name] = {"dtype": "F32", "shape": list(shape),
                        "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * ((8 - len(text) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        for blob in blobs:
            f.write(blob)


def run_pack(args) -> int:
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import golden
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors, settings = {}, {}
    for spec in args.run:
        label, run = spec.split("=", 1)
        run = Path(run)
        # llamacpp_mtmd_vision's stdout: its last line is its settings.
        s = json.loads((run / "settings.json").read_text().strip().splitlines()[-1])
        settings[label] = s
        if "mode" not in s:
            # mtmd: each media chunk's rows in order (embd.<k>.f32).
            media = [c for c in s["chunks"] if c.get("type") != "text"]
            for k, chunk in enumerate(media):
                rows = int(chunk.get("rows", chunk.get("tokens", 0)))
                data = (run / f"embd.{k}.f32").read_bytes()
                if len(data) != 4 * s["n_embd"] * rows:
                    raise SystemExit(f"{run}: embd.{k} has {len(data)} bytes")
                tensors[f"{label}.embd.{k}"] = ((rows, s["n_embd"]), data)
        elif s["mode"] == "encode":
            for i, clip in enumerate(s["clips"]):
                for w, window in enumerate(clip["windows"]):
                    for what, width, count in (("features", 128, window["frames"]),
                                               ("embd", s["n_embd"], window["tokens"])):
                        data = (run / f"{what}.{i}.{w}.f32").read_bytes()
                        if len(data) != 4 * width * count:
                            raise SystemExit(f"{run}: {what}.{i}.{w} has {len(data)} bytes")
                        tensors[f"{label}.{what}.{i}.{w}"] = ((count, width), data)
        else:
            for source in s["sources"]:
                i = source["index"]
                for what in ("source", "soxr", "poly"):
                    values = np.frombuffer((run / f"{i}.{what}.f64").read_bytes(), "<f8")
                    tensors[f"{label}.{what}.{i}"] = ((values.size,),
                                                     values.astype("<f4").tobytes())
    write_safetensors(out / args.golden, tensors)
    (out / "settings.json").write_text(json.dumps(settings, indent=1, sort_keys=True) + "\n")
    checkpoints = []
    if args.repo:
        checkpoints.append(golden.archive_files(args.hf_root, args.repo, args.files,
                                                verify_bytes=tuple(args.verify)))
    inputs = {}
    for path in args.inputs:
        inputs[f"{args.inputs_repo_dir}/{Path(path).name}"] = golden.sha256_file(Path(path))
    golden.write_provenance(out, generator="tools/reference/audio_gemma4_golden.py",
                            command=args.command, image=args.image, source_pin=args.source_pin,
                            checkpoints=checkpoints, outputs=[args.golden, "settings.json"],
                            inputs=inputs or None)
    print(json.dumps({"golden": args.golden, "tensors": len(tensors)}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("clips")
    p.add_argument("--kokoro", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default="cuda")
    p = sub.add_parser("resample")
    p.add_argument("--input", nargs="*", default=[])
    p.add_argument("--out-dir", required=True)
    p = sub.add_parser("resample16")
    p.add_argument("--input", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    p = sub.add_parser("encode")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--input", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p = sub.add_parser("pack")
    p.add_argument("--run", action="append", required=True, help="LABEL=DIR")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--golden", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--source-pin", required=True)
    p.add_argument("--command", required=True)
    p.add_argument("--repo", default="")
    p.add_argument("--files", nargs="*", default=[])
    p.add_argument("--verify", nargs="*", default=[])
    p.add_argument("--hf-root", default="")
    p.add_argument("--inputs", nargs="*", default=[])
    p.add_argument("--inputs-repo-dir", default="docs/experiments/m35-p4-audio/inputs")
    args = parser.parse_args()
    return {"clips": run_clips, "resample": run_resample, "resample16": run_resample16,
            "encode": run_encode,
            "pack": run_pack}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
