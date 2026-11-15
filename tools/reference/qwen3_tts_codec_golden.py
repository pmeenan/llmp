#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen3-TTS 12 Hz codec decoder (code2wav) references (slice P6a), in llmp-tts-reference.

(qwen3_tts_codec_golden.sh is the driver that starts them):

    qwen3_tts_codec_golden.py codes --talker DIR --out-dir DIR
        Qwen3TTSModel (0.6B-CustomVoice, BF16, CUDA, seed 0 before each clip, the first sorted
        speaker, English) synthesizes four fixed sentences. Per clip, `<name>.codes.i32`: the
        generated codec codes as int32 little-endian [T, 16] frame-major; `<name>.json`: T,
        speaker, text, seed; `<name>.upstream.wav.f32`: upstream's own decode (chunked_decode
        through Qwen3TTSTokenizer.decode, the model's bundled speech tokenizer) for reference.
    qwen3_tts_codec_golden.py decode --tokenizer DIR --codes-dir DIR --out-dir DIR
                                     --device cpu|cuda --dtype float32|bfloat16
        Only the tokenizer's decoder, Qwen3TTSTokenizerV2Decoder.forward (not chunked_decode) on
        each codes file ([1, 16, T] -> clamp(-1, 1) wav, 1920 samples per frame at 24 kHz) to
        `<name>.wav.f32` (F32 little-endian [T * 1920]), and provenance.json.
    qwen3_tts_codec_golden.py spread --run DIR... --out-dir DIR
        The reference's own spread between decode runs, per clip and pair: waveform SNR (dB),
        max abs difference and the 80-mel log distance (24 kHz, n_fft 1024, hop 256) -> spread.json.
    qwen3_tts_codec_golden.py time --tokenizer DIR --codes-dir DIR --out-dir DIR
        The speed comparator (slice P6a-1, prereg.json "speed"): decode's forward in F32 on CUDA
        (TF32 off, as the truth), each clip 2 warm-ups then the median of 5 (synchronized), and the
        clips decoded in sequence the same way -> time.json.

Upstream's default decode (Qwen3TTSTokenizerV2Model.decode) is chunked_decode with chunk_size 300
frames and left_context_size 25: up to 300 frames (24 s) it is one forward() call.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden  # noqa: E402

TEXTS = {
    "tiny": "Hello there.",
    "short": "How are you doing today, my friend?",
    "medium": "The quick brown fox jumps over the lazy dog near the quiet river bank.",
    "long": ("When the morning light reached the valley, the farmers walked out to their fields "
             "and began the long work of the harvest."),
}
SEED = 0
CODEBOOKS = 16
SAMPLES_PER_FRAME = 1920
RATE = 24000
GENERATOR = "tools/reference/qwen3_tts_codec_golden.py"
TALKER_REPO = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice@85e237c12c027371202489a0ec509ded67b5e4b5"
TOKENIZER_REPO = "Qwen/Qwen3-TTS-Tokenizer-12Hz@7dd38ad4e9bad454aae9cd937d0cd577604fe229"


def versions():
    import torch
    import transformers
    import qwen_tts
    return {"torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "qwen_tts": getattr(qwen_tts, "__version__", "0.1.1")}


def cmd_codes(args):
    import numpy as np
    import torch
    from qwen_tts import Qwen3TTSModel
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = Qwen3TTSModel.from_pretrained(args.talker, device_map="cuda:0", dtype=torch.bfloat16,
                                          attn_implementation="sdpa")
    speaker = sorted(model.get_supported_speakers())[0]
    captured = []
    inner = model.model.generate

    def spy(*a, **k):
        result = inner(*a, **k)
        captured.append([c.detach().cpu().numpy().astype("<i4") for c in result[0]])
        return result
    model.model.generate = spy
    outputs = []
    for name, text in TEXTS.items():
        captured.clear()
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        wavs, rate = model.generate_custom_voice(text=text, speaker=speaker, language="English")
        codes = captured[0][0]
        if codes.ndim != 2 or codes.shape[1] != CODEBOOKS:
            raise SystemExit(f"{name}: codes {codes.shape}, not [T, {CODEBOOKS}]")
        (out / f"{name}.codes.i32").write_bytes(np.ascontiguousarray(codes, dtype="<i4").tobytes())
        wav = np.asarray(wavs[0], dtype="<f4")
        (out / f"{name}.upstream.wav.f32").write_bytes(wav.tobytes())
        (out / f"{name}.json").write_text(json.dumps(
            {"name": name, "frames": int(codes.shape[0]), "speaker": speaker, "language": "English",
             "text": text, "seed": SEED, "sample_rate": int(rate),
             "upstream_samples": int(wav.size), "code_min": int(codes.min()),
             "code_max": int(codes.max())}, indent=1) + "\n")
        outputs += [f"{name}.codes.i32", f"{name}.json", f"{name}.upstream.wav.f32"]
        print(f"{name}: T={codes.shape[0]} upstream samples={wav.size}", flush=True)
    ckpt = golden.archive_files(args.hf_root, TALKER_REPO, [
        "config.json", "generation_config.json", "model.safetensors", "tokenizer_config.json",
        "vocab.json", "merges.txt", "preprocessor_config.json"],
        verify_bytes=("config.json", "generation_config.json"))
    golden.write_provenance(
        out, generator=GENERATOR, command=args.command, image=args.image,
        source_pin="qwen-tts==0.1.1 (llmp-tts-reference:20261103): Qwen3TTSModel.generate_custom_voice",
        checkpoints=[ckpt], outputs=outputs,
        extra={"versions": versions(), "speaker": speaker, "seed": SEED, "dtype": "bfloat16",
               "texts": TEXTS})


def cmd_decode(args):
    import numpy as np
    import torch
    from qwen_tts import Qwen3TTSTokenizer
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    tf32 = {}
    if args.dtype == "float32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    tf32 = {"cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision()}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = Qwen3TTSTokenizer.from_pretrained(args.tokenizer, dtype=dtype)
    tok.model.to(args.device).eval()
    decoder = tok.model.decoder
    if next(decoder.parameters()).dtype != dtype:
        raise SystemExit(f"decoder dtype {next(decoder.parameters()).dtype}, wanted {dtype}")
    outputs, clips = [], {}
    for path in sorted(Path(args.codes_dir).glob("*.codes.i32")):
        name = path.name[:-len(".codes.i32")]
        codes = np.frombuffer(path.read_bytes(), dtype="<i4").reshape(-1, CODEBOOKS)
        t = torch.from_numpy(codes.astype("int64")).t().unsqueeze(0).to(args.device)
        with torch.inference_mode():
            wav = decoder(t)  # forward(), one call; not chunked_decode
            chunked = decoder.chunked_decode(t)
        wav = wav.float().cpu().numpy().reshape(-1)
        if wav.size != codes.shape[0] * SAMPLES_PER_FRAME:
            raise SystemExit(f"{name}: {wav.size} samples for {codes.shape[0]} frames")
        chunk_diff = float(np.abs(wav - chunked.float().cpu().numpy().reshape(-1)).max())
        (out / f"{name}.wav.f32").write_bytes(wav.astype("<f4").tobytes())
        outputs.append(f"{name}.wav.f32")
        clips[name] = {"frames": int(codes.shape[0]), "samples": int(wav.size),
                       "peak": float(np.abs(wav).max()), "finite": bool(np.isfinite(wav).all()),
                       "max_abs_diff_vs_chunked_decode": chunk_diff}
        print(f"{name}: T={codes.shape[0]} peak={clips[name]['peak']:.4f}", flush=True)
    ckpt = golden.archive_files(args.hf_root, TOKENIZER_REPO,
                                ["config.json", "model.safetensors", "preprocessor_config.json"],
                                verify_bytes=("config.json",))
    inputs = {p.name: golden.sha256_file(p) for p in sorted(Path(args.codes_dir).glob("*.codes.i32"))}
    golden.write_provenance(
        out, generator=GENERATOR, command=args.command, image=args.image,
        source_pin="qwen-tts==0.1.1 (llmp-tts-reference:20261103): Qwen3TTSTokenizerV2Decoder.forward",
        checkpoints=[ckpt], outputs=outputs, inputs=inputs,
        extra={"versions": versions(), "device": args.device, "dtype": args.dtype, "tf32": tf32,
               "clips": clips,
               "upstream_default_decode": "chunked_decode(chunk_size=300, left_context_size=25)"})


def cmd_time(args):
    import statistics
    import time
    import numpy as np
    import torch
    from qwen_tts import Qwen3TTSTokenizer
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    tok = Qwen3TTSTokenizer.from_pretrained(args.tokenizer, dtype=torch.float32)
    tok.model.to("cuda").eval()
    decoder = tok.model.decoder
    clips = {}
    for path in sorted(Path(args.codes_dir).glob("*.codes.i32")):
        codes = np.frombuffer(path.read_bytes(), dtype="<i4").reshape(-1, CODEBOOKS)
        clips[path.name[:-len(".codes.i32")]] = (
            torch.from_numpy(codes.astype("int64")).t().unsqueeze(0).to("cuda"))

    def timed(run):
        ms = []
        for i in range(7):
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                run()
            torch.cuda.synchronize()
            if i >= 2:
                ms.append((time.perf_counter() - start) * 1000.0)
        return statistics.median(ms)
    result = {"format": "llmp-qwen3-tts-codec-time/1", "versions": versions(),
              "warmups": 2, "timed": 5, "statistic": "median", "unit": "ms",
              "c1": {name: timed(lambda t=t: decoder(t).cpu()) for name, t in clips.items()}}
    result["sequence"] = timed(lambda: [decoder(t).cpu() for t in clips.values()])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "time.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


def read_f32(path):
    import numpy as np
    return np.frombuffer(Path(path).read_bytes(), dtype="<f4").astype("float64")


def cmd_spread(args):
    import itertools
    import librosa
    import numpy as np
    runs = [Path(r) for r in args.run]
    names = sorted(p.name[:-len(".wav.f32")] for p in runs[0].glob("*.wav.f32"))

    def logmel(x):
        mel = librosa.feature.melspectrogram(y=x.astype("float32"), sr=RATE, n_fft=1024,
                                             hop_length=256, n_mels=80)
        return np.log10(mel.astype("float64") + 1e-5)
    pairs = {}
    for a, b in itertools.combinations(runs, 2):
        key = f"{a.name}__{b.name}"
        pairs[key] = {}
        for name in names:
            x, y = read_f32(a / f"{name}.wav.f32"), read_f32(b / f"{name}.wav.f32")
            err = float(((x - y) ** 2).sum())
            snr = float("inf") if err == 0 else float(10 * np.log10((x ** 2).sum() / err))
            pairs[key][name] = {"samples": int(x.size), "snr_db": snr,
                                "max_abs_diff": float(np.abs(x - y).max()),
                                "log_mel_distance": float(np.abs(logmel(x) - logmel(y)).mean())}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "spread.json").write_text(json.dumps(
        {"format": "llmp-qwen3-tts-codec-spread/1", "runs": [r.name for r in runs],
         "mel": {"sr": RATE, "n_fft": 1024, "hop": 256, "n_mels": 80, "floor": 1e-5, "log": "log10"},
         "pairs": pairs}, indent=1, sort_keys=True) + "\n")
    for key, clips in pairs.items():
        for name, m in clips.items():
            print(f"{key} {name}: snr {m['snr_db']:.2f} dB, max {m['max_abs_diff']:.3e}, "
                  f"mel {m['log_mel_distance']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("codes", "decode", "spread", "time"):
        p = sub.add_parser(mode)
        p.add_argument("--out-dir", required=True)
        p.add_argument("--hf-root", default="/archive")
        p.add_argument("--image", default="")
        p.add_argument("--command", default="")
        if mode == "codes":
            p.add_argument("--talker", required=True)
        if mode in ("decode", "time"):
            p.add_argument("--tokenizer", required=True)
            p.add_argument("--codes-dir", required=True)
        if mode == "decode":
            p.add_argument("--device", choices=("cpu", "cuda"), required=True)
            p.add_argument("--dtype", choices=("float32", "bfloat16"), required=True)
        if mode == "spread":
            p.add_argument("--run", nargs="+", required=True)
    args = parser.parse_args()
    {"codes": cmd_codes, "decode": cmd_decode, "spread": cmd_spread,
     "time": cmd_time}[args.mode](args)


if __name__ == "__main__":
    main()
