# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent reference for llmpalooza's FFmpeg-based media decoders (MediaIn).

Runs in the pinned llmp-media-reference image (images/media): Pillow (its
wheel's libwebp/libavif/libtiff/openjpeg), pillow-heif (libheif) and soundfile
(libsndfile) decode; PyAV's bundled FFmpeg only ENCODES fixtures (and decodes
AAC, which no other reference here reads: that golden is marked as FFmpeg's).

    media_golden.py inputs --out-dir DIR
    media_golden.py golden --inputs DIR --out-dir DIR [--container T] [--command T]

``inputs`` writes DIR/images, DIR/audio, DIR/video and DIR/inputs.json
(deterministic synthetic signals from fixed seeds; every file is small).
``golden`` writes DIR/<name>.rgb (raw RGB8, first frame, EXIF/irot applied) and
DIR/<name>.f32 (little-endian float32 mono, channels averaged), plus
DIR/index.json (sizes, SHA-256 of the raw bytes, which decoder produced each,
library versions).
"""

from __future__ import annotations

import argparse
import hashlib
from fractions import Fraction
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, features

SEED = 20261114
SIZES = {"": (96, 64), "-odd": (77, 51)}
IMAGE_EXT = {".png", ".jpg", ".webp", ".heic", ".avif", ".gif", ".tiff", ".bmp"}
REFUSE_EXT = {".jp2", ".ico", ".ppm"}
AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def photo(width: int, height: int, seed: int) -> np.ndarray:
    """A photo-like RGB8 pattern: gradients, hard edges, a disc and noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    r = 255 * x / max(width - 1, 1)
    g = 255 * y / max(height - 1, 1)
    b = 128 + 100 * np.sin(2 * np.pi * (x / width * 2 + y / height))
    img = np.stack([r, g, b], axis=-1)
    img[height // 4:height // 2, width // 8:width // 3] = (230, 30, 40)       # hard-edged block
    img[:, width * 2 // 3:width * 2 // 3 + 2] = (10, 10, 10)                   # thin line
    disc = (x - width * 0.6) ** 2 + (y - height * 0.65) ** 2 < (min(width, height) * 0.22) ** 2
    img[disc] = (240, 220, 40)
    img += rng.normal(0, 6, img.shape).astype(np.float32)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def write(path: Path, data: bytes, entries: list, note: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    entries.append({"file": f"{path.parent.name}/{path.name}", "bytes": len(data),
                    "sha256": sha256(data), "note": note})


def heic_bytes(im: Image.Image, **info) -> bytes:
    """HEIC via pillow-heif directly (its opener is never registered, so Pillow keeps its own AVIF)."""
    import pillow_heif
    b = io.BytesIO()
    he = pillow_heif.from_pillow(im)
    he.info.update(info)
    he.save(b, quality=80)
    return b.getvalue()


def save_bytes(im: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    im.save(buf, fmt, **kw)
    return buf.getvalue()


def make_images(out: Path, entries: list, skipped: list) -> None:
    d = out / "images"
    for suffix, (w, h) in SIZES.items():
        arr = photo(w, h, SEED + (1 if suffix else 0))
        im = Image.fromarray(arr, "RGB")
        write(d / f"source{suffix}.png", save_bytes(im, "PNG"), entries,
              f"{w}x{h} RGB8 truth (PNG, 8-bit)")
        write(d / f"photo{suffix}.jpg", save_bytes(im, "JPEG", quality=90, subsampling=2, optimize=False),
              entries, f"{w}x{h} baseline JPEG q=90 4:2:0")
        write(d / f"webp-lossy{suffix}.webp", save_bytes(im, "WEBP", quality=80, method=4), entries,
              f"{w}x{h} lossy WebP q=80")
        write(d / f"photo{suffix}.heic", heic_bytes(im), entries, f"{w}x{h} HEIC (pillow-heif) q=80")
        write(d / f"bmp24{suffix}.bmp", save_bytes(im, "BMP"), entries, f"{w}x{h} 24-bit BMP")
    arr = photo(*SIZES[""], SEED)
    im = Image.fromarray(arr, "RGB")
    write(d / "webp-lossless.webp", save_bytes(im, "WEBP", lossless=True), entries,
          "96x64 lossless WebP (must equal source.png)")
    for suffix, (w, h) in SIZES.items():
        i = Image.fromarray(photo(w, h, SEED + (1 if suffix else 0)), "RGB")
        try:
            write(d / f"photo{suffix}.avif", save_bytes(i, "AVIF", quality=80), entries,
                  f"{w}x{h} AVIF (Pillow libavif) q=80")
        except Exception as e:  # noqa: BLE001
            skipped.append(f"avif{suffix}: {e}")
    # GIF: first frame of a 2-frame palette animation.
    f0 = im.quantize(colors=64, dither=Image.Dither.NONE)
    f1 = Image.fromarray(np.roll(arr, 8, axis=1), "RGB").quantize(colors=64, dither=Image.Dither.NONE)
    write(d / "anim.gif", save_bytes(f0, "GIF", save_all=True, append_images=[f1], duration=100, loop=0),
          entries, "96x64 2-frame palette GIF (first frame is the truth)")
    # TIFF: uncompressed, LZW, PackBits, and Orientation=6.
    for name, comp in (("raw", None), ("lzw", "tiff_lzw"), ("packbits", "packbits")):
        kw = {"compression": comp} if comp else {}
        write(d / f"tiff-{name}.tiff", save_bytes(im, "TIFF", **kw), entries,
              f"96x64 RGB8 TIFF, {comp or 'uncompressed'}")
    tags = Image.Exif()
    tiff_o = io.BytesIO()
    im.save(tiff_o, "TIFF", compression="tiff_lzw", exif=_exif6())
    write(d / "tiff-orient6.tiff", tiff_o.getvalue(), entries, "96x64 TIFF LZW with Orientation=6 (decodes 64x96)")
    del tags
    # BMP 32-bit (BGRA): Pillow writes 32-bit only for RGBA.
    rgba = im.convert("RGBA")
    write(d / "bmp32.bmp", save_bytes(rgba, "BMP"), entries, "96x64 32-bit BMP (opaque alpha)")
    # WebP with EXIF Orientation=6.
    write(d / "webp-exif6.webp", save_bytes(im, "WEBP", quality=80, exif=_exif6()), entries,
          "96x64 lossy WebP with EXIF Orientation=6 (decodes 64x96)")
    # HEIC with an irot rotation: pillow-heif writes the EXIF orientation as irot when asked.
    try:
        data = heic_bytes(im, exif=_exif6())
        write(d / "heic-orient6.heic", data, entries, "96x64 HEIC saved with EXIF Orientation=6 (see inputs.json irot)")
    except Exception as e:  # noqa: BLE001
        skipped.append(f"heic-orient6: {e}")
    # Outside the allowlist: refusal tests.
    try:
        write(d / "refuse.jp2", save_bytes(im, "JPEG2000"), entries, "96x64 JPEG 2000 (refusal)")
    except Exception as e:  # noqa: BLE001
        skipped.append(f"jp2: {e}")
    write(d / "refuse.ico", save_bytes(im.resize((32, 32)), "ICO"), entries, "32x32 ICO (refusal)")
    write(d / "refuse.ppm", save_bytes(im, "PPM"), entries, "96x64 binary PPM P6 (refusal)")


def _exif6() -> bytes:
    e = Image.Exif()
    e[0x0112] = 6
    return e.tobytes()


def tones(rate: int, channels: int, seconds: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(round(rate * seconds))) / rate
    out = []
    for c in range(channels):
        f = (220.0 * (1 + c * 0.5), 523.25, 1318.5 if rate >= 16000 else 700.0)
        x = (0.25 * np.sin(2 * np.pi * f[0] * t) + 0.18 * np.sin(2 * np.pi * f[1] * t + 0.3 * c)
             + 0.10 * np.sin(2 * np.pi * f[2] * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)))
        x += rng.normal(0, 0.005, t.size)
        out.append(x)
    return np.stack(out, axis=1).astype(np.float32)  # [frames, channels]


AUDIO_SPECS = {"mono16k": (16000, 1, 2.0), "stereo44k": (44100, 2, 1.5)}


def pyav_encode(path: Path, codec: str, fmt: str, x: np.ndarray, rate: int, bit_rate: int | None,
                out_rate: int | None = None, opts: dict | None = None) -> None:
    import av
    ch = x.shape[1]
    layout = "mono" if ch == 1 else "stereo"
    out_rate = out_rate or rate
    with av.open(str(path), "w", format=fmt) as c:
        s = c.add_stream(codec, rate=out_rate, layout=layout)
        if bit_rate:
            s.bit_rate = bit_rate
        if opts:
            s.codec_context.options = opts
        inframe = av.AudioFrame.from_ndarray(np.ascontiguousarray(x.T), format="fltp", layout=layout)
        inframe.sample_rate = rate
        res = av.AudioResampler(format=s.codec_context.format.name, layout=layout, rate=out_rate,
                                frame_size=s.codec_context.frame_size or None)
        for fr in [*res.resample(inframe), *res.resample(None)]:
            c.mux(s.encode(fr))
        c.mux(s.encode(None))


def make_audio(out: Path, entries: list, skipped: list) -> None:
    import soundfile as sf
    d = out / "audio"
    d.mkdir(parents=True, exist_ok=True)
    for tag, (rate, ch, sec) in AUDIO_SPECS.items():
        x = tones(rate, ch, sec, SEED + rate)
        buf = io.BytesIO()
        sub = "FLOAT" if ch == 1 else "PCM_16"  # one float and one int16 WAV: both decode paths, small
        sf.write(buf, x, rate, format="WAV", subtype=sub)
        write(d / f"{tag}.wav", buf.getvalue(), entries,
              f"{sec}s {rate} Hz {ch}ch {'float32' if sub == 'FLOAT' else '16-bit PCM'} WAV (the truth)")
        buf = io.BytesIO()
        sf.write(buf, x, rate, format="FLAC", subtype="PCM_16")
        write(d / f"{tag}.flac", buf.getvalue(), entries, "16-bit FLAC (libsndfile)")
        buf = io.BytesIO()
        sf.write(buf, x, rate, format="OGG", subtype="VORBIS")
        write(d / f"{tag}.vorbis.ogg", buf.getvalue(), entries, "Vorbis in Ogg (libsndfile/libvorbis, default quality)")
        jobs = [
            ("mp3", "libmp3lame", "mp3", 96000, None, "MP3 (libmp3lame, 96 kbit/s)"),
            ("m4a", "aac", "ipod", 64000, None, "AAC-LC in M4A (FFmpeg native aac, 64 kbit/s)"),
            ("aac", "aac", "adts", 64000, None, "AAC-LC ADTS"),
            ("opus.ogg", "libopus", "ogg", 48000, 48000, "Opus in Ogg (libopus, input resampled to 48 kHz)"),
        ]
        for ext, codec, fmt, br, orate, note in jobs:
            p = d / f"{tag}.{ext}"
            try:
                pyav_encode(p, codec, fmt, x, rate, br, orate)
                data = p.read_bytes()
                entries.append({"file": f"audio/{p.name}", "bytes": len(data), "sha256": sha256(data),
                                "note": note})
            except Exception as e:  # noqa: BLE001
                skipped.append(f"audio {p.name} ({codec}): {e}")
                p.unlink(missing_ok=True)


def make_video(out: Path, entries: list, skipped: list) -> None:
    import av
    d = out / "video"
    d.mkdir(parents=True, exist_ok=True)
    codecs = [("h264", "libx264", "mp4", "mp4", {"crf": "30", "preset": "medium"}),
              ("hevc", "libx265", "mp4", "mp4", {"crf": "30", "x265-params": "log-level=none"}),
              ("vp9", "libvpx-vp9", "webm", "webm", {"crf": "40", "b": "0"}),
              ("av1", "libaom-av1", "matroska", "mkv", {"crf": "45", "cpu-used": "8"}),
              ("av1", "libsvtav1", "matroska", "mkv", {"crf": "45"})]
    for (w, h, sec, tag) in ((64, 48, 1, ""), (320, 240, 2, "-320x240")):
        n = 25 * sec
        done = set()
        for name, enc, fmt, ext, opts in codecs:
            if name in done:
                continue
            p = d / f"{name}{tag}.{ext}"
            try:
                with av.open(str(p), "w", format=fmt) as c:
                    s = c.add_stream(enc, rate=25)
                    s.width, s.height, s.pix_fmt = w, h, "yuv420p"
                    s.codec_context.options = opts
                    for i in range(n):
                        arr = moving(w, h, i)
                        fr = av.VideoFrame.from_ndarray(arr, format="rgb24").reformat(format="yuv420p")
                        fr.pts = i
                        fr.time_base = Fraction(1, 25)
                        c.mux(s.encode(fr))
                    c.mux(s.encode(None))
                data = p.read_bytes()
                entries.append({"file": f"video/{p.name}", "bytes": len(data), "sha256": sha256(data),
                                "note": f"{w}x{h} {n} frames at 25 fps, {enc} (PyAV FFmpeg)"})
                done.add(name)
            except Exception as e:  # noqa: BLE001
                skipped.append(f"video {p.name} ({enc}): {e}")
                p.unlink(missing_ok=True)


def moving(w: int, h: int, i: int) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([(x * 4 + i * 6) % 256, (y * 5 + i * 3) % 256, 128 + 100 * np.sin((x + y) / 9 + i / 4)], -1)
    cx, cy = (i * w / 25) % w, h / 2 + (h / 4) * np.sin(i / 4)
    img[(x - cx) ** 2 + (y - cy) ** 2 < (h / 6) ** 2] = (250, 250, 30)
    return np.clip(img, 0, 255).astype(np.uint8)


def versions() -> dict:
    import av
    import pillow_heif
    import soundfile
    return {"pillow": Image.__version__, "pillow_heif": pillow_heif.__version__,
            "libheif": pillow_heif.libheif_version(), "soundfile": soundfile.__version__,
            "libsndfile": soundfile.__libsndfile_version__, "av": av.__version__,
            "numpy": np.__version__,
            "libwebp": features.version("webp"), "libavif": features.version("avif"),
            "libtiff": features.version("libtiff"), "openjpeg": features.version("jpg_2000"),
            "libjpeg": features.version("jpg"), "zlib": features.version("zlib"),
            "av_libraries": {k: list(v) if isinstance(v, tuple) else v for k, v in av.library_versions.items()}}


def cmd_inputs(a) -> None:
    out = Path(a.out_dir)
    entries, skipped = [], []
    make_images(out, entries, skipped)
    make_audio(out, entries, skipped)
    make_video(out, entries, skipped)
    meta = {"format": "llmp-media-inputs/1", "seed": SEED, "versions": versions(),
            "files": sorted(entries, key=lambda e: e["file"]), "skipped": skipped,
            "total_bytes": sum(e["bytes"] for e in entries)}
    (out / "inputs.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({"files": len(entries), "bytes": meta["total_bytes"], "skipped": skipped}, indent=1))


def decode_image(path: Path):
    """The reference decode: Pillow (pillow-heif for HEIC), first frame, EXIF transpose, RGB."""
    if path.suffix == ".heic":
        import pillow_heif
        im = pillow_heif.open_heif(str(path)).to_pillow()
        who = "pillow-heif"
    else:
        im = Image.open(path)
        who = "Pillow"
    im.seek(0)
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB"), who


def decode_audio(path: Path):
    import soundfile as sf
    try:
        x, rate = sf.read(str(path), dtype="float32", always_2d=True)
        who = "soundfile"
    except Exception:  # noqa: BLE001 - AAC (and anything libsndfile cannot read): FFmpeg via PyAV
        import av
        chunks = []
        with av.open(str(path)) as c:
            s = c.streams.audio[0]
            rate = s.rate
            for fr in c.decode(s):
                chunks.append(fr.to_ndarray().astype(np.float32).reshape(len(s.layout.channels), -1).T
                              if not fr.format.is_planar else fr.to_ndarray().astype(np.float32).T)
        x = np.concatenate(chunks, 0)
        who = "PyAV/FFmpeg (no independent decoder for this format)"
    return x.mean(axis=1, dtype=np.float32), rate, who


def cmd_golden(a) -> None:
    inp, out = Path(a.inputs), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    for p in sorted((inp / "images").iterdir()):
        if p.suffix not in IMAGE_EXT:
            continue
        im, who = decode_image(p)
        raw = im.tobytes()
        (out / f"{p.name}.rgb").write_bytes(raw)
        entries.append({"name": p.name, "kind": "image", "decoder": who, "width": im.width,
                        "height": im.height, "bytes": len(raw), "sha256": sha256(raw)})
    for p in sorted((inp / "audio").iterdir()):
        if p.suffix not in AUDIO_EXT:
            continue
        x, rate, who = decode_audio(p)
        raw = np.ascontiguousarray(x, dtype="<f4").tobytes()
        (out / f"{p.name}.f32").write_bytes(raw)
        entries.append({"name": p.name, "kind": "audio", "decoder": who, "samples": int(x.size),
                        "rate": int(rate), "bytes": len(raw), "sha256": sha256(raw)})
    meta = {"format": "llmp-media-golden/1", "container": a.container, "command": a.command,
            "versions": versions(), "files": entries}
    (out / "index.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps([(e["name"], e["decoder"]) for e in entries], indent=0))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("inputs")
    s.add_argument("--out-dir", required=True)
    s.set_defaults(fn=cmd_inputs)
    s = sub.add_parser("golden")
    s.add_argument("--inputs", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--container", default="")
    s.add_argument("--command", default="")
    s.set_defaults(fn=cmd_golden)
    a = ap.parse_args()
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
