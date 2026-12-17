# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent reference for llmpalooza's video input on Gemma 4 (slice P5).

Three stages, run by video_gemma4_golden.sh in two pinned images:

    video_gemma4_golden.py inputs --out-dir DIR [--seed-dir DIR]      (llmp-media-reference)
    video_gemma4_golden.py decode --inputs DIR --out-dir DIR          (llmp-media-reference)
    video_gemma4_golden.py golden --decoded DIR --model-dir DIR --out-dir DIR
                                  [--container T] [--command T]       (llmp-hf-reference)
    video_gemma4_golden.py hf-score --decoded DIR --model-dir DIR --out-dir DIR
                                  --dtype bfloat16|float32 CLIP...    (llmp-hf-reference, GPU)

``inputs`` encodes synthetic clips whose source frames are the truth
(``moving``: gradients, a moving disc) with PyAV's FFmpeg: H.264, HEVC, VP9
and AV1 in MP4, WebM and Matroska, at 320x240, odd sizes and 1920x1080, plus
a 75 s clip (minutes in the timestamps) and an NTSC-rate clip; ``--seed-dir``
copies the committed MediaIn clips in beside them.

``decode`` reads every clip the way transformers' PyAV loader does
(``container.decode(video=0)``, ``to_ndarray(format="rgb24")``) into
``<name>.npy`` (frames, H, W, 3) and ``<name>.json`` (the stream's stated
frame count, its average rate, the frames decoded).

``golden`` runs transformers' Gemma4VideoProcessor and Gemma4Processor from
the checkpoint's own processor config on the decoded arrays with explicit
VideoMetadata (total_num_frames = the frames decoded, fps = the average rate;
num_frames = min(32, total), since the processor refuses more than the video
holds). It writes, per clip: the sampled indices, the timestamps text, the
frame size and rows (index.json); the processor's fitted frames
(``<name>.ref.png``) and the truth frames at the same indices resized by the
processor's own resize (``<name>.truth.png``), each the frames stacked
vertically as lossless RGB8; and the chat prompt's ``input_ids``
(``<name>.ids.i32``, little-endian int32) for one user turn holding the video
and PROMPT.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

PROMPT = "Describe what moves in this video."
VIDEO_EXT = {".mp4", ".webm", ".mkv", ".mov"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def moving(w: int, h: int, i: int) -> np.ndarray:
    """media_golden.py's truth frame i (the same function, kept identical)."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([(x * 4 + i * 6) % 256, (y * 5 + i * 3) % 256, 128 + 100 * np.sin((x + y) / 9 + i / 4)], -1)
    cx, cy = (i * w / 25) % w, h / 2 + (h / 4) * np.sin(i / 4)
    img[(x - cx) ** 2 + (y - cy) ** 2 < (h / 6) ** 2] = (250, 250, 30)
    return np.clip(img, 0, 255).astype(np.uint8)


# (name, encoder, container format, extension, options, pix_fmt)
CODECS = {
    "h264": ("libx264", {"crf": "23", "preset": "medium"}),
    "hevc": ("libx265", {"crf": "23", "x265-params": "log-level=none"}),
    "vp9": ("libvpx-vp9", {"crf": "32", "b": "0"}),
    "av1": ("libaom-av1", {"crf": "32", "cpu-used": "8"}),
}
FORMATS = {"mp4": ("mp4", "mp4"), "webm": ("webm", "webm"), "mkv": ("matroska", "mkv")}

# (codec, container, width, height, frames, rate, pix_fmt, tag)
CLIPS = [
    ("vp9", "mp4", 320, 240, 50, Fraction(25), "yuv420p", "-320x240"),
    ("av1", "webm", 320, 240, 50, Fraction(25), "yuv420p", "-320x240"),
    ("h264", "mkv", 320, 240, 64, Fraction(25), "yuv420p", "-64f"),
    ("h264", "mp4", 321, 241, 40, Fraction(25), "yuv444p", "-321x241"),
    ("hevc", "mp4", 321, 241, 40, Fraction(25), "yuv444p", "-321x241"),
    ("vp9", "webm", 321, 241, 40, Fraction(25), "yuv420p", "-321x241"),
    ("av1", "webm", 321, 241, 40, Fraction(25), "yuv420p", "-321x241"),
    ("h264", "mp4", 1920, 1080, 40, Fraction(25), "yuv420p", "-1080p"),
    ("hevc", "mp4", 1920, 1080, 40, Fraction(25), "yuv420p", "-1080p"),
    ("vp9", "webm", 1920, 1080, 40, Fraction(25), "yuv420p", "-1080p"),
    ("av1", "webm", 1920, 1080, 40, Fraction(25), "yuv420p", "-1080p"),
    ("h264", "mp4", 64, 48, 150, Fraction(2), "yuv420p", "-75s"),
    ("h264", "mp4", 64, 48, 100, Fraction(30000, 1001), "yuv420p", "-ntsc"),
]


# Slice P5b's G4 clips (bounds-g4b.json): 32 frames at 4 fps, so the
# processor samples every frame (indices 0..31), each event a single frame,
# every event frame odd. The answer depends on which frames the model sees and
# in what order: dropping every other frame (odd ones replaced by their even
# neighbour) removes every event, and reversing the frames reverses the order.
# (name, events: frame -> (shape, rgb)), drawn on a near-white field.
EVENT_FRAMES = 32
EVENT_RATE = Fraction(4)
EVENT_SIZE = (640, 480)
EVENT_CLIPS = {
    "g4b-order.mp4": {3: ("square", (220, 30, 30)), 11: ("circle", (30, 60, 220)),
                      19: ("triangle", (30, 170, 50)), 27: ("diamond", (240, 140, 0))},
    "g4b-count.mp4": {f: ("circle", (20, 20, 20)) for f in (1, 7, 11, 17, 21, 29)},
}
EVENT_PROMPTS = {
    "g4b-order.mp4": ("Coloured shapes appear briefly in this video, one at a time. List every shape "
                      "with its colour in the order they appear, then say how many appeared in total."),
    "g4b-count.mp4": ("A black dot flashes briefly in this video. How many times does it appear? Give "
                      "the time of each appearance, then the total."),
}


def prompt_of(name: str) -> str:
    return EVENT_PROMPTS.get(name, PROMPT)


def event_frame(name: str, w: int, h: int, i: int) -> np.ndarray:
    """An event clip's truth frame i: the field, and frame i's shape if it has one."""
    img = np.full((h, w, 3), 245, np.uint8)
    ev = EVENT_CLIPS[name].get(i)
    if ev is None:
        return img
    shape, rgb = ev
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy, r = w / 2, h / 2, h * 0.3
    dx, dy = x - cx, y - cy
    mask = {"square": (abs(dx) < r) & (abs(dy) < r),
            "circle": dx * dx + dy * dy < r * r,
            "triangle": (dy < r) & (dy > -r) & (abs(dx) < (dy + r) / 2),
            "diamond": abs(dx) + abs(dy) < r * 1.2}[shape]
    img[mask] = rgb
    return img


def truth_frame(name: str, w: int, h: int, i: int) -> np.ndarray:
    return event_frame(name, w, h, i) if name in EVENT_CLIPS else moving(w, h, i)


def cmd_events(a) -> None:
    """The P5b G4 clips (H.264 CRF 12, yuv420p, MP4) into OUT/video, inputs.json beside."""
    import av
    out = Path(a.out_dir) / "video"
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    w, h = EVENT_SIZE
    for name in EVENT_CLIPS:
        p = out / name
        with av.open(str(p), "w", format="mp4") as c:
            s = c.add_stream("libx264", rate=EVENT_RATE)
            s.width, s.height, s.pix_fmt = w, h, "yuv420p"
            s.codec_context.options = {"crf": "12", "preset": "medium"}
            for i in range(EVENT_FRAMES):
                fr = av.VideoFrame.from_ndarray(event_frame(name, w, h, i), format="rgb24").reformat(
                    format="yuv420p")
                fr.pts = i
                fr.time_base = 1 / EVENT_RATE
                c.mux(s.encode(fr))
            c.mux(s.encode(None))
        data = p.read_bytes()
        entries.append({"file": name, "bytes": len(data), "sha256": sha256(data),
                        "note": f"{w}x{h} {EVENT_FRAMES} frames at {EVENT_RATE} fps, libx264 yuv420p in mp4; "
                                f"events {sorted(EVENT_CLIPS[name])}", "prompt": prompt_of(name),
                        "width": w, "height": h, "rate": f"{EVENT_RATE.numerator}/{EVENT_RATE.denominator}"})
    meta = {"format": "llmp-video-inputs/1", "av": av.__version__,
            "av_libraries": {k: list(v) for k, v in av.library_versions.items()}, "files": entries}
    (Path(a.out_dir) / "inputs.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(entries, indent=1))


def cmd_vfr(a) -> None:
    """Slice P5b: a variable-rate VP9 WebM without DefaultDuration (as MediaRecorder writes
    them) and the rate PyAV reports for it (av.open runs avformat_find_stream_info, whose
    estimate the processor's VideoMetadata takes as fps), into OUT/vfr."""
    import av
    out = Path(a.out_dir) / "vfr"
    out.mkdir(parents=True, exist_ok=True)
    name, w, h = "vp9-vfr.webm", 64, 48
    # 20 frames 40 ms apart, then 20 frames 100 ms apart: the first frames' rate (what
    # find_stream_info estimates) differs from the whole stream's mean.
    pts, t = [], 0
    for i in range(40):
        pts.append(t)
        t += 40 if i < 19 else 100
    p = out / name
    with av.open(str(p), "w", format="webm") as c:
        s = c.add_stream("libvpx-vp9", rate=25)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        s.time_base = Fraction(1, 1000)
        s.codec_context.time_base = Fraction(1, 1000)
        s.codec_context.options = {"crf": "30", "b": "0", "deadline": "realtime", "cpu-used": "8"}
        for i, ms in enumerate(pts):
            fr = av.VideoFrame.from_ndarray(moving(w, h, i), format="rgb24").reformat(format="yuv420p")
            fr.pts = ms
            fr.time_base = Fraction(1, 1000)
            for pk in s.encode(fr):
                c.mux(pk)
        for pk in s.encode(None):
            c.mux(pk)
    data = bytearray(p.read_bytes())
    # DefaultDuration (EBML 0x23E383) overwritten by a Void element (0xEC) of its length.
    at = data.find(b"\x23\xe3\x83")
    if at >= 0:
        size_byte = data[at + 3]
        assert size_byte & 0x80, "a one-byte DefaultDuration size"
        total = 4 + (size_byte & 0x7F)
        data[at:at + total] = bytes([0xEC, 0x80 | (total - 2)]) + bytes(total - 2)
    assert data.find(b"\x23\xe3\x83") < 0
    p.write_bytes(bytes(data))
    with av.open(str(p)) as c:
        st = c.streams.video[0]
        rate = st.average_rate
        stated_frames = st.frames
        guessed = st.guessed_rate
        decoded = [f.pts for f in c.decode(st)]
    span = (pts[-1] - pts[0]) / 1000
    meta = {"format": "llmp-video-vfr/1", "av": av.__version__,
            "av_libraries": {k: list(v) for k, v in av.library_versions.items()},
            "file": name, "bytes": len(data), "sha256": sha256(bytes(data)), "width": w, "height": h,
            "pts_ms": pts, "average_rate": [rate.numerator, rate.denominator] if rate else None,
            "fps": float(rate) if rate else None,
            "guessed_rate": [guessed.numerator, guessed.denominator] if guessed else None,
            "stated_frames": stated_frames, "decoded_frames": len(decoded),
            "whole_span_fps": (len(pts) - 1) / span,
            "note": "PyAV's average_rate after av.open (avformat_find_stream_info): what "
                    "transformers' VideoMetadata takes as fps for this stream (none here: the "
                    "reference states no rate for it; llmpalooza takes the packets' mean, "
                    "whole_span_fps)"}
    (out / "vfr.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "pts_ms"}, indent=1))


def cmd_inputs(a) -> None:
    import av
    out = Path(a.out_dir) / "video"
    out.mkdir(parents=True, exist_ok=True)
    entries, skipped = [], []
    if a.seed_dir:
        for p in sorted(Path(a.seed_dir).iterdir()):
            # vp9-vfr.webm is the `vfr` mode's clip: it has no rate to sample by.
            if p.suffix in VIDEO_EXT and p.name != "vp9-vfr.webm":
                shutil.copyfile(p, out / p.name)
                data = p.read_bytes()
                entries.append({"file": p.name, "bytes": len(data), "sha256": sha256(data),
                                "note": "MediaIn's committed clip (media_golden.py)",
                                "width": 0, "height": 0, "rate": "25/1"})
    for codec, cont, w, h, n, rate, pix, tag in CLIPS:
        enc, opts = CODECS[codec]
        fmt, ext = FORMATS[cont]
        p = out / f"{codec}{tag}.{ext}"
        try:
            with av.open(str(p), "w", format=fmt) as c:
                s = c.add_stream(enc, rate=rate)
                s.width, s.height, s.pix_fmt = w, h, pix
                s.codec_context.options = opts
                for i in range(n):
                    fr = av.VideoFrame.from_ndarray(moving(w, h, i), format="rgb24").reformat(format=pix)
                    fr.pts = i
                    fr.time_base = 1 / rate
                    c.mux(s.encode(fr))
                c.mux(s.encode(None))
            data = p.read_bytes()
            entries.append({"file": p.name, "bytes": len(data), "sha256": sha256(data),
                            "note": f"{w}x{h} {n} frames at {rate} fps, {enc} {pix} in {fmt} (PyAV FFmpeg)",
                            "width": w, "height": h, "rate": f"{rate.numerator}/{rate.denominator}"})
        except Exception as e:  # noqa: BLE001
            skipped.append(f"{p.name} ({enc} {pix}): {e}")
            p.unlink(missing_ok=True)
    import av as _av
    meta = {"format": "llmp-video-inputs/1", "av": _av.__version__,
            "av_libraries": {k: list(v) for k, v in _av.library_versions.items()},
            "files": entries, "skipped": skipped}
    (Path(a.out_dir) / "inputs.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({"files": len(entries), "skipped": skipped}, indent=1))


def cmd_decode(a) -> None:
    import av
    inp, out = Path(a.inputs) / "video", Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted(inp.iterdir()):
        if p.suffix not in VIDEO_EXT:
            continue
        with av.open(str(p)) as c:
            s = c.streams.video[0]
            stated, rate, codec = int(s.frames), s.average_rate, s.codec_context.name
            frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        arr = np.stack(frames)
        np.save(out / f"{p.name}.npy", arr)
        (out / f"{p.name}.json").write_text(json.dumps({
            "stated_frames": stated, "decoded_frames": len(frames), "codec": codec,
            "rate": [rate.numerator, rate.denominator], "fps": float(rate),
            "width": int(arr.shape[2]), "height": int(arr.shape[1])}) + "\n")
        print(p.name, arr.shape, stated, float(rate))


def stack_png(frames: np.ndarray, path: Path) -> str:
    from PIL import Image
    im = Image.fromarray(np.ascontiguousarray(frames.reshape(-1, frames.shape[2], 3)), "RGB")
    im.save(path, format="PNG", compress_level=9)
    return sha256(path.read_bytes())


def unpatch(pixel_values, positions, rows_h: int, rows_w: int, patch: int) -> np.ndarray:
    """The processor's patches back to frames (frames, H, W, 3), RGB8 by round(x*255)."""
    import torch
    n = rows_h * rows_w
    pv = pixel_values[:, :n].to(torch.float64)
    f = pv.shape[0]
    x = pv.reshape(f, rows_h, rows_w, patch, patch, 3).permute(0, 1, 3, 2, 4, 5)
    x = x.reshape(f, rows_h * patch, rows_w * patch, 3)
    # Positions are (col, row) in raster order; check rather than assume.
    pos = positions[0, :n].to(torch.int64)
    exp = torch.stack(torch.meshgrid(torch.arange(rows_w), torch.arange(rows_h), indexing="xy"), -1).reshape(n, 2)
    assert torch.equal(pos, exp), "unexpected patch order"
    return (x * 255).round().clamp(0, 255).to(torch.uint8).numpy()


def cmd_golden(a) -> None:
    import torch
    import transformers
    from transformers import AutoProcessor
    from transformers.video_utils import VideoMetadata
    dec, out = Path(a.decoded), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(a.model_dir)
    vp = proc.video_processor
    entries = []
    for npy in sorted(dec.glob("*.npy")):
        name = npy.name[:-4]
        info = json.loads((dec / f"{name}.json").read_text())
        arr = np.load(npy)
        total, fps = int(arr.shape[0]), float(info["fps"])
        n = min(int(vp.num_frames), total)

        def meta():
            return VideoMetadata(total_num_frames=total, fps=fps, width=int(arr.shape[2]),
                                 height=int(arr.shape[1]), duration=total / fps, video_backend="pyav")

        md = meta()
        feats = vp(videos=[arr], video_metadata=[md], num_frames=n, return_metadata=True, return_tensors="pt")
        md = feats["video_metadata"][0]
        idx = [int(i) for i in md.frames_indices]
        rows = int(feats["num_soft_tokens_per_video"][0])
        # The fitted size: the processor's own function.
        from transformers.models.gemma4.video_processing_gemma4 import get_aspect_ratio_preserving_size
        k = vp.pooling_kernel_size
        fh, fw = get_aspect_ratio_preserving_size(height=arr.shape[1], width=arr.shape[2], patch_size=vp.patch_size,
                                                  max_patches=vp.max_soft_tokens * k * k, pooling_kernel_size=k)
        ph, pw = fh // vp.patch_size, fw // vp.patch_size
        assert rows == (ph // k) * (pw // k), (rows, ph, pw)
        ref = unpatch(feats["pixel_values_videos"], feats["video_position_ids"], ph, pw, vp.patch_size)
        # Truth at the same indices, resized by the processor's resize (uint8 in, as the processor does).
        truth = np.stack([truth_frame(name, int(arr.shape[2]), int(arr.shape[1]), i) for i in idx])
        tt = torch.from_numpy(truth).permute(0, 3, 1, 2).contiguous()
        tr = vp.aspect_ratio_preserving_resize(tt, patch_size=vp.patch_size, max_patches=vp.max_soft_tokens * k * k,
                                               pooling_kernel_size=k, resample=vp.resample)
        tr = tr.permute(0, 2, 3, 1).contiguous().numpy()
        assert tr.dtype == np.uint8 and tr.shape == ref.shape, (tr.dtype, tr.shape, ref.shape)
        ref_sha = stack_png(ref, out / f"{name}.ref.png")
        truth_sha = stack_png(tr, out / f"{name}.truth.png")
        stamps = [f"{int(s // 60):02d}:{int(s % 60):02d}" for s in md.timestamps]
        # G3: one user turn, the video then the prompt; the processor's own rendering.
        msgs = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt_of(name)}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = proc(text=text, videos=[arr], video_metadata=[meta()], videos_kwargs={"num_frames": n},
                   return_tensors="pt")
        ids = enc["input_ids"][0].to(torch.int32).numpy().astype("<i4")
        (out / f"{name}.ids.i32").write_bytes(ids.tobytes())
        entries.append({"name": name, "codec": info["codec"], "width": int(arr.shape[2]),
                        "height": int(arr.shape[1]), "stated_frames": info["stated_frames"],
                        "total_frames": total, "rate": info["rate"], "fps": fps, "num_frames": n,
                        "indices": idx, "timestamps": stamps, "frame_width": fw, "frame_height": fh,
                        "rows": rows, "ref_png_sha256": ref_sha, "truth_png_sha256": truth_sha,
                        "ids": len(ids), "ids_sha256": sha256(ids.tobytes()), "prompt": prompt_of(name),
                        "prompt_text": text})
        print(name, n, (fw, fh), rows, stamps[:2], stamps[-1:], len(ids))
    meta = {"format": "llmp-video-golden/1", "container": a.container, "command": a.command,
            "model_dir": a.model_dir,
            # One prompt for every clip (P5's index), else each clip's own.
            **({"prompt": PROMPT} if all(e["prompt"] == PROMPT for e in entries) else {}),
            "versions": {"transformers": transformers.__version__, "torch": torch.__version__,
                         "numpy": np.__version__},
            "processor": {k: getattr(vp, k) for k in ("num_frames", "max_soft_tokens", "patch_size",
                                                      "pooling_kernel_size", "resample")},
            "files": entries}
    (out / "index.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")


NEAR_TIE = 0.05  # P3a-3's near tie (bounds-g4.json)
REPLY_TOKENS = 48


def score_stats(truth: list, cand: "np.ndarray") -> dict:
    """vision_serving_gemma4_gpu_test.cc's Score(): `truth` the F32 rows (target, its
    logprob, top 32), `cand` the candidate's full log-probabilities at the same rows."""
    nll, topk, hard, ties = [], [], 0, 0
    for row, lp in zip(truth, cand):
        nll.append(abs(float(lp[row["target"]]) - row["target_logprob"]))
        topk.append(max(abs(float(lp[t]) - v) for t, v in row["top"]))
        ref, arg = row["top"][0][0], int(np.argmax(lp))
        if arg != ref:
            at = [t for t, _ in row["top"]]
            tie = (arg in at and row["top"][0][1] - row["top"][at.index(arg)][1] <= NEAR_TIE
                   and float(lp[arg]) - float(lp[ref]) <= NEAR_TIE)
            ties, hard = ties + tie, hard + (not tie)

    def q99(v):
        v = sorted(v)
        return v[min(int(round(0.99 * (len(v) - 1))), len(v) - 1)]
    return {"rows": len(nll), "mean_abs_nll_diff": float(np.mean(nll)), "p99_abs_nll_diff": q99(nll),
            "mean_topk_diff": float(np.mean(topk)), "p99_topk_diff": q99(topk),
            "hard_mismatches": hard, "near_ties": ties}


def cmd_hf_score(a) -> None:
    """G4 (bounds-g4.json): the HF forward on the processor's video, teacher-forced on
    the BF16 run's greedy reply. bfloat16 first (generates the reply, keeps its full
    log-probabilities), then float32 (the truth; the spread is BF16 against it)."""
    import torch
    import transformers
    from transformers import AutoProcessor, Gemma4ForConditionalGeneration
    from transformers.video_utils import VideoMetadata
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    kind = {"float32": torch.float32, "bfloat16": torch.bfloat16}[a.dtype]
    dec, out = Path(a.decoded), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(a.model_dir)
    vp = proc.video_processor
    if a.max_gpu_gib:
        # A model past the device's memory (31B in F32): the layers that do
        # not fit streamed from an offload folder on disk (the Spark's CPU
        # memory is the same physical budget, so CPU offload would not help).
        model = Gemma4ForConditionalGeneration.from_pretrained(
            a.model_dir, torch_dtype=kind, attn_implementation="eager", device_map="auto",
            max_memory={0: f"{a.max_gpu_gib}GiB", "cpu": "2GiB"}, offload_folder="/offload",
            offload_state_dict=True).eval()
    else:
        model = Gemma4ForConditionalGeneration.from_pretrained(
            a.model_dir, torch_dtype=kind, attn_implementation="eager", device_map={"": "cuda"}).eval()
    peak_load = torch.cuda.max_memory_allocated()
    video_id = int(model.config.video_token_id)
    for clip in a.clips:
        arr = np.load(dec / f"{clip}.npy")
        info = json.loads((dec / f"{clip}.json").read_text())
        total, fps = int(arr.shape[0]), float(info["fps"])
        n = min(int(vp.num_frames), total)
        md = VideoMetadata(total_num_frames=total, fps=fps, width=int(arr.shape[2]), height=int(arr.shape[1]),
                           duration=total / fps, video_backend="pyav")
        msgs = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt_of(clip)}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = proc(text=text, videos=[arr], video_metadata=[md], videos_kwargs={"num_frames": n},
                   return_tensors="pt")
        # transformers 5.22.1's Gemma4Processor drops the video processor's
        # num_frames_per_video, which the model requires: one video of n frames.
        enc = dict(enc)
        enc.setdefault("num_frames_per_video", torch.tensor([n], dtype=torch.long))
        enc = {k: (v.to("cuda", kind) if v.is_floating_point() else v.to("cuda")) for k, v in enc.items()}
        prompt = enc["input_ids"][0]
        prompt_len = int(prompt.shape[0])
        reply_path = out / f"{clip}.reply.json"
        if a.dtype == "bfloat16":
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=a.reply_tokens, do_sample=False)
            reply = [int(t) for t in gen[0, prompt_len:]]
            reply_path.write_text(json.dumps({"reply": reply, "text": proc.decode(reply)}) + "\n")
        reply = json.loads(reply_path.read_text())["reply"]
        ids = torch.cat([prompt, torch.tensor(reply, device="cuda", dtype=prompt.dtype)])
        forced = dict(enc)
        forced["input_ids"] = ids[None]
        forced["attention_mask"] = torch.ones_like(ids)[None]
        if "token_type_ids" in forced:
            forced["token_type_ids"] = torch.cat(
                [enc["token_type_ids"][0], torch.zeros(len(reply), dtype=enc["token_type_ids"].dtype,
                                                       device="cuda")])[None]
        # transformers 5.22.1's Gemma4Model.forward calls get_video_features
        # without num_frames_per_video (generate passes it): give it this
        # video's count. The features are the same function's.
        inner = model.model
        orig = type(inner).get_video_features

        def with_count(pv, pos=None, num_frames_per_video=None, **kw):
            count = num_frames_per_video if num_frames_per_video is not None else enc["num_frames_per_video"]
            return orig(inner, pv, pos, count, **kw)
        inner.get_video_features = with_count
        with torch.no_grad():
            logits = model(**forced).logits[0]
        del inner.get_video_features
        positions = list(range(prompt_len, int(ids.shape[0])))
        lp = torch.log_softmax(logits[[p - 1 for p in positions]].double(), dim=-1).cpu().numpy()
        rows = []
        for i, p in enumerate(positions):
            top = np.argsort(-lp[i], kind="stable")[:32]
            rows.append({"position": p, "target": int(ids[p]), "target_logprob": float(lp[i][int(ids[p])]),
                         "top": [[int(t), float(lp[i][t])] for t in top]})
        idl = [int(t) for t in ids]
        spans, i = [], 0
        while i < len(idl):
            if idl[i] == video_id:
                j = i
                while j < len(idl) and idl[j] == video_id:
                    j += 1
                spans.append([i, j - i])
                i = j
            else:
                i += 1
        record = {"format": "llmp-video-g4-scores/1", "clip": clip, "dtype": a.dtype,
                  "model_dir": a.model_dir, "container": a.container,
                  "versions": {"transformers": transformers.__version__, "torch": torch.__version__},
                  "prompt": prompt_of(clip), "prompt_len": prompt_len, "ids": idl, "frames": spans, "reply": reply, "rows": rows,
                  "peak_bytes": int(max(peak_load, torch.cuda.max_memory_allocated()))}
        if a.dtype == "bfloat16":
            np.save(out / f"{clip}.bf16.lp.npy", lp)
        else:
            spread = out / f"{clip}.bf16.lp.npy"
            if spread.exists():
                record["spread_bf16_vs_f32"] = score_stats(rows, np.load(spread))
        (out / f"{clip}.{a.dtype}.json").write_text(json.dumps(record) + "\n")
        print(clip, a.dtype, prompt_len, len(reply), record.get("spread_bf16_vs_f32"), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inputs")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--seed-dir")
    s = sub.add_parser("events")
    s.add_argument("--out-dir", required=True)
    s = sub.add_parser("vfr")
    s.add_argument("--out-dir", required=True)
    s = sub.add_parser("decode")
    s.add_argument("--inputs", required=True)
    s.add_argument("--out-dir", required=True)
    s = sub.add_parser("golden")
    s.add_argument("--decoded", required=True)
    s.add_argument("--model-dir", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--container", default="")
    s.add_argument("--command", default="")
    s = sub.add_parser("hf-score")
    s.add_argument("--decoded", required=True)
    s.add_argument("--model-dir", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--dtype", required=True, choices=["bfloat16", "float32"])
    s.add_argument("--reply-tokens", type=int, default=REPLY_TOKENS)
    s.add_argument("--max-gpu-gib", type=int, default=0)
    s.add_argument("--container", default="")
    s.add_argument("clips", nargs="+")
    a = ap.parse_args()
    {"inputs": cmd_inputs, "events": cmd_events, "vfr": cmd_vfr, "decode": cmd_decode, "golden": cmd_golden, "hf-score": cmd_hf_score}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
