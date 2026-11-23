#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent reference for llmpalooza's video input on Qwen3-VL (slice P5c).

Subcommands (run in llmp-media-reference:20261114 and llmp-hf-reference:20261103):

    video_qwen3vl_golden.py events   --out-dir DIR
    video_qwen3vl_golden.py decode   --inputs DIR --out-dir DIR
    video_qwen3vl_golden.py golden   --decoded DIR --model-dir DIR --out-dir DIR
    video_qwen3vl_golden.py hf-score --decoded DIR --model-dir DIR --out-dir DIR
                                     --dtype bfloat16|float32 [--max-gpu-gib N] CLIP...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

EVENT_FRAMES = 16
EVENT_RATE = Fraction(2)
EVENT_SIZE = (640, 480)
EVENT_CLIPS = {
    "p5c-order.mp4": {
        1: ("square", (220, 30, 30)),
        5: ("circle", (30, 60, 220)),
        9: ("triangle", (30, 170, 50)),
        13: ("diamond", (240, 140, 0)),
    },
    "p5c-count.mp4": {f: ("circle", (20, 20, 20)) for f in (1, 3, 7, 9, 11, 15)},
}
EVENT_PROMPTS = {
    "p5c-order.mp4": (
        "Coloured shapes appear briefly in this video, one at a time. List every shape "
        "with its colour in the order they appear, then say how many appeared in total."
    ),
    "p5c-count.mp4": (
        "A black dot flashes briefly in this video. How many times does it appear? Give "
        "the time of each appearance, then the total."
    ),
}
NEAR_TIE = 0.05
TOP32_FLOOR = -20.0
REPLY_TOKENS = 128


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def event_frame(name: str, w: int, h: int, i: int) -> np.ndarray:
    img = np.full((h, w, 3), 245, np.uint8)
    ev = EVENT_CLIPS[name].get(i)
    if ev is None:
        return img
    shape, rgb = ev
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy, r = w / 2, h / 2, h * 0.3
    dx, dy = x - cx, y - cy
    mask = {
        "square": (abs(dx) < r) & (abs(dy) < r),
        "circle": dx * dx + dy * dy < r * r,
        "triangle": (dy < r) & (dy > -r) & (abs(dx) < (dy + r) / 2),
        "diamond": abs(dx) + abs(dy) < r * 1.2,
    }[shape]
    img[mask] = rgb
    return img


def cmd_events(a) -> None:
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
                    format="yuv420p"
                )
                fr.pts = i
                fr.time_base = 1 / EVENT_RATE
                c.mux(s.encode(fr))
            c.mux(s.encode(None))
        data = p.read_bytes()
        entries.append(
            {
                "file": name,
                "bytes": len(data),
                "sha256": sha256(data),
                "note": f"{w}x{h} {EVENT_FRAMES} frames at {EVENT_RATE} fps, libx264 yuv420p in mp4; "
                f"events {sorted(EVENT_CLIPS[name])}",
                "prompt": EVENT_PROMPTS[name],
                "width": w,
                "height": h,
                "rate": f"{EVENT_RATE.numerator}/{EVENT_RATE.denominator}",
            }
        )
    meta = {
        "format": "llmp-video-inputs/1",
        "av": av.__version__,
        "av_libraries": {k: list(v) for k, v in av.library_versions.items()},
        "files": entries,
    }
    (Path(a.out_dir) / "inputs.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(entries, indent=1))


def cmd_decode(a) -> None:
    import av

    inp, out = Path(a.inputs), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted(inp.iterdir()):
        if p.suffix not in {".mp4", ".webm", ".mkv", ".mov"}:
            continue
        with av.open(str(p)) as c:
            st = c.streams.video[0]
            rate = st.average_rate
            frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        arr = np.stack(frames, axis=0)
        np.save(out / f"{p.name}.npy", arr)
        info = {
            "file": p.name,
            "sha256": sha256(p.read_bytes()),
            "frames": int(arr.shape[0]),
            "width": int(arr.shape[2]),
            "height": int(arr.shape[1]),
            "fps": float(rate) if rate else None,
            "rate": [rate.numerator, rate.denominator] if rate else None,
        }
        (out / f"{p.name}.json").write_text(json.dumps(info, indent=1) + "\n")
        print(p.name, arr.shape, info["fps"], flush=True)


def cmd_golden(a) -> None:
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor
    from transformers.video_utils import VideoMetadata

    dec, out = Path(a.decoded), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(a.model_dir, local_files_only=True)
    vp = proc.video_processor
    entries = []
    for meta_path in sorted(dec.glob("*.json")):
        info = json.loads(meta_path.read_text())
        name = info["file"]
        if name not in EVENT_PROMPTS:
            continue
        arr = np.load(dec / f"{name}.npy")
        total, fps = int(arr.shape[0]), float(info["fps"])
        md = VideoMetadata(
            total_num_frames=total,
            fps=fps,
            width=int(arr.shape[2]),
            height=int(arr.shape[1]),
            duration=total / fps,
            video_backend="pyav",
        )
        msgs = [
            {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": EVENT_PROMPTS[name]}]}
        ]
        text = proc.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        enc = proc(
            text=[text],
            videos=[arr],
            video_metadata=[md],
            return_tensors="pt",
            cap_pixels_per_frame=True,
        )
        grid = [int(v) for v in enc["video_grid_thw"][0].tolist()]
        ids = enc["input_ids"][0].to(torch.int32).cpu().numpy()
        ids.tofile(out / f"{name}.ids.i32")
        # Save resized frames (un-normalized to RGB8) stacked vertically for the reference arm.
        # Re-run sample_frames + resize to get the exact processor RGB frames.
        indices = vp.sample_frames(metadata=md).tolist()
        sampled = torch.from_numpy(arr[indices]).permute(0, 3, 1, 2)  # [T, C, H, W]
        resized = vp.resize(
            videos=sampled.unsqueeze(0),
            size=vp.size,
            resample=vp.resample,
            factor=vp.patch_size * vp.merge_size,
            temporal_factor=vp.temporal_patch_size,
            cap_pixels_per_frame=True,
        )[0]  # [T, C, H', W']
        if resized.shape[0] % vp.temporal_patch_size != 0:
            pad = vp.temporal_patch_size - (resized.shape[0] % vp.temporal_patch_size)
            resized = torch.cat([resized, resized[-1:].expand(pad, -1, -1, -1)], dim=0)
        stacked = resized.permute(0, 2, 3, 1).contiguous().cpu().numpy().astype(np.uint8)
        t_pad, fh, fw, _ = stacked.shape
        Image.fromarray(stacked.reshape(t_pad * fh, fw, 3)).save(out / f"{name}.ref.png")
        entries.append(
            {
                "file": name,
                "sha256": info["sha256"],
                "prompt": EVENT_PROMPTS[name],
                "indices": indices,
                "grid_thw": grid,
                "frame_width": fw,
                "frame_height": fh,
                "padded_frames": t_pad,
                "ids_len": int(ids.shape[0]),
                "ids_sha256": sha256(ids.tobytes()),
            }
        )
        print(name, grid, f"{fw}x{fh}", f"ids={len(ids)}", flush=True)
    meta = {
        "format": "llmp-qwen3vl-video-golden/1",
        "model_dir": a.model_dir,
        "versions": {"transformers": transformers.__version__, "torch": torch.__version__},
        "files": entries,
    }
    (out / "index.json").write_text(json.dumps(meta, indent=1) + "\n")


def score_stats(truth: list, cand: "np.ndarray") -> dict:
    nll, topk, hard, ties = [], [], 0, 0
    for row, lp in zip(truth, cand):
        nll.append(abs(float(lp[row["target"]]) - row["target_logprob"]))
        topk.append(
            max(
                abs(max(float(lp[t]), TOP32_FLOOR) - max(v, TOP32_FLOOR))
                for t, v in row["top"]
            )
        )
        ref, arg = row["top"][0][0], int(np.argmax(lp))
        if arg != ref:
            at = [t for t, _ in row["top"]]
            tie = (
                arg in at
                and row["top"][0][1] - row["top"][at.index(arg)][1] <= NEAR_TIE
                and float(lp[arg]) - float(lp[ref]) <= NEAR_TIE
            )
            ties, hard = ties + tie, hard + (not tie)

    def q99(v):
        v = sorted(v)
        return v[min(int(round(0.99 * (len(v) - 1))), len(v) - 1)]

    return {
        "rows": len(nll),
        "mean_abs_nll_diff": float(np.mean(nll)),
        "p99_abs_nll_diff": q99(nll),
        "mean_topk_diff": float(np.mean(topk)),
        "p99_topk_diff": q99(topk),
        "hard_mismatches": hard,
        "near_ties": ties,
    }


def load_qwen35_dequantized(model_dir: str, dtype, attn: str):
    """Fast GPU block-FP8 dequantization loader for Qwen3_5ForConditionalGeneration.

    Avoids transformers' slow CPU FineGrainedFP8Config(dequantize=True) loop
    (which takes >40 min on 27B) by streaming each safetensors shard, dequantizing
    128x128 FP8 blocks on CUDA in F32, and assigning directly to meta parameters.
    """
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration

    m = Path(model_dir)
    config = AutoConfig.from_pretrained(m, local_files_only=True)
    if hasattr(config, "quantization_config"):
        config.quantization_config = None
    config._attn_implementation = attn
    config.text_config._attn_implementation = attn
    config.vision_config._attn_implementation = attn
    with torch.device("meta"):
        model = Qwen3_5ForConditionalGeneration(config)
    needed = set(model.state_dict().keys())
    idx = json.loads((m / "model.safetensors.index.json").read_text())["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for k, shard in idx.items():
        if k in needed or (k.endswith("_scale_inv") and k[:-10] in needed):
            by_shard.setdefault(shard, []).append(k)
    state: dict[str, torch.Tensor] = {}
    for shard, keys in sorted(by_shard.items()):
        key_set = set(keys)
        with safe_open(m / shard, framework="pt", device="cuda") as f:
            for k in keys:
                if k.endswith("_scale_inv") or k not in needed:
                    continue
                t = f.get_tensor(k)
                sk = k + "_scale_inv"
                if sk in key_set:
                    s = f.get_tensor(sk).to(torch.float32)
                    rows, cols = t.shape
                    sf = s.repeat_interleave(128, dim=0)[:rows].repeat_interleave(128, dim=1)[:, :cols]
                    t = (t.to(torch.float32) * sf).to(dtype)
                    del s, sf
                else:
                    t = t.to(dtype)
                state[k] = t
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    # Ignore non-persistent rotary buffers that are re-initialized below.
    missing = [k for k in missing if not k.endswith(("inv_freq", "original_inv_freq"))]
    if missing or unexpected:
        raise RuntimeError(f"load_state_dict mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    for name, mod in model.named_modules():
        for bname, buf in list(mod.named_buffers(recurse=False)):
            if buf.device.type == "meta":
                if bname in ("inv_freq", "original_inv_freq") and hasattr(mod, "rope_init_fn"):
                    inv_freq, _ = mod.rope_init_fn(mod.config, device="cuda")
                    mod.register_buffer(bname, inv_freq.clone(), persistent=False)
                elif bname in ("inv_freq", "original_inv_freq"):
                    dim = buf.shape[0] * 2
                    theta = getattr(mod, "theta", 10000.0)
                    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device="cuda") / dim))
                    mod.register_buffer(bname, inv_freq, persistent=False)
                else:
                    raise RuntimeError(f"meta buffer remaining: {name}.{bname}")
    del state
    torch.cuda.empty_cache()
    return model.eval()


def cmd_hf_score(a) -> None:
    import torch
    import transformers
    from transformers import AutoProcessor
    from transformers.video_utils import VideoMetadata

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    kind = {"float32": torch.float32, "bfloat16": torch.bfloat16}[a.dtype]
    attn = "eager" if a.dtype == "float32" else "sdpa"
    dec, out = Path(a.decoded), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(a.model_dir, local_files_only=True)
    model = load_qwen35_dequantized(a.model_dir, kind, attn)
    peak_load = torch.cuda.max_memory_allocated()
    video_id = int(model.config.video_token_id)

    for clip in a.clips:
        arr = np.load(dec / f"{clip}.npy")
        info = json.loads((dec / f"{clip}.json").read_text())
        total, fps = int(arr.shape[0]), float(info["fps"])
        md = VideoMetadata(
            total_num_frames=total,
            fps=fps,
            width=int(arr.shape[2]),
            height=int(arr.shape[1]),
            duration=total / fps,
            video_backend="pyav",
        )
        msgs = [
            {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": EVENT_PROMPTS[clip]}]}
        ]
        text = proc.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        enc = proc(
            text=[text],
            videos=[arr],
            video_metadata=[md],
            return_tensors="pt",
            cap_pixels_per_frame=True,
        )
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
        if "mm_token_type_ids" in forced:
            forced["mm_token_type_ids"] = torch.cat(
                [
                    enc["mm_token_type_ids"][0],
                    torch.zeros(len(reply), dtype=enc["mm_token_type_ids"].dtype, device="cuda"),
                ]
            )[None]
        with torch.no_grad():
            logits = model(**forced).logits[0]
        positions = list(range(prompt_len, int(ids.shape[0])))
        lp = torch.log_softmax(logits[[p - 1 for p in positions]].double(), dim=-1).cpu().numpy()
        rows = []
        for i, p in enumerate(positions):
            top = np.argsort(-lp[i], kind="stable")[:32]
            rows.append(
                {
                    "position": p,
                    "target": int(ids[p]),
                    "target_logprob": float(lp[i][int(ids[p])]),
                    "top": [[int(t), float(lp[i][t])] for t in top],
                }
            )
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
        record = {
            "format": "llmp-video-g4-scores/1",
            "clip": clip,
            "dtype": a.dtype,
            "model_dir": a.model_dir,
            "container": a.container,
            "versions": {"transformers": transformers.__version__, "torch": torch.__version__},
            "prompt": EVENT_PROMPTS[clip],
            "prompt_len": prompt_len,
            "ids": idl,
            "frames": spans,
            "reply": reply,
            "rows": rows,
            "peak_bytes": int(max(peak_load, torch.cuda.max_memory_allocated())),
        }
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
    s = sub.add_parser("events")
    s.add_argument("--out-dir", required=True)
    s = sub.add_parser("decode")
    s.add_argument("--inputs", required=True)
    s.add_argument("--out-dir", required=True)
    s = sub.add_parser("golden")
    s.add_argument("--decoded", required=True)
    s.add_argument("--model-dir", required=True)
    s.add_argument("--out-dir", required=True)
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
    {
        "events": cmd_events,
        "decode": cmd_decode,
        "golden": cmd_golden,
        "hf-score": cmd_hf_score,
    }[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
