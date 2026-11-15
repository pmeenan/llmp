#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice P6a-2c's Qwen3-TTS talker and code-predictor references (prereg-talker.json).

Run only through qwen3_tts_talker_golden.sh, offline, in llmp-tts-reference:20261103.

forced: for each clip of docs/experiments/m35-p6a-qwen3-tts/inputs (text, speaker, language),
  upstream's F32 free-running greedy generation (talker and subtalker greedy, repetition penalty
  1.0, streaming prompt) gives the frames; their rows are then fed back (teacher forcing) to the
  F32 and the BF16 talker and code predictor in one causal forward each. Written per clip:
    <name>.rows.i32      I32 [rows, 17]: each talker row's side IDs (codec table, the code
                         predictor's 15 tables, the text table; -1 none), prompt then frames
    <name>.tokens.i32    I32 [rows]: each row's history token (its codec ID; a role row's
                         codec_pad, which no table reads)
    <name>.frames.i32    I32 [frames, 16]: F32's greedy frames
    <name>.<dtype>.code0.f32   F32 [frames + 1, 3072]: the talker's logits of the rows
                         predicting each frame's first code and the end (prompt's last row on)
    <name>.<dtype>.cp.f32      F32 [frames, 15, 2048]: the code predictor's logits of codes
                         1..15 of each frame, its earlier codes forced
  and summary.json: per clip each dtype's argmax agreement with F32's and KL(F32 || dtype) at
  temperature 1, codebook 0 (suppressed range masked as upstream masks it) and codebooks 1..15,
  and how upstream's own prompt rows compare with the rows rebuilt from rows.i32.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden  # noqa: E402

GENERATOR = "tools/reference/qwen3_tts_talker_golden.py"
TALKER_REPO = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice@85e237c12c027371202489a0ec509ded67b5e4b5"
GROUPS = 16
MAX_FRAMES = 1024


def versions():
    import torch
    import transformers
    return {"torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": transformers.__version__, "qwen_tts": "0.1.1"}


def exact_f32():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def load(path, dtype):
    from qwen_tts import Qwen3TTSModel
    m = Qwen3TTSModel.from_pretrained(path, device_map="cuda:0", dtype=dtype,
                                      attn_implementation="sdpa")
    m.model.eval()
    return m


def side_rows(cfg, input_id, speaker, language, frames):
    """Each talker row's IDs as upstream's generate sums them (streaming, CustomVoice)."""
    t = cfg.talker_config
    ids = [int(x) for x in input_id]
    lang = t.codec_language_id[language.lower()]
    spk = t.spk_id[speaker.lower()]
    none = [-1] * (GROUPS - 1)
    rows, tokens = [], []
    for x in ids[:3]:  # the role: <|im_start|>assistant\n, text alone
        rows.append([-1] + none + [x])
        tokens.append(t.codec_pad_id)
    codec = [t.codec_think_id, t.codec_think_bos_id, lang, t.codec_think_eos_id, spk,
             t.codec_pad_id, t.codec_bos_id]
    text = [cfg.tts_pad_token_id] * (len(codec) - 2) + [cfg.tts_bos_token_id]
    for c, x in zip(codec[:-1], text):
        rows.append([c] + none + [x])
        tokens.append(c)
    rows.append([codec[-1]] + none + [ids[3]])  # the first text token and codec_bos
    tokens.append(codec[-1])
    trailing = ids[4:-5] + [cfg.tts_eos_token_id]
    for f, frame in enumerate(frames):
        x = trailing[f] if f < len(trailing) else cfg.tts_pad_token_id
        rows.append([int(frame[0])] + [int(c) for c in frame[1:]] + [x])
        tokens.append(int(frame[0]))
    return rows, tokens


def embed(talker, rows):
    import torch
    r = torch.tensor(rows, device=talker.device)
    codec = talker.get_input_embeddings()
    stack = talker.code_predictor.get_input_embeddings()
    out = torch.zeros(r.shape[0], codec.weight.shape[1], device=r.device, dtype=codec.weight.dtype)
    for i in range(r.shape[0]):
        if r[i, 0] >= 0:
            out[i] += codec(r[i, 0])
        for g in range(GROUPS - 1):
            if r[i, 1 + g] >= 0:
                out[i] += stack[g](r[i, 1 + g])
        if r[i, GROUPS] >= 0:
            out[i] += talker.text_projection(talker.get_text_embeddings()(r[i, GROUPS:GROUPS + 1]))[0]
    return out


def forced(talker, rows, prompt_rows, frames):
    """Teacher-forced talker logits (rows predicting each frame's first code, then the end) and
    code-predictor logits for codes 1..15 of each frame."""
    import torch
    e = embed(talker, rows)[None]
    n = e.shape[1]
    pos = torch.arange(n, device=e.device).view(1, 1, -1).expand(3, 1, -1)
    with torch.inference_mode():
        h = talker.model(inputs_embeds=e, attention_mask=torch.ones(1, n, device=e.device,
                         dtype=torch.long), position_ids=pos, use_cache=False).last_hidden_state
        code0 = talker.codec_head(h)[0, prompt_rows - 1:].float()
        cp = talker.code_predictor
        f = torch.tensor(frames, device=e.device)
        stack = cp.get_input_embeddings()
        x = [h[0, prompt_rows - 1:prompt_rows - 1 + len(frames)],
             talker.get_input_embeddings()(f[:, 0])]
        x += [stack[g](f[:, 1 + g]) for g in range(GROUPS - 2)]
        x = cp.small_to_mtp_projection(torch.stack(x, dim=1))
        p = torch.arange(GROUPS, device=e.device).view(1, -1).expand(len(frames), -1)
        hc = cp.model(inputs_embeds=x, position_ids=p, use_cache=False).last_hidden_state
        logits = torch.stack([cp.lm_head[g](hc[:, g + 1]) for g in range(GROUPS - 1)], dim=1)
    return code0, logits.float()


def masked(cfg, code0):
    t = cfg.talker_config
    m = code0.clone()
    keep = t.codec_eos_token_id
    m[:, t.vocab_size - 1024:keep] = float("-inf")
    m[:, keep + 1:] = float("-inf")
    m[:2, keep] = float("-inf")  # min_new_tokens 2: no end before the third frame
    return m


def compare(ref, got):
    import torch
    agree = (ref.argmax(-1) == got.argmax(-1)).float().mean().item()
    lp = torch.log_softmax(ref, -1)
    lq = torch.log_softmax(got, -1)
    pr = lp.exp()
    kl = torch.where(pr > 0, pr * (lp - lq), torch.zeros_like(pr)).sum(-1)
    return {"agreement": agree, "kl_mean": kl.mean().item(), "kl_max": kl.max().item()}


def cmd_forced(args):
    import numpy as np
    import torch
    exact_f32()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clips = [json.loads(p.read_text()) for p in sorted(Path(args.inputs).glob("*.json"))]
    f32 = load(args.talker, torch.float32)
    cfg = f32.model.config
    seen = {}

    def spy_talker(inner):
        def spy(*a, **k):
            seen["prompt"] = k["inputs_embeds"][0].detach().float()
            seen["trailing"] = k["trailing_text_hidden"][0].detach().float()
            return inner(*a, **k)
        return spy
    f32.model.talker.generate = spy_talker(f32.model.talker.generate)
    captured = []
    inner = f32.model.generate

    def spy(*a, **k):
        seen["input_id"] = k["input_ids"][0][0].detach().cpu().tolist()
        result = inner(*a, **k)
        captured.append(result[0][0].detach().cpu().numpy().astype("<i4"))
        return result
    f32.model.generate = spy
    summary, outputs, ends = {}, [], {}
    for clip in clips:
        name = clip["name"]
        captured.clear()
        with torch.inference_mode():
            f32.generate_custom_voice(text=clip["text"], speaker=clip["speaker"],
                                      language=clip["language"], non_streaming_mode=False,
                                      do_sample=False, subtalker_dosample=False,
                                      repetition_penalty=1.0, max_new_tokens=MAX_FRAMES)
        frames = captured[0]
        ends[name] = int(frames.shape[0]) < MAX_FRAMES
        rows, tokens = side_rows(cfg, seen["input_id"], clip["speaker"], clip["language"],
                                 frames.tolist())
        prompt_rows = len(rows) - len(frames)
        with torch.inference_mode():
            rebuilt = embed(f32.model.talker, rows[:prompt_rows]).float()
        prompt_diff = (rebuilt - seen["prompt"]).abs().max().item()
        if seen["prompt"].shape[0] != prompt_rows or prompt_diff > 1e-5:
            raise SystemExit(f"{name}: rebuilt prompt rows differ from upstream's ({prompt_diff})")
        (out / f"{name}.rows.i32").write_bytes(np.asarray(rows, dtype="<i4").tobytes())
        (out / f"{name}.tokens.i32").write_bytes(np.asarray(tokens, dtype="<i4").tobytes())
        (out / f"{name}.frames.i32").write_bytes(np.ascontiguousarray(frames, "<i4").tobytes())
        outputs += [f"{name}.rows.i32", f"{name}.tokens.i32", f"{name}.frames.i32"]
        code0, cp = forced(f32.model.talker, rows, prompt_rows, frames.tolist())
        greedy = masked(cfg, code0).argmax(-1).cpu().numpy()
        want = np.append(frames[:, 0], cfg.talker_config.codec_eos_token_id)
        summary[name] = {"frames": int(frames.shape[0]), "prompt_rows": prompt_rows,
                         "eos": ends[name], "prompt_rows_max_abs_diff": prompt_diff,
                         "f32_forced_vs_free_code0": float((greedy == want).mean()),
                         "f32_forced_vs_free_cp": float(
                             (cp.argmax(-1).cpu().numpy() == frames[:, 1:]).mean())}
        seen[name] = (rows, prompt_rows, frames, code0, cp)
        for tag, x in (("code0", code0), ("cp", cp)):
            (out / f"{name}.float32.{tag}.f32").write_bytes(x.cpu().numpy().astype("<f4").tobytes())
            outputs.append(f"{name}.float32.{tag}.f32")
    del f32
    torch.cuda.empty_cache()
    bf16 = load(args.talker, torch.bfloat16)
    for clip in clips:
        name = clip["name"]
        rows, prompt_rows, frames, code0, cp = seen[name]
        b0, bcp = forced(bf16.model.talker, rows, prompt_rows, frames.tolist())
        for tag, x in (("code0", b0), ("cp", bcp)):
            (out / f"{name}.bfloat16.{tag}.f32").write_bytes(x.cpu().numpy().astype("<f4").tobytes())
            outputs.append(f"{name}.bfloat16.{tag}.f32")
        summary[name]["bfloat16"] = {
            "code0": compare(masked(cfg, code0), masked(cfg, b0)),
            "cp": compare(cp.reshape(-1, cp.shape[-1]), bcp.reshape(-1, bcp.shape[-1]))}
        print(name, json.dumps(summary[name]), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    outputs.append("summary.json")
    ckpt = golden.archive_files(args.hf_root, TALKER_REPO, [
        "config.json", "generation_config.json", "model.safetensors", "tokenizer_config.json",
        "vocab.json", "merges.txt"], verify_bytes=("config.json", "generation_config.json"))
    golden.write_provenance(
        out, generator=GENERATOR, command=args.command, image=args.image,
        source_pin="qwen-tts==0.1.1 (llmp-tts-reference:20261103): "
                   "Qwen3TTSModel.generate_custom_voice, then teacher-forced talker and "
                   "code-predictor forwards", checkpoints=[ckpt], outputs=outputs,
        extra={"versions": versions(), "max_frames": MAX_FRAMES,
               "f32": "TF32 off, highest matmul precision", "attention": "sdpa"})


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("forced")
    p.add_argument("--talker", required=True)
    p.add_argument("--inputs", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--hf-root", default="/archive")
    p.add_argument("--image", default="")
    p.add_argument("--command", default="")
    p.set_defaults(run=cmd_forced)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
