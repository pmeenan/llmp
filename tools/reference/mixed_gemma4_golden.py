#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice AUDIO-3's combined image + audio reference: Gemma 4 E4B, one user turn, teacher-forced.

Offline in the pinned ``llmp-hf-reference`` image (mixed_gemma4_golden.sh is the driver):

    mixed_gemma4_golden.py hf-mixed --model-dir DIR --out-dir DIR --dtype float32|bfloat16
                           --images DIR --clips DIR [--answers DIR] [--device cuda]

transformers' ``Gemma4ForConditionalGeneration`` on the release's weights
(eager attention). Each sample (SAMPLES: one image, one clip) is one user
turn of the image part, the clip part (or the clip first) and the text
INSTRUCTION after both, rendered by the processor's chat template.

The image enters as llama.cpp mtmd fits it, not as the processor's own
resize (at most 280 soft tokens): ``vision_hf_gemma4_golden.py``'s
``target_size`` and ``fit`` (70 to 1120 soft tokens, bicubic, aspect kept on
black), its 16 x 16 patches and (x, y) positions, fed through the model's
``pixel_values`` and ``image_position_ids``. The processor renders the chat
(text, the audio's ``<|audio>`` run and its wrap, the image's wrap) around a
placeholder image of its own fit; this script then makes the image's run of
soft tokens (``<|image|>``, 258880) exactly the mtmd fit's token count
(``input_ids``, ``attention_mask`` and ``mm_token_type_ids`` edited in step).
The audio enters as ``audio_gemma4_golden.py hf-transcribe`` feeds it (a 16
kHz 16-bit mono WAV read by ``read_clip``, the processor's feature
extractor).

The answer is the F32 eager arm's greedy answer (at most 96 new tokens, stops
at the end of turn), generated once per sample (no ``--answers``) and
written to ``answers.json``; every arm (``--answers DIR``: that run) scores
that text as the assistant's answer, teacher-forced: the whole conversation
rendered again with the answer as the assistant turn, every answer position's
target token and its float64 log-softmax log-probability and top 32.

Writes ``pixels.<i>.u8`` (the fitted image, H x W x 3), ``ids.<i>.i32`` (the
full prompt + answer token ids), ``scores.<i>.jsonl``, ``answers.json`` and
``settings.json`` (each sample's parts in order, names, fitted size, token
counts, and where the media runs and their wraps sit in the ids).

    mixed_gemma4_golden.py pack --run LABEL=DIR ... --out-dir DIR --golden FILE ...

writes the arms as a safetensors golden: ``<label>.ids.<i>`` and
``<label>.score.<i>`` (F32, as audio_gemma4_golden.py's: the score tensor is
the flat triplets (position, target token, log-probability), the target's
log-softmax from the float64 arithmetic stored as F32), ``<label>.top.<i>``
(top-32 ids then their log-probabilities), and ``pixels.<i>`` (U8 [H, W, 3],
from the first run) with provenance.json (tools/reference/golden.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

INSTRUCTION = "Transcribe the audio, then describe the image in one sentence."
MAX_NEW_TOKENS = 96

# (image file in the vision inputs, clip path under the audio inputs, the
# order of the two media parts in the message).
SAMPLES = [
    ("photo.jpg", "lights.wav", "image-first"),
    ("shapes.png", "library.wav", "audio-first"),
    ("small.png", "spread/sp01.wav", "image-first"),
    ("tall.png", "spread/sp02.wav", "audio-first"),
    ("wide.png", "garden.wav", "image-first"),
    ("photo.jpg", "spread/sp03.wav", "audio-first"),
    ("shapes.png", "forecast.wav", "image-first"),
    ("small.png", "spread/sp04.wav", "audio-first"),
    ("tall.png", "spread/sp05.wav", "image-first"),
    ("wide.png", "spread/sp06.wav", "image-first"),
]


def run_hf_mixed(args) -> int:
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Gemma4ForConditionalGeneration
    import audio_gemma4_golden as ag
    import vision_hf_gemma4_golden as vg

    model_dir = Path(args.model_dir)
    kind = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = AutoProcessor.from_pretrained(model_dir)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        model_dir, torch_dtype=kind, attn_implementation="eager",
        device_map={"": args.device}).eval()
    vrope = model.model.vision_tower.rotary_emb.rope_type if hasattr(
        model.model.vision_tower, "rotary_emb") else "?"
    image_id, audio_id = model.config.image_token_id, model.config.audio_token_id
    boi_id, eoi_id = model.config.boi_token_id, model.config.eoi_token_id
    boa_id, eoa_id = model.config.boa_token_id, model.config.eoa_token_id
    answers = {}
    if args.answers:
        answers = json.loads((Path(args.answers) / "answers.json").read_text())
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def to_device(value):
        return value.to(args.device, kind) if value.is_floating_point() else value.to(args.device)

    def prepare(inputs, fitted_tokens, patches, positions):
        """The processor's tensors with the image's soft-token run made the mtmd fit's length."""
        ids = inputs["input_ids"][0]
        run = [p for p in range(len(ids)) if int(ids[p]) == image_id]
        first, last = run[0], run[-1] + 1
        if len(run) != last - first:
            raise SystemExit("the image's soft tokens are not one run")
        keep = lambda t: torch.cat([t[:, :first], t[:, first:first + 1].expand(-1, fitted_tokens),
                                    t[:, last:]], dim=1)
        made = {"input_ids": keep(inputs["input_ids"]),
                "attention_mask": keep(inputs["attention_mask"]),
                "mm_token_type_ids": keep(inputs["mm_token_type_ids"]),
                "pixel_values": patches[None], "image_position_ids": positions[None],
                "input_features": inputs["input_features"],
                "input_features_mask": inputs["input_features_mask"]}
        return {k: to_device(v) for k, v in made.items()}

    def runs_of(ids):
        """Contiguous runs of the media soft tokens, with the token before and after each."""
        found = []
        for name, token in (("image", image_id), ("audio", audio_id)):
            positions = [p for p, t in enumerate(ids) if t == token]
            if not positions:
                continue
            if positions[-1] - positions[0] + 1 != len(positions):
                raise SystemExit(f"{name}'s soft tokens are not one run")
            first, last = positions[0], positions[-1] + 1
            found.append({"kind": name, "first": first, "end": last, "rows": last - first,
                          "before": ids[first - 1], "after": ids[last]})
        return sorted(found, key=lambda r: r["first"])

    records = []
    new_answers = {}
    for i, (image_name, clip_name, order) in enumerate(SAMPLES):
        sid = f"{Path(image_name).stem}+{Path(clip_name).stem}"
        with Image.open(Path(args.images) / image_name) as opened:
            rgb = opened.convert("RGB")
        w, h = vg.target_size(*rgb.size)
        fitted = vg.fit(rgb, w, h)
        raw = fitted.tobytes()
        (out / f"pixels.{i}.u8").write_bytes(raw)
        pixels = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(h, w, 3)
        image = pixels.permute(2, 0, 1).float() / 255.0
        ph, pw = h // vg.PATCH, w // vg.PATCH
        patches = image.reshape(3, ph, vg.PATCH, pw, vg.PATCH).permute(1, 3, 2, 4, 0).reshape(
            ph * pw, -1)
        gx, gy = torch.meshgrid(torch.arange(pw), torch.arange(ph), indexing="xy")
        positions = torch.stack([gx, gy], dim=-1).reshape(ph * pw, 2)
        fitted_tokens = (pw // vg.POOL) * (ph // vg.POOL)
        samples = ag.read_clip(str(Path(args.clips) / clip_name))

        def turn(answer=None):
            media = [{"type": "image", "image": fitted}, {"type": "audio", "audio": samples}]
            if order == "audio-first":
                media.reverse()
            user = {"role": "user", "content": media + [{"type": "text", "text": INSTRUCTION}]}
            if answer is None:
                return [user]
            return [user, {"role": "assistant", "content": [{"type": "text", "text": answer}]}]

        prompt_in = processor.apply_chat_template(turn(), add_generation_prompt=True, tokenize=True,
                                                  return_dict=True, return_tensors="pt")
        prompt_kw = prepare(prompt_in, fitted_tokens, patches, positions)
        prompt_len = int(prompt_kw["input_ids"].shape[1])
        record = {"index": i, "id": sid, "image": image_name, "clip": clip_name, "order": order,
                  "parts": [image_name, clip_name] if order == "image-first"
                  else [clip_name, image_name],
                  "source": list(rgb.size), "fitted": [w, h], "image_tokens": fitted_tokens,
                  "processor_image_tokens": int((prompt_in["input_ids"][0] == image_id).sum()),
                  "audio_samples": int(len(samples)), "prompt": prompt_len}
        if sid in answers:
            answer = answers[sid]["text"]
        else:
            with torch.no_grad():
                generated = model.generate(**prompt_kw, max_new_tokens=MAX_NEW_TOKENS,
                                           do_sample=False)
            gen = generated[0, prompt_len:]
            answer = processor.decode(gen, skip_special_tokens=True)
            new_answers[sid] = {"text": answer, "generated_ids": [int(t) for t in gen],
                                "stopped": len(gen) < MAX_NEW_TOKENS}
        forced_in = processor.apply_chat_template(turn(answer), tokenize=True, return_dict=True,
                                                  return_tensors="pt")
        forced = prepare(forced_in, fitted_tokens, patches, positions)
        ids = forced["input_ids"][0].tolist()
        if ids[:prompt_len] != prompt_kw["input_ids"][0].tolist():
            raise SystemExit(f"{sid}: the answered turn's prompt differs from the generation prompt")
        (out / f"ids.{i}.i32").write_bytes(
            np.asarray(ids, "<i4").tobytes())
        with torch.no_grad():
            logits = model(**forced).logits[0, prompt_len - 1:len(ids) - 1].double()
        logp = torch.log_softmax(logits, dim=-1)
        with open(out / f"scores.{i}.jsonl", "w") as f:
            for k, p in enumerate(range(prompt_len, len(ids))):
                row = logp[k]
                top = torch.topk(row, 32)
                f.write(json.dumps({"position": p, "target": ids[p],
                                    "target_logprob": float(row[ids[p]]),
                                    "top": [[int(t), float(v)] for v, t in
                                            zip(top.values.tolist(), top.indices.tolist())]})
                        + "\n")
        record.update({"ids": len(ids), "scored": len(ids) - prompt_len,
                       "media": runs_of(ids), "head": ids[:4], "tail": ids[prompt_len:][-4:],
                       "answer": answer})
        records.append(record)
        print(json.dumps({k: v for k, v in record.items() if k != "answer"}), flush=True)
        del logits, logp
        torch.cuda.empty_cache()
    if new_answers:
        (out / "answers.json").write_text(json.dumps(new_answers, indent=1, sort_keys=True) + "\n")
    else:
        (out / "answers.json").write_text(json.dumps(answers, indent=1, sort_keys=True) + "\n")
    settings = {"generator": "tools/reference/mixed_gemma4_golden.py", "mode": "hf-mixed",
                "transformers": transformers.__version__, "torch": torch.__version__,
                "device": args.device, "dtype": args.dtype, "attn": "eager",
                "instruction": INSTRUCTION, "max_new_tokens": MAX_NEW_TOKENS,
                "answers_from": args.answers or "generated here",
                "vision_rope_type": vrope,
                "tokens": {"image": image_id, "audio": audio_id, "boi": boi_id, "eoi": eoi_id,
                           "boa": boa_id, "eoa": eoa_id},
                "samples": records}
    (out / "settings.json").write_text(json.dumps(settings, sort_keys=True) + "\n")
    return 0


def run_pack(args) -> int:
    import numpy as np
    import gemma3_mtmd_golden as i3
    import golden
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors, settings = [], {}
    for n, spec in enumerate(args.run):
        label, run = spec.split("=", 1)
        run = Path(run)
        s = json.loads((run / "settings.json").read_text().strip().splitlines()[-1])
        settings[label] = s
        for i, sample in enumerate(s["samples"]):
            if n == 0:
                w, h = sample["fitted"]
                raw = (run / f"pixels.{i}.u8").read_bytes()
                if len(raw) != w * h * 3:
                    raise SystemExit(f"{run}: pixels.{i} is not the fitted size")
                tensors.append((f"pixels.{i}", "U8", [h, w, 3], raw))
            ids = np.frombuffer((run / f"ids.{i}.i32").read_bytes(), "<i4")
            tensors.append((f"{label}.ids.{i}", "F32", [ids.size], ids.astype("<f4").tobytes()))
            rows = [json.loads(x) for x in (run / f"scores.{i}.jsonl").read_text().splitlines()]
            flat = np.array([[r["position"], r["target"], r["target_logprob"]] for r in rows],
                            dtype="<f4")
            tensors.append((f"{label}.score.{i}", "F32", list(flat.shape), flat.tobytes()))
            top = np.array([[t for t, _ in r["top"]] + [v for _, v in r["top"]] for r in rows],
                           dtype="<f4")
            tensors.append((f"{label}.top.{i}", "F32", list(top.shape), top.tobytes()))
    tensors.sort(key=lambda t: t[0])
    i3.write_safetensors(out / args.golden, tensors,
                         {"settings": json.dumps(settings, sort_keys=True)})
    (out / "settings.json").write_text(json.dumps(settings, indent=1, sort_keys=True) + "\n")
    checkpoints = [golden.archive_files(args.hf_root, args.repo, args.files,
                                        verify_bytes=tuple(args.verify))]
    inputs = {}
    for path, repo_dir in zip(args.inputs, args.inputs_repo_dirs):
        inputs[f"{repo_dir}/{Path(path).name}"] = golden.sha256_file(Path(path))
    golden.write_provenance(out, generator="tools/reference/mixed_gemma4_golden.py",
                            command=args.command, image=args.image, source_pin=args.source_pin,
                            checkpoints=checkpoints, outputs=[args.golden, "settings.json"],
                            inputs=inputs or None)
    print(json.dumps({"golden": args.golden, "tensors": len(tensors)}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("hf-mixed")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--images", required=True, help="the vision inputs directory")
    p.add_argument("--clips", required=True, help="the audio inputs directory")
    p.add_argument("--answers", default="", help="a run whose answers.json to teacher-force")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p = sub.add_parser("pack")
    p.add_argument("--run", action="append", required=True, help="LABEL=DIR")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--golden", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--source-pin", required=True)
    p.add_argument("--command", required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--files", nargs="+", required=True)
    p.add_argument("--verify", nargs="*", default=[])
    p.add_argument("--hf-root", required=True)
    p.add_argument("--inputs", nargs="*", default=[])
    p.add_argument("--inputs-repo-dirs", nargs="*", default=[])
    args = parser.parse_args()
    return {"hf-mixed": run_hf_mixed, "pack": run_pack}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
