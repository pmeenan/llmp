#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Golden final-norm hidden states of the Clef-Flash (Qwen3.5-9B) backbone.

Slice I2's references for the engine's hidden-state export
(engine/prefill.h PromptWork::hidden; tests/unit/hidden_export_gpu_test.cc):

``hf`` (inside ``llmp-hf-reference``, GPU, offline): transformers'
``Qwen3_5ForConditionalGeneration`` on the archived BF16 checkpoint
``Cloudflare/clef-flash``; the text model's ``last_hidden_state`` (after the
final norm, what Clef's head reads) of four ragged prompts, each from an
empty cache. The reference truth is the float32 model (BF16 weights widened
exactly); the BF16 model alone and the BF16 model over the four prompts
batched (right padding, attention mask) are its self-variance, recorded in
the output's metadata before any native run. The output-head rows of a few
token IDs are recorded too: ``lm_head.weight[ids]`` widened from BF16
(exact), and the GGUF's ``output.weight`` rows decoded by ``gguf``'s own
dequantizer (the cross-stage weight read's references).

``pack`` (host Python, standard library only): llama.cpp's per-token
final-norm rows (``llamacpp_hidden``: its graph's ``result_norm`` at every
position, what ``llama-embedding --pooling none`` returns for an ordinary
decoder; the GGUF's arch ``clef`` routes the embeddings API to its decision
head instead) on the Clef-Flash GGUF over the same IDs, flash attention on
and off (its self-variance), packed into the GGUF golden.

Both write ``<file>.safetensors`` and ``provenance.json`` (golden.py). Rows
stored: every row of the first prompt, every 16th row and the last of the
others (the test compares every row the engine returns at those indices).

Run only through ``qwen35_hidden_golden.sh``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import golden  # noqa: E402

BF16_REPO = "Cloudflare/clef-flash@17f0b0ad64efb65d273590632833508766b2aae6"
GGUF_REPO = "ggml-org/Clef-Flash-GGUF@4a192915ef971886004b5b13294f2b4c7a7fc39d"
GGUF_FILE = "Clef-Flash-Q4_K_M.gguf"
CORPUS_SHA256 = "55381941fdb19f99a88c5170f25d7cbc3e091d7d839a8776ac491a593c978ceb"
# The prompts: the corpus's characters from each offset, tokenized by the
# checkpoint's tokenizer without special tokens, cut to each length.
OFFSETS = [1000, 200003, 400009, 700001]
LENGTHS = [29, 211, 640, 1100]
STRIDE = 16
# Output-head rows read across stages (Clef's option tokens are ordinary IDs).
LEXICAL_IDS = [0, 1, 13, 220, 1000, 12345, 151643, 248044, 248319]
BF16_FILES = ["config.json", "model.safetensors.index.json", "tokenizer.json",
              "tokenizer_config.json"] + [f"model-0000{i}-of-00004.safetensors" for i in range(1, 5)]


def stored_rows(document: int, n: int) -> list[int]:
    if document == 0:
        return list(range(n))
    rows = list(range(0, n, STRIDE))
    if rows[-1] != n - 1:
        rows.append(n - 1)
    return rows


def write_safetensors(path: Path, tensors: list[tuple[str, str, list[int], bytes]],
                      metadata: dict[str, str]) -> None:
    header: dict = {"__metadata__": metadata}
    offset = 0
    for name, dtype, shape, data in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    blob = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    blob += b" " * ((8 - len(blob) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        for _, _, _, data in tensors:
            f.write(data)


def relative_errors(a, b) -> list[float]:
    """Per row ||a - b|| / ||b|| (rows of floats)."""
    out = []
    for x, y in zip(a, b):
        num = sum((p - q) * (p - q) for p, q in zip(x, y))
        den = sum(q * q for q in y)
        out.append((num / den) ** 0.5 if den > 0 else float("inf"))
    return out


def run_hf(args) -> int:
    import torch
    import transformers
    import gguf

    root = Path(args.hf_root)
    model_dir = root / BF16_REPO
    corpus = Path(args.corpus).read_bytes()
    if hashlib.sha256(corpus).hexdigest() != CORPUS_SHA256:
        raise SystemExit("the corpus is not the pinned one")
    text = corpus.decode("utf-8")
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    documents = []
    for offset, length in zip(OFFSETS, LENGTHS):
        ids = tokenizer(text[offset:offset + 8 * length], add_special_tokens=False)["input_ids"]
        if len(ids) < length:
            raise SystemExit("a passage is shorter than its length")
        documents.append(ids[:length])
    out = Path(args.out_dir)
    for d, ids in enumerate(documents):
        (out / f"doc{d}.i32").write_bytes(b"".join(struct.pack("<i", i) for i in ids))

    torch.manual_seed(0)
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    text_model = model.model.language_model

    def solo():
        rows = []
        with torch.no_grad():
            for ids in documents:
                h = text_model(input_ids=torch.tensor([ids], device="cuda"),
                               use_cache=False).last_hidden_state
                rows.append(h[0].to(torch.float64).cpu())
        return rows

    def batched():
        longest = max(len(i) for i in documents)
        ids = torch.zeros((len(documents), longest), dtype=torch.int64)
        mask = torch.zeros_like(ids)
        for b, doc in enumerate(documents):
            ids[b, :len(doc)] = torch.tensor(doc)
            mask[b, :len(doc)] = 1
        with torch.no_grad():
            h = text_model(input_ids=ids.cuda(), attention_mask=mask.cuda(),
                           use_cache=False).last_hidden_state
        return [h[b, :len(doc)].to(torch.float64).cpu() for b, doc in enumerate(documents)]

    bf16_solo = solo()
    bf16_batched = batched()
    head = model.lm_head.weight.detach()
    lexical_bf16 = head[torch.tensor(LEXICAL_IDS, device=head.device)].to(torch.float32).cpu()
    model = model.float()
    text_model = model.model.language_model
    fp32_solo = solo()
    del model

    # The GGUF head's rows, decoded by gguf's reference dequantizer.
    reader = gguf.GGUFReader(str(Path(args.gguf)))
    tensor = next(t for t in reader.tensors if t.name == "output.weight")
    rows = tensor.data[LEXICAL_IDS]
    lexical_gguf = gguf.quants.dequantize(rows, tensor.tensor_type).astype("float32")

    variance = {}
    tensors = []
    for d, ids in enumerate(documents):
        keep = stored_rows(d, len(ids))
        truth = fp32_solo[d][keep]
        stats = {}
        for name, other in (("bf16_solo", bf16_solo[d]), ("bf16_batched", bf16_batched[d])):
            err = relative_errors(other[keep].tolist(), truth.tolist())
            stats[name] = {"max": max(err), "mean": sum(err) / len(err)}
        err = relative_errors(bf16_batched[d][keep].tolist(), bf16_solo[d][keep].tolist())
        stats["bf16_batched_vs_solo"] = {"max": max(err), "mean": sum(err) / len(err)}
        variance[str(d)] = stats
        tensors.append((f"ids.{d}", "I32", [len(ids)], struct.pack(f"<{len(ids)}i", *ids)))
        tensors.append((f"rows.{d}", "I32", [len(keep)], struct.pack(f"<{len(keep)}i", *keep)))
        for name, value in (("fp32", truth), ("bf16", bf16_solo[d][keep])):
            flat = value.to(torch.float32).contiguous().numpy().tobytes()
            tensors.append((f"hidden.{name}.{d}", "F32", list(value.shape), flat))
    tensors.append(("lexical.ids", "I32", [len(LEXICAL_IDS)],
                    struct.pack(f"<{len(LEXICAL_IDS)}i", *LEXICAL_IDS)))
    tensors.append(("lexical.bf16", "F32", list(lexical_bf16.shape),
                    lexical_bf16.contiguous().numpy().tobytes()))
    tensors.append(("lexical.gguf", "F32", list(lexical_gguf.shape), lexical_gguf.tobytes()))
    meta = {"variance": json.dumps(variance, sort_keys=True),
            "reference": "transformers Qwen3_5ForConditionalGeneration.model.language_model "
                         "last_hidden_state; truth float32 (BF16 weights widened)",
            "gguf_output_type": str(tensor.tensor_type.name)}
    name = "qwen35_hidden_hf.safetensors"
    write_safetensors(out / name, tensors, meta)
    print(json.dumps({"variance": variance}, indent=1, sort_keys=True))
    checkpoints = [
        golden.archive_files(root, BF16_REPO, BF16_FILES, verify_bytes=("config.json",)),
        golden.archive_files(root, GGUF_REPO, [GGUF_FILE]),
    ]
    golden.write_provenance(
        out, generator="tools/reference/qwen35_hidden_golden.py", command=args.command,
        image=args.image,
        source_pin=f"transformers=={transformers.__version__}, gguf=={gguf.__version__ if hasattr(gguf, '__version__') else '0.19.0'}, torch {torch.__version__}",
        checkpoints=checkpoints, outputs=[name],
        inputs={"corpus_sha256": CORPUS_SHA256, "offsets": OFFSETS, "lengths": LENGTHS,
                "stride": STRIDE, "lexical_ids": LEXICAL_IDS,
                "tokenizer": "the checkpoint's tokenizer.json, add_special_tokens=False"})
    return 0


def run_pack(args) -> int:
    hf = Path(args.hf_root)
    ids_dir = Path(args.ids_dir)
    out = Path(args.out_dir)
    settings = {k: json.loads(Path(v).read_text().strip().splitlines()[-1])
                for k, v in (("fa_on", args.settings_on), ("fa_off", args.settings_off))}
    n_embd = settings["fa_on"]["n_embd"]
    tensors, variance = [], {}
    d = 0
    while (ids_dir / f"doc{d}.i32").exists():
        raw = (ids_dir / f"doc{d}.i32").read_bytes()
        ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
        keep = stored_rows(d, len(ids))
        rows = {}
        for k, directory in (("fa_on", args.on_dir), ("fa_off", args.off_dir)):
            blob = (Path(directory) / f"doc{d}.f32").read_bytes()
            if len(blob) != len(ids) * n_embd * 4:
                raise SystemExit(f"doc{d}: {k} rows are not every position")
            rows[k] = [list(struct.unpack_from(f"<{n_embd}f", blob, r * n_embd * 4)) for r in keep]
        err = relative_errors(rows["fa_off"], rows["fa_on"])
        variance[str(d)] = {"fa_off_vs_on": {"max": max(err), "mean": sum(err) / len(err)}}
        tensors.append((f"ids.{d}", "I32", [len(ids)], struct.pack(f"<{len(ids)}i", *ids)))
        tensors.append((f"rows.{d}", "I32", [len(keep)], struct.pack(f"<{len(keep)}i", *keep)))
        for k in ("fa_on", "fa_off"):
            flat = b"".join(struct.pack(f"<{n_embd}f", *r) for r in rows[k])
            tensors.append((f"hidden.{k}.{d}", "F32", [len(keep), n_embd], flat))
        d += 1
    name = "qwen35_hidden_gguf.safetensors"
    write_safetensors(out / name, tensors,
                      {"variance": json.dumps(variance, sort_keys=True),
                       "settings": json.dumps(settings, sort_keys=True),
                       "reference": "llama.cpp result_norm (output norm rows) at every position"})
    print(json.dumps({"variance": variance}, indent=1, sort_keys=True))
    src = Path(__file__).resolve().parent / "llamacpp_hidden.cc"
    golden.write_provenance(
        out, generator="tools/reference/qwen35_hidden_golden.py", command=args.command,
        image=args.image, source_pin=args.source_pin,
        checkpoints=[golden.archive_files(hf, GGUF_REPO, [GGUF_FILE])], outputs=[name],
        inputs={"ids": "the hf golden's ids (same documents)", "settings": settings,
                "llamacpp_hidden_sha256": golden.sha256_file(src),
                "binary_sha256": args.binary_sha256})
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    h = sub.add_parser("hf")
    h.add_argument("--hf-root", required=True)
    h.add_argument("--corpus", required=True)
    h.add_argument("--gguf", required=True)
    h.add_argument("--out-dir", required=True)
    h.add_argument("--image", required=True)
    h.add_argument("--command", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--hf-root", required=True)
    p.add_argument("--ids-dir", required=True)
    p.add_argument("--on-dir", required=True)
    p.add_argument("--off-dir", required=True)
    p.add_argument("--settings-on", required=True)
    p.add_argument("--settings-off", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--source-pin", required=True)
    p.add_argument("--binary-sha256", required=True)
    p.add_argument("--command", required=True)
    args = parser.parse_args()
    return run_hf(args) if args.mode == "hf" else run_pack(args)


if __name__ == "__main__":
    sys.exit(main())
