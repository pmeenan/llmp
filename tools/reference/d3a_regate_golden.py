#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""D3a's re-gate golden from llama.cpp v0.9.0 (prereg-d3a-regate.json).

    d3a_regate_golden.py pack --hf-root DIR --components WORK --rowcount RUN.json
        --ids IDS.i32 --out-dir OUT --image NAME@sha256:... --source-pin PIN --command CMD

Packs two references the D3a re-gate reads, both from the llmp-llamacpp-reference
v0.9.0 image, into OUT (copied unchanged to
docs/experiments/m35-d3a-ggml-v090/golden/) with ``provenance.json``
(golden.py):

- ``gemma26_components.safetensors``: from ``gemma4_components_golden.sh run
  WORK``, llama.cpp's full log-probability rows of the Gemma 4 26B-A4B GGUF at
  the prompt [2, 818]'s frontier and after its argmax T, at n_ubatch 1 and 4:
  tensor ``logprobs`` F32 [2 geometries][2 rows][vocab]; metadata the prompt, T
  and each row's argmax. ComponentsGemma4ModelsGpu.Gemma26 measures llama.cpp's
  distance from its FP64 reference executor with them.
- ``llama1b_rowcount.json``: ``batch_sensitivity_golden.sh rowcount OUT
  llama1b``'s result (``llmp-row-count/1`` as the VQ golden's row_count.json,
  one model): the first two rows of a two-row against a four-row probe at the VQ
  probe positions over Llama 3.2 1B Q4_K_M's own tokenization of the VQ passage.
  DenseDecoderServingGpu's Q4_K_M joined-wave rule read it until 2026-12-15
  (now docs/experiments/m6-dense-joined-spread, dense_joined_golden.py).
"""

from __future__ import annotations

import argparse
import array
import json
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden  # noqa: E402

GENERATOR = "tools/reference/d3a_regate_golden.py"
GEMMA26 = "unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841"
GEMMA26_FILE = "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"
LLAMA1B = "bartowski/Llama-3.2-1B-Instruct-GGUF@067b946cf014b7c697f3654f621d577a3e3afd1c"
LLAMA1B_FILE = "Llama-3.2-1B-Instruct-Q4_K_M.gguf"
PROMPT = [2, 818]
COMPONENTS = "gemma26_components.safetensors"
ROWCOUNT = "llama1b_rowcount.json"


def rows_of(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_safetensors(path: Path, name: str, shape: list[int], data: bytes,
                      metadata: dict[str, str]) -> None:
    header = {"__metadata__": metadata,
              name: {"dtype": "F32", "shape": shape, "data_offsets": [0, len(data)]}}
    blob = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    blob += b" " * ((8 - len(blob) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        f.write(data)


def pack(args) -> int:
    work, out = Path(args.components), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pick = rows_of(work / "pick.jsonl")[1]["top"][0][0]
    values, vocab, argmax = array.array("f"), None, {}
    for ub in (1, 4):
        rows = rows_of(work / f"ub{ub}.jsonl")
        if [r["target"] for r in rows] != PROMPT[1:] + [pick, 0]:
            raise SystemExit(f"ub{ub}: targets {[r['target'] for r in rows]}")
        for label, r in (("frontier", rows[1]), ("decode", rows[2])):
            row = {int(t): float(lp) for t, lp in r["top"]}
            if sorted(row) != list(range(len(row))) or vocab not in (None, len(row)):
                raise SystemExit(f"ub{ub} {label}: not a full row of the vocabulary")
            vocab = len(row)
            values.extend(row[t] for t in range(vocab))
            argmax[f"ub{ub}.{label}"] = r["top"][0][0]
    if sys.byteorder != "little":
        raise SystemExit("little-endian hosts only")
    write_safetensors(out / COMPONENTS, "logprobs", [2, 2, vocab], values.tobytes(), {
        "prompt": json.dumps(PROMPT), "decode_token": str(pick), "argmax": json.dumps(argmax),
        "geometries": "n_ubatch 1, 4 (flash attention on, n_batch 2048)",
        "rows": "frontier (after the prompt), decode (after the decode token)",
        "values": "float64 log-softmax of llama_get_logits_ith, stored as float32"})
    result = json.loads(Path(args.rowcount).read_text().strip().splitlines()[-1])
    document = {"format": "llmp-row-count/1", "probes": [2, 4],
                "settings": {k: result[k] for k in ("n_ctx", "flash_attn", "swa_full", "chunk")},
                "models": {"llama1b": {"checkpoint": LLAMA1B, "file": LLAMA1B_FILE,
                                       "positions": result["positions"]}}}
    (out / ROWCOUNT).write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    golden.write_provenance(
        out, generator=GENERATOR, command=args.command, image=args.image,
        source_pin=args.source_pin,
        checkpoints=[golden.archive_files(args.hf_root, GEMMA26, [GEMMA26_FILE]),
                     golden.archive_files(args.hf_root, LLAMA1B, [LLAMA1B_FILE])],
        outputs=[COMPONENTS, ROWCOUNT],
        inputs={"components": {"prompt": PROMPT, "decode_token": pick,
                               "dumper": "tools/reference/llamacpp_logits.cc",
                               "dumper_sha256": golden.sha256_file(Path(args.logits_dumper))},
                "rowcount": {"ids": {"sha256": golden.sha256_file(Path(args.ids)),
                                     "tokenizer": f"{LLAMA1B}/{LLAMA1B_FILE}"},
                             "passage": "docs/experiments/m35-vq-verify-equivalence/inputs/passage.txt",
                             "dumper": "tools/reference/batch_sensitivity.cc",
                             "dumper_sha256": golden.sha256_file(Path(args.rowcount_dumper))}})
    print(json.dumps({"decode_token": pick, "argmax": argmax, "vocab": vocab}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("pack")
    for flag in ("--hf-root", "--components", "--rowcount", "--ids", "--out-dir", "--image",
                 "--source-pin", "--command", "--logits-dumper", "--rowcount-dumper"):
        p.add_argument(flag, required=True)
    return pack(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
