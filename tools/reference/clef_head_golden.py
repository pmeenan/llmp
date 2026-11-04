#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Golden values for Clef's JointSchemaHead from upstream PyTorch.

Runs upstream ``joint_schema_model.py`` ``JointSchemaHead``, as each archived
Clef revision ships it, on that revision's real ``joint_head.safetensors``,
and writes the per-question logits and probabilities that
``tests/unit/clef_pipeline_test.cc`` compares the IR oracle
(``tests/support/clef_head_oracle.h``) with.

The inputs are synthetic but exactly reproducible: every hidden-state and
lexical-table value is an integer hash scaled by a power of two, so the C++
test builds bit-identical float32 inputs from the recipe recorded in the
output. The head runs in float64 (the reference values) and in float32 (for
information), with the checkpoint's BF16 weights widened exactly.

Run only through ``clef_head_golden.sh`` (the pinned PyTorch container, no
network, checkpoints mounted read-only). It follows the golden convention
(``golden.py``): ``OUT_DIR/clef_head_golden.json`` and
``OUT_DIR/provenance.json``, copied into
``docs/experiments/m35-clef-decision-head-and-execution/golden/``. Usage:

  clef_head_golden.py --out-dir OUT_DIR --container IMAGE@DIGEST --command CMD \\
      --checkpoint ROOT REPO@REVISION [--checkpoint ...]
"""

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # never write __pycache__ beside a checkpoint
sys.path.insert(0, str(Path(__file__).resolve().parent))  # golden.py (python -I drops it)

import golden  # noqa: E402
import torch  # noqa: E402

OUTPUT = "clef_head_golden.json"
INPUT_FILES = ("joint_head.safetensors", "joint_head_config.json", "joint_schema_model.py")

# The input recipe, which the C++ test reads back from the output.
SEQ_LEN = 16
VOCAB = 32
INPUT_IDS = [1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
HASH_MULTIPLIER = 2654435761
HIDDEN = {"seed": 12345, "scale_log2": -3}  # values in [-1/8, 1/8)
TABLE = {"seed": 67890, "scale_log2": -5}  # values in [-1/32, 1/32)
QUESTIONS = [
    {"question_id": "safe", "type": 0, "question_span": [5, 8],
     "option_spans": [[5, 7], [7, 8]], "option_ids": ["true", "false"]},
    {"question_id": "topic", "type": 1, "question_span": [8, 12],
     "option_spans": [[8, 9], [9, 11], [11, 12]], "option_ids": ["a", "b", "c"]},
    {"question_id": "quality", "type": 2, "question_span": [12, 16],
     "option_spans": [[12, 14], [14, 16]], "option_ids": ["0", "1"]},
]

SAFETENSORS_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def hashed_values(count, seed, scale_log2):
    """value(i) = (((i * K + seed) mod 2^32) >> 8) - 2^23, times 2^(scale_log2 - 23).

    Exact in float32 (a 24-bit integer times a power of two).
    """
    index = torch.arange(count, dtype=torch.int64)
    hashed = (index * HASH_MULTIPLIER + seed) & 0xFFFFFFFF
    centred = (hashed >> 8) - (1 << 23)
    return centred.to(torch.float64) * math.ldexp(1.0, scale_log2 - 23)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def read_safetensors(path):
    data = Path(path).read_bytes()
    (header_bytes,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8:8 + header_bytes])
    base = 8 + header_bytes
    tensors = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        begin, end = entry["data_offsets"]
        dtype = SAFETENSORS_DTYPES[entry["dtype"]]
        raw = bytearray(data[base + begin:base + end])
        tensors[name] = torch.frombuffer(raw, dtype=dtype).reshape(entry["shape"]).clone()
    return tensors


def load_upstream(directory):
    name = "clef_joint_schema_model_" + hashlib.sha256(str(directory).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, directory / "joint_schema_model.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up by name
    spec.loader.exec_module(module)
    return module


def run_case(root, repo_at_revision):
    directory = Path(root) / repo_at_revision
    upstream = load_upstream(directory)
    config = json.loads((directory / "joint_head_config.json").read_text())
    hidden_size = int(config["hidden_size"])
    state = read_safetensors(directory / "joint_head.safetensors")

    hidden = hashed_values(SEQ_LEN * hidden_size, **HIDDEN).reshape(1, SEQ_LEN, hidden_size)
    table = hashed_values(VOCAB * hidden_size, **TABLE).reshape(VOCAB, hidden_size)
    input_ids = torch.tensor([INPUT_IDS], dtype=torch.int64)
    attention_mask = torch.ones((1, SEQ_LEN), dtype=torch.int64)
    record = upstream.EncodedRecord(
        input_ids=tuple(INPUT_IDS),
        questions=tuple(
            upstream.EncodedQuestion(
                question_id=q["question_id"],
                question_type=q["type"],
                question_span=tuple(q["question_span"]),
                option_spans=tuple(tuple(s) for s in q["option_spans"]),
                option_ids=tuple(q["option_ids"]),
            )
            for q in QUESTIONS),
        record_id="clef_head_golden",
    )

    results = {}
    for label, dtype in (("fp64", torch.float64), ("fp32", torch.float32)):
        head = upstream.JointSchemaHead(**config)
        head.load_state_dict({k: v.to(dtype) for k, v in state.items()}, strict=True)
        head = head.to(dtype).eval()
        with torch.no_grad():
            logits = head(hidden.to(dtype), input_ids, attention_mask, [record],
                          table.to(dtype))[0]
        results[label] = [
            (row.to(torch.float64).tolist(),
             torch.softmax(row.to(torch.float64), dim=0).tolist()) for row in logits]

    questions = []
    for index, q in enumerate(QUESTIONS):
        questions.append({
            "question_id": q["question_id"],
            "option_ids": q["option_ids"],
            "logits": results["fp64"][index][0],
            "probabilities": results["fp64"][index][1],
            "logits_fp32": results["fp32"][index][0],
            "probabilities_fp32": results["fp32"][index][1],
        })
    head_path = directory / "joint_head.safetensors"
    return {
        "checkpoint": repo_at_revision,
        "hidden_size": hidden_size,
        "joint_head_config": config,
        "joint_head_bytes": head_path.stat().st_size,
        "joint_head_sha256": sha256(head_path),
        "joint_schema_model_sha256": sha256(directory / "joint_schema_model.py"),
        "questions": questions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--command", required=True, help="the command line that ran this")
    parser.add_argument("--checkpoint", nargs=2, action="append", required=True,
                        metavar=("ROOT", "REPO@REVISION"))
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    cases = [run_case(root, repo) for root, repo in args.checkpoint]
    output = {
        "generator": "tools/reference/clef_head_golden.py",
        "command": "tools/reference/clef_head_golden.sh",
        "container": args.container,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "reference": "upstream joint_schema_model.py JointSchemaHead, float64; probabilities "
                     "are softmax over each question's logits",
        "inputs": {
            "seq_len": SEQ_LEN,
            "vocab": VOCAB,
            "input_ids": INPUT_IDS,
            "hash_multiplier": HASH_MULTIPLIER,
            "hidden": HIDDEN,
            "table": TABLE,
            "layout": "hidden[t * hidden_size + c] = value(t * hidden_size + c); "
                      "table[v * hidden_size + c] = value(v * hidden_size + c)",
            "questions": QUESTIONS,
        },
        "cases": cases,
    }
    out_dir = Path(args.out_dir)
    (out_dir / OUTPUT).write_text(json.dumps(output, indent=1) + "\n")
    golden.write_provenance(
        out_dir,
        generator="tools/reference/clef_head_golden.py",
        command=args.command,
        image=args.container,
        source_pin="upstream joint_schema_model.py as each checkpoint revision ships it "
                   "(SHA-256 per case in the golden); torch " + torch.__version__,
        checkpoints=[golden.archive_files(root, repo, list(INPUT_FILES),
                                          verify_bytes=INPUT_FILES)
                     for root, repo in args.checkpoint],
        outputs=[OUTPUT],
        inputs=output["inputs"])


if __name__ == "__main__":
    main()
