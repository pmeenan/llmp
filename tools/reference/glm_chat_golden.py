#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""transformers' renderings of GLM-4.7-Flash's chat template (slice F5).

The template is the staged GGUF's own ``tokenizer.chat_template`` (read from
the archived ``unsloth/GLM-4.7-Flash-GGUF`` file's header, SHA-256
d63ad536..., which is also zai-org/GLM-4.7-Flash's ``chat_template.jinja``
byte for byte in the chat-template corpus). It is rendered by
transformers' ``render_jinja_template`` on every conversation of
``tests/unit/data/chat/corpus-conversations.json``, passing messages and
options as llmpalooza does (docs/experiments/chat-template-corpus/collect.py:
role and content, reasoning_content when given, OpenAI-shaped tool calls,
``thinking`` beside ``enable_thinking``, the GGUF's BOS and EOS token texts,
``strftime_now`` fixed at 2026-10-02 12:34:56). It writes
``glm_chat_golden.json`` and ``provenance.json`` (golden.py) into OUT_DIR,
copied into ``docs/experiments/m35-glm-4-7-flash/golden/``. The archive holds
no zai-org tokenizer.json, so the cases carry text only; token IDs are
compared with llama.cpp's own tokenizer (docs/experiments/m35-glm-4-7-flash).
Run only through ``glm_chat_golden.sh`` (the pinned hf reference image, no
network).

  glm_chat_golden.py --hf-root /hf --conversations FILE --out-dir OUT_DIR \\
      --container IMAGE@DIGEST --command CMD
"""

import argparse
import datetime
import hashlib
import json
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))  # golden.py (python -I drops it)

import golden  # noqa: E402

import transformers  # noqa: E402
from transformers.utils import chat_template_utils  # noqa: E402

REVISION = "unsloth/GLM-4.7-Flash-GGUF@0d32489ecb9db6d2a4fc93bd27ef01519f95474d"
FILE = "GLM-4.7-Flash-Q8_0.gguf"
NOW = datetime.datetime(2026, 10, 2, 12, 34, 56)
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def gguf_metadata(path: Path, wanted: set) -> dict:
    """The named keys of a GGUF header (the tensors are not read)."""
    out = {}
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        _, _, count = struct.unpack("<IQQ", f.read(20))

        def string():
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n)

        def value(kind):
            if kind in SCALAR:
                return struct.unpack("<" + SCALAR[kind], f.read(struct.calcsize(SCALAR[kind])))[0]
            if kind == 8:
                return string()
            assert kind == 9
            inner, n = struct.unpack("<IQ", f.read(12))
            return [value(inner) for _ in range(n)]

        for _ in range(count):
            key = string().decode()
            (kind,) = struct.unpack("<I", f.read(4))
            v = value(kind)
            if key in wanted:
                out[key] = v
    return out


def template_messages(conv):
    """collect.py's: the messages as llmpalooza hands a template."""
    out = []
    for m in conv["messages"]:
        msg = {"role": m["role"], "content": m.get("content")}
        if "reasoning_content" in m:
            msg["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"):
            msg["tool_calls"] = [{"type": "function",
                                  "function": {"name": c["name"], "arguments": c["arguments"]}}
                                 for c in m["tool_calls"]]
        out.append(msg)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-root", required=True)
    parser.add_argument("--conversations", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--command", required=True)
    args = parser.parse_args()

    checkpoint = golden.archive_files(args.hf_root, REVISION, [FILE])
    path = Path(args.hf_root) / REVISION / FILE
    meta = gguf_metadata(path, {"tokenizer.chat_template", "tokenizer.ggml.tokens",
                                "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id"})
    template_bytes = meta["tokenizer.chat_template"]
    template = template_bytes.decode("utf-8")
    tokens = meta["tokenizer.ggml.tokens"]
    bos = tokens[meta["tokenizer.ggml.bos_token_id"]].decode("utf-8")
    eos = tokens[meta["tokenizer.ggml.eos_token_id"]].decode("utf-8")

    class FixedNow(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    chat_template_utils.datetime = FixedNow
    conversations = json.loads(Path(args.conversations).read_text())["conversations"]
    cases = []
    for conv in conversations:
        kwargs = dict(conv.get("options", {}))
        if "enable_thinking" in kwargs:
            kwargs["thinking"] = kwargs["enable_thinking"]
        kwargs["bos_token"] = bos
        kwargs["eos_token"] = eos
        entry = {"name": conv["name"]}
        try:
            rendered, _ = chat_template_utils.render_jinja_template(
                conversations=[template_messages(conv)], tools=conv.get("tools"),
                chat_template=template,
                add_generation_prompt=conv.get("add_generation_prompt", True), **kwargs)
            entry["text"] = rendered[0]
        except Exception as e:  # noqa: BLE001 (the template's own exceptions are results)
            entry["error"] = f"{type(e).__name__}: {e}"[:300]
        cases.append(entry)
    print(f"glm chat: {sum('text' in c for c in cases)}/{len(cases)} rendered")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "glm_chat_golden.json").write_text(json.dumps({
        "format": "llmp-glm-chat-golden/1",
        "renderer": f"transformers {transformers.__version__} render_jinja_template",
        "template_sha256": hashlib.sha256(template_bytes).hexdigest(),
        "now": NOW.isoformat(),
        "bos_token": bos,
        "eos_token": eos,
        "cases": cases,
    }, indent=1, ensure_ascii=False) + "\n")
    golden.write_provenance(
        out_dir,
        generator="tools/reference/glm_chat_golden.py",
        command=args.command,
        image=args.container,
        source_pin=f"transformers {transformers.__version__} (render_jinja_template)",
        checkpoints=[checkpoint],
        outputs=["glm_chat_golden.json"],
        inputs={"conversations": "tests/unit/data/chat/corpus-conversations.json",
                "conversations_sha256": golden.sha256_file(Path(args.conversations))},
    )


if __name__ == "__main__":
    main()
