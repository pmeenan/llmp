#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Golden values for gpt-oss from Hugging Face transformers (slice F4).

Two goldens from the archived ``openai/gpt-oss-120b`` (the source model of
ggml-org's GGUF; no weights are read):

- ``gpt_oss_yarn_golden.json``: transformers' own ``GptOssConfig`` built
  from ``config.json`` (its ``rope_scaling`` states ``truncate: false``) and
  transformers' YaRN initialization (``modeling_rope_utils.
  ROPE_INIT_FUNCTIONS["yarn"]``) run twice: as configured (the unrounded
  correction range) and with ``truncate`` forced true (rounded outward, as
  ggml_rope_yarn_corr_dims rounds it): each case's ``inv_freq`` (one a
  rotary pair, float32 as upstream forms it, written as float64) and
  ``attention_factor``. ``tests/unit/gpt_oss_rope_test.cc`` (the reference
  executor) and ``gpt_oss_rope_gpu_test.cc`` (the GGML lowering) compare
  against it.
- ``gpt_oss_harmony_golden.json``: ``chat_template.jinja`` (byte for byte
  the GGUF's ``tokenizer.chat_template``, SHA-256 a4c9919c...) rendered by
  transformers' ``render_jinja_template`` on every conversation of
  ``tests/unit/data/chat/corpus-conversations.json``, each with
  ``reasoning_effort`` unset, ``low`` and ``high``, passing messages and
  options as llmpalooza does (docs/experiments/chat-template-corpus/
  collect.py: role and content, reasoning_content when given, OpenAI-shaped
  tool calls, ``thinking`` beside ``enable_thinking``, the tokenizer's BOS
  and EOS texts, ``strftime_now`` fixed at 2026-10-02 12:34:56), with each
  rendering's IDs from ``tokenizer.json`` (the tokenizers library, no
  special tokens added). ``tests/unit/gpt_oss_chat_test.cc`` holds the
  interpreter and ``ChatTemplate``'s choice to it.

It writes both and their ``provenance.json`` (the golden convention,
golden.py) into OUT_DIR, which is copied into
``docs/experiments/m35-gpt-oss-120b/golden/``. Run only through
``gpt_oss_golden.sh`` (the pinned hf reference image, no network).

  gpt_oss_golden.py --hf-root /hf --conversations FILE --out-dir OUT_DIR \\
      --container IMAGE@DIGEST --command CMD
"""

import argparse
import copy
import datetime
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))  # golden.py (python -I drops it)

import golden  # noqa: E402

import tokenizers  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS  # noqa: E402
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig  # noqa: E402
from transformers.utils import chat_template_utils  # noqa: E402

REVISION = "openai/gpt-oss-120b@b5c939de8f754692c1647ca79fbf85e8c1e70f8a"
NOW = datetime.datetime(2026, 10, 2, 12, 34, 56)
EFFORTS = (None, "low", "high")
FILES = ["config.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json"]


def rope_dict(config):
    """The YaRN parameters' dictionary, by either name transformers uses."""
    for name in ("rope_parameters", "rope_scaling"):
        value = getattr(config, name, None)
        if isinstance(value, dict) and value:
            return name, value
    raise SystemExit("gpt_oss_yarn_golden.py: the config carries no rope parameters")


def case(config, label):
    inv_freq, attention_factor = ROPE_INIT_FUNCTIONS["yarn"](config, torch.device("cpu"))
    _, rope = rope_dict(config)
    return {
        "label": label,
        "truncate": bool(rope.get("truncate", True)),
        "inv_freq": [float(v) for v in inv_freq.to(torch.float32).tolist()],
        "attention_factor": float(attention_factor),
    }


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


def yarn(root: Path) -> dict:
    source = json.loads((root / "config.json").read_text())
    config = GptOssConfig(**source)
    name, rope = rope_dict(config)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    truncated = copy.deepcopy(config)
    setattr(truncated, name, dict(rope, truncate=True))
    return {
        "format": "llmp-gpt-oss-yarn-golden/1",
        "transformers": transformers.__version__,
        "rope_attribute": name,
        "config": {
            "head_dim": head_dim,
            "rope_theta": float(rope.get("rope_theta", getattr(config, "rope_theta", 0.0))),
            "factor": float(rope["factor"]),
            "original_max_position_embeddings": int(rope["original_max_position_embeddings"]),
            "beta_fast": float(rope.get("beta_fast", 32.0)),
            "beta_slow": float(rope.get("beta_slow", 1.0)),
            "truncate": bool(rope.get("truncate", True)),
        },
        "cases": [case(config, "as_configured"), case(truncated, "truncate_true")],
    }


def harmony(root: Path, conversations_path: Path) -> dict:
    template = (root / "chat_template.jinja").read_text(encoding="utf-8")
    config = json.loads((root / "tokenizer_config.json").read_text())
    tokenizer = tokenizers.Tokenizer.from_file(str(root / "tokenizer.json"))

    class FixedNow(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    chat_template_utils.datetime = FixedNow
    conversations = json.loads(conversations_path.read_text())["conversations"]
    cases = []
    for conv in conversations:
        for effort in EFFORTS:
            kwargs = dict(conv.get("options", {}))
            if "enable_thinking" in kwargs:
                kwargs["thinking"] = kwargs["enable_thinking"]
            if effort is not None:
                kwargs["reasoning_effort"] = effort
            kwargs["bos_token"] = config["bos_token"]
            kwargs["eos_token"] = config["eos_token"]
            name = conv["name"] + ("" if effort is None else f"@{effort}")
            entry = {"name": name, "conversation": conv["name"], "reasoning_effort": effort}
            try:
                rendered, _ = chat_template_utils.render_jinja_template(
                    conversations=[template_messages(conv)], tools=conv.get("tools"),
                    chat_template=template,
                    add_generation_prompt=conv.get("add_generation_prompt", True), **kwargs)
                entry["text"] = rendered[0]
                entry["ids"] = tokenizer.encode(rendered[0], add_special_tokens=False).ids
            except Exception as e:  # noqa: BLE001 (the template's own exceptions are results)
                entry["error"] = f"{type(e).__name__}: {e}"[:300]
            cases.append(entry)
    print(f"harmony: {sum('text' in c for c in cases)}/{len(cases)} rendered")
    return {
        "format": "llmp-gpt-oss-harmony-golden/1",
        "renderer": f"transformers {transformers.__version__} render_jinja_template",
        "tokenizer": f"tokenizers {tokenizers.__version__}",
        "now": NOW.isoformat(),
        "bos_token": config["bos_token"],
        "eos_token": config["eos_token"],
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-root", required=True)
    parser.add_argument("--conversations", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--command", required=True)
    args = parser.parse_args()

    checkpoint = golden.archive_files(args.hf_root, REVISION, FILES, verify_bytes=tuple(FILES))
    root = Path(args.hf_root) / REVISION
    conversations = Path(args.conversations)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gpt_oss_yarn_golden.json").write_text(json.dumps(yarn(root), indent=1) + "\n")
    (out_dir / "gpt_oss_harmony_golden.json").write_text(
        json.dumps(harmony(root, conversations), indent=1, ensure_ascii=False) + "\n")
    golden.write_provenance(
        out_dir,
        generator="tools/reference/gpt_oss_golden.py",
        command=args.command,
        image=args.container,
        source_pin=f"transformers {transformers.__version__} (modeling_rope_utils yarn, "
                   f"render_jinja_template), tokenizers {tokenizers.__version__}",
        checkpoints=[checkpoint],
        outputs=["gpt_oss_yarn_golden.json", "gpt_oss_harmony_golden.json"],
        inputs={"conversations": "tests/unit/data/chat/corpus-conversations.json",
                "conversations_sha256": golden.sha256_file(conversations),
                "reasoning_efforts": [e for e in EFFORTS if e is not None]},
    )


if __name__ == "__main__":
    main()
