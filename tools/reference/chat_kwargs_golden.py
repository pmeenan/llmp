#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""transformers' renderings of every supported chat template under chat_template_kwargs (slice CTK).

Each template of tests/unit/data/chat/templates is rendered by transformers'
``apply_chat_template`` (the checkpoint's tokenizer, ``chat_template=`` the
template's text) on a set of corpus conversations with each ``chat_template_kwargs``
the template reads (KWARGS below; every value the template distinguishes), and the
rendering's token IDs are encoded with the same tokenizer
(``add_special_tokens=False``, as the earlier chat fixtures). A rendering the template
refuses is kept as an ``error`` case. The cases carry the conversation in the corpus's
own shape (tests/unit/data/chat/corpus-conversations.json), so the tests'
``ConversationFrom`` reads them. Writes ``chat_template_kwargs_golden.json`` and
``provenance.json`` (golden.py) into OUT_DIR, copied into
``docs/experiments/m35-ctk/golden/``. Run only through ``chat_kwargs_golden.sh`` (the pinned
hf reference image, no network).

  chat_kwargs_golden.py --hf-root /hf --templates DIR --conversations FILE \\
      --out-dir OUT_DIR --container IMAGE@DIGEST --command CMD
"""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))  # golden.py (python -I drops it)

import golden  # noqa: E402

import transformers  # noqa: E402

QWEN = "Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6c14c6c9442ef83e8f05b5a3c39304f69"
GEMMA = "google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
MUSE = "nvidia/Muse-Glimmer-30B-NVFP4@47818374517751c48c55cde2621594926b1888b6"
ORNITH = "ornith-ai/Ornith-1.5-35B-A3B@10fbf86fed7ecee4a061f8b499a618f46001cac1"
DEEPSEEK = "Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw@64ba41b6c916a587db06eae2e19b7845f7be6e6b"

CONVERSATIONS = ["single-user", "system-user", "multi-turn", "multi-turn-reasoning",
                 "tools-full-round", "no-generation-prompt", "ending-assistant", "two-systems"]

T, F = True, False
THINK = [{"enable_thinking": T}, {"enable_thinking": F}]
DATE = {"current_date": "2026-11-04"}  # Muse renders the date without a system prompt

# template file -> (tokenizer revision, base kwargs every case adds, the kwargs each case sets)
KWARGS = {
    "qwen3.8": (QWEN, {}, [
        {}, *THINK,
        {"reasoning_effort": "low"}, {"reasoning_effort": "medium"}, {"reasoning_effort": "high"},
        {"reasoning_effort": "xhigh"}, {"reasoning_effort": "max"},
        {"enable_thinking": T, "reasoning_effort": "low"},
        {"enable_thinking": F, "reasoning_effort": "low"},
        {"preserve_thinking": T}, {"preserve_thinking": F},
        {"enable_thinking": F, "preserve_thinking": T}]),
    "deepseek-v4-0731": (DEEPSEEK, {}, [
        {}, {"thinking": T}, {"thinking": F}, *THINK,
        {"thinking": T, "reasoning_effort": "low"}, {"thinking": T, "reasoning_effort": "high"},
        {"thinking": T, "reasoning_effort": "max"}, {"thinking": F, "reasoning_effort": "max"},
        {"enable_thinking": T, "reasoning_effort": "max"}, {"reasoning_effort": "high"},
        {"thinking": T, "enable_thinking": F}]),
    "deepseek-v4-chat-v2": (DEEPSEEK, {}, [{}, *THINK]),
    "gemma-4": (GEMMA, {}, [{}, *THINK, {"preserve_thinking": T}, {"preserve_thinking": F},
                            {"enable_thinking": T, "preserve_thinking": T}]),
    "gemma-4-e": (GEMMA, {}, [{}, *THINK, {"preserve_thinking": T}, {"preserve_thinking": F},
                              {"enable_thinking": T, "preserve_thinking": T}]),
    "gemma-4-20260402": (GEMMA, {}, [{}, *THINK]),
    "gemma-4-20260410": (GEMMA, {}, [{}, *THINK]),
    "gemma-4-20260428": (GEMMA, {}, [{}, *THINK]),
    "gemma-4-20260518": (GEMMA, {}, [{}, *THINK]),
    "ornith-1.5-gguf": (ORNITH, {}, [{}, *THINK]),
    "muse-glimmer": (MUSE, DATE, [
        {}, {"reasoning_strength": "low"}, {"reasoning_strength": "medium"},
        {"reasoning_strength": "high"}, {"reasoning_strength": "minimal"},
        {"reasoning_strength": ""}, {"reasoning_strength": "low", "knowledge_cutoff": "2025-06-30"},
        {"knowledge_cutoff": "2025-06-30"},
        {"tool_namespace_descriptions": {"files": "File tools.", "web": "Web search."}},
        {"reasoning_strength": "max", "current_date": "2026-12-31"}]),
    "muse-glimmer-gguf": (MUSE, DATE, [
        {}, {"reasoning_strength": "low"}, {"reasoning_strength": "medium"},
        {"reasoning_strength": "high"}, {"reasoning_strength": "minimal"},
        {"reasoning_strength": ""}, {"reasoning_strength": "low", "knowledge_cutoff": "2025-06-30"},
        {"knowledge_cutoff": "2025-06-30"},
        {"tool_namespace_descriptions": {"files": "File tools.", "web": "Web search."}},
        {"reasoning_strength": "max", "current_date": "2026-12-31"}]),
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-root", required=True)
    parser.add_argument("--templates", required=True)
    parser.add_argument("--conversations", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--command", required=True)
    args = parser.parse_args()

    corpus = {c["name"]: c for c in json.loads(Path(args.conversations).read_text())["conversations"]}
    tokenizers = {}
    checkpoints = {}
    for _, (revision, _, _) in KWARGS.items():
        if revision not in tokenizers:
            checkpoints[revision] = golden.archive_files(
                args.hf_root, revision, ["tokenizer.json"], verify_bytes=("tokenizer.json",))
            tokenizers[revision] = transformers.PreTrainedTokenizerFast(
                tokenizer_file=str(Path(args.hf_root) / revision / "tokenizer.json"))
            # transformers' own bos/eos come from tokenizer_config.json; read it when present
            cfg = Path(args.hf_root) / revision / "tokenizer_config.json"
            if cfg.exists():
                conf = json.loads(cfg.read_text())
                for key in ("bos_token", "eos_token", "pad_token", "unk_token"):
                    value = conf.get(key)
                    if isinstance(value, dict):
                        value = value.get("content")
                    if value:
                        setattr(tokenizers[revision], key, value)

    templates, cases = [], []
    for name, (revision, base, variants) in KWARGS.items():
        text = (Path(args.templates) / f"{name}.jinja").read_text()
        templates.append({"name": name, "sha256": hashlib.sha256(text.encode()).hexdigest(),
                          "tokenizer": revision})
        tokenizer = tokenizers[revision]
        for variant in variants:
            kwargs = {**base, **variant}
            for conv_name in CONVERSATIONS:
                conv = copy.deepcopy(corpus[conv_name])
                conv.pop("options", None)
                case = {"template": name, "name": f"{name}/{conv_name}/{json.dumps(variant, sort_keys=True)}",
                        "kwargs": kwargs, **conv}
                try:
                    rendered = tokenizer.apply_chat_template(
                        template_messages(conv), tools=conv.get("tools"), chat_template=text,
                        tokenize=False,
                        add_generation_prompt=conv.get("add_generation_prompt", True), **kwargs)
                    case["text"] = rendered
                    case["hf_ids"] = tokenizer(rendered, add_special_tokens=False)["input_ids"]
                except Exception as e:  # noqa: BLE001 (the template's own exceptions are results)
                    case["error"] = f"{type(e).__name__}: {e}"[:300]
                cases.append(case)
    rendered_count = sum("text" in c for c in cases)
    print(f"chat_template_kwargs: {rendered_count}/{len(cases)} rendered, "
          f"{len(cases) - rendered_count} refused by their templates")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "chat_template_kwargs_golden.json").write_text(json.dumps({
        "format": "llmp-chat-template-kwargs-golden/1",
        "renderer": f"transformers {transformers.__version__} apply_chat_template",
        "templates": templates,
        "cases": cases,
    }, indent=1, ensure_ascii=False) + "\n")
    golden.write_provenance(
        out_dir,
        generator="tools/reference/chat_kwargs_golden.py",
        command=args.command,
        image=args.container,
        source_pin=f"transformers {transformers.__version__} (apply_chat_template)",
        checkpoints=list(checkpoints.values()),
        outputs=["chat_template_kwargs_golden.json"],
        inputs={"conversations": "tests/unit/data/chat/corpus-conversations.json",
                "conversations_sha256": golden.sha256_file(Path(args.conversations)),
                "templates": "tests/unit/data/chat/templates/*.jinja"},
    )


if __name__ == "__main__":
    main()
