#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference token arrays for the M6 trace from a Hugging Face checkpoint's own
tokenizer and chat template (transformers' apply_chat_template), run inside
`llmp-hf-reference` offline with the checkpoint mounted read-only:

    m6_hf_render.py MODEL_DIR CONVERSATIONS.json OUT.json

Input and output as benchmarks/chat_render.cc's (llmp_chat_render).
"""

import json
import sys

sys.dont_write_bytecode = True


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    import transformers
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)
    renders = []
    for item in json.load(open(sys.argv[2]))["conversations"]:
        ids = tokenizer.apply_chat_template(item["messages"], tokenize=True,
                                            add_generation_prompt=item["add_generation_prompt"])
        if not isinstance(ids, list):  # transformers 5 returns a BatchEncoding
            ids = ids["input_ids"]
        renders.append({"name": item["name"], "ids": [int(i) for i in ids]})
    json.dump({"transformers": transformers.__version__, "renders": renders}, open(sys.argv[3], "w"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
