#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""F16f-q: the short prompts as the Gemma 4 model's own turn (RE-056).

    turn_prompts.py text OUT.txt                 write tools/k1_quality.py's GEMMA4_TURN
    turn_prompts.py build PREFIX.json SHORT.json OUT.json
                                                 PREFIX.json: logits_hf.py --tokenize --ensure-bos
                                                 on that text; SHORT.json: the raw-text short
                                                 prompts (the first 1,024 corpus IDs). OUT holds
                                                 prefix IDs + those IDs, and its first scored
                                                 position (--score-from) is len(prefix): the
                                                 prefix is fed, not scored.
"""
import json
import pathlib
import re
import sys


def turn_text() -> str:
    src = (pathlib.Path(__file__).resolve().parents[3] / "tools" / "k1_quality.py").read_text()
    m = re.search(r"GEMMA4_TURN = \(\n(.*?)\n\)\n", src, re.S)
    return "".join(eval(line.strip()) for line in m.group(1).splitlines())  # string literals only


def main() -> int:
    if sys.argv[1] == "text":
        pathlib.Path(sys.argv[2]).write_text(turn_text())
        return 0
    prefix = json.loads(pathlib.Path(sys.argv[2]).read_text())["documents"][0]["ids"]
    short = json.loads(pathlib.Path(sys.argv[3]).read_text())["documents"][0]["ids"]
    assert len(short) == 1024 and prefix[0] == 2, (len(short), prefix[:3])
    body = {"format": "llmp-logit-prompts/1",
            "source": f"F16f-q: {len(prefix)}-token Gemma 4 turn prefix (k1_quality GEMMA4_TURN, BOS) "
                      f"then the first 1,024 corpus IDs; score from position {len(prefix)}",
            "documents": [{"id": "doc0", "ids": prefix + short}]}
    pathlib.Path(sys.argv[4]).write_text(json.dumps(body) + "\n")
    print(len(prefix))
    return 0


raise SystemExit(main())
