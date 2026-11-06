#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The Qwen2 FP16 control's exact truth and the frozen bridge's NLL spread (G1c).

    qwen2_truth.py ids ORACLE_DIR IDS.json
        the control and heldout IDs as a logits.py prompts input
    qwen2_truth.py table ORACLE_DIR TRUTH_DUMP.jsonl OUT.txt
        reads transformers' FP32 dump (tools/reference/logits_hf.py) and the
        sealed bridge oracles; writes OUT.txt, the test's truth table, and
        prints each document's d(bridge fused), d(bridge unfused) and spread

OUT.txt (tests/unit/data/qwen2_fp16_truth.txt) is plain text: per document a
line `doc NAME TARGETS SPREAD`, then TARGETS lines `POSITION TARGET NLL`
(position i scores ID i given IDs [0, i)). d(X) is the mean |NLL_X - NLL_truth|
over a document's targets; spread is the mean |NLL_fused - NLL_unfused| of the
bridge (prereg-g1c-qwen2-fp16-v2.json).
"""
import array
import json
import math
import pathlib
import struct
import sys

VOCAB = 151936
DOCS = (("control", "control-tokens.txt", "fp16-logits-{}.f32le", 76),
        ("heldout", "heldout-ids.i64le", "fp16-heldout-{}.f32le", 577))


def ids_of(oracles: pathlib.Path, name: str, count: int) -> list[int]:
    path = oracles / name
    if name.endswith(".txt"):
        ids = [int(x) for x in path.read_text().split()]
    else:
        data = path.read_bytes()
        ids = list(struct.unpack(f"<{len(data) // 8}q", data))
    if len(ids) < count:
        raise SystemExit(f"{path}: {len(ids)} IDs, need {count}")
    return ids[:count]


def nll_rows(path: pathlib.Path, ids: list[int]) -> list[float]:
    data = array.array("f")
    data.frombytes(path.read_bytes())
    if sys.byteorder != "little":
        data.byteswap()
    if len(data) != len(ids) * VOCAB:
        raise SystemExit(f"{path}: {len(data)} floats, want {len(ids)} rows")
    out = []
    for i in range(len(ids) - 1):
        row = data[i * VOCAB:(i + 1) * VOCAB]
        m = max(row)
        lse = m + math.log(math.fsum(math.exp(x - m) for x in row))
        out.append(lse - row[ids[i + 1]])
    return out


def mean_abs(a: list[float], b: list[float]) -> float:
    return math.fsum(abs(x - y) for x, y in zip(a, b)) / len(a)


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    mode = sys.argv[1]
    oracles = pathlib.Path(sys.argv[2])
    if mode == "ids" and len(sys.argv) == 4:
        body = {name: ids_of(oracles, file, n) for name, file, _, n in DOCS}
        pathlib.Path(sys.argv[3]).write_text(json.dumps(body))
        return 0
    if mode != "table" or len(sys.argv) != 5:
        raise SystemExit(__doc__)
    truth: dict[int, dict[int, tuple[int, float]]] = {}
    with open(sys.argv[3]) as f:
        header = json.loads(f.readline())
        for line in f:
            r = json.loads(line)
            truth.setdefault(r["document"], {})[r["position"]] = (r["target"], r["nll"])
    lines = []
    report = {"truth": {k: header.get(k) for k in ("engine", "engine_pin", "checkpoint", "image",
                                                   "settings")}}
    for d, (name, file, oracle, n) in enumerate(DOCS):
        ids = ids_of(oracles, file, n)
        t = [truth[d][p] for p in range(1, n)]
        if any(t[p - 1][0] != ids[p] for p in range(1, n)):
            raise SystemExit(f"{name}: the truth dump's targets are not the control's IDs")
        t_nll = [x[1] for x in t]
        fused = nll_rows(oracles / oracle.format("fused"), ids)
        unfused = nll_rows(oracles / oracle.format("unfused"), ids)
        spread = mean_abs(fused, unfused)
        report[name] = {"targets": n - 1, "truth_mean_nll": math.fsum(t_nll) / (n - 1),
                        "d_bridge_fused": mean_abs(fused, t_nll),
                        "d_bridge_unfused": mean_abs(unfused, t_nll), "spread": spread}
        lines.append(f"doc {name} {n - 1} {spread!r}")
        lines += [f"{p} {ids[p]} {t_nll[p - 1]!r}" for p in range(1, n)]
    pathlib.Path(sys.argv[4]).write_text("\n".join(lines) + "\n")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
