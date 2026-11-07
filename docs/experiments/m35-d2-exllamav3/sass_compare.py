#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-function SASS comparison of two static libraries (slice D2).

    sass_compare.py OLD.a NEW.a sm_121 [--details OUT.json]

Runs CUDA's cuobjdump -sass on both, splits by "Function :", drops the container headers between
members (paths, arch, producer) and the address comments, collapses whitespace (column alignment
follows address width), and compares each function's text and encodings by name. With --details,
every differing function's changed instructions (opcodes of removed and added lines) are written.
"""
import collections
import difflib
import hashlib
import json
import re
import subprocess
import sys

HEADERS = (".", "member", "Fatbin", "arch =", "code version", "host =", "compile_size", "producer",
           "identifier", "has debug", "ptxasOptions")


def functions(path, arch):
    out = subprocess.run(["/usr/local/cuda/bin/cuobjdump", "-sass", "-arch", arch, path],
                         check=True, capture_output=True, text=True).stdout
    funcs = collections.defaultdict(list)
    name, body = None, []

    def flush():
        if name is not None:
            funcs[name].append(body)

    for line in out.splitlines():
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            flush()
            name, body = m.group(1), []
            continue
        if name is None or line.strip().startswith(HEADERS):
            continue
        s = " ".join(re.sub(r"/\*[0-9a-f]{4,}\*/", "", line).split())
        if s:
            body.append(s)
    flush()
    return funcs


def digest(bodies):
    return sorted(hashlib.sha256("\n".join(b).encode()).hexdigest() for b in bodies)


def opcodes(lines):
    ops = collections.Counter()
    for line in lines:
        m = re.match(r"(@!?U?P\w+ )?([A-Z][A-Z0-9_.]+)", line)
        if m:
            ops[m.group(2)] += 1
    return dict(ops)


def main():
    old, new, arch = sys.argv[1:4]
    details = sys.argv[sys.argv.index("--details") + 1] if "--details" in sys.argv else None
    a, b = functions(old, arch), functions(new, arch)
    same = [f for f in a if f in b and digest(a[f]) == digest(b[f])]
    diff = [f for f in a if f in b and digest(a[f]) != digest(b[f])]
    record = {"arch": arch, "old_functions": len(a), "new_functions": len(b), "identical": len(same),
              "different": len(diff), "missing_in_new": sorted(f for f in a if f not in b),
              "added_in_new": len([f for f in b if f not in a])}
    if details:
        per = {}
        for f in diff:
            x, y = a[f][0], b[f][0]
            removed, added = [], []
            for line in difflib.unified_diff(x, y, lineterm="", n=0):
                if line.startswith("-") and not line.startswith("---"):
                    removed.append(line[1:])
                elif line.startswith("+") and not line.startswith("+++"):
                    added.append(line[1:])
            per[f] = {"old_lines": len(x), "new_lines": len(y), "removed": len(removed),
                      "added": len(added), "removed_ops": opcodes(removed), "added_ops": opcodes(added)}
        record["changed_line_counts"] = sorted({v["removed"] + v["added"] for v in per.values()})
        record["new_minus_old_lines"] = sorted({v["new_lines"] - v["old_lines"] for v in per.values()})
        record["op_signatures"] = collections.Counter(
            json.dumps([v["removed_ops"], v["added_ops"]], sort_keys=True) for v in per.values()
        ).most_common()
        json.dump(per, open(details, "w"), indent=1)
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
