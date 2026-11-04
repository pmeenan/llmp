# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The hard-coded expected-value check: tests read reference values only as goldens.

Values from an independent reference (logits, probabilities, schedules,
captured activations) reach a test only through tests/support/golden.h, with
the generator that produced them committed under tools/reference/ and their
provenance beside them (docs/reference-comparisons.md, "Golden values").
Pasting such values into a test as literals is refused: nothing then shows
where they came from or lets anyone regenerate them.

Over the C, C++ and CUDA sources under tests/ and benchmarks/, this check
finds every brace-enclosed initializer made only of numeric literals (with
nested braces, so a table of rows counts as one) and fails when it holds

- PRECISE or more decimal floating-point literals with at least SIGNIFICANT
  significant digits (values printed by a reference, not chosen by hand:
  `0.9869637489318848`, not `0.5f` or `10.0`), or
- HEX_BITS or more 32-bit hexadecimal literals (`0x3f6a5856U`: float bit
  patterns written as integers). Short lists of hand-picked edge patterns
  (signed zeros, infinities, NaN payloads, subnormals) stay below it.

Hand-written inputs, small tables of chosen constants and Unicode or hash
constants pass. GRANDFATHERED lists the initializers that predate the rule
(2026-11-03), keyed by file and the SHA-256 of their literal text, each with
what it is; changing one makes it new, and a new one is refused. Remove an
entry when its test moves to a golden.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import llmp_boundaries as boundaries  # noqa: E402

SCOPE = ("tests/", "benchmarks/")
SOURCE_SUFFIXES = (".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh")
SIGNIFICANT = 5
PRECISE = 8
HEX_BITS = 24

_NUMBER = re.compile(
    r"[-+]?(?:0[xX][0-9a-fA-F']+|(?:\d[\d']*\.[\d']*|\.\d[\d']*|\d[\d']*)(?:[eE][-+]?\d+)?)"
    r"[fFlLuU]*")
_HEX32 = re.compile(r"[-+]?0[xX][0-9a-fA-F]{8}[uU]?[lL]{0,2}")

# (file, SHA-256 of the initializer's literals joined by ","): what it is.
GRANDFATHERED: dict[tuple[str, str], str] = {
    ("tests/unit/dsv4_engine_serving_gpu_test.cc",
     "544b5570cddb629f8c2d03b1c4390e65193bce2cc6dcccc277e1e1f96e906043"):
        "kReference: llama.cpp v0.6.0 forced-row top-2 logits (docs/experiments/m35-f12-frozen/"
        "forced_rows.cc), pasted rather than loaded as a golden",
    ("tests/unit/ggml_lower_dsv4_gpu_test.cc",
     "558828ee014d11a82f02c47a5561fff9e81542634d663c0cb3393caa67d79727"):
        "HC post tile tuples: captured DS35 round-sensitive inputs (an input regression)",
    ("tests/unit/ggml_lower_dsv4_gpu_test.cc",
     "72e186e50e674e18b41d45b13d9c2e4667153a4fecdda59b390328994789a53a"):
        "kLayer3Logits: captured router logits (a same-engine regression capture)",
    ("tests/unit/ggml_lower_dsv4_gpu_test.cc",
     "ca21785d10641d79b582fc5337ff7ab69b400604ddb43f47b1d97ea557f6cbff"):
        "kLayer3Bias: captured router bias (a same-engine regression capture)",
    ("tests/unit/ggml_lower_dsv4_gpu_test.cc",
     "bc8de15dcffee05ec4f6f4fde8777d1f7f356a8482ab636c0721b092085324da"):
        "kLayer8Logits: captured router logits (a same-engine regression capture)",
    ("tests/unit/ggml_lower_dsv4_gpu_test.cc",
     "a41b146800b4974b927d3107cb901b610afb922dad09ff1dbc50d1744f63e652"):
        "kLayer8Bias: captured router bias (a same-engine regression capture)",
    ("tests/unit/ggml_lower_dsv4_gpu_test.cc",
     "e3e79d6f75e8e0433a0962fdbde3a0a3f80cc0299619523ab68b9ff4b5b3d478"):
        "DS39d router output: captured regression operands, not model qualification",
    ("tests/unit/ggml_lower_dsv4_gpu_test.cc",
     "0485eb2cfff93d091426f2d1dd775346b3432628446d4ceeec0760d4efadceae"):
        "DS35 four-stream input tuples: captured input regressions",
    ("tests/unit/qwen_image_test.cc",
     "e585f204375e942480d34e937c103cd6bfb12bdc73ffea5c708af936cf811dcb"):
        "diffusers FlowMatchEulerDiscreteScheduler sigmas as Python printed them; "
        "no committed generator yet",
}


def significant_digits(literal: str) -> int:
    """Significant digits of a decimal floating literal; 0 for integers and hex."""
    text = literal.lstrip("+-").rstrip("fFlLuU").replace("'", "")
    if text[:2].lower() == "0x" or not re.search(r"[.eE]", text):
        return 0
    mantissa = re.split(r"[eE]", text)[0].replace(".", "").lstrip("0").rstrip("0")
    return len(mantissa)


def initializers(code: str):
    """(start offset, literals) for each maximal brace list of numeric literals only."""
    stack: list[int] = []
    spans: list[tuple[int, int]] = []
    for i, c in enumerate(code):
        if c == "{":
            stack.append(i)
        elif c == "}" and stack:
            spans.append((stack.pop(), i))
    numeric: list[tuple[int, int, list[str]]] = []
    for start, end in spans:
        body = code[start + 1:end]
        tokens = [t.strip() for t in re.split(r"[{},]", body)]
        tokens = [t for t in tokens if t]
        if tokens and all(_NUMBER.fullmatch(t) for t in tokens):
            numeric.append((start, end, tokens))
    # Keep only the outermost numeric lists.
    numeric.sort()
    outer: list[tuple[int, int, list[str]]] = []
    for start, end, tokens in numeric:
        if outer and start < outer[-1][1] and end <= outer[-1][1]:
            continue
        outer.append((start, end, tokens))
    return [(start, tokens) for start, _, tokens in outer]


def digest(tokens: list[str]) -> str:
    return hashlib.sha256(",".join(tokens).encode()).hexdigest()


def findings(name: str, text: str) -> list[tuple[int, str, str]]:
    """(line, digest, problem) for each refused initializer in one file."""
    code, _, _ = boundaries.split(text)
    out = []
    for start, tokens in initializers(code):
        precise = sum(1 for t in tokens if significant_digits(t) >= SIGNIFICANT)
        hex_bits = sum(1 for t in tokens if _HEX32.fullmatch(t))
        if precise < PRECISE and hex_bits < HEX_BITS:
            continue
        key = digest(tokens)
        if (name, key) in GRANDFATHERED:
            continue
        line = code.count("\n", 0, start) + 1
        what = (f"{precise} precise float literals" if precise >= PRECISE
                else f"{hex_bits} 32-bit hex literals")
        out.append((line, key, f"{name}:{line}: an initializer of {len(tokens)} literals with "
                               f"{what} (digest {key}); expected values from a reference are "
                               f"goldens: tests/support/golden.h, docs/reference-comparisons.md"))
    return out


def check(root: pathlib.Path, names: list[str]) -> tuple[int, list[str]]:
    """(files checked, problems) over `names` (paths relative to root)."""
    problems: list[str] = []
    seen: set[tuple[str, str]] = set()
    checked = 0
    for name in sorted(names):
        if not name.startswith(SCOPE) or not name.endswith(SOURCE_SUFFIXES):
            continue
        path = root / name
        if path.is_symlink() or not path.is_file():
            continue
        checked += 1
        text = path.read_text(encoding="utf-8", errors="replace")
        code, _, _ = boundaries.split(text)
        for _, tokens in initializers(code):
            seen.add((name, digest(tokens)))
        problems += [problem for _, _, problem in findings(name, text)]
    for (name, key), what in sorted(GRANDFATHERED.items()):
        if (name, key) not in seen and name in names:
            problems.append(f"{name}: grandfathered initializer {key} ({what}) is gone; "
                            "remove its GRANDFATHERED entry")
    return checked, problems


def scope_files(root: pathlib.Path) -> list[str]:
    """Every file under the checked scope, for a tree without Git (a Spark's copy)."""
    return sorted(p.relative_to(root).as_posix() for top in SCOPE
                  for p in (root / top).rglob("*") if p.is_file())


def main() -> int:
    """Checks this checkout (tools/check runs check() over the files Git lists)."""
    import sys
    root = pathlib.Path(__file__).resolve().parent.parent
    checked, problems = check(root, scope_files(root))
    for problem in problems:
        print(problem)
    print(f"literal check: {checked} files, {len(problems)} problem(s)", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
