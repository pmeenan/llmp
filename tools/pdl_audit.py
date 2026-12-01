#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Finds memory accesses that a CUDA build may schedule before a kernel's PDL wait (RE-069).

Under programmatic dependent launch (PDL) GGML lets each kernel's successor
launch at once, and the successor waits (griddepcontrol.wait, ``ACQBULK`` in
SASS) before it may read its predecessor's output or write what the
predecessor still reads. A global load, asynchronous copy, atomic, texture or
surface access, or store that runs before the wait can race with the
predecessor. NVCC 13.4 did that for invariant loads (``LDG.E.*.CONSTANT``)
through a ``__restrict__`` const pointer: GGML's vector flash attention read
its query rows early (slice X3, GGML patch 0017).

    pdl_audit.py [--cuobjdump PATH] [--list-no-wait] OBJECT_OR_LIBRARY...

Per function (deduplicated by name: a source compiled into two targets is
judged once), it reports:

- **accesses before a wait.** SASS text order is not control flow, and a
  branch may reach a later wait without passing an earlier one. The check is
  therefore conservative: every access placed before the function's *last*
  ``ACQBULK`` is suspect.
- **launch_dependents without a wait** (a warning). A function that triggers
  its successor (``PREEXIT``), accesses global memory and never waits is safe
  only if it is launched without the PDL attribute (a plain ``<<<>>>`` launch
  waits for its predecessor): otherwise it can read early and finish before
  its own predecessor, breaking the ordering every later kernel relies on.
  Stubs that trigger and return (GGML's unused vector-attention variants) are
  not listed.

The first finding makes it exit nonzero; the second is printed for review at
the launch sites. A function with neither instruction
cannot be judged from its SASS: whether it is launched with the PDL attribute
is decided at the launch site (GGML's ``ggml_cuda_kernel_launch`` sets it for
any kernel whose PTX is 9.0 or newer). ``--list-no-wait`` lists those
functions, and the count is always printed. A load of immutable data (weights)
before the wait is safe but still listed: judge each finding. Prefetches
(``CCTL``, ``prefetch.global``) are not accesses. ``tools/check spark`` runs it
over the native build's CUDA objects.
"""

import sys

sys.dont_write_bytecode = True

import argparse
import re
import shutil
import subprocess

FUNCTION = re.compile(r"Function : (\S+)")
# The instruction of a SASS line: after the address comment, before the ';',
# without its predicate.
INSTRUCTION = re.compile(r"^\s*/\*[0-9a-f]+\*/\s*(?:@!?U?P[T0-9]+\s+)?([A-Z0-9_.]+)")
WAIT = "ACQBULK"
TRIGGER = "PREEXIT"
# Global, generic, tensor-memory, texture and surface accesses. Shared (LDS,
# STS, ATOMS), local (LDL, STL) and constant (LDC) accesses are not: no other
# kernel can write them.
ACCESS = frozenset({
    "LDG", "ULDG", "LDGSTS", "STG", "ATOMG", "ATOM", "REDG", "RED", "LD", "ST",
    "LDGM", "STGM", "REDGM",
    "UTMALDG", "UTMASTG", "UTMAREDG", "UBLKCP", "UBLKRED",
    "TEX", "TLD", "TLD4", "TXD", "TMML", "SULD", "SUST", "SURED", "SUATOM",
})


def opcode(line: str) -> str | None:
    m = INSTRUCTION.match(line)
    return m.group(1).split(".")[0] if m else None


class Function:
    def __init__(self, name: str) -> None:
        self.name = name
        self.lines: list[str] = []

    def findings(self) -> tuple[list[str], bool, bool]:
        """(accesses before the last wait, whether it waits, whether it triggers and accesses
        global memory)."""
        ops = [opcode(line) for line in self.lines]
        waits = [i for i, op in enumerate(ops) if op == WAIT]
        triggers = TRIGGER in ops and any(op in ACCESS for op in ops)
        if not waits:
            return [], False, triggers
        early = [self.lines[i].strip() for i, op in enumerate(ops[:waits[-1]]) if op in ACCESS]
        return early, True, triggers


def parse(sass: str) -> list[Function]:
    functions: list[Function] = []
    for line in sass.splitlines():
        m = FUNCTION.search(line)
        if m:
            functions.append(Function(m.group(1)))
        elif functions:
            functions[-1].lines.append(line)
    return functions


def audit(sass: str) -> dict[str, list[str]]:
    """Each waiting function's accesses before its last wait, by function (none omitted)."""
    out: dict[str, list[str]] = {}
    for f in parse(sass):
        early, _, _ = f.findings()
        if early:
            out[f.name] = early
    return out


def unwaited(sass: str) -> list[str]:
    """The functions that trigger their successor and access global memory but never wait."""
    out = []
    for f in parse(sass):
        _, waits, triggers = f.findings()
        if triggers and not waits:
            out.append(f.name)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cuobjdump", default=shutil.which("cuobjdump") or "cuobjdump")
    parser.add_argument("--list-no-wait", action="store_true")
    parser.add_argument("objects", nargs="+")
    args = parser.parse_args()
    early: dict[str, tuple[str, list[str]]] = {}
    triggering: dict[str, str] = {}
    no_wait: dict[str, str] = {}
    audited: set[str] = set()
    for path in args.objects:
        run = subprocess.run([args.cuobjdump, "-sass", path], capture_output=True, text=True,
                             check=False)
        if run.returncode != 0:
            # An object with no device code has nothing to audit.
            if "does not contain device code" in run.stderr:
                continue
            print(f"{path}: cuobjdump failed: {run.stderr.strip()}", file=sys.stderr)
            return 2
        for f in parse(run.stdout):
            audited.add(f.name)
            found, waits, triggers = f.findings()
            if found:
                early.setdefault(f.name, (path, found))
            elif triggers and not waits:
                triggering.setdefault(f.name, path)
            elif not waits:
                no_wait.setdefault(f.name, path)
    if not audited:
        print("pdl_audit: 0 functions audited (no device functions found)", file=sys.stderr)
        return 1
    for name, (path, found) in early.items():
        print(f"{path}: {name}: {len(found)} access(es) before its last PDL wait")
        for line in found[:4]:
            print(f"    {line}")
    for name, path in triggering.items():
        print(f"{path}: {name}: warning: triggers its successor (PREEXIT) and never waits; "
              "safe only if launched without the PDL attribute")
    if args.list_no_wait:
        for name, path in no_wait.items():
            print(f"{path}: {name}: no PDL instruction (not judged)")
    print(f"functions audited: {len(audited)}; "
          f"with accesses before their PDL wait: {len(early)}; "
          f"triggering without a wait (warnings): {len(triggering)}; "
          f"without PDL instructions (not judged): {len(no_wait)}")
    return 1 if early else 0


if __name__ == "__main__":
    sys.exit(main())
