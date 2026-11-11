#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""A reproducible identity for the source tree a binary was built from.

A timing or quality record names the source its runtime was built from by
this digest, so "the timed binary was built from commit Y" can be checked
later from Git alone, without the build host's logs:

    source_manifest.py commit REV [--repo DIR] [--list]
    source_manifest.py tree DIR [--list]

`commit` reads the files of a Git commit; `tree` reads a checkout or a
synced copy (a Spark's ~/src/... has no .git). Both print the same digest
for the same content. The manifest is one line per regular file or symlink,
"<sha256 of its bytes (a symlink: of its target text)>  <path>\\n", in byte
order of the POSIX path; the digest is the SHA-256 of that text (the same as
`sha256sum` over the files in that order, then `sha256sum` of its output).
A tree walk leaves out what never feeds a build and is never in a commit:
the top-level `build/`, `.git` and `.env`, and `__pycache__` directories.
File modes are not part of the identity. `--list` prints the manifest itself
instead of its digest (compare two with diff).

D3a's earlier `source_manifest` digests (adc8d84b…, 4f140f83…) hashed an
ad hoc JSON listing with a creation timestamp and cannot be recomputed;
see docs/experiments/m35-d3a-ggml-v090/README.md (D3a-f).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import subprocess
import sys

SKIP_TOP = {"build", ".git", ".env"}
SKIP_ANY = {"__pycache__"}


def manifest_text(entries: dict[str, str]) -> str:
    """The manifest of {path: sha256}, in byte order of the paths."""
    return "".join(f"{entries[p]}  {p}\n" for p in sorted(entries, key=lambda p: p.encode()))


def digest(entries: dict[str, str]) -> str:
    return hashlib.sha256(manifest_text(entries).encode()).hexdigest()


def tree_entries(root: pathlib.Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for top, dirs, files in os.walk(root):
        rel_top = pathlib.Path(top).relative_to(root)
        keep = []
        for d in dirs:
            full = pathlib.Path(top) / d
            if (rel_top == pathlib.Path(".") and d in SKIP_TOP) or d in SKIP_ANY:
                continue
            if full.is_symlink():  # a symlinked directory is one entry, as Git stores it
                files.append(d)
                continue
            keep.append(d)
        dirs[:] = keep
        for f in files:
            if rel_top == pathlib.Path(".") and f in SKIP_TOP:
                continue
            path = pathlib.Path(top) / f
            rel = (rel_top / f).as_posix()
            if path.is_symlink():
                data = os.readlink(path).encode()
            elif path.is_file():
                data = path.read_bytes()
            else:
                continue
            entries[rel] = hashlib.sha256(data).hexdigest()
    return entries


def commit_entries(repo: pathlib.Path, rev: str) -> dict[str, str]:
    listing = subprocess.run(["git", "-C", str(repo), "ls-tree", "-r", "-z", rev],
                             check=True, capture_output=True).stdout
    blobs: list[tuple[str, str]] = []
    for item in listing.split(b"\0"):
        if not item:
            continue
        meta, _, path = item.partition(b"\t")
        mode, kind, oid = meta.split()
        if kind != b"blob":  # submodules (commit entries) carry no bytes here
            continue
        del mode
        blobs.append((path.decode(), oid.decode()))
    proc = subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert proc.stdin is not None and proc.stdout is not None
    entries: dict[str, str] = {}
    for path, oid in blobs:
        proc.stdin.write(oid.encode() + b"\n")
        proc.stdin.flush()
        header = proc.stdout.readline().split()
        size = int(header[2])
        data = proc.stdout.read(size)
        proc.stdout.read(1)  # the trailing newline
        entries[path] = hashlib.sha256(data).hexdigest()
    proc.stdin.close()
    proc.wait()
    return entries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("commit", help="the files of a Git commit")
    c.add_argument("rev")
    c.add_argument("--repo", default=str(pathlib.Path(__file__).resolve().parent.parent))
    c.add_argument("--list", action="store_true")
    t = sub.add_parser("tree", help="the files under a directory")
    t.add_argument("dir")
    t.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "commit":
        entries = commit_entries(pathlib.Path(args.repo), args.rev)
    else:
        entries = tree_entries(pathlib.Path(args.dir))
    sys.stdout.write(manifest_text(entries) if args.list else digest(entries) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
