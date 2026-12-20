# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The golden-value convention's writer side (tests/support/golden.h reads it).

A generator ``tools/reference/<family>_<what>.py`` runs a pinned upstream
implementation inside a pinned reference image, offline, on archived
checkpoints, and writes its golden files into an output directory together
with ``provenance.json``:

    {"format": "llmp-golden-provenance/1",
     "generator": "tools/reference/<family>_<what>.py",
     "command": "<the exact command that ran it>",
     "image": "<name>@sha256:<digest>",
     "source_pin": "<the upstream source: a git commit, a wheel version>",
     "host": "<the Spark>", "date": "<UTC ISO-8601>",
     "checkpoints": [{"repo": "<org>/<name>", "revision": "<40-hex>",
                      "files": [{"path": ..., "size": N, "sha256": ...}]}],
     "outputs": {"<golden file>": {"bytes": N, "sha256": ...}},
     "inputs": {...}}                       optional: the recipe of the inputs

``files`` names every checkpoint file the generator read; their sizes and
SHA-256 come from the archive's revision manifest (``llmp-archive.json``),
which the C++ loader checks again against the archive at test time. The
output directory's contents are then copied unchanged into
``docs/experiments/<exp>/golden/``.

This module is imported by generators inside reference images (Python 3.10
or later, standard library only).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import socket
from pathlib import Path

FORMAT = "llmp-golden-provenance/1"
MANIFEST = "llmp-archive.json"
_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_DIGEST = re.compile(r"@sha256:[0-9a-f]{64}$")


class GoldenError(Exception):
    """The provenance cannot be written truthfully."""


def split_revision(repo_at_revision: str) -> tuple[str, str]:
    repo, sep, revision = repo_at_revision.partition("@")
    if not sep or not _REPO.match(repo) or not _COMMIT.match(revision):
        raise GoldenError(f"{repo_at_revision!r} is not <org>/<name>@<40-hex commit>")
    return repo, revision


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def archive_files(hf_root: str | Path, repo_at_revision: str, paths: list[str],
                  verify_bytes: tuple[str, ...] = ()) -> dict:
    """The provenance record of the checkpoint files a generator read.

    ``hf_root`` is the archive's ``hf/`` directory (however it is mounted).
    Sizes and SHA-256 come from the revision manifest; each file must be
    present there and on disk at that size. Files named in ``verify_bytes``
    are also hashed and must equal the manifest's digest (use it for the
    small files whose contents the golden depends on).
    """
    repo, revision = split_revision(repo_at_revision)
    directory = Path(hf_root) / repo_at_revision
    manifest = json.loads((directory / MANIFEST).read_text())
    if manifest.get("format") != "llmp-archive-checkpoint":
        raise GoldenError(f"{directory / MANIFEST} is not a revision manifest")
    if manifest.get("repo") != repo or manifest.get("commit") != revision:
        raise GoldenError(f"{directory / MANIFEST} names {manifest.get('repo')}@"
                          f"{manifest.get('commit')}, not {repo_at_revision}")
    by_path = {f.get("path"): f for f in manifest.get("files", [])}
    files = []
    for path in sorted(set(paths)):
        entry = by_path.get(path)
        if entry is None or entry.get("present") is not True or not entry.get("sha256"):
            raise GoldenError(f"{repo_at_revision}: {path} is not archived")
        size = (directory / path).stat().st_size
        if size != entry["size"]:
            raise GoldenError(f"{repo_at_revision}: {path} is {size} bytes, "
                              f"the manifest's {entry['size']}")
        if path in verify_bytes and sha256_file(directory / path) != entry["sha256"]:
            raise GoldenError(f"{repo_at_revision}: {path} does not hash to the manifest's digest")
        files.append({"path": path, "size": entry["size"], "sha256": entry["sha256"]})
    return {"repo": repo, "revision": revision, "files": files}


def write_provenance(out_dir: str | Path, *, generator: str, command: str, image: str,
                     source_pin: str, checkpoints: list[dict], outputs: list[str],
                     inputs: dict | None = None, host: str | None = None,
                     extra: dict | None = None, filename: str = "provenance.json") -> Path:
    """Writes provenance JSON (default ``provenance.json``) for ``outputs`` in ``out_dir``."""
    if not filename or "/" in filename or "\\" in filename:
        raise GoldenError(f"bad provenance filename {filename}")
    if not generator.startswith("tools/reference/"):
        raise GoldenError(f"generator {generator} is not under tools/reference/")
    if not _DIGEST.search(image):
        raise GoldenError(f"image {image} is not pinned by digest")
    for value, what in ((command, "command"), (source_pin, "source_pin")):
        if not isinstance(value, str) or not value:
            raise GoldenError(f"{what} is empty")
    out = Path(out_dir)
    records = {}
    for name in outputs:
        if "/" in name or name == filename:
            raise GoldenError(f"bad output name {name}")
        path = out / name
        records[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    host = host or os.environ.get("LLMP_REFERENCE_HOST") or socket.gethostname()
    record = {
        "format": FORMAT,
        "generator": generator,
        "command": command,
        "image": image,
        "source_pin": source_pin,
        "host": host,
        "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checkpoints": checkpoints,
        "outputs": records,
    }
    if inputs is not None:
        record["inputs"] = inputs
    if extra:
        overlap = set(extra) & set(record)
        if overlap:
            raise GoldenError(f"extra keys {sorted(overlap)} would replace required ones")
        record.update(extra)
    target = out / filename
    target.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    return target
