#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Builds one pinned reference image, once, with network, and writes its receipt.

    images/build.py NAME --tag TAG --out RECEIPT_DIR

Run on a Spark under ``spark-job`` (docs/reference-comparisons.md,
"Reference images"): the build is the only step with network access (the
owner's permission of 2026-11-03); every later run of the image is offline
(``--network none``, the archive mounted read-only). The build context is
tools/reference and the Dockerfile ``images/NAME/Dockerfile``, whose base is
pinned by digest. The receipt, ``RECEIPT_DIR/NAME.json``, records the base
digest, the Dockerfile's and every context file's SHA-256, the resulting image
ID, and the image's resolved Python packages (``pip freeze``, read offline
from the built image) and, when the image has poppler, its ``dpkg-query``
versions. Copy it to ``images/NAME/receipt.json`` and the digest into
docs/reference-comparisons.md.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pathlib
import re
import socket
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
CONTEXT = HERE.parent
DOCKER = ["sudo", "-n", "docker"]


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command: list[str], **kw) -> subprocess.CompletedProcess:
    print("+", " ".join(command), flush=True)
    return subprocess.run(command, check=True, **kw)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name")
    parser.add_argument("--tag", required=True, help="e.g. llmp-hf-reference:20261103")
    parser.add_argument("--out", required=True)
    parser.add_argument("--build-arg", action="append", default=[])
    args = parser.parse_args()
    dockerfile = HERE / args.name / "Dockerfile"
    text = dockerfile.read_text()
    bases = re.findall(r"^FROM\s+(\S+)", text, re.M)
    if not bases or not all(re.search(r"@sha256:[0-9a-f]{64}$", b) for b in bases):
        raise SystemExit(f"{dockerfile}: every FROM must be pinned by digest: {bases}")
    command = [*DOCKER, "build", "--network", "default", "--progress", "plain",
               "-f", str(dockerfile), "-t", args.tag]
    for build_arg in args.build_arg:
        command += ["--build-arg", build_arg]
    run([*command, str(CONTEXT)])
    inspect = json.loads(run([*DOCKER, "image", "inspect", args.tag], capture_output=True,
                             text=True).stdout)[0]
    freeze = subprocess.run(
        [*DOCKER, "run", "--rm", "--network", "none", "--entrypoint", "sh", args.tag, "-c",
         "python3 -m pip freeze --all 2>/dev/null || true"],
        capture_output=True, text=True, check=True).stdout.split()
    dpkg = subprocess.run(
        [*DOCKER, "run", "--rm", "--network", "none", "--entrypoint", "sh", args.tag, "-c",
         "dpkg-query -W poppler-utils 'libpoppler*' 2>/dev/null || true"],
        capture_output=True, text=True, check=True).stdout.split()
    context_files = sorted(p for p in CONTEXT.rglob("*")
                           if p.is_file() and "__pycache__" not in p.parts)
    receipt = {
        "format": "llmp-reference-image/1",
        "name": args.name,
        "tag": args.tag,
        "image_id": inspect["Id"],
        "repo_digests": inspect.get("RepoDigests", []),
        "architecture": inspect.get("Architecture"),
        "bases": bases,
        "build_args": args.build_arg,
        "dockerfile_sha256": sha256(dockerfile),
        "context_sha256": {str(p.relative_to(CONTEXT)): sha256(p) for p in context_files},
        "packages": freeze,
        **({"dpkg_packages": dpkg} if dpkg else {}),
        "built_on": socket.gethostname(),
        "built_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps({"tag": args.tag, "image_id": inspect["Id"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
