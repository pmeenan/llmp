#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Build a signed Debian/Ubuntu apt repository from .deb packages (M3.11).

Generates standard Debian repository metadata using only the Python standard
library (plus `gpg` when signing):

    <out>/pool/<component>/<prefix>/<package>/<deb>
    <out>/dists/<suite>/<component>/binary-<arch>/Packages
    <out>/dists/<suite>/<component>/binary-<arch>/Packages.gz
    <out>/dists/<suite>/Release
    <out>/dists/<suite>/Release.gpg   (detached ASCII-armored GPG signature)
    <out>/dists/<suite>/InRelease     (clearsigned GPG Release)

Pass either `--gpg-key <key-id-or-fpr>` or `--no-sign` (fail closed so
unsigned metadata is never produced accidentally). When signing with a
passphrase-protected key, supply it via `LLMP_GPG_PASSPHRASE` env var — never
on the command line.
"""

from __future__ import annotations

import argparse
import email.utils
import gzip
import hashlib
import os
import pathlib
import shutil
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import llmp_package as packagelib  # noqa: E402


class RepoError(Exception):
    pass


def _pool_subdir(package_name: str) -> str:
    prefix = package_name[:4] if package_name.startswith("lib") and len(package_name) > 3 else package_name[:1]
    return f"{prefix}/{package_name}"


def _file_hashes(path: pathlib.Path) -> tuple[int, str, str, str, str]:
    size = 0
    md5 = hashlib.md5()  # noqa: S324 (Debian apt repository metadata format)
    sha1 = hashlib.sha1()  # noqa: S324 (Debian apt repository metadata format)
    sha256 = hashlib.sha256()
    sha512 = hashlib.sha512()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            size += len(chunk)
            md5.update(chunk)
            sha1.update(chunk)
            sha256.update(chunk)
            sha512.update(chunk)
    return size, md5.hexdigest(), sha1.hexdigest(), sha256.hexdigest(), sha512.hexdigest()


def _parse_control_fields(control_bytes: bytes) -> dict[str, str]:
    text = control_bytes.decode("utf-8")
    fields: dict[str, str] = {}
    current: str | None = None
    for line in text.splitlines():
        if not line:
            continue
        if line[0] in (" ", "\t") and current is not None:
            fields[current] += "\n" + line
        elif ":" in line:
            key, val = line.split(":", 1)
            current = key.strip()
            fields[current] = val.strip()
    return fields


def _deb_stanza(deb_path: pathlib.Path, pool_rel: str) -> tuple[dict[str, str], str]:
    try:
        parts = packagelib.read_deb(deb_path)
    except packagelib.PackageError as e:
        raise RepoError(str(e)) from None
    control_entry = parts["control"].get("control")
    if control_entry is None or control_entry[1] is None:
        raise RepoError(f"{deb_path}: missing DEBIAN/control")
    control_text = control_entry[1].decode("utf-8").strip()
    fields = _parse_control_fields(control_entry[1])
    for required in ("Package", "Version", "Architecture"):
        if not fields.get(required):
            raise RepoError(f"{deb_path}: DEBIAN/control missing required field {required}")
    size, md5, sha1, sha256, sha512 = _file_hashes(deb_path)
    stanza_lines = [
        line for line in control_text.splitlines()
        if not line.startswith(("Filename:", "Size:", "MD5sum:", "SHA1:", "SHA256:", "SHA512:"))
    ]
    stanza_lines += [
        f"Filename: {pool_rel}",
        f"Size: {size}",
        f"MD5sum: {md5}",
        f"SHA1: {sha1}",
        f"SHA256: {sha256}",
        f"SHA512: {sha512}",
    ]
    return fields, "\n".join(stanza_lines) + "\n"


def _sign_release(release_path: pathlib.Path, gpg_key: str, export_pubkey: pathlib.Path | None) -> None:
    gpg = shutil.which("gpg")
    if not gpg:
        raise RepoError("gpg is required to sign the apt repository (or pass --no-sign)")
    passphrase = os.environ.get("LLMP_GPG_PASSPHRASE")
    base = [gpg, "--batch", "--yes", "--no-tty", "--pinentry-mode", "loopback"]
    if passphrase is not None:
        base += ["--passphrase-fd", "0"]
    stdin_bytes = (passphrase + "\n").encode("utf-8") if passphrase is not None else None

    for args in (
        ["--armor", "--local-user", gpg_key, "--detach-sign",
         "-o", str(release_path.with_name("Release.gpg")), str(release_path)],
        ["--local-user", gpg_key, "--clearsign",
         "-o", str(release_path.with_name("InRelease")), str(release_path)],
    ):
        result = subprocess.run([*base, *args], input=stdin_bytes, capture_output=True)
        if result.returncode:
            raise RepoError(f"gpg failed ({result.returncode}): {result.stderr.decode('utf-8', 'replace').strip()}")

    if export_pubkey is not None:
        export_pubkey.parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run([gpg, "--batch", "--yes", "--armor", "--export", gpg_key],
                                capture_output=True)
        if result.returncode or not result.stdout:
            raise RepoError(f"gpg --export failed for {gpg_key}: "
                            f"{result.stderr.decode('utf-8', 'replace').strip()}")
        export_pubkey.write_bytes(result.stdout)


def build_repo(
    debs: list[pathlib.Path],
    out_dir: pathlib.Path,
    suite: str = "beta",
    component: str = "main",
    arches: tuple[str, ...] = ("arm64", "amd64"),
    origin: str = "llmpalooza",
    label: str = "llmpalooza",
    description: str = "llmpalooza Debian/Ubuntu package repository",
    codename: str | None = None,
    version: str | None = None,
    gpg_key: str | None = None,
    no_sign: bool = False,
    export_pubkey: pathlib.Path | None = None,
) -> pathlib.Path:
    """Populate `out_dir` with an apt repository layout and return the Release path."""
    if not gpg_key and not no_sign:
        raise RepoError("refusing to generate an unsigned apt repository: pass --gpg-key KEY or --no-sign")
    if gpg_key and no_sign:
        raise RepoError("pass either --gpg-key or --no-sign, not both")
    if not debs:
        raise RepoError("no .deb packages provided")
    if not arches:
        raise RepoError("at least one architecture must be declared")

    seen: dict[tuple[str, str, str], bytes] = {}
    by_arch: dict[str, list[tuple[tuple[str, str, str, str], str]]] = {arch: [] for arch in arches}
    out_dir.mkdir(parents=True, exist_ok=True)

    for deb in sorted(debs):
        if not deb.is_file():
            raise RepoError(f".deb not found: {deb}")
        raw_bytes = deb.read_bytes()
        # Probe control fields before copying into pool.
        try:
            parts = packagelib.read_deb(deb)
        except packagelib.PackageError as e:
            raise RepoError(str(e)) from None
        control_entry = parts["control"].get("control")
        if control_entry is None or control_entry[1] is None:
            raise RepoError(f"{deb}: missing DEBIAN/control")
        fields = _parse_control_fields(control_entry[1])
        pkg = fields.get("Package", "")
        ver = fields.get("Version", "")
        arch = fields.get("Architecture", "")
        if not pkg or not ver or not arch:
            raise RepoError(f"{deb}: DEBIAN/control missing Package, Version, or Architecture")
        if arch not in by_arch:
            raise RepoError(f"{deb}: architecture {arch!r} not in declared --arches ({', '.join(arches)})")
        key = (pkg, ver, arch)
        if key in seen:
            if seen[key] != raw_bytes:
                raise RepoError(f"conflicting duplicate .deb for {pkg} {ver} ({arch}): {deb}")
            continue
        seen[key] = raw_bytes

        pool_rel = f"pool/{component}/{_pool_subdir(pkg)}/{deb.name}"
        pool_dst = out_dir / pool_rel
        pool_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(deb, pool_dst)
        _, stanza = _deb_stanza(pool_dst, pool_rel)
        by_arch[arch].append(((pkg, arch, ver, pool_rel), stanza))

    dist_dir = out_dir / "dists" / suite
    index_files: list[tuple[str, pathlib.Path]] = []
    for arch in arches:
        entries = sorted(by_arch[arch], key=lambda item: item[0])
        packages_text = "\n\n".join(stanza.rstrip("\n") for _, stanza in entries)
        if packages_text:
            packages_text += "\n"
        arch_dir = dist_dir / component / f"binary-{arch}"
        arch_dir.mkdir(parents=True, exist_ok=True)
        packages_path = arch_dir / "Packages"
        packages_path.write_text(packages_text, encoding="utf-8")
        gz_path = arch_dir / "Packages.gz"
        with gz_path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            gz.write(packages_text.encode("utf-8"))
        index_files.append((f"{component}/binary-{arch}/Packages", packages_path))
        index_files.append((f"{component}/binary-{arch}/Packages.gz", gz_path))

    header_lines = [
        f"Origin: {origin}",
        f"Label: {label}",
        f"Suite: {suite}",
        f"Codename: {codename or suite}",
    ]
    if version:
        header_lines.append(f"Version: {version}")
    header_lines += [
        f"Date: {email.utils.formatdate(usegmt=True)}",
        f"Architectures: {' '.join(arches)}",
        f"Components: {component}",
        f"Description: {description}",
    ]

    md5_lines = ["MD5Sum:"]
    sha1_lines = ["SHA1:"]
    sha256_lines = ["SHA256:"]
    for rel, path in index_files:
        size, md5, sha1, sha256, _ = _file_hashes(path)
        md5_lines.append(f" {md5} {size:16d} {rel}")
        sha1_lines.append(f" {sha1} {size:16d} {rel}")
        sha256_lines.append(f" {sha256} {size:16d} {rel}")

    release_path = dist_dir / "Release"
    release_path.write_text(
        "\n".join([*header_lines, *md5_lines, *sha1_lines, *sha256_lines]) + "\n",
        encoding="utf-8",
    )

    if gpg_key:
        _sign_release(release_path, gpg_key, export_pubkey)
    return release_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, required=True, help="output apt repository root directory")
    parser.add_argument("--suite", default="beta", help="Debian suite/codename (default: beta)")
    parser.add_argument("--codename", default=None, help="override Codename field (default: same as --suite)")
    parser.add_argument("--version", default=None, help="optional Release Version field")
    parser.add_argument("--component", default="main", help="repository component (default: main)")
    parser.add_argument("--arches", default="arm64,amd64", help="comma-separated architectures (default: arm64,amd64)")
    parser.add_argument("--origin", default="llmpalooza", help="Release Origin field")
    parser.add_argument("--label", default="llmpalooza", help="Release Label field")
    parser.add_argument("--description", default="llmpalooza Debian/Ubuntu package repository",
                        help="Release Description field")
    parser.add_argument("--input-dir", type=pathlib.Path, action="append", default=[],
                        help="directory to scan recursively for *.deb packages")
    sign = parser.add_mutually_exclusive_group()
    sign.add_argument("--gpg-key", default=None, help="GPG key ID or fingerprint to sign InRelease/Release.gpg")
    sign.add_argument("--no-sign", action="store_true", help="skip GPG signing (dry-run / local CI only)")
    parser.add_argument("--export-pubkey", type=pathlib.Path, default=None,
                        help="export the signing public key (ASCII-armored) to this path")
    parser.add_argument("debs", nargs="*", type=pathlib.Path, help=".deb package files to include")
    args = parser.parse_args(argv)

    all_debs = list(args.debs)
    for directory in args.input_dir:
        all_debs.extend(sorted(directory.rglob("*.deb")))
    arches = tuple(part.strip() for part in args.arches.split(",") if part.strip())
    try:
        release_path = build_repo(
            all_debs,
            args.out,
            suite=args.suite,
            component=args.component,
            arches=arches,
            origin=args.origin,
            label=args.label,
            description=args.description,
            codename=args.codename,
            version=args.version,
            gpg_key=args.gpg_key,
            no_sign=args.no_sign,
            export_pubkey=args.export_pubkey,
        )
    except RepoError as e:
        print(f"build_apt_repo: {e}", file=sys.stderr)
        return 1
    print(f"apt-repo: wrote {release_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
