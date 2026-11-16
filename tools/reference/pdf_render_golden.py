#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""DocIn-2c's PDF page-image gate (run it through pdf_render_golden.sh, which pins the image).

Every fixture with pages of tests/unit/data/pdf goes through llmp-pdf
--render-dpi 144 (a host process: the production arguments) and through poppler's
pdftoppm (Splash) and pdftocairo (Cairo) in the pinned reference container,
at the subject's own pixel size. Pages are scored by ink-mask F1 with a
one-pixel tolerance, under the measure, bound and decision tree of
docs/experiments/m35-docin2c/prereg.json (written before the first run).
Writes render-report.json and render-README.md, and the reference pages
(reference/NAME-N.png) the served check gives the model.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import operator
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import zlib

sys.dont_write_bytecode = True

DPI = 144
MAX_PIXELS = 4194304
MARGIN = 0.05
INK_LOW, INK_HIGH = 0.85, 1.18
DARK = 128
DIFF = 32


# ---------------------------------------------------------------- images

def decode_png(data: bytes):
    """8-bit gray, RGB or RGBA PNG (no interlace) to (width, height, rgb bytes)."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    pos, idat, header = 8, [], None
    while pos < len(data):
        size = int.from_bytes(data[pos:pos + 4], "big")
        kind = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + size]
        pos += 12 + size
        if kind == b"IHDR":
            header = body
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            break
    width, height = int.from_bytes(header[0:4], "big"), int.from_bytes(header[4:8], "big")
    depth, color, _, _, interlace = header[8:13]
    assert depth == 8 and interlace == 0 and color in (0, 2, 4, 6), "unsupported PNG"
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color]
    raw = zlib.decompress(b"".join(idat))
    stride = width * channels
    assert len(raw) == (stride + 1) * height
    rows, prev = [], bytearray(stride)
    for y in range(height):
        kind = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        if kind == 1:
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 255
        elif kind == 2:
            line = bytearray(map(lambda a, b: (a + b) & 255, line, prev))
        elif kind == 3:
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 255
        elif kind == 4:
            for i in range(stride):
                a = line[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        elif kind != 0:
            raise AssertionError("bad PNG filter")
        rows.append(bytes(line))
        prev = line
    if channels == 3:
        return width, height, b"".join(rows)
    out = []
    for line in rows:
        if channels == 1:
            out.append(bytes(v for g in line for v in (g, g, g)))
        elif channels == 2:
            out.append(bytes(v for g in line[0::2] for v in (g, g, g)))
        else:
            r, g, b = line[0::4], line[1::4], line[2::4]
            out.append(bytes(v for t in zip(r, g, b) for v in t))
    return width, height, b"".join(out)


def decode_ppm(data: bytes):
    """Binary PPM (P6, 8-bit) to (width, height, rgb bytes)."""
    parts, pos = [], 2
    assert data[:2] == b"P6"
    while len(parts) < 3:
        while data[pos:pos + 1].isspace():
            pos += 1
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        parts.append(int(data[pos:end]))
        pos = end
    pos += 1
    width, height, maxval = parts
    assert maxval == 255 and len(data) - pos == width * height * 3
    return width, height, data[pos:]


TABLE = bytes(48 + (1 if v < DARK else 0) for v in range(256))  # '1' for dark samples, else '0'


def ink_rows(width: int, height: int, rgb: bytes):
    """One int per row: bit (width-1-x) set when pixel x has a channel below 128."""
    rows = []
    stride = width * 3
    for y in range(height):
        row = rgb[y * stride:(y + 1) * stride]
        mask = 0
        for channel in range(3):
            mask |= int(row[channel::3].translate(TABLE), 2)
        rows.append(mask)
    return rows


def dilate(rows, width: int):
    full = (1 << width) - 1
    out = []
    for y, row in enumerate(rows):
        v = row | (rows[y - 1] if y else 0) | (rows[y + 1] if y + 1 < len(rows) else 0)
        out.append((v | (v << 1) | (v >> 1)) & full)
    return out


def count(rows):
    return sum(r.bit_count() for r in rows)


def f1(reference, subject, ref_dilated, sub_dilated):
    """Tolerant ink F1 of `subject` against `reference`, with recall and precision."""
    ref_ink, sub_ink = count(reference), count(subject)
    if ref_ink == 0 and sub_ink == 0:
        return 1.0, 1.0, 1.0
    recall = (count([r & d for r, d in zip(reference, sub_dilated)]) / ref_ink) if ref_ink else 1.0
    precision = (count([s & d for s, d in zip(subject, ref_dilated)]) / sub_ink) if sub_ink else 1.0
    if recall + precision == 0:
        return 0.0, recall, precision
    return 2 * recall * precision / (recall + precision), recall, precision


def differing_share(a: bytes, b: bytes) -> float:
    far = sum(1 for d in map(abs, map(operator.sub, a, b)) if d > DIFF)
    return far / len(a)


# ---------------------------------------------------------------- engines

def parse_pages(data: bytes):
    """The framing of src/pdf/llmp_pdf.cc with drawn pages: a list of PNG bytes, or (None, why)."""
    if not data.startswith(b"llmp-pdf 2\n"):
        return None, "missing header"
    pos, images = len(b"llmp-pdf 2\n"), []
    pages = 0
    while True:
        eol = data.find(b"\n", pos)
        if eol < 0:
            return None, "truncated"
        line = data[pos:eol].decode("ascii", "replace").split()
        pos = eol + 1
        if len(line) == 2 and line[0] == "end":
            if int(line[1]) != pages or pages != len(images) or pos != len(data):
                return None, "bad end record"
            return images, ""
        if len(line) != 3 or line[0] not in ("page", "image") or not line[2].isdigit():
            return None, "bad record"
        n = int(line[2])
        if data[pos + n:pos + n + 1] != b"\n":
            return None, "bad record length"
        if line[0] == "page":
            pages += 1
        else:
            images.append(data[pos:pos + n])
        pos += n + 1


def run_llmp_pdf(args, name: str):
    path = args.data / f"{name}.pdf"
    flags = ["--render-dpi", str(DPI), "--max-image-pixels", str(MAX_PIXELS)]
    confined = True
    while True:
        done = subprocess.run([str(args.llmp_pdf), *flags], stdin=path.open("rb"),
                              capture_output=True, timeout=300)
        if done.returncode == 5 and confined:
            confined = False
            flags.append("--no-confine")
            continue
        break
    images, why = (parse_pages(done.stdout) if done.returncode == 0 else (None, ""))
    return {"rc": done.returncode, "images": images or [], "framing_error": why,
            "confined": confined, "stderr": done.stderr.decode("utf-8", "replace").strip()[:300]}


def docker(args, mounts, script: str):
    command = ["sudo", "-n", "docker", "run", "--rm", "--network", "none", "--read-only",
               "--tmpfs", "/tmp", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"]
    for host, guest, mode in mounts:
        command += ["-v", f"{host}:{guest}:{mode}"]
    command += ["--entrypoint", "sh", args.image_id, "-c", script]
    return subprocess.run(command, capture_output=True, timeout=600)


def reference_pages(args, name: str, sizes, work: pathlib.Path):
    """pdftoppm at its natural size, then pdftoppm and pdftocairo at `sizes` (per page)."""
    lines = ["set -e", "cd /o"]
    for i, (w, h) in enumerate(sizes, 1):
        common = f"-r {DPI} -f {i} -l {i} -singlefile /fx/{name}.pdf"
        lines += [f"pdftoppm {common} nat-{i}",
                  f"pdftoppm -scale-to-x {w} -scale-to-y {h} {common} sp-{i}",
                  f"pdftoppm -png -scale-to-x {w} -scale-to-y {h} {common} rp-{i}",
                  f"pdftocairo -png -scale-to-x {w} -scale-to-y {h} {common} cr-{i}"]
    # PPM output of pdftoppm is `nat-N.ppm` by default.
    done = docker(args, [(args.data, "/fx", "ro"), (work, "/o", "rw")], "\n".join(lines))
    return done.returncode, done.stderr.decode("utf-8", "replace").strip()[:300]


# ---------------------------------------------------------------- the gate

def judge_page(i, subject_png, work: pathlib.Path, keep: pathlib.Path):
    sw, sh, srgb = decode_png(subject_png)
    nat = decode_ppm((work / f"nat-{i}.ppm").read_bytes())
    spw, sph, sprgb = decode_ppm((work / f"sp-{i}.ppm").read_bytes())
    crw, crh, crrgb = decode_png((work / f"cr-{i}.png").read_bytes())
    row = {"page": i, "subject_size": [sw, sh], "natural_size": [nat[0], nat[1]],
           "size_ok": abs(sw - nat[0]) <= 1 and abs(sh - nat[1]) <= 1}
    if (spw, sph) != (sw, sh) or (crw, crh) != (sw, sh):
        row.update(status="fail_other", why=f"reference sizes {(spw, sph)} {(crw, crh)} differ from {(sw, sh)}")
        return row
    S, P, C = (ink_rows(sw, sh, x) for x in (srgb, sprgb, crrgb))
    dS, dP, dC = (dilate(m, sw) for m in (S, P, C))
    f_sp, r_sp, p_sp = f1(P, S, dP, dS)
    f_sc, r_sc, p_sc = f1(C, S, dC, dS)
    f_pc, _, _ = f1(P, C, dP, dC)
    ink = {"subject": count(S) / (sw * sh), "pdftoppm": count(P) / (sw * sh),
           "pdftocairo": count(C) / (sw * sh)}
    bound = f_pc - MARGIN
    ratios = [ink["subject"] / v if v else (1.0 if ink["subject"] == 0 else float("inf"))
              for v in (ink["pdftoppm"], ink["pdftocairo"])]
    ink_ok = all(INK_LOW <= r <= INK_HIGH for r in ratios)
    ok = min(f_sp, f_sc) >= bound and ink_ok and row["size_ok"]
    row.update(
        f1_subject_pdftoppm=round(f_sp, 4), recall_subject_pdftoppm=round(r_sp, 4),
        precision_subject_pdftoppm=round(p_sp, 4), f1_subject_pdftocairo=round(f_sc, 4),
        f1_poppler_pair=round(f_pc, 4), bound=round(bound, 4), ink_fraction={k: round(v, 5) for k, v in ink.items()},
        ink_ratio=[round(r, 3) for r in ratios], ink_ok=ink_ok,
        mean_channel={"subject": round(sum(srgb) / len(srgb), 2), "pdftoppm": round(sum(sprgb) / len(sprgb), 2),
                      "pdftocairo": round(sum(crrgb) / len(crrgb), 2)},
        differing_share_vs_pdftoppm=round(differing_share(srgb, sprgb), 5),
        status="pass" if ok else "miss")
    if not ok:
        keep.mkdir(parents=True, exist_ok=True)
        (keep / f"{work.name}-{i}-subject.png").write_bytes(subject_png)
        for f in (f"sp-{i}.ppm", f"cr-{i}.png"):
            shutil.copy(work / f, keep / f"{work.name}-{f}")
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--llmp-pdf", required=True, type=pathlib.Path)
    parser.add_argument("--data", required=True, type=pathlib.Path)
    parser.add_argument("--prereg", required=True, type=pathlib.Path)
    parser.add_argument("--out-dir", required=True, type=pathlib.Path)
    parser.add_argument("--container", required=True)
    args = parser.parse_args()
    args.image_id = args.container.split("@", 1)[1]
    prereg = json.loads(args.prereg.read_text())["part_a_pixels"]
    version = subprocess.run(["sudo", "-n", "docker", "run", "--rm", "--network", "none", "--entrypoint",
                              "pdftoppm", args.image_id, "-v"], capture_output=True, text=True)
    report = {
        "format": "llmp-pdf-render-gate/1",
        "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": os.environ.get("LLMP_REFERENCE_HOST", ""),
        "container": args.container,
        "poppler_version": version.stderr.splitlines()[0] if version.stderr else "unknown",
        "prereg_sha256": hashlib.sha256(args.prereg.read_bytes()).hexdigest(),
        "llmp_pdf_sha256": hashlib.sha256(args.llmp_pdf.read_bytes()).hexdigest(),
        "dpi": DPI, "max_pixels": MAX_PIXELS, "margin": MARGIN, "fixtures": {},
        "confine_refused_fixtures": [],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    refdir = args.out_dir / "reference"
    refdir.mkdir(exist_ok=True)
    keep = args.out_dir / "diagnostics"
    for name in prereg["fixtures"]:
        subject = run_llmp_pdf(args, name)
        if not subject["confined"]:
            report["confine_refused_fixtures"].append(name)
        result = {"llmp_rc": subject["rc"], "pages": []}
        if subject["rc"] != 0 or subject["framing_error"] or not subject["images"]:
            result.update(status="fail_other", why=f"llmp-pdf rc {subject['rc']} {subject['framing_error']} "
                                                  f"{subject['stderr']}")
        else:
            sizes = [decode_png(p)[:2] for p in subject["images"]]
            with tempfile.TemporaryDirectory(prefix=f"{name}-") as tmp:
                work = pathlib.Path(tmp) / name
                work.mkdir()
                rc, err = reference_pages(args, name, sizes, work)
                if rc != 0:
                    result.update(status="fail_other", why=f"reference renderers failed: {err}")
                else:
                    for i, png in enumerate(subject["images"], 1):
                        result["pages"].append(judge_page(i, png, work, keep))
                        shutil.copy(work / f"rp-{i}.png", refdir / f"{name}-{i}.png")
                    bad = [p for p in result["pages"] if p["status"] != "pass"]
                    result["status"] = "pass" if not bad else "miss"
                    result["why"] = ("every page within the bound" if not bad
                                     else "pages " + ", ".join(str(p["page"]) for p in bad))
        report["fixtures"][name] = result
        print(name, result["status"], result.get("why", ""), flush=True)
    report["confined"] = not report["confine_refused_fixtures"]
    report["ok"] = all(r["status"] == "pass" for r in report["fixtures"].values())
    (args.out_dir / "render-report.json").write_text(json.dumps(report, indent=1) + "\n")
    (args.out_dir / "render-README.md").write_text(readme(report))
    return 0 if report["ok"] else 1


def readme(report) -> str:
    lines = [
        "<!-- SPDX-" "FileCopyrightText: 2026 llmpalooza contributors -->",
        "<!-- SPDX-" "License-Identifier: Apache-2.0 -->",
        "",
        "## Pixel gate: llmp-pdf's drawn pages against poppler",
        "",
        f"Generated by `tools/reference/pdf_render_golden.sh`. Prereg SHA-256 `{report['prereg_sha256'][:16]}…`; "
        f"subject `llmp-pdf` SHA-256 `{report['llmp_pdf_sha256'][:16]}…`, {report['dpi']} dpi, "
        f"at most {report['max_pixels']} pixels a page, "
        f"{'confined' if report['confined'] else 'NOT confined: ' + ', '.join(report['confine_refused_fixtures'])}.",
        f"Reference: {report['poppler_version']} in `{report['container']}`, pdftoppm (Splash) and pdftocairo (Cairo). "
        f"Host {report['host']}, {report['utc']}.",
        "",
        "| Fixture | Page | Size (ours / natural) | F1 vs pdftoppm | F1 vs pdftocairo | Poppler pair F1 | Bound | Ink ratio (vs ppm / cairo) | Differing samples | Result |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, r in report["fixtures"].items():
        if not r["pages"]:
            lines.append(f"| {name} | - | - | - | - | - | - | - | - | **{r['status']}**: {r.get('why', '')} |")
        for p in r["pages"]:
            if "f1_subject_pdftoppm" not in p:
                lines.append(f"| {name} | {p['page']} | - | - | - | - | - | - | - | **{p['status']}**: {p.get('why', '')} |")
                continue
            lines.append(
                f"| {name} | {p['page']} | {p['subject_size'][0]}x{p['subject_size'][1]} / "
                f"{p['natural_size'][0]}x{p['natural_size'][1]} | {p['f1_subject_pdftoppm']:.4f} | "
                f"{p['f1_subject_pdftocairo']:.4f} | {p['f1_poppler_pair']:.4f} | {p['bound']:.4f} | "
                f"{p['ink_ratio'][0]:.3f} / {p['ink_ratio'][1]:.3f} | {p['differing_share_vs_pdftoppm']:.4f} | "
                f"**{p['status']}** |")
    lines += ["", f"Overall: **{'PASS' if report['ok'] else 'MISS (findings)'}**.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
