#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""DocIn-2b's PDF text gate (run it through pdf_golden.sh, which pins the image).

Every fixture of tests/unit/data/pdf goes through llmp-pdf (a host process) and
through poppler's `pdftotext -enc UTF-8` in the pinned reference container. The
text of each page is scored, under the normalization, bounds and decision tree
of docs/experiments/m35-docin2b/prereg.json (written before the first run),
for agreement between the engines and for similarity to the fixture's source
text (tests/unit/data/pdf/truth). Writes report.json and README.md.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys

sys.dont_write_bytecode = True

BIDI = re.compile("[؜‎‏‪-‮⁦-⁩]")
LIGATURES = re.compile("[ﬀ-ﬆ]")
LIG_FOLD = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl",
            "ﬅ": "st", "ﬆ": "st"}
EXCERPT = 400
CLOSER = 0.01


def normalize(text: str) -> str:
    return " ".join(BIDI.sub("", text.replace("\f", " ")).split())


def fold_ligatures(text: str) -> str:
    return LIGATURES.sub(lambda m: LIG_FOLD[m.group(0)], text)


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def sim(a: str, b: str) -> float:
    longest = max(len(a), len(b))
    return 1.0 if longest == 0 else 1.0 - levenshtein(a, b) / longest


def run_pdftotext(args, name: str):
    command = ["sudo", "-n", "docker", "run", "--rm", "--network", "none", "--read-only",
               "--tmpfs", "/tmp", "--user", f"{os.getuid()}:{os.getgid()}",
               "-e", "HOME=/tmp", "-v", f"{args.data}:/fx:ro", "--entrypoint", "pdftotext",
               args.image_id, "-enc", "UTF-8", f"/fx/{name}.pdf", "-"]
    done = subprocess.run(command, capture_output=True, timeout=120)
    pages = done.stdout.decode("utf-8", "replace").split("\f")
    if pages and pages[-1] == "":
        pages.pop()
    if done.returncode != 0:
        pages = []
    return {"rc": done.returncode, "pages": pages, "stdout_bytes": len(done.stdout),
            "stderr": done.stderr.decode("utf-8", "replace").strip()[:300]}


def parse_llmp_pdf(data: bytes):
    """The strict framing of src/pdf/llmp_pdf.cc; None and a reason if it is malformed."""
    if not data.startswith(b"llmp-pdf 2\n"):
        return None, "missing header"
    pos, pages = len(b"llmp-pdf 2\n"), []
    while True:
        eol = data.find(b"\n", pos)
        if eol < 0:
            return None, "truncated"
        line = data[pos:eol].decode("ascii", "replace").split()
        pos = eol + 1
        if len(line) == 2 and line[0] == "end":
            if not line[1].isdigit() or int(line[1]) != len(pages) or pos != len(data):
                return None, "bad end record"
            return [p.decode("utf-8", "replace") for p in pages], ""
        if (len(line) != 3 or line[0] != "page" or not line[1].isdigit()
                or not line[2].isdigit() or int(line[1]) != len(pages) + 1):
            return None, "bad page record"
        n = int(line[2])
        if data[pos + n:pos + n + 1] != b"\n":
            return None, "bad page length"
        pages.append(data[pos:pos + n])
        pos += n + 1


def run_llmp_pdf(args, name: str):
    path = args.data / f"{name}.pdf"
    confined = True
    flags: list[str] = []
    while True:
        done = subprocess.run([str(args.llmp_pdf), *flags], stdin=path.open("rb"),
                              capture_output=True, timeout=120)
        if done.returncode == 5 and confined:
            confined, flags = False, ["--no-confine"]
            continue
        break
    pages, why = (parse_llmp_pdf(done.stdout) if done.returncode == 0 else ([], ""))
    return {"rc": done.returncode, "pages": pages, "framing_error": why, "confined": confined,
            "confine_refused": not confined, "stderr": done.stderr.decode("utf-8", "replace").strip()[:300]}


def judge_text(fx, bound, truth_pages, llmp, ref):
    """Scores one text fixture and applies the prereg's decision tree."""
    t_norm = [normalize(p) for p in truth_pages]
    l_norm = [normalize(p) for p in llmp["pages"]]
    r_norm = [normalize(p) for p in ref["pages"]]
    out = {"truth_pages": len(t_norm), "llmp_pages": len(l_norm), "ref_pages": len(r_norm)}
    n = max(len(t_norm), len(l_norm), len(r_norm))

    def at(seq, i):
        return seq[i] if i < len(seq) else ""

    pages = []
    for i in range(n):
        row = {"page": i + 1,
               "agreement": sim(at(l_norm, i), at(r_norm, i)),
               "truth_llmp": sim(at(l_norm, i), at(t_norm, i)),
               "truth_ref": sim(at(r_norm, i), at(t_norm, i)),
               "truth_llmp_folded": sim(fold_ligatures(at(l_norm, i)), at(t_norm, i)),
               "truth_ref_folded": sim(fold_ligatures(at(r_norm, i)), at(t_norm, i))}
        pages.append(row)
    out["per_page"] = pages
    out["evidence"] = [{"page": i + 1, "truth": at(t_norm, i)[:EXCERPT], "llmp_pdf": at(l_norm, i)[:EXCERPT],
                        "pdftotext": at(r_norm, i)[:EXCERPT]} for i in range(min(n, 6))]
    out["min_agreement"] = min(p["agreement"] for p in pages)
    out["min_truth_llmp"] = min(p["truth_llmp"] for p in pages)
    out["min_truth_ref"] = min(p["truth_ref"] for p in pages)
    counts_equal = len(l_norm) == len(r_norm)
    out["page_counts_equal"] = counts_equal
    agree = counts_equal and all(p["agreement"] >= bound for p in pages)
    lig_ok = True
    if fx["name"] == "ligatures":
        lt, rt = "".join(llmp["pages"]), "".join(ref["pages"])
        lig = {"llmp_presentation_forms": len(LIGATURES.findall(lt)),
               "pdftotext_presentation_forms": len(LIGATURES.findall(rt)),
               "llmp_fi_fl_substrings": len(re.findall("fi|fl", lt)),
               "pdftotext_fi_fl_substrings": len(re.findall("fi|fl", rt)),
               "truth_fi_fl_substrings": len(re.findall("fi|fl", "".join(truth_pages)))}
        lig_ok = lig["llmp_presentation_forms"] == lig["pdftotext_presentation_forms"]
        lig["equal"] = lig_ok
        out["exact_ligature"] = lig
    out["bound"] = bound
    if agree and lig_ok:
        out["status"], out["why"] = "pass", "agreement holds on every page"
        return out
    # a miss: the prereg's decision tree
    d = out["min_truth_llmp"] - out["min_truth_ref"]
    out["d_truth"] = d
    if not counts_equal:
        if len(l_norm) == len(t_norm):
            out["status"], out["why"] = "pass_a", "page counts differ; llmp-pdf's equals the truth's"
        elif len(r_norm) == len(t_norm):
            out["status"], out["why"] = "fail_b", "page counts differ; pdftotext's equals the truth's"
        else:
            out["status"], out["why"] = "fail_c", "page counts differ and neither equals the truth's"
    elif d >= CLOSER and out["min_truth_llmp"] >= bound:
        out["status"], out["why"] = "pass_a", "llmp-pdf is closer to the source text"
    elif d <= -CLOSER and out["min_truth_ref"] >= bound:
        out["status"], out["why"] = "fail_b", "pdftotext is closer to the source text: finding"
    elif out["min_truth_llmp"] >= bound and out["min_truth_ref"] >= bound:
        out["status"], out["why"] = "pass_c", "both within the bound of the source text (reading-order difference)"
    else:
        out["status"], out["why"] = "fail_c", "engines disagree and at least one is below the bound of the source text: finding"
    return out


def judge_special(fx, llmp, ref):
    kind = fx["expect"]
    out = {"llmp_rc": llmp["rc"], "pdftotext_rc": ref["rc"], "pdftotext_stdout_bytes": ref["stdout_bytes"],
           "llmp_stderr": llmp["stderr"], "pdftotext_stderr": ref["stderr"]}
    if kind == "empty":
        l_text = [normalize(p) for p in llmp["pages"]]
        r_text = [normalize(p) for p in ref["pages"]]
        ok = (llmp["rc"] == 0 and ref["rc"] == 0 and not llmp["framing_error"]
              and len(l_text) == fx["pages"] == len(r_text) and not any(l_text) and not any(r_text))
        out.update(llmp_pages=len(l_text), pdftotext_pages=len(r_text))
    elif kind == "encrypted":
        ok = llmp["rc"] == 4 and ref["rc"] != 0 and ref["stdout_bytes"] == 0
    else:
        ok = llmp["rc"] == 2 and ref["rc"] != 0 and ref["stdout_bytes"] == 0
    out["status"] = "pass" if ok else "fail_other"
    out["why"] = {"empty": "both engines return one empty page",
                  "encrypted": "llmp-pdf exit 4, pdftotext refuses",
                  "corrupt": "llmp-pdf exit 2, pdftotext refuses"}[kind] if ok else "expectation not met: finding"
    return out


def readme(report) -> str:
    lines = [
        "<!-- SPDX-" "FileCopyrightText: 2026 llmpalooza contributors -->",
        "<!-- SPDX-" "License-Identifier: Apache-2.0 -->",
        "",
        "# DocIn-2b: llmp-pdf against poppler's pdftotext",
        "",
        "Generated by `tools/reference/pdf_golden.sh` (the Findings section at the end is added by hand). "
        "The measure, the bounds and the decision tree were written in "
        f"[prereg.json](prereg.json) (SHA-256 `{report['prereg_sha256'][:16]}…`) before the first run.",
        "",
        f"- Subject: `llmp-pdf` (binary SHA-256 `{report['llmp_pdf_sha256'][:16]}…`), "
        f"{'confined' if report['confined'] else 'run with --no-confine (the Spark refused confinement, exit 5): ' + ', '.join(report['confine_refused_fixtures'])}.",
        f"- Reference: {report['pdftotext_version']} in `{report['container']}`, `--network none --read-only`.",
        f"- Host `{report['host']}`, {report['utc']}. Fixtures: `tests/unit/data/pdf` "
        "(generated by `tools/reference/pdf_fixtures.sh`; `fixtures.json` and `truth/` hold their expectations and source text).",
        "- Measure: per page, 1 - Levenshtein / longest over code points, after dropping form feeds and bidi "
        "formatting characters and collapsing whitespace; no Unicode normalization.",
        "",
        "| Fixture | Pages (truth / llmp-pdf / pdftotext) | Min agreement | Bound | Min vs source: llmp-pdf | Min vs source: pdftotext | Result |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, r in report["fixtures"].items():
        if "per_page" in r:
            lines.append(f"| {name} | {r['truth_pages']} / {r['llmp_pages']} / {r['ref_pages']} | "
                         f"{r['min_agreement']:.4f} | {r['bound']} | {r['min_truth_llmp']:.4f} | "
                         f"{r['min_truth_ref']:.4f} | **{r['status']}**: {r['why']} |")
        else:
            lines.append(f"| {name} | - | - | - | llmp-pdf exit {r['llmp_rc']} | pdftotext exit {r['pdftotext_rc']} | "
                         f"**{r['status']}**: {r['why']} |")
    lines += ["", f"Overall: **{'PASS' if report['ok'] else 'FAIL'}**. Statuses: `pass` (agreement holds), "
              "`pass_a` (llmp-pdf is closer to the source text), `pass_c` (both within the bound of the source text), "
              "`fail_b` (pdftotext closer: finding), `fail_c`/`fail_other` (finding).", ""]
    lig = report["fixtures"].get("ligatures", {}).get("exact_ligature")
    if lig:
        lines += ["## Ligatures", "",
                  f"U+FB00-FB06 presentation forms in the output: llmp-pdf {lig['llmp_presentation_forms']}, "
                  f"pdftotext {lig['pdftotext_presentation_forms']} (equal: {lig['equal']}); `fi`/`fl` substrings: "
                  f"llmp-pdf {lig['llmp_fi_fl_substrings']}, pdftotext {lig['pdftotext_fi_fl_substrings']}, "
                  f"source {lig['truth_fi_fl_substrings']}. Similarity to the source after folding the "
                  f"presentation forms (information only): llmp-pdf "
                  f"{min(p['truth_llmp_folded'] for p in report['fixtures']['ligatures']['per_page']):.4f}, pdftotext "
                  f"{min(p['truth_ref_folded'] for p in report['fixtures']['ligatures']['per_page']):.4f}.", ""]
    shown = [(n, r) for n, r in report["fixtures"].items()
             if "per_page" in r and (r["status"] != "pass" or n in ("rtl", "cjk", "twocolumn", "ligatures"))]
    if shown:
        lines += ["## Page excerpts (normalized, first page of each)", ""]
        for n, r in shown:
            e = r["evidence"][0]
            lines += [f"### {n}", "", "```", f"source    : {e['truth']}", f"llmp-pdf  : {e['llmp_pdf']}",
                      f"pdftotext : {e['pdftotext']}", "```", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--llmp-pdf", required=True, type=pathlib.Path)
    parser.add_argument("--data", required=True, type=pathlib.Path)
    parser.add_argument("--prereg", required=True, type=pathlib.Path)
    parser.add_argument("--out-dir", required=True, type=pathlib.Path)
    parser.add_argument("--container", required=True)
    args = parser.parse_args()
    args.image_id = args.container.split("@", 1)[1]
    prereg = json.loads(args.prereg.read_text())
    fixtures = json.loads((args.data / "fixtures.json").read_text())["fixtures"]
    version = subprocess.run(["sudo", "-n", "docker", "run", "--rm", "--network", "none", "--entrypoint",
                              "pdftotext", args.image_id, "-v"], capture_output=True, text=True)
    report = {
        "format": "llmp-pdf-gate/1",
        "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": os.environ.get("LLMP_REFERENCE_HOST", ""),
        "container": args.container,
        "pdftotext_version": version.stderr.splitlines()[0] if version.stderr else "unknown",
        "prereg_sha256": hashlib.sha256(args.prereg.read_bytes()).hexdigest(),
        "llmp_pdf_sha256": hashlib.sha256(args.llmp_pdf.read_bytes()).hexdigest(),
        "fixtures": {}, "confine_refused_fixtures": [],
    }
    for fx in fixtures:
        name = fx["name"]
        llmp, ref = run_llmp_pdf(args, name), run_pdftotext(args, name)
        if llmp["confine_refused"]:
            report["confine_refused_fixtures"].append(name)
        if fx["expect"] == "text":
            truth = (args.data / fx["truth"]).read_text().split("\f")
            result = judge_text(fx, prereg["bounds"][name], truth, llmp, ref)
            result["llmp_rc"], result["pdftotext_rc"] = llmp["rc"], ref["rc"]
            if llmp["rc"] != 0 or ref["rc"] != 0 or llmp["framing_error"]:
                result["status"], result["why"] = "fail_other", (
                    f"extraction failed: llmp-pdf rc {llmp['rc']} {llmp['framing_error']} "
                    f"{llmp['stderr']}; pdftotext rc {ref['rc']} {ref['stderr']}")
        else:
            result = judge_special(fx, llmp, ref)
        report["fixtures"][name] = result
        print(name, result["status"], result["why"], flush=True)
    report["confined"] = not report["confine_refused_fixtures"]
    report["ok"] = all(r["status"].startswith("pass") for r in report["fixtures"].values())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    (args.out_dir / "README.md").write_text(readme(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
