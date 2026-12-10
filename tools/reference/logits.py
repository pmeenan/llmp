#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Q-gate correctness tooling: teacher-forced full-vocabulary logit dumps, comparison and PPL.

Step 2 of the Q-gate (docs/reference-comparisons.md, "The Q-gate's logit
dumps"): the candidate (llmpalooza) and the same-format reference engine
score the same token IDs, teacher-forced; every engine computes a
log-softmax over its full vocabulary at every position and the dump keeps,
per position, the actual target's log-probability (its NLL), the argmax and
the top K. Comparing two dumps gives the greedy agreement with near ties
separated, the top-K overlap and the perplexity difference, against bounds
written before the run.

    logits.py prompts --ids-json FILE --out PROMPTS.json [--source TEXT]
    logits.py openai --base URL --model NAME --prompts PROMPTS.json --top-k K
                     --engine NAME --engine-pin PIN --checkpoint REPO@REV[/FILE]
                     [--image IMAGE@DIGEST] --out DUMP.jsonl
    logits.py llamacpp --binary PATH --model GGUF --prompts PROMPTS.json --top-k K
                       --engine-pin PIN --checkpoint REPO@REV/FILE --image IMAGE@DIGEST
                       --out DUMP.jsonl [-- DUMPER_ARGS...]
    logits.py compare --candidate DUMP --reference DUMP --bounds BOUNDS.json
                      [--report OUT.json] [--json] [--score-from N]
    logits.py ppl DUMP...

A *prompts file* is ``{"format": "llmp-logit-prompts/1", "source": ...,
"documents": [{"id": NAME, "ids": [...]}]}``: the token IDs every engine
scores (tokenized once, by the reference's tokenizer, so a tokenizer
difference cannot hide in the comparison).

A *dump* (``llmp-logits/1``) is JSON lines: a header
``{"format": "llmp-logits/1", "engine", "engine_pin", "checkpoint", "image",
"top_k", "prompts_sha256", "settings"}``, then one row per scored position
``{"document": D, "position": P, "target": ID, "nll": X, "argmax": ID,
"top": [[ID, LOGPROB], ...]}``: position P >= 1 scores ids[P] given
ids[:P]; ``top`` is the K most likely tokens, most likely first. Its rows
are also ``quality_pair.py`` loss rows (document, position, target, nll).

The engines' drivers: ``openai`` for any server with vLLM-style
``prompt_logprobs`` on ``/v1/completions`` (vLLM; llmp-runtime emits the
same rows, src/runtime/api_output.cc);
``llamacpp`` runs ``llamacpp_logits`` (built into ``llmp-llamacpp-reference``);
``logits_hf.py`` (``llmp-hf-reference``) and ``logits_exl3.py``
(``llmp-exl3-reference``) run inside their images. TensorFold scores
teacher-forced histories only through each family's in-process engine
(docs/experiments/qwen-device-masks/tensorfold_reference.py is one); such a
family driver writes this format with ``DumpWriter``, imported from here.

Bounds (``llmp-logit-bounds/1``), every key optional but at least one:
``expected_targets``, ``near_tie`` (a greedy mismatch is a near tie when each
engine's log-probability of the other's argmax is within this of its own
top 1), ``max_hard_mismatches``, ``min_top1_agreement``,
``max_ppl_increase_pct``, ``max_abs_ppl_delta_pct``, ``max_mean_abs_nll_diff``,
``max_abs_nll_diff``, ``min_topk_overlap``; ``near_tie`` needs
``max_hard_mismatches`` and never stands alone. A dump compared with itself,
or a reference dump whose engine is llmpalooza's own, is refused. Exit status: 0 every bound
holds, 1 a bound fails, 2 the inputs are refused.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import urllib.parse

sys.dont_write_bytecode = True

PROMPTS_FORMAT = "llmp-logit-prompts/1"
DUMP_FORMAT = "llmp-logits/1"
BOUNDS_FORMAT = "llmp-logit-bounds/1"
REPORT_FORMAT = "llmp-logit-compare/1"
CAP = 4 << 30  # an 8K-token dump with top 20 is tens of MiB; refuse an absurd file
BOUNDS = ("expected_targets", "near_tie", "max_hard_mismatches", "min_top1_agreement",
          "max_ppl_increase_pct", "max_abs_ppl_delta_pct", "max_mean_abs_nll_diff",
          "max_abs_nll_diff", "min_topk_overlap", "max_mean_kld_nats", "max_domain_kld_nats",
          "max_domain_abs_ppl_delta_pct", "min_domain_top1_agreement")
DOMAIN_BOUNDS = ("max_domain_kld_nats", "max_domain_abs_ppl_delta_pct",
                 "min_domain_top1_agreement")


class Refused(Exception):
    """The inputs cannot be compared (exit 2)."""


# ------------------------------------------------------------------ prompts


def load_prompts(path: str | pathlib.Path) -> tuple[dict, str]:
    raw = pathlib.Path(path).read_bytes()
    prompts = json.loads(raw)
    if not isinstance(prompts, dict) or prompts.get("format") != PROMPTS_FORMAT:
        raise Refused(f"{path}: not {PROMPTS_FORMAT}")
    docs = prompts.get("documents")
    if not isinstance(docs, list) or not docs:
        raise Refused(f"{path}: no documents")
    for doc in docs:
        if not isinstance(doc, dict):
            raise Refused(f"{path}: document entry must be an object")
        ids = doc.get("ids")
        if (not isinstance(ids, list) or len(ids) < 2
                or not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in ids)):
            raise Refused(f"{path}: document {doc.get('id')!r} needs two or more token IDs")
        if "domain" in doc and doc["domain"] is not None:
            if not isinstance(doc["domain"], str) or not doc["domain"].strip():
                raise Refused(f"{path}: document {doc.get('id')!r} has invalid domain")
    return prompts, hashlib.sha256(raw).hexdigest()


def prompt_domains(prompts: dict) -> dict[int, str]:
    """Map document index -> domain name for prompts that carry domain labels."""
    out: dict[int, str] = {}
    for idx, doc in enumerate(prompts.get("documents", [])):
        domain = doc.get("domain")
        if isinstance(domain, str) and domain.strip():
            out[idx] = domain.strip()
    return out


def write_prompts(out: str | pathlib.Path,
                  documents: list[tuple[str, list[int]] | tuple[str, list[int], str]],
                  source: str) -> None:
    docs = []
    for item in documents:
        if len(item) == 3:
            name, ids, domain = item
            docs.append({"id": name, "ids": ids, "domain": domain})
        else:
            name, ids = item
            docs.append({"id": name, "ids": ids})
    body = {"format": PROMPTS_FORMAT, "source": source, "documents": docs}
    pathlib.Path(out).write_text(json.dumps(body) + "\n")


# ------------------------------------------------------------------ dumps


def log_softmax_rows(logits_row: list[float]) -> list[float]:
    """Exact (float64) log-softmax of one row, for drivers without numpy."""
    top = max(logits_row)
    total = math.fsum(math.exp(x - top) for x in logits_row)
    shift = top + math.log(total)
    return [x - shift for x in logits_row]


def driver_hashes(*extra) -> dict[str, str]:
    """SHA-256 of the driver code that produced a dump: this file and each of ``extra``."""
    out = {}
    for path in (pathlib.Path(__file__), *map(pathlib.Path, extra)):
        out[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


class DumpWriter:
    """Writes a dump: the header first, then rows in (document, position) order."""

    def __init__(self, path: str | pathlib.Path, *, engine: str, engine_pin: str, checkpoint: str,
                 image: str | None, top_k: int, prompts_sha256: str, settings: dict | None = None,
                 drivers=()):
        if top_k < 1:
            raise Refused("top_k must be at least 1")
        self.top_k = top_k
        self.file = open(path, "w")
        header = {"format": DUMP_FORMAT, "engine": engine, "engine_pin": engine_pin,
                  "checkpoint": checkpoint, "image": image, "top_k": top_k,
                  "prompts_sha256": prompts_sha256, "settings": settings or {},
                  "driver_sha256": driver_hashes(*drivers)}
        self.file.write(json.dumps(header, sort_keys=True) + "\n")

    def row(self, document: int, position: int, target: int, target_logprob: float,
            top: list[tuple[int, float]]) -> None:
        if not math.isfinite(target_logprob) or target_logprob > 1e-6:
            raise Refused(f"document {document} position {position}: target log-probability "
                          f"{target_logprob} is not finite and nonpositive")
        top = sorted(top, key=lambda t: (-t[1], t[0]))[:self.top_k]
        if len(top) < min(self.top_k, 1):
            raise Refused("an empty top list")
        self.file.write(json.dumps({"document": document, "position": position, "target": target,
                                    "nll": -float(target_logprob), "argmax": top[0][0],
                                    "top": [[int(i), float(v)] for i, v in top]}) + "\n")

    def close(self) -> None:
        self.file.close()


class Dump:
    def __init__(self, path: str):
        self.path = path
        raw = pathlib.Path(path).read_bytes()
        if len(raw) > CAP:
            raise Refused(f"{path}: over {CAP} bytes")
        self.sha256 = hashlib.sha256(raw).hexdigest()
        lines = raw.decode().splitlines()
        if not lines:
            raise Refused(f"{path}: empty")
        self.header = json.loads(lines[0])
        if self.header.get("format") != DUMP_FORMAT:
            raise Refused(f"{path}: not {DUMP_FORMAT}")
        drivers = self.header.get("driver_sha256")
        if not isinstance(drivers, dict) or not drivers or not all(
                isinstance(v, str) and len(v) == 64 for v in drivers.values()):
            raise Refused(f"{path}: no driver_sha256 of the code that wrote it")
        self.rows: dict[tuple[int, int], dict] = {}
        for number, line in enumerate(lines[1:], start=2):
            row = json.loads(line)
            key = (row["document"], row["position"])
            if key in self.rows:
                raise Refused(f"{path}:{number}: a second row for {key}")
            nll = row["nll"]
            if not isinstance(nll, (int, float)) or not math.isfinite(nll) or nll < -1e-6:
                raise Refused(f"{path}:{number}: NLL {nll!r} is not finite and nonnegative")
            if not row.get("top") or row["top"][0][0] != row["argmax"]:
                raise Refused(f"{path}:{number}: argmax is not the top list's first")
            seen_tids: set[int] = set()
            for entry in row["top"]:
                if (not isinstance(entry, list) or len(entry) != 2
                        or isinstance(entry[0], bool) or not isinstance(entry[0], int)
                        or entry[0] < 0 or isinstance(entry[1], bool)
                        or not isinstance(entry[1], (int, float))
                        or not math.isfinite(entry[1]) or entry[1] > 1e-6):
                    raise Refused(f"{path}:{number}: invalid top-k entry {entry!r}")
                if entry[0] in seen_tids:
                    raise Refused(f"{path}:{number}: duplicate token ID {entry[0]} in top-k")
                seen_tids.add(entry[0])
            self.rows[key] = row


# ------------------------------------------------------------------ compare


def aggregate(nlls: list[float]) -> tuple[float, float]:
    mean = math.fsum(nlls) / len(nlls)
    return mean, math.exp(mean)


def position_kld(ref_top: list[list[float | int]],
                 cand_top: list[list[float | int]]) -> tuple[float, float]:
    """Truncated forward KL divergence D_KL(P_ref || P_cand) in nats over ref's top-K support.

    Returns (kld_nats, ref_covered_mass). Probabilities exceeding 1.0 due to
    low-precision log-softmax rounding are renormalized. Residual candidate tail
    mass is shared conservatively across missing ref top-K tokens and the
    residual ref tail bucket so the tail bucket never collapses artificially.
    """
    eps = 1e-12
    ref_probs = [(int(tid), math.exp(min(0.0, float(lp)))) for tid, lp in ref_top]
    ref_raw_mass = math.fsum(p for _, p in ref_probs)
    if ref_raw_mass > 1.0:
        ref_probs = [(tid, p / ref_raw_mass) for tid, p in ref_probs]
        ref_mass = 1.0
    else:
        ref_mass = ref_raw_mass

    cand_probs = {int(tid): math.exp(min(0.0, float(lp))) for tid, lp in cand_top}
    cand_raw_mass = math.fsum(cand_probs.values())
    if cand_raw_mass > 1.0:
        cand_probs = {tid: q / cand_raw_mass for tid, q in cand_probs.items()}
        cand_mass = 1.0
    else:
        cand_mass = cand_raw_mass

    ref_tail = max(0.0, 1.0 - ref_mass)
    cand_min_p = min(cand_probs.values()) if cand_probs else eps
    cand_tail = max(eps, 1.0 - cand_mass)

    missing = [tid for tid, _ in ref_probs if tid not in cand_probs]
    # Reserve at least one share of cand_tail for the residual ref_tail bucket
    # whenever ref_tail is non-trivial so cand_tail_rem cannot collapse to eps.
    shares = len(missing) + (1 if ref_tail > eps else 0)
    missing_q = max(eps, min(cand_min_p, cand_tail / max(1, shares))) if missing else eps

    kld = 0.0
    matched_q_sum = 0.0
    for tid, p in ref_probs:
        q = max(eps, cand_probs.get(tid, missing_q))
        matched_q_sum += q
        if p > eps:
            kld += p * math.log(p / q)

    if ref_tail > eps:
        cand_tail_rem = max(eps, 1.0 - min(1.0 - eps, matched_q_sum))
        kld += ref_tail * math.log(ref_tail / cand_tail_rem)
    return max(0.0, kld), ref_mass


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct / 100.0 * len(ordered)) - 1))
    return ordered[idx]


def compare(candidate: Dump, reference: Dump, near_tie: float | None, score_from: int = 0,
            domains: dict[int, str] | None = None) -> dict:
    if candidate.sha256 == reference.sha256:
        raise Refused("the candidate and the reference are the same dump")
    if str(reference.header.get("engine", "")).lower().startswith("llmp"):
        raise Refused(f"the reference engine {reference.header.get('engine')!r} is llmpalooza "
                      "itself: a reference is an independent engine")
    if candidate.header.get("prompts_sha256") != reference.header.get("prompts_sha256"):
        raise Refused("the dumps scored different prompts files")
    if set(candidate.rows) != set(reference.rows):
        only_c = sorted(set(candidate.rows) - set(reference.rows))[:5]
        only_r = sorted(set(reference.rows) - set(candidate.rows))[:5]
        raise Refused(f"different positions: candidate only {only_c}, reference only {only_r}")
    # score_from: only positions at or after it count (a chat-turn prefix is fed, not scored).
    keys = sorted(k for k in candidate.rows if k[1] >= score_from)
    if not keys:
        raise Refused(f"no scored position at or after {score_from}")
    c_nll, r_nll, diffs, klds, ref_masses = [], [], [], [], []
    agree = near = hard = 0
    overlap_sum = 0.0
    worst = None
    worst_kld = None
    hard_examples = []
    by_domain: dict[str, dict[str, list]] = {}
    for key in keys:
        c, r = candidate.rows[key], reference.rows[key]
        if c["target"] != r["target"]:
            raise Refused(f"{key}: target {c['target']} against {r['target']}")
        c_nll.append(c["nll"])
        r_nll.append(r["nll"])
        d = c["nll"] - r["nll"]
        abs_d = abs(d)
        diffs.append(abs_d)
        if worst is None or abs_d > worst[0]:
            worst = (abs_d, key)
        k = min(len(c["top"]), len(r["top"]))
        ov = len({i for i, _ in c["top"][:k]} & {i for i, _ in r["top"][:k]}) / k
        overlap_sum += ov
        kld_val, mass_val = position_kld(r["top"], c["top"])
        klds.append(kld_val)
        ref_masses.append(mass_val)
        if worst_kld is None or kld_val > worst_kld[0]:
            worst_kld = (kld_val, key)
        is_agree = c["argmax"] == r["argmax"]
        is_hard = False
        if is_agree:
            agree += 1
        else:
            # A near tie both ways: each engine ranks the other's argmax within
            # near_tie of its own top 1 (one engine confidently ahead is hard).
            ref_lp = dict((i, v) for i, v in r["top"])
            cand_lp = dict((i, v) for i, v in c["top"])
            gap = r["top"][0][1] - ref_lp[c["argmax"]] if c["argmax"] in ref_lp else math.inf
            cand_gap = (c["top"][0][1] - cand_lp[r["argmax"]] if r["argmax"] in cand_lp
                        else math.inf)
            if near_tie is not None and max(gap, cand_gap) <= near_tie:
                near += 1
            else:
                hard += 1
                is_hard = True
                if len(hard_examples) < 10:
                    hard_examples.append({"document": key[0], "position": key[1],
                                          "candidate_argmax": c["argmax"],
                                          "reference_argmax": r["argmax"],
                                          "reference_gap": None if math.isinf(gap) else gap,
                                          "candidate_gap": None if math.isinf(cand_gap) else cand_gap})
        if domains and key[0] in domains:
            dom = domains[key[0]]
            bucket = by_domain.setdefault(
                dom, {"c_nll": [], "r_nll": [], "diffs": [], "klds": [], "masses": [],
                      "overlaps": [], "agree": [], "hard": []})
            bucket["c_nll"].append(c["nll"])
            bucket["r_nll"].append(r["nll"])
            bucket["diffs"].append(abs_d)
            bucket["klds"].append(kld_val)
            bucket["masses"].append(mass_val)
            bucket["overlaps"].append(ov)
            bucket["agree"].append(1 if is_agree else 0)
            bucket["hard"].append(1 if is_hard else 0)
    n = len(keys)
    c_mean, c_ppl = aggregate(c_nll)
    r_mean, r_ppl = aggregate(r_nll)
    out = {
        "targets": n,
        "candidate": {"nll": c_mean, "ppl": c_ppl},
        "reference": {"nll": r_mean, "ppl": r_ppl},
        "ppl_delta_pct": (c_ppl / r_ppl - 1.0) * 100.0,
        "mean_abs_nll_diff": math.fsum(diffs) / n,
        "max_abs_nll_diff": worst[0],
        "max_abs_nll_diff_at": list(worst[1]),
        "top1_agreement": agree / n,
        "greedy_mismatches": n - agree,
        "near_tie_mismatches": near,
        "hard_mismatches": hard,
        "hard_mismatch_examples": hard_examples,
        "topk_overlap": overlap_sum / n,
        "mean_kld_nats": math.fsum(klds) / n,
        "p99_kld_nats": percentile(klds, 99.0),
        "max_kld_nats": worst_kld[0],
        "max_kld_at": list(worst_kld[1]),
        "mean_kld_ref_mass": math.fsum(ref_masses) / n,
    }
    if by_domain:
        domain_summary = {}
        for dom in sorted(by_domain):
            b = by_domain[dom]
            dn = len(b["c_nll"])
            _, dc_ppl = aggregate(b["c_nll"])
            _, dr_ppl = aggregate(b["r_nll"])
            domain_summary[dom] = {
                "targets": dn,
                "candidate_ppl": dc_ppl,
                "reference_ppl": dr_ppl,
                "ppl_delta_pct": (dc_ppl / dr_ppl - 1.0) * 100.0,
                "mean_abs_nll_diff": math.fsum(b["diffs"]) / dn,
                "top1_agreement": sum(b["agree"]) / dn,
                "hard_mismatches": sum(b["hard"]),
                "topk_overlap": math.fsum(b["overlaps"]) / dn,
                "mean_kld_nats": math.fsum(b["klds"]) / dn,
                "p99_kld_nats": percentile(b["klds"], 99.0),
                "mean_kld_ref_mass": math.fsum(b["masses"]) / dn,
            }
        out["domains"] = domain_summary
        out["untagged_documents"] = sorted({k[0] for k in keys if k[0] not in domains})
        out["missing_domains"] = sorted(set(domains.values()) - set(domain_summary))
    return out


def load_bounds(path: str) -> tuple[dict, str]:
    raw = pathlib.Path(path).read_bytes()
    body = json.loads(raw)
    if not isinstance(body, dict) or body.get("format") != BOUNDS_FORMAT:
        raise Refused(f"{path}: not {BOUNDS_FORMAT}")
    bounds = body.get("bounds")
    if not isinstance(bounds, dict) or not bounds:
        raise Refused(f"{path}: no bounds")
    unknown = set(bounds) - set(BOUNDS)
    if unknown:
        raise Refused(f"{path}: unknown bounds {sorted(unknown)}")
    for key, value in bounds.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise Refused(f"{path}: bound {key} is not a finite number")
        if key in ("max_mean_kld_nats", "max_domain_kld_nats", "max_domain_abs_ppl_delta_pct",
                   "max_abs_ppl_delta_pct", "max_mean_abs_nll_diff", "max_abs_nll_diff",
                   "max_hard_mismatches", "expected_targets") and value < 0:
            raise Refused(f"{path}: bound {key} must be nonnegative")
        if key in ("min_top1_agreement", "min_domain_top1_agreement", "min_topk_overlap") and not (
                0.0 <= value <= 1.0):
            raise Refused(f"{path}: bound {key} must be in [0, 1]")
    if not set(bounds) - {"near_tie"}:
        raise Refused(f"{path}: near_tie alone checks nothing")
    if "near_tie" in bounds and (bounds["near_tie"] < 0 or "max_hard_mismatches" not in bounds):
        raise Refused(f"{path}: near_tie needs to be nonnegative and to come with "
                      "max_hard_mismatches, the bound it separates")
    return bounds, hashlib.sha256(raw).hexdigest()


def check_bounds(result: dict, bounds: dict) -> list[dict]:
    checks = []

    def add(name, value, limit, ok):
        checks.append({"bound": name, "value": value, "limit": limit, "pass": bool(ok)})

    for name, value in bounds.items():
        if name == "near_tie":
            continue
        if name == "expected_targets":
            add(name, result["targets"], value, result["targets"] == value)
        elif name == "max_hard_mismatches":
            add(name, result["hard_mismatches"], value, result["hard_mismatches"] <= value)
        elif name == "min_top1_agreement":
            add(name, result["top1_agreement"], value, result["top1_agreement"] >= value)
        elif name == "max_ppl_increase_pct":
            add(name, result["ppl_delta_pct"], value, result["ppl_delta_pct"] <= value)
        elif name == "max_abs_ppl_delta_pct":
            add(name, abs(result["ppl_delta_pct"]), value, abs(result["ppl_delta_pct"]) <= value)
        elif name == "max_mean_abs_nll_diff":
            add(name, result["mean_abs_nll_diff"], value, result["mean_abs_nll_diff"] <= value)
        elif name == "max_abs_nll_diff":
            add(name, result["max_abs_nll_diff"], value, result["max_abs_nll_diff"] <= value)
        elif name == "min_topk_overlap":
            add(name, result["topk_overlap"], value, result["topk_overlap"] >= value)
        elif name == "max_mean_kld_nats":
            add(name, result["mean_kld_nats"], value, result["mean_kld_nats"] <= value)
        elif name in DOMAIN_BOUNDS:
            domains = result.get("domains")
            if not domains:
                raise Refused(f"bound {name} requires domain labels (--prompts with domain tags)")
            if result.get("untagged_documents"):
                raise Refused(f"bound {name}: untagged documents {result['untagged_documents']} "
                              "would be omitted from domain checks")
            if result.get("missing_domains"):
                raise Refused(f"bound {name}: prompt domains {result['missing_domains']} have "
                              "no scored positions (check --score-from)")
            if name == "max_domain_kld_nats":
                worst_val = max(d["mean_kld_nats"] for d in domains.values())
                add(name, worst_val, value, worst_val <= value)
            elif name == "max_domain_abs_ppl_delta_pct":
                worst_val = max(abs(d["ppl_delta_pct"]) for d in domains.values())
                add(name, worst_val, value, worst_val <= value)
            elif name == "min_domain_top1_agreement":
                worst_val = min(d["top1_agreement"] for d in domains.values())
                add(name, worst_val, value, worst_val >= value)
    return checks


def cmd_compare(args: argparse.Namespace) -> int:
    try:
        bounds, bounds_sha = load_bounds(args.bounds)
        candidate, reference = Dump(args.candidate), Dump(args.reference)
        domains = None
        prompts_info = None
        if getattr(args, "prompts", None):
            prompts, prompts_sha = load_prompts(args.prompts)
            if prompts_sha != candidate.header.get("prompts_sha256"):
                raise Refused("--prompts SHA-256 does not match the dumps' prompts_sha256")
            domains = prompt_domains(prompts)
            prompts_info = {"path": args.prompts, "sha256": prompts_sha}
        result = compare(candidate, reference, bounds.get("near_tie"), args.score_from,
                         domains=domains)
        checks = check_bounds(result, bounds)
    except (Refused, OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    report = {"format": REPORT_FORMAT, "bounds": bounds, "bounds_sha256": bounds_sha,
              "driver_sha256": driver_hashes(),
              "candidate": {"path": args.candidate, "sha256": candidate.sha256,
                            "header": candidate.header},
              "reference": {"path": args.reference, "sha256": reference.sha256,
                            "header": reference.header},
              "result": result, "checks": checks, "pass": all(c["pass"] for c in checks)}
    if prompts_info is not None:
        report["prompts"] = prompts_info
    if args.report:
        pathlib.Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    if args.json:
        print(json.dumps(report, indent=1))
    else:
        r = result
        print(f"{r['targets']} targets; PPL {r['candidate']['ppl']:.6g} vs {r['reference']['ppl']:.6g} "
              f"({r['ppl_delta_pct']:+.4f}%); mean |dNLL| {r['mean_abs_nll_diff']:.4g}, "
              f"max {r['max_abs_nll_diff']:.4g} at {r['max_abs_nll_diff_at']}")
        print(f"top-1 agreement {r['top1_agreement']:.6f}: {r['greedy_mismatches']} mismatches, "
              f"{r['near_tie_mismatches']} near ties, {r['hard_mismatches']} hard; "
              f"top-k overlap {r['topk_overlap']:.4f}; "
              f"KLD {r['mean_kld_nats']:.5f} nats (p99 {r['p99_kld_nats']:.5f}, "
              f"ref mass {r['mean_kld_ref_mass']:.4f})")
        if r.get("domains"):
            for dom, ds in r["domains"].items():
                print(f"  domain[{dom}]: {ds['targets']} targets, PPL {ds['ppl_delta_pct']:+.4f}%, "
                      f"top-1 {ds['top1_agreement']:.4f}, KLD {ds['mean_kld_nats']:.5f} nats")
        for c in checks:
            print(f"  {'PASS' if c['pass'] else 'FAIL'} {c['bound']}: {c['value']} (limit {c['limit']})")
    return 0 if report["pass"] else 1


def cmd_ppl(args: argparse.Namespace) -> int:
    try:
        for path in args.dumps:
            dump = Dump(path)
            by_doc: dict[int, list[float]] = {}
            for (doc, _), row in sorted(dump.rows.items()):
                by_doc.setdefault(doc, []).append(row["nll"])
            nll, ppl = aggregate([n for rows in by_doc.values() for n in rows])
            docs = {d: aggregate(v)[1] for d, v in by_doc.items()}
            print(json.dumps({"dump": path, "engine": dump.header.get("engine"),
                              "targets": len(dump.rows), "nll": nll, "ppl": ppl,
                              "document_ppl": docs}))
    except (Refused, OSError, ValueError, KeyError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    return 0


# ------------------------------------------------------------------ drivers


def openai_prompt_rows(base: str, model: str, ids: list[int], top_k: int, timeout: float,
                       max_tokens: int = 1) -> list:
    """The prompt_logprobs rows of one teacher-forced request (vLLM-style API)."""
    url = urllib.parse.urlsplit(base)
    conn = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=timeout)
    body = {"model": model, "prompt": ids, "max_tokens": max_tokens, "temperature": 0,
            "prompt_logprobs": top_k}
    conn.request("POST", url.path.rstrip("/") + "/v1/completions", json.dumps(body),
                 {"Content-Type": "application/json"})
    try:
        response = conn.getresponse()
        raw = response.read()
    finally:
        conn.close()
    if response.status != 200:
        raise Refused(f"HTTP {response.status}: {raw[:400]!r}")
    rows = json.loads(raw)["choices"][0]["prompt_logprobs"]
    if not isinstance(rows, list) or len(rows) != len(ids):
        raise Refused(f"{len(rows) if isinstance(rows, list) else rows!r} prompt rows for "
                      f"{len(ids)} IDs")
    return rows


def cmd_openai(args: argparse.Namespace) -> int:
    prompts, prompts_sha = load_prompts(args.prompts)
    writer = DumpWriter(args.out, engine=args.engine, engine_pin=args.engine_pin,
                        checkpoint=args.checkpoint, image=args.image, top_k=args.top_k,
                        prompts_sha256=prompts_sha,
                        settings={"base": args.base, "model": args.model, "route": "/v1/completions",
                                  "prompt_logprobs": args.top_k, "server": args.server_args})
    try:
        for d, doc in enumerate(prompts["documents"]):
            ids = doc["ids"]
            rows = openai_prompt_rows(args.base, args.model, ids, args.top_k, args.timeout,
                                          args.max_tokens)
            for p in range(1, len(ids)):
                entries = rows[p]
                if not isinstance(entries, dict) or str(ids[p]) not in entries:
                    raise Refused(f"document {d} position {p}: no score for the target")
                scored = [(int(k), float(v["logprob"]), int(v.get("rank", 0)))
                          for k, v in entries.items()]
                top = [(i, lp) for i, lp, rank in scored if 1 <= rank <= args.top_k]
                if len(top) < min(args.top_k, 1) or not any(rank == 1 for _, _, rank in scored):
                    raise Refused(f"document {d} position {p}: no rank-1 entry")
                writer.row(d, p, ids[p], float(entries[str(ids[p])]["logprob"]), top)
    finally:
        writer.close()
    return 0


def cmd_llamacpp(args: argparse.Namespace) -> int:
    prompts, prompts_sha = load_prompts(args.prompts)
    # The dumper's source sits beside its binary (images/llamacpp/Dockerfile).
    source = pathlib.Path(args.binary).with_suffix(".cc")
    if not source.is_file():
        raise Refused(f"the dumper's source {source} is not beside {args.binary}")
    with tempfile.TemporaryDirectory() as scratch:
        files = []
        for d, doc in enumerate(prompts["documents"]):
            path = pathlib.Path(scratch) / f"doc{d}.i32"
            path.write_bytes(b"".join(int(i).to_bytes(4, "little", signed=True) for i in doc["ids"]))
            files.append(str(path))
        rows_path = pathlib.Path(scratch) / "rows.jsonl"
        command = [args.binary, "--model", args.model, "--top-k", str(args.top_k),
                   "--out", str(rows_path), *args.dumper_args, "--", *files]
        # llama.cpp's log can hold bytes of vocabulary pieces that are not UTF-8.
        run = subprocess.run(command, capture_output=True, text=True, errors="replace")
        sys.stderr.write(run.stderr[-20000:])
        if run.returncode:
            print(f"llamacpp_logits failed with {run.returncode}", file=sys.stderr)
            return 1
        settings = json.loads(run.stdout.strip().splitlines()[-1])
        writer = DumpWriter(args.out, engine="llama.cpp", engine_pin=args.engine_pin,
                            checkpoint=args.checkpoint, image=args.image, top_k=args.top_k,
                            prompts_sha256=prompts_sha, settings=settings,
                            drivers=[source])
        try:
            with open(rows_path) as f:
                for line in f:
                    row = json.loads(line)
                    d, p = row["document"], row["position"]
                    ids = prompts["documents"][d]["ids"]
                    if row["target"] != ids[p]:
                        raise Refused(f"document {d} position {p}: the dumper scored another token")
                    writer.row(d, p, row["target"], row["target_logprob"],
                               [(i, v) for i, v in row["top"]])
        finally:
            writer.close()
    return 0


def cmd_prompts(args: argparse.Namespace) -> int:
    body = json.loads(pathlib.Path(args.ids_json).read_text())
    if isinstance(body, list):
        documents = [
            (d["id"], d["ids"], d["domain"]) if d.get("domain") is not None else (d["id"], d["ids"])
            for d in body
        ]
    else:
        documents = [(k, v) for k, v in body.items()]
    write_prompts(args.out, documents, args.source)
    load_prompts(args.out)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--ids-json", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--source", required=True)
    p = sub.add_parser("openai")
    p.add_argument("--base", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--engine", required=True)
    p.add_argument("--engine-pin", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image")
    p.add_argument("--timeout", type=float, default=3600)
    p.add_argument("--max-tokens", type=int, default=1,
                   help="completion tokens a request asks for (0: score the prompt only, so a "
                   "prompt as long as the context fits)")
    p.add_argument("--server-args", help="the server's command line, recorded in the header")
    p.add_argument("--out", required=True)
    p = sub.add_parser("llamacpp")
    p.add_argument("--binary", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--engine-pin", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("dumper_args", nargs="*")
    p = sub.add_parser("compare")
    p.add_argument("--candidate", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--bounds", required=True)
    p.add_argument("--prompts",
                   help="optional llmp-logit-prompts/1 file for per-domain (code/prose/tool_json) slices")
    p.add_argument("--report")
    p.add_argument("--json", action="store_true")
    p.add_argument("--score-from", type=int, default=0,
                   help="count only positions >= N (a fed, unscored prefix such as a chat turn)")
    p = sub.add_parser("ppl")
    p.add_argument("dumps", nargs="+")
    args = parser.parse_args(argv)
    try:
        return {"prompts": cmd_prompts, "openai": cmd_openai, "llamacpp": cmd_llamacpp,
                "compare": cmd_compare, "ppl": cmd_ppl}[args.cmd](args)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
