#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice S3g: the quality gate on drafterless history-copy speculation on the
Gemmas (prereg-gemma-quality.json; README.md section 10).

    history_quality.py render --model NAME --work WORK
        the model's prompts (the prereg's selection, rendered with its chat
        format): WORK/prompts/ID.txt and WORK/prompts.list, for
        tools/reference/history_quality_golden.sh tokenize
    history_quality.py analyze --model NAME --work WORK
        the quality criteria from WORK/score/*.jsonl and WORK/native/*/
    history_quality.py speed --model NAME --work WORK
        the speed rules from WORK/speed/{decode,prefill}-ARM-N/bench.json

Raw output stays in WORK, outside the repository.
"""
import argparse
import hashlib
import json
import math
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402  (the corpus renderers)

PREREG = HERE / "prereg-gemma-quality.json"
PREREG_V2 = HERE / "prereg-gemma4-quality-v2.json"
# prereg-gemma4-quality-v2.json's selections (corpus indices).
V2_SELECT = {"gemma26": lambda i: True, "gemma31": lambda i: i % 3 != 2}


def prereg():
    raw = PREREG.read_bytes()
    print(f"prereg {PREREG.name} sha256 {hashlib.sha256(raw).hexdigest()}")
    return json.loads(raw)


def render_gemma4(messages):
    """Gemma 4's turn format for the corpus: tool turns as text (run.flatten),
    the generation prompt with the empty thought channel the 31B template
    closes when thinking is off."""
    out = ["<bos>"]
    for m in run.flatten(messages):
        role = "model" if m["role"] == "assistant" else "user"
        out.append(f"<|turn>{role}\n{m['content']}<turn|>\n")
    out.append("<|turn>model\n<|channel>thought\n<channel|>")
    return "".join(out)


def cmd_render(a, p):
    m = p["models"][a.model]
    prompts = json.loads(run.CORPUS.read_text())["prompts"]
    sel = prompts[::m["every"]][:m["prompts"]]
    if a.v2:
        sel = [q for i, q in enumerate(prompts) if V2_SELECT[a.model](i)]
    work = pathlib.Path(a.work)
    (work / "prompts").mkdir(parents=True, exist_ok=True)
    lines = []
    for q in sel:
        text = run.render(q["messages"], "gemma") if m["template"] == "gemma3" \
            else render_gemma4(q["messages"])
        (work / "prompts" / f"{q['id']}.txt").write_text(text)
        lines.append(f"{q['id']} prompts/{q['id']}.txt")
    (work / "prompts.list").write_text("\n".join(lines) + "\n")
    print(f"{len(sel)} prompts, every {m['every']}, max_tokens {m['max_tokens']}")


def read_scores(work, arm):
    files = sorted((work / "score").glob(f"{arm}.jsonl")) + \
        sorted((work / "score").glob(f"{arm}.*.jsonl"))
    out = {}
    for f in files:
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out


def read_transcripts(path):
    out = {}
    for line in pathlib.Path(path).read_text().splitlines():
        f = line.split()
        if f:
            out[f[0]] = (int(f[1]), [int(t) for t in f[2:]])
    return out


def stats(scores, hard, chosen=None):
    """D (positions whose token is not the ub1 argmax), H (regret above the
    hard bound), R (mean regret) and NLL (mean -log p of the chosen token),
    all under the ub1 rows. `chosen` picks another token's ub1
    log-probability (a K-row argmax's) instead of the arm's own."""
    n = d = h = 0
    reg = nll = 0.0
    for r in scores.values():
        lps = r["lp"] if chosen is None else r["k"][chosen]["lp"]
        for lp, top in zip(lps, r["lp_top"]):
            g = max(0.0, top - lp)
            n += 1
            d += g > 0
            h += g > hard
            reg += g
            nll -= lp
    return {"rows": n, "D": d, "H": h, "Drate": d / max(1, n), "Hrate": h / max(1, n),
            "R": reg / max(1, n), "NLL": nll / max(1, n)}


def bootstrap_sigma(plain, hist, hard, key, draws=10000, seed=20261105):
    """prereg-gemma4-quality-v2.json: the standard deviation of
    rate(hist) - rate(plain) over paired bootstrap resamples of the prompts."""
    import random
    ids = sorted(set(plain) & set(hist))
    if len(ids) != len(plain) or len(ids) != len(hist):
        raise SystemExit("v2 needs the same prompts in both arms")

    def counts(r):
        n = len(r["lp"])
        hits = 0
        for lp, top in zip(r["lp"], r["lp_top"]):
            g = max(0.0, top - lp)
            hits += (g > 0) if key == "Drate" else (g > hard)
        return hits, n
    cp = {i: counts(plain[i]) for i in ids}
    ch = {i: counts(hist[i]) for i in ids}
    rng = random.Random(seed)
    deltas = []
    for _ in range(draws):
        pick = rng.choices(ids, k=len(ids))
        hp = sum(cp[i][0] for i in pick); npl = sum(cp[i][1] for i in pick)
        hh = sum(ch[i][0] for i in pick); nh = sum(ch[i][1] for i in pick)
        deltas.append(hh / nh - hp / npl)
    return statistics.pstdev(deltas)


def cmd_analyze(a, p):
    work = pathlib.Path(a.work)
    q = p["quality"]
    hard = q["hard_regret_nats"]
    arms = {}
    for arm in ("plain", "hist", "R1", "R2", "R3"):
        s = read_scores(work, arm)
        if s:
            arms[arm] = s
    res = {"model": a.model}
    for arm, s in arms.items():
        res[arm] = stats(s, hard)
        print(f"{arm:6} rows {res[arm]['rows']:6}  D {res[arm]['D']:5}  H {res[arm]['H']:4}  "
              f"R {res[arm]['R']:.5f}  NLL {res[arm]['NLL']:.5f}")
    # Q1: the arm's choices against the reference's own K-row choices on the
    # arm's texts, both under the ub1 rows.
    env = {}
    if "hist" in arms:
        for k in q["ubatches"]:
            env[k] = stats(arms["hist"], hard, str(k))
            print(f"  ub{k} on hist texts: D {env[k]['D']} H {env[k]['H']} R {env[k]['R']:.5f}")
        if "plain" in arms:
            for k in q["ubatches"]:
                if all(str(k) in r["k"] for r in arms["plain"].values()):
                    e = stats(arms["plain"], hard, str(k))
                    print(f"  ub{k} on plain texts (information): D {e['D']} H {e['H']} R {e['R']:.5f}")
    if env and "plain" in arms:
        h, pl = res["hist"], res["plain"]
        q1 = {}
        for key in ("Drate", "Hrate", "R"):
            bound = pl[key] + max(e[key] for e in env.values())
            q1[key] = {"hist": h[key], "bound": bound, "pass": h[key] <= bound}
        res["Q1"] = q1
        res["Q1_pass"] = all(v["pass"] for v in q1.values())
        print("Q1 (v1)", json.dumps(q1), "PASS" if res["Q1_pass"] else "FAIL")
        if a.v2:
            q1v2 = {}
            for key in ("Drate", "Hrate"):
                sigma = bootstrap_sigma(arms["plain"], arms["hist"], hard, key)
                delta = h[key] - pl[key]
                env_max = max(e[key] for e in env.values())
                q1v2[key] = {"delta": delta, "envelope": env_max, "sigma": sigma,
                             "bound": env_max + 2 * sigma, "pass": delta <= env_max + 2 * sigma}
            q1v2["R"] = q1["R"]
            res["Q1_v2"] = q1v2
            res["Q1_v2_pass"] = all(v["pass"] for v in q1v2.values())
            print("Q1 (v2)", json.dumps(q1v2), "PASS" if res["Q1_v2_pass"] else "FAIL")
    if all(r in res for r in ("R1", "R2", "R3", "hist", "plain")):
        nl = [res[r]["NLL"] for r in ("R1", "R2", "R3")]
        spread = max(nl) - min(nl)
        diff = res["hist"]["NLL"] - res["plain"]["NLL"]
        res["Q2"] = {"hist_minus_plain": diff, "reference_spread": spread,
                     "pass": abs(diff) <= spread}
        print(f"Q2 NLL hist - plain {diff:+.5f}, reference spread {spread:.5f}:",
              "PASS" if res["Q2"]["pass"] else "FAIL")
    # E1: the history arm's repeat at C1.
    nat = work / "native"
    if (nat / "hist" / "transcripts.txt").exists() and (nat / "hist_b" / "transcripts.txt").exists():
        x = read_transcripts(nat / "hist" / "transcripts.txt")
        y = read_transcripts(nat / "hist_b" / "transcripts.txt")
        same = sum(x[k] == y.get(k) for k in x)
        res["E1"] = {"equal": same, "of": len(x), "pass": same == len(x) == len(y)}
        print(f"E1 hist_b equal to hist on {same} of {len(x)}:",
              "PASS" if res["E1"]["pass"] else "FAIL")
    if (nat / "plain" / "transcripts.txt").exists() and (nat / "hist" / "transcripts.txt").exists():
        x = read_transcripts(nat / "plain" / "transcripts.txt")
        y = read_transcripts(nat / "hist" / "transcripts.txt")
        print(f"(information) hist equal to plain on {sum(x[k] == y.get(k) for k in x)} of {len(x)}")
    for arm in ("plain", "hist"):
        f = nat / arm / "capture.json"
        if f.exists():
            st = json.loads(f.read_text()).get("final_stats") or {}
            keep = {k: v for k, v in st.items() if any(w in k for w in ("draft", "accept", "verify"))}
            print(f"(information) {arm} counters {json.dumps(keep)[:400]}")
    (work / "quality.json").write_text(json.dumps(res, indent=1))


def cmd_speed(a, p):
    work = pathlib.Path(a.work) / "speed"
    sp = p["speed"]
    out = {}
    for kind, widths in (("decode", sp["decode_widths"]), ("prefill", sp["prefill_widths"])):
        per = {}
        for arm in ("plain", "h7"):
            runs = sorted(work.glob(f"{kind}-{arm}-*"))
            vals = {w: [] for w in widths}
            for r in runs:
                b = json.loads((r / "bench.json").read_text())
                for c in b["cells"]:
                    w = c["width"]
                    if w not in vals:
                        continue
                    errs = [q.get("error") for q in c["requests"] if q.get("error")]
                    if errs:
                        raise SystemExit(f"{r}: errors {errs[:2]}")
                    if kind == "decode":
                        rates = c["per_request_decode_tps"]
                        vals[w].append(w * sum(rates) / len(rates))
                    else:
                        firsts = [q["first"] for q in c["requests"]]
                        vals[w].append(sum(firsts) / len(firsts))
            per[arm] = vals
            print(kind, arm, {w: [round(v, 4) for v in vs] for w, vs in vals.items()})
        ratios = {}
        for w in widths:
            if len(per["plain"][w]) != sp["runs"] or len(per["h7"][w]) != sp["runs"]:
                raise SystemExit(f"{kind} C{w}: not {sp['runs']} runs per arm")
            ratios[w] = statistics.median(per["h7"][w]) / statistics.median(per["plain"][w])
        out[kind] = {"medians": {arm: {w: statistics.median(per[arm][w]) for w in widths}
                                 for arm in per}, "ratios": ratios}
        print(kind, "median ratios h7/plain", {w: round(r, 4) for w, r in ratios.items()})
    dec = out["decode"]["ratios"]
    geo = math.exp(sum(math.log(r) for r in dec.values()) / len(dec))
    out["decode_pass"] = geo >= sp["geomean_min"] and min(dec.values()) >= sp["width_min"]
    out["geomean"] = geo
    out["prefill_pass"] = max(out["prefill"]["ratios"].values()) <= sp["prefill_max"]
    print(f"decode geomean {geo:.4f}, min {min(dec.values()):.4f}:",
          "PASS" if out["decode_pass"] else "FAIL")
    print(f"uncached prefill max ratio {max(out['prefill']['ratios'].values()):.4f}:",
          "PASS" if out["prefill_pass"] else "FAIL")
    (work.parent / "speed.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["render", "analyze", "speed"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--v2", action="store_true", help="prereg-gemma4-quality-v2.json's selection and Q1")
    a = ap.parse_args()
    p = prereg()
    if a.v2:
        print(f"prereg {PREREG_V2.name} sha256 {hashlib.sha256(PREREG_V2.read_bytes()).hexdigest()}")
    {"render": cmd_render, "analyze": cmd_analyze, "speed": cmd_speed}[a.cmd](a, p)


if __name__ == "__main__":
    main()
