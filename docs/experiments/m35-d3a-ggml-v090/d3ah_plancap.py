#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""D3a-h plan capture (README.md, "D3a-h"): one short greedy chat turn per served family under --debug-plans.

    d3ah_plancap.py capture --tree TREE --runtime BIN --out DIR --families a,b,... [--env NAME=VALUE]
    d3ah_plancap.py compare BEFORE_DIR AFTER_DIR

Every plan record line (installed_plan headers without their serial and host bytes) is
compared as a multiset per family, since records of plans built on different threads may
interleave in the log; compare also reports each plan record's policy digests and whether
the (policy, graph, registry, missing-qualification) tuples are equal.
"""
import hashlib, json, os, pathlib, subprocess, sys, time, collections

PROMPT = ("Summarize in two sentences why a hash table needs a collision strategy, "
          "and name one common strategy.")


def capture(args):
    tree = pathlib.Path(args.tree).resolve()
    sys.path.insert(0, str(tree / "tools"))
    import speed_gate  # noqa
    out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)
    share = pathlib.Path("~/.local/share/llmp").expanduser()
    env = dict(os.environ)
    for pair in args.env or []:
        k, v = pair.split("=", 1); env[k] = v
    status = 0
    for name in args.families.split(","):
        fam = speed_gate.FAMILIES[name]
        work = out / f"work-{name}"; work.mkdir(exist_ok=True)
        fenv = dict(env, CUDA_DISABLE_PTX_JIT="1")
        if name == "gptoss":
            fenv["LLMP_TEST_V1_STORE"] = str(share / "m35-f4/store")
        old = os.environ.get("LLMP_TEST_V1_STORE")
        if "LLMP_TEST_V1_STORE" in fenv: os.environ["LLMP_TEST_V1_STORE"] = fenv["LLMP_TEST_V1_STORE"]
        cfg = work / "node.toml"
        cfg.write_text(speed_gate.config_text(fam, share, work / "data", 18999))
        if old is None: os.environ.pop("LLMP_TEST_V1_STORE", None)
        cmd = [args.runtime, "--config", str(cfg), "--anchor", str(work / "enrollment"), "--debug-plans", "chat", "--turn", fam.model,
               "A red apple and a green pear." if fam.kind == "image" else PROMPT]
        if fam.kind != "image": cmd += ["--max-tokens", "24"]
        t = time.monotonic()
        with open(out / f"{name}.log", "wb") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=fenv, timeout=1500).returncode
        print(json.dumps({"family": name, "rc": rc, "seconds": round(time.monotonic() - t, 1)}), flush=True)
        status |= rc != 0
    return status


def records(path):
    """Every plan record line, as a multiset (installed_plan serials dropped):
    records of plans built on different threads may interleave in the log."""
    tag = "llmp-runtime: debug plan model \""
    out = collections.Counter()
    for line in open(path, "rb"):
        line = line.decode("utf-8", "replace")
        if not line.startswith(tag):
            continue
        model, _, rec = line[len(tag):].partition("\": ")
        rec = rec.strip()
        if not rec.startswith("{"):
            continue
        if rec.startswith('{"kind":"installed_plan"'):
            obj = json.loads(rec); obj.pop("id", None); obj.pop("host_bytes", None)
            rec = json.dumps(obj, sort_keys=True)
        out[(model, rec)] += 1
    return out


def plan_lines(path):
    tag = "llmp-runtime: debug plan model \""
    out = collections.Counter()
    for line in open(path, "rb"):
        line = line.decode("utf-8", "replace")
        if line.startswith(tag) and '{"kind":"plan"' in line:
            rec = json.loads(line.split("\": ", 1)[1])
            out[(rec["policy"], rec["graph"], rec["registry"], rec["missing_numerical_qualifications"])] += 1
    return out


def compare(args):
    a, b = pathlib.Path(args.before), pathlib.Path(args.after)
    report = {}
    for log in sorted(a.glob("*.log")):
        other = b / log.name
        fam = log.stem
        if not other.exists():
            report[fam] = "missing after"; continue
        cx, cy = records(log), records(other)
        px, py = plan_lines(log), plan_lines(other)
        diff = [r for r in (cx - cy)] + [r for r in (cy - cx)]
        kinds = collections.Counter(json.loads(r[1]).get("kind") for r in diff)
        report[fam] = {"plans_before": sum(px.values()), "plans_after": sum(py.values()),
                       "records_before": sum(cx.values()), "records_after": sum(cy.values()),
                       "records_identical": sum((cx & cy).values()),
                       "only_before": sum((cx - cy).values()), "only_after": sum((cy - cx).values()),
                       "differing_kinds": dict(kinds),
                       "policies_before": sorted({p[0][:16] for p in px}),
                       "policies_after": sorted({p[0][:16] for p in py}),
                       "plan_digests_equal": px == py}
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture"); c.add_argument("--tree", required=True); c.add_argument("--runtime", required=True)
    c.add_argument("--out", required=True); c.add_argument("--families", required=True)
    c.add_argument("--env", action="append")
    d = sub.add_parser("compare"); d.add_argument("before"); d.add_argument("after")
    a = p.parse_args()
    sys.exit(capture(a) if a.cmd == "capture" else compare(a))
