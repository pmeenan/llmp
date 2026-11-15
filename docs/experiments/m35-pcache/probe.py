# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""M3.5 PCache probe (prereg.json): a dedicated-mode runtime started on a clean page cache,
the cache then filled from this process, and the first uses after it timed.

    python3 probe.py --runtime BUILD/src/runtime/llmp-runtime --out DIR [--order clean,filled,...]

Each run: POSIX_FADV_DONTNEED over the share directory and the source trees, a fresh runtime
(speed_gate's qwen38 configuration plus `[memory] mode = "dedicated"`), phase A (C1 twice), the
fill (filled runs) or the same idle time (clean runs), phase B (first-use C2 and C4, then C1
and C2 replays). Writes DIR/<n>-<arm>.json and DIR/summary.json; raw logs stay in DIR/work.
"""

import argparse
import json
import os
import pathlib
import re
import stat
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "tools"))
import speed_gate as sg  # noqa: E402

FILL_FREE_FLOOR = 3 << 30
FILL_MAX = 110 << 30
RECORDED = re.compile(r"graph recorded: (\d+) device bytes, instantiated in ([0-9.]+) s; "
                      r"before it MemFree ([0-9.]+) GiB, Cached ([0-9.]+) GiB"
                      r"(?:[^\n]*?host stalls across it: (\d+) reclaim, (\d+) compaction, "
                      r"(\d+) pages swapped in)?")


def meminfo() -> dict:
    out = {}
    for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
        k, _, v = line.partition(":")
        out[k] = int(v.split()[0]) * 1024
    return {k: out[k] for k in ("MemFree", "Cached", "MemAvailable", "SwapFree")}


def vmstat() -> dict:
    out = {}
    for line in pathlib.Path("/proc/vmstat").read_text().splitlines():
        k, v = line.split()
        if k in ("pswpin", "pswpout", "allocstall_normal", "allocstall_movable",
                 "compact_stall", "pgscan_direct", "pgsteal_direct"):
            out[k] = int(v)
    return out


def regular_files(roots):
    for top in roots:
        for dirpath, _, files in os.walk(top, followlinks=False):
            for name in sorted(files):
                path = os.path.join(dirpath, name)
                try:
                    if stat.S_ISREG(os.lstat(path).st_mode):
                        yield path
                except OSError:
                    pass


def drop(roots) -> int:
    n = 0
    for path in regular_files(roots):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        except OSError:
            continue
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            n += 1
        except OSError:
            pass
        finally:
            os.close(fd)
    return n


def fill(sources) -> dict:
    """Buffered sequential reads until MemFree < FILL_FREE_FLOOR or FILL_MAX read."""
    t0 = time.monotonic()
    read = 0
    buf = bytearray(16 << 20)
    for path in regular_files(sources):
        with open(path, "rb", buffering=0) as f:
            while (n := f.readinto(buf)) > 0:
                read += n
                if read % (1 << 30) < n and (meminfo()["MemFree"] < FILL_FREE_FLOOR
                                             or read >= FILL_MAX):
                    return {"read_bytes": read, "seconds": time.monotonic() - t0}
    return {"read_bytes": read, "seconds": time.monotonic() - t0, "exhausted": True}


def recordings(log: pathlib.Path, start: int, end: int) -> list[dict]:
    text = log.read_bytes()[start:end].decode(errors="replace")
    out = []
    for m in RECORDED.finditer(text):
        out.append({"bytes": int(m[1]), "instantiate_s": float(m[2]), "free_gib": float(m[3]),
                    "cached_gib": float(m[4]),
                    "stalls": [int(m[5] or 0), int(m[6] or 0), int(m[7] or 0)]})
    return out


def cell(port, family, corpus, index, width):
    c = sg.run_cell(port, family, corpus, index, width)
    return {"width": width, "metrics": c.get("metrics"), "problems": c["problems"]}


def one_run(n, arm, args, family, share, corpus, drop_roots, fill_sources, fill_seconds):
    run_dir = sg.fresh_run_dir(args.out, f"{n}-{arm}")
    rec = {"arm": arm, "dropped_files": drop(drop_roots)}
    rec["mem_before_start"] = meminfo()
    vs = vmstat()
    config = run_dir / "node.toml"
    text = sg.config_text(family, share, run_dir / "data", args.port)
    config.write_text(text.replace("[client]", '[memory]\nmode = "dedicated"\n[client]', 1))
    service = sg.Service(pathlib.Path(args.runtime), config, run_dir, args.port, {})
    log = run_dir / "runtime.log"
    try:
        rec["ready_s"] = service.wait_ready()
        rec["mem_ready"] = meminfo()
        vr = vmstat()
        rec["vmstat_start"] = {k: vr[k] - vs.get(k, 0) for k in vr}
        index = 0
        a0 = log.stat().st_size
        rec["A"] = [cell(args.port, family, corpus, index, 1)]
        index += 1
        rec["A"].append(cell(args.port, family, corpus, index, 1))
        index += 1
        a1 = log.stat().st_size
        rec["recordings_A"] = recordings(log, a0, a1)
        rec["mem_after_A"] = meminfo()
        v0 = vmstat()
        rec["vmstat_A"] = {k: v0[k] - vr.get(k, 0) for k in v0}
        if arm == "filled":
            rec["fill"] = fill(fill_sources)
        else:
            time.sleep(fill_seconds)
        rec["mem_before_B"] = meminfo()
        b0 = log.stat().st_size
        rec["B"] = {}
        for name, width in (("C2_first", 2), ("C4_first", 4), ("C1_replay", 1),
                            ("C2_replay", 2)):
            rec["B"][name] = cell(args.port, family, corpus, index, width)
            index += width
        rec["recordings_B"] = recordings(log, b0, log.stat().st_size)
        rec["mem_after_B"] = meminfo()
        v1 = vmstat()
        rec["vmstat_B"] = {k: v1[k] - v0.get(k, 0) for k in v1}
    finally:
        rec["stop"] = service.stop()
    rec["inst_B"] = sum(r["instantiate_s"] for r in rec.get("recordings_B", []))
    rec["warnings"] = [l for l in log.read_text(errors="replace").splitlines()
                       if "RE-057" in l][:20]
    rec["cache_dropped_after"] = drop(fill_sources)
    (args.out / f"{n}-{arm}.json").write_text(json.dumps(rec, indent=1))
    return rec


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--runtime", required=True)
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--order", default="clean,filled,filled,clean")
    p.add_argument("--port", type=int, default=18431)
    p.add_argument("--share", default="~/.local/share/llmp")
    p.add_argument("--fill-seconds-clean", type=float, default=25.0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    share = pathlib.Path(args.share).expanduser()
    corpus = sg.load_corpus(pathlib.Path(
        "~/.local/share/llmp/m36-baselines/inputs/corpus-1facc957.md").expanduser())
    family = sg.FAMILIES["qwen38"]
    store = pathlib.Path(sg.v1_store(share)).resolve()
    used = {sg.QWEN_V1, sg.QWEN_MTP_V1}
    fill_sources = [store / sg.DSV4_V1] + sorted(
        d for d in store.iterdir() if d.is_dir() and d.name not in used and d.name != sg.DSV4_V1)
    drop_roots = [store, share / "models", pathlib.Path("~/src").expanduser()]
    runs = []
    for n, arm in enumerate(args.order.split(",")):
        runs.append(one_run(n, arm, args, family, share, corpus, drop_roots, fill_sources,
                            args.fill_seconds_clean))
    summary = []
    for n, r in enumerate(runs):
        b = r.get("B", {})
        m = lambda k, f: (b.get(k, {}).get("metrics") or {}).get(f)  # noqa: E731
        summary.append({
            "run": n, "arm": r["arm"], "inst_A": sum(x["instantiate_s"] for x in r.get("recordings_A", [])),
            "inst_B": r["inst_B"], "recordings_B": len(r.get("recordings_B", [])),
            "min_free_B_gib": min((x["free_gib"] for x in r.get("recordings_B", [])), default=None),
            "prefill_C2_first": m("C2_first", "prefill_s"), "prefill_C4_first": m("C4_first", "prefill_s"),
            "decode_C1_replay": m("C1_replay", "decode_tok_s"), "decode_C2_replay": m("C2_replay", "decode_tok_s"),
            "decode_C2_first": m("C2_first", "decode_tok_s"), "decode_C4_first": m("C4_first", "decode_tok_s"),
            "mem_before_B": r.get("mem_before_B"), "vmstat_B": r.get("vmstat_B"),
            "fill": r.get("fill"), "warnings": len(r.get("warnings", [])),
            "problems": sorted({q for c in b.values() for q in c["problems"]})})
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
