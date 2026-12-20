#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The M6 D-055 acceptance harness (docs/retention-policy.md "M6 acceptance
workload"): arms, the seeded interleaved schedule, trial records and the
pass-rule analysis.

    m6_abba.py arms                        the arm table and what each still needs
    m6_abba.py schedule --seed N --repetitions R [--arms A,...] [--orientations O,...]
                                           [--caches C,...] [--out FILE]
                                           the interleaved order, recorded before a run
    m6_abba.py analyze RESULTS.jsonl --schedule FILE [--out FILE]
                                           the pass rule over accepted trials; refuses
                                           records that do not match the schedule

Every trial starts clean (fresh processes, no state from earlier trials) and
runs one orientation, cache condition and arm through the whole cycle: history
(untimed), the outward switch and the return (both timed). `tools/m6_reference.py
run` executes a schedule. Llmpalooza arms whose runtime features or budgets do
not exist yet are declared with what they wait for; `run` refuses them, never
fakes them.

A trial record (one JSON line):
  {"repetition": R, "attempt": K, "slot": I, "orientation": "o1"|"o2",
   "cache": "cold"|"warm", "arm": NAME,
   "status": "accepted"|"rejected"|"correctness_failure", "reason": str,
   "outward": {"first_token_s": X, ...}, "return": {...},
   "valid": bool}  # a reference arm that failed its own controls is not valid
A rejection rejects the whole repetition attempt, which is rerun in the same
recorded order as the next attempt; a correctness failure is never a rejection.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import random
import sys
from collections import defaultdict
from typing import Iterable, Sequence

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import m6_stats  # noqa: E402

ORIENTATIONS = {"o1": {"A": "fp16", "B": "exl3"}, "o2": {"A": "exl3", "B": "fp16"}}
CACHES = ("cold", "warm")
DIRECTIONS = ("outward", "return")
REPETITIONS = 72  # accepted repetitions per arm, orientation and cache condition
FLOOR_ARMS = ("J-partial", "J-spill")


@dataclasses.dataclass(frozen=True)
class Arm:
    name: str
    engine: str  # "llmp" or "reference"
    budget: str  # "B_all" | "B_half" | "one model" (reference)
    weights: str
    state: str
    role: str
    pending: str = ""  # what it waits for; empty when runnable

    @property
    def runnable(self) -> bool:
        return not self.pending


_BUDGETS = "budgets B_all/B_half from M0b"
ARMS: tuple[Arm, ...] = (
    Arm("J-all", "llmp", "B_all", "-", "resident", "provenance control; concurrent cohort"),
    Arm("J-partial", "llmp", "B_half", "extent-level (D-008)", "entries resident", "floor gate"),
    Arm("J-spill", "llmp", "B_half", "extent-level", "M_state = 0: spilled, restored on return",
        "floor gate"),
    Arm("J-whole", "llmp", "B_half", "whole-model control (D-036)", "as J-partial",
        "whole-model comparator"),
    Arm("J-whole-spill", "llmp", "B_half", "whole-model control", "as J-spill",
        "whole-model comparator for spill"),
    Arm("J-recompute", "llmp", "B_half", "extent-level", "no retention", "fallback control",
        pending="no-retention mode disabling live-history reuse"),
    # Reference arms (D-025, D-036): llama.cpp runs FP16 through its router (one
    # child per load, slot files for restore); ExLlamaV3 runs EXL3 in one
    # persistent process (its disk page cache for restore). One model loaded at a time.
    Arm("ref-restore-matched", "reference", "one model", "whole reload", "saved, restored",
        "reference floor"),
    Arm("ref-recompute-matched", "reference", "one model", "whole reload", "re-prefill",
        "reference floor"),
    Arm("ref-restore-normal", "reference", "one model", "whole reload", "saved, restored",
        "reference floor"),
    Arm("ref-recompute-normal", "reference", "one model", "whole reload", "re-prefill",
        "reference floor"),
)
ARM_NAMES = tuple(a.name for a in ARMS)


def arm(name: str) -> Arm:
    for a in ARMS:
        if a.name == name:
            return a
    raise KeyError(name)


def cells(arms: Iterable[str] = ARM_NAMES,
          orientations: Iterable[str] = ORIENTATIONS,
          caches: Iterable[str] = CACHES) -> list[tuple[str, str, str]]:
    """Every (orientation, cache, arm) a repetition runs once."""
    return [(o, c, a) for o in orientations for c in caches for a in arms]


def repetition_order(seed: int, repetition: int, arms: Iterable[str] = ARM_NAMES,
                     orientations: Iterable[str] = ORIENTATIONS,
                     caches: Iterable[str] = CACHES) -> list[tuple[str, str, str]]:
    """One repetition's interleaved order: a seeded shuffle of every cell.

    Seeded by the string "m6:<seed>:<repetition>" (Python's string seeding is
    SHA-512 based and stable across versions), so a rerun of a rejected
    repetition replays the order that was recorded before the run."""
    order = cells(arms, orientations, caches)
    random.Random(f"m6:{seed}:{repetition}").shuffle(order)
    return order


def schedule(seed: int, repetitions: int, arms: Iterable[str] = ARM_NAMES,
             orientations: Iterable[str] = ORIENTATIONS,
             caches: Iterable[str] = CACHES) -> dict:
    arms = tuple(arms)
    orientations = tuple(orientations)
    caches = tuple(caches)
    unknown = sorted(set(arms) - set(ARM_NAMES))
    if unknown:
        raise ValueError(f"unknown arms {unknown}")
    unknown_o = sorted(set(orientations) - set(ORIENTATIONS))
    if unknown_o:
        raise ValueError(f"unknown orientations {unknown_o}")
    unknown_c = sorted(set(caches) - set(CACHES))
    if unknown_c:
        raise ValueError(f"unknown caches {unknown_c}")
    if not arms or not orientations or not caches:
        raise ValueError("arms, orientations, and caches must be non-empty")
    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    return {
        "format": "llmp-m6-schedule/1",
        "seed": seed,
        "repetitions": repetitions,
        "arms": list(arms),
        "orientations": list(orientations),
        "caches": list(caches),
        "order": [[list(c) for c in repetition_order(seed, r, arms, orientations, caches)]
                  for r in range(repetitions)],
    }


# ------------------------------------------------------------------ analysis


def attempt(t: dict) -> tuple[int, int]:
    return (t["repetition"], t["attempt"])


def accepted(trials: Sequence[dict], schedule: dict) -> list[dict]:
    """The successful attempt of every scheduled repetition, after checking the
    records against the schedule recorded before the run: each record is its
    scheduled cell, no cell twice; every repetition has exactly one attempt with no
    rejection and it covers every cell; a rejected attempt counts nowhere (its
    rerun, the next attempt in the same order, replaces it). Raises ValueError
    on a duplicate, incomplete or unscheduled dataset."""
    if schedule.get("format") != "llmp-m6-schedule/1":
        raise ValueError("not an llmp-m6-schedule/1 schedule")
    order = schedule["order"]
    by_attempt: dict[tuple[int, int], dict[int, dict]] = defaultdict(dict)
    for t in trials:
        rep, slot = t["repetition"], t["slot"]
        if not (0 <= rep < len(order) and 0 <= slot < len(order[rep])) or \
                [t["orientation"], t["cache"], t["arm"]] != list(order[rep][slot]):
            raise ValueError(f"record {attempt(t)} slot {slot} is not the schedule's cell")
        if slot in by_attempt[attempt(t)]:
            raise ValueError(f"duplicate record for {attempt(t)} slot {slot}")
        by_attempt[attempt(t)][slot] = t
    kept = []
    for rep, cells_ in enumerate(order):
        good = [k for (r, k), recs in by_attempt.items()
                if r == rep and all(x["status"] != "rejected" for x in recs.values())]
        if not good:
            raise ValueError(f"repetition {rep}: no successful attempt (incomplete dataset)")
        if len(good) > 1:
            raise ValueError(f"repetition {rep}: {len(good)} successful attempts {sorted(good)}")
        recs = by_attempt[(rep, good[0])]
        if len(recs) != len(cells_):
            raise ValueError(f"repetition {rep} attempt {good[0]}: {len(recs)} of "
                             f"{len(cells_)} cells (incomplete dataset)")
        kept.extend(recs[slot] for slot in range(len(cells_)))
    return kept


def analyze(trials: Iterable[dict], schedule: dict) -> dict:
    """The pass rule over accepted trials: each orientation, direction, cache
    condition and floor arm, at the median and at p95, against every valid
    reference arm. A correctness failure in any trial, a rejected attempt's
    included, fails the gate (a correctness failure is never a rejection)."""
    trials = list(trials)
    kept = accepted(trials, schedule)
    failures = [t for t in trials if t["status"] == "correctness_failure"]
    samples: dict[tuple, list[float]] = defaultdict(list)
    invalid: set[tuple] = set()
    for t in kept:
        if t["status"] != "accepted":
            continue
        engine = arm(t["arm"]).engine
        if engine == "llmp" and not t.get("valid", True):
            failures.append(t)
            continue
        for d in DIRECTIONS:
            key = (t["orientation"], d, t["cache"], t["arm"])
            if engine == "reference" and not t.get("valid", False):
                invalid.add(key)
                continue
            samples[key].append(float(t[d]["first_token_s"]))
    scheduled_arms = set(schedule.get("arms", ARM_NAMES))
    scheduled_orientations = tuple(schedule.get("orientations", ORIENTATIONS))
    scheduled_caches = tuple(schedule.get("caches", CACHES))
    floor_arms = tuple(a for a in FLOOR_ARMS if a in scheduled_arms) or FLOOR_ARMS
    comparisons = []
    for o in scheduled_orientations:
        for d in DIRECTIONS:
            for c in scheduled_caches:
                refs = {a.name: samples[(o, d, c, a.name)] for a in ARMS
                        if a.engine == "reference" and (o, d, c, a.name) not in invalid
                        and samples.get((o, d, c, a.name))}
                for floor in floor_arms:
                    mine = samples.get((o, d, c, floor))
                    for stat in m6_stats.STATISTICS:
                        key = (o, d, c, floor, stat)
                        if not mine:
                            comparisons.append(m6_stats.Comparison(
                                key, "inconclusive", None, None, None, "no accepted floor-arm trials"))
                            continue
                        comparisons.append(m6_stats.compare(key, mine, refs, stat))
    verdict = "fail" if failures else m6_stats.gate(comparisons)
    report = {
        "verdict": verdict,
        "correctness_failures": len(failures),
        "rejected_attempts": sorted({attempt(t) for t in trials if t["status"] == "rejected"}),
        "rejections_by_arm": {a: n for a in ARM_NAMES
                              if (n := sum(t["arm"] == a and t["status"] == "rejected" for t in trials))},
        "comparisons": [{"key": list(x.key), "verdict": x.verdict, "reason": x.reason,
                         "llmp": None if x.llmp is None else dataclasses.asdict(x.llmp),
                         "reference_floor": x.reference_floor, "floor_arm": x.floor_arm}
                        for x in comparisons],
        "arms": _arm_summary(samples),
    }
    return report


def _arm_summary(samples: dict[tuple, list[float]]) -> dict:
    out = {}
    for key, values in sorted(samples.items()):
        if values:
            out["/".join(key)] = {s: dataclasses.asdict(m6_stats.bounds(values, q))
                                  for s, q in m6_stats.STATISTICS.items()}
    return out


def read_trials(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("arms", help="the arm table")
    s = sub.add_parser("schedule", help="the interleaved order, recorded before a run")
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--repetitions", type=int, default=REPETITIONS)
    s.add_argument("--arms", default=",".join(ARM_NAMES))
    s.add_argument("--orientations", default=",".join(ORIENTATIONS))
    s.add_argument("--caches", default=",".join(CACHES))
    s.add_argument("--out", type=pathlib.Path)
    a = sub.add_parser("analyze", help="the pass rule over a results file")
    a.add_argument("results", type=pathlib.Path)
    a.add_argument("--schedule", type=pathlib.Path, required=True, help="the run's recorded schedule")
    a.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args(argv)
    if args.command == "arms":
        for x in ARMS:
            print(f"{x.name:24} {x.engine:9} {x.budget:9} {x.role:40} "
                  f"{'runnable' if x.runnable else 'pending: ' + x.pending}")
        return 0
    if args.command == "schedule":
        out = schedule(args.seed, args.repetitions,
                       [n for n in args.arms.split(",") if n],
                       [o for o in args.orientations.split(",") if o],
                       [c for c in args.caches.split(",") if c])
    else:
        try:
            out = analyze(read_trials(args.results), json.loads(args.schedule.read_text()))
        except ValueError as e:
            print(f"m6_abba.py analyze: {e}", file=sys.stderr)
            return 1
    text = json.dumps(out, indent=1) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
