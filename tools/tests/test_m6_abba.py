# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the M6 acceptance harness: tools/m6_stats.py, m6_abba.py, m6_trace.py."""

import json
import pathlib
import sys
import tempfile
import types
import unittest
from fractions import Fraction

sys.dont_write_bytecode = True
TOOLS_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import m6_abba  # noqa: E402
import m6_reference  # noqa: E402
import m6_stats  # noqa: E402
import m6_trace  # noqa: E402

P95, MEDIAN = Fraction(95, 100), Fraction(1, 2)


def brute_upper(n, q, c):
    """Smallest k with P(Binomial(n, q) <= k - 1) >= c, by direct summation."""
    for k in range(1, n + 1):
        cdf = sum(m6_stats._binomial_pmf(n, j, q) for j in range(k))
        if cdf >= c:
            return k
    return None


class OrderStatisticTests(unittest.TestCase):
    def test_n72_p95_upper_is_the_maximum(self):
        # The policy's design point: 0.95^72 < 0.025, so the maximum bounds p95.
        self.assertLess(Fraction(95, 100) ** 72, Fraction(25, 1000))
        self.assertEqual(m6_stats.upper_rank(72, P95), 72)
        # At n = 71, 0.95^71 > 0.025: not even the maximum bounds p95.
        self.assertGreater(Fraction(95, 100) ** 71, Fraction(25, 1000))
        self.assertIsNone(m6_stats.upper_rank(71, P95))

    def test_ranks_match_brute_force(self):
        for n in (1, 5, 10, 20, 36, 72, 100):
            for q in (MEDIAN, P95):
                self.assertEqual(m6_stats.upper_rank(n, q), brute_upper(n, q, m6_stats.CONFIDENCE))

    def test_lower_rank_definition(self):
        for n in (10, 30, 72):
            for q in (MEDIAN, P95):
                k = m6_stats.lower_rank(n, q)
                if k is None:
                    continue
                tail = sum(m6_stats._binomial_pmf(n, j, q) for j in range(k, n + 1))
                self.assertGreaterEqual(tail, m6_stats.CONFIDENCE)
                if k < n:
                    tail1 = sum(m6_stats._binomial_pmf(n, j, q) for j in range(k + 1, n + 1))
                    self.assertLess(tail1, m6_stats.CONFIDENCE)

    def test_median_ranks_symmetric(self):
        for n in (10, 20, 72):
            self.assertEqual(m6_stats.lower_rank(n, MEDIAN) + m6_stats.upper_rank(n, MEDIAN), n + 1)

    def test_small_samples_have_no_bound(self):
        self.assertIsNone(m6_stats.upper_rank(5, MEDIAN))  # 0.5^5 > 0.025
        self.assertIsNone(m6_stats.lower_rank(5, MEDIAN))

    def test_bounds_order(self):
        values = [float(i) for i in range(72, 0, -1)]
        b = m6_stats.bounds(values, P95)
        self.assertEqual(b.upper, 72.0)
        self.assertLessEqual(b.lower, b.estimate)
        with self.assertRaises(ValueError):
            m6_stats.bounds([], P95)
        with self.assertRaises(ValueError):
            m6_stats.bounds([float("nan")], P95)


class PassRuleTests(unittest.TestCase):
    def test_pass_fail_inconclusive(self):
        fast = [1.0 + i * 0.001 for i in range(72)]
        slow = [2.0 + i * 0.001 for i in range(72)]
        key = ("o1", "return", "cold", "J-partial", "p95")
        self.assertEqual(m6_stats.compare(key, fast, {"r": slow}, "p95").verdict, "pass")
        self.assertEqual(m6_stats.compare(key, slow, {"r": fast}, "p95").verdict, "fail")
        self.assertEqual(m6_stats.compare(key, fast, {}, "p95").verdict, "inconclusive")
        self.assertEqual(m6_stats.compare(key, fast[:10], {"r": slow}, "p95").verdict, "inconclusive")

    def test_smallest_reference_lower_bound_sets_the_floor(self):
        mine = [1.5] * 72
        refs = {"slow": [3.0] * 72, "fast": [1.4] * 72}
        c = m6_stats.compare(("k",), mine, refs, "median")
        self.assertEqual((c.verdict, c.floor_arm, c.reference_floor), ("fail", "fast", 1.4))

    def test_equality_passes(self):
        c = m6_stats.compare(("k",), [1.0] * 72, {"r": [1.0] * 72}, "median")
        self.assertEqual(c.verdict, "pass")

    def test_gate(self):
        mk = lambda v: m6_stats.Comparison(("k",), v, None, None, None, "")  # noqa: E731
        self.assertEqual(m6_stats.gate([mk("pass"), mk("pass")]), "pass")
        self.assertEqual(m6_stats.gate([mk("pass"), mk("inconclusive")]), "inconclusive")
        self.assertEqual(m6_stats.gate([mk("inconclusive"), mk("fail")]), "fail")
        self.assertEqual(m6_stats.gate([]), "inconclusive")


class ScheduleTests(unittest.TestCase):
    def test_every_cell_once_per_repetition_and_reproducible(self):
        s = m6_abba.schedule(7, 5)
        cells = sorted(map(tuple, m6_abba.cells()))
        for r, order in enumerate(s["order"]):
            self.assertEqual(sorted(map(tuple, order)), cells)
            self.assertEqual([list(c) for c in m6_abba.repetition_order(7, r)], order)
        self.assertEqual(s, m6_abba.schedule(7, 5))
        self.assertNotEqual(s["order"][0], m6_abba.schedule(8, 1)["order"][0])
        self.assertNotEqual(s["order"][0], s["order"][1])

    def test_rejects_unknown_arm_and_empty(self):
        with self.assertRaises(ValueError):
            m6_abba.schedule(1, 1, ["J-nope"])
        with self.assertRaises(ValueError):
            m6_abba.schedule(1, 0)

    def test_pending_arms_are_declared_not_runnable(self):
        for name in ("J-all", "J-partial", "J-spill", "J-whole", "J-whole-spill"):
            self.assertTrue(m6_abba.arm(name).runnable, name)
            self.assertEqual(m6_abba.arm(name).pending, "", name)
        self.assertFalse(m6_abba.arm("J-recompute").runnable)
        self.assertTrue(m6_abba.arm("J-recompute").pending)
        self.assertTrue(m6_abba.arm("ref-restore-matched").runnable)

    def test_schedule_orientation_and_cache_filters(self):
        s = m6_abba.schedule(7, 4, arms=("J-partial", "J-spill"), orientations=("o2",), caches=("cold",))
        self.assertEqual(s["orientations"], ["o2"])
        self.assertEqual(s["caches"], ["cold"])
        self.assertEqual(len(s["order"]), 4)
        for rep in s["order"]:
            self.assertEqual(sorted(map(tuple, rep)), [("o2", "cold", "J-partial"), ("o2", "cold", "J-spill")])
        with self.assertRaises(ValueError):
            m6_abba.schedule(1, 1, orientations=("o9",))
        with self.assertRaises(ValueError):
            m6_abba.schedule(1, 1, caches=("hot",))


def trial(rep, slot, cell, out, ret, status="accepted", valid=True, attempt=0):
    o, c, arm = cell
    return {"repetition": rep, "attempt": attempt, "slot": slot, "orientation": o, "cache": c,
            "arm": arm, "status": status, "valid": valid,
            "outward": {"first_token_s": out}, "return": {"first_token_s": ret}}


class AnalyzeTests(unittest.TestCase):
    SCHEDULE = m6_abba.schedule(3, 72)

    def synthetic(self, floor=1.0, ref=2.0, reps=None, attempt=0):
        trials = []
        for r in range(72) if reps is None else reps:
            for slot, cell in enumerate(self.SCHEDULE["order"][r]):
                v = floor if m6_abba.arm(cell[2]).engine == "llmp" else ref
                trials.append(trial(r, slot, cell, v + r * 1e-4, v + r * 1e-4, attempt=attempt))
        return trials

    def analyze(self, trials):
        return m6_abba.analyze(trials, self.SCHEDULE)

    def test_pass(self):
        self.assertEqual(self.analyze(self.synthetic())["verdict"], "pass")

    def test_fail(self):
        self.assertEqual(self.analyze(self.synthetic(floor=3.0))["verdict"], "fail")

    def test_rejected_attempt_is_replaced_by_its_rerun(self):
        trials = self.synthetic()
        first = [t for t in trials if t["repetition"] == 0]
        rejected = [dict(first[0]), dict(first[1], status="rejected")]
        rerun = [dict(t, attempt=1) for t in first]
        trials = [t for t in trials if t["repetition"] != 0] + rejected + rerun
        report = self.analyze(trials)
        self.assertEqual(report["verdict"], "pass")
        self.assertEqual(report["rejected_attempts"], [(0, 0)])
        self.assertEqual(report["rejections_by_arm"], {first[1]["arm"]: 1})

    def test_incomplete_or_duplicate_datasets_are_refused(self):
        trials = self.synthetic()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.analyze(trials[1:])  # a missing cell
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.analyze(trials + trials[:1])  # a cell twice
        with self.assertRaisesRegex(ValueError, "no successful attempt"):
            # a rejected attempt with no rerun
            self.analyze([dict(t, status="rejected") if t["repetition"] == 5 and t["slot"] == 0
                          else t for t in trials if not (t["repetition"] == 5 and t["slot"] > 0)])
        with self.assertRaisesRegex(ValueError, "successful attempts"):
            # two successful attempts of one repetition
            self.analyze(trials + self.synthetic(reps=[4], attempt=1))
        with self.assertRaisesRegex(ValueError, "schedule"):
            moved = dict(trials[0], arm="J-all" if trials[0]["arm"] != "J-all" else "J-spill")
            self.analyze([moved] + trials[1:])  # not the scheduled cell
        with self.assertRaisesRegex(ValueError, "schedule"):
            self.analyze(trials + [dict(trials[0], repetition=72)])  # outside the schedule

    def test_correctness_failure_in_a_rejected_attempt_still_fails(self):
        trials = self.synthetic()
        first = [t for t in trials if t["repetition"] == 0]
        attempt0 = [dict(first[0], status="correctness_failure"), dict(first[1], status="rejected")]
        rerun = [dict(t, attempt=1) for t in first]
        trials = [t for t in trials if t["repetition"] != 0] + attempt0 + rerun
        report = self.analyze(trials)
        self.assertEqual(report["correctness_failures"], 1)
        self.assertEqual(report["verdict"], "fail")

    def test_correctness_failure_fails(self):
        trials = self.synthetic()
        trials[0]["status"] = "correctness_failure"
        self.assertEqual(self.analyze(trials)["verdict"], "fail")

    def test_invalid_reference_arm_cannot_set_the_floor(self):
        trials = self.synthetic(floor=1.5, ref=2.0)
        for t in trials:
            if t["arm"] == "ref-recompute-normal":
                t["outward"]["first_token_s"] = t["return"]["first_token_s"] = 1.0
                t["valid"] = False
        self.assertEqual(self.analyze(trials)["verdict"], "pass")
        for t in trials:
            if t["arm"] == "ref-recompute-normal":
                t["valid"] = True
        self.assertEqual(self.analyze(trials)["verdict"], "fail")

    def test_invalid_llmp_trial_fails_analysis(self):
        trials = self.synthetic(floor=1.0, ref=2.0)
        for t in trials:
            if t["arm"] == "J-partial":
                t["valid"] = False
                break
        report = self.analyze(trials)
        self.assertEqual(report["correctness_failures"], 1)
        self.assertEqual(report["verdict"], "fail")


class TraceTests(unittest.TestCase):
    @staticmethod
    def counter(sizes):
        # A deterministic stand-in for a tokenizer: about four bytes a token.
        return {name: sum(len(m["content"]) for m in msgs) // 4 + 5 * len(msgs)
                for name, msgs in m6_trace.messages(sizes).items()}

    def test_fit_meets_targets(self):
        sizes = m6_trace.fit(self.counter)
        got = m6_trace.lengths(self.counter(sizes))
        for k, frac in m6_trace.TARGETS.items():
            self.assertLessEqual(abs(got[k] - frac * m6_trace.CONTEXT),
                                 m6_trace.TOLERANCE * m6_trace.CONTEXT, k)

    def test_requests_share_history_and_system_prefix(self):
        msgs = m6_trace.messages(m6_trace.Sizes(4, 2, 2, 1, 1, 3))
        self.assertEqual(msgs["A2"][:2], msgs["A1"])
        self.assertEqual(msgs["R"][:6], msgs["A3"])
        self.assertEqual([m["role"] for m in msgs["R"]],
                         ["system", "user", "assistant", "user", "assistant", "user", "assistant", "user"])
        self.assertEqual(msgs["S"], msgs["A1"][:1])
        self.assertNotEqual(msgs["B"][0], msgs["A1"][0])

    def test_record_round_trip_and_tamper(self):
        sizes = m6_trace.Sizes(4, 2, 2, 1, 1, 3)
        system = list(range(m6_trace.SHARED_PREFIX_MIN))
        renders = {"S": system, "A1": system + [3], "A2": system + [3, 4], "A3": system + [3, 4, 5],
                   "B": [9], "R": system + [3, 4, 5, 6]}
        model = m6_trace.record_model("fp16", renders)
        self.assertEqual(model["shared_prefix_tokens"], len(system))
        self.assertEqual(model["history_prefix_tokens"], len(system) + 3)
        self.assertEqual(model["requests"]["A1"]["ids_sha256"], m6_trace.ids_sha256(system + [3]))
        record = m6_trace.build_record(sizes, {"fp16": model}, {"fp16": "test"})
        self.assertEqual(m6_trace.check_record(record), sizes)
        import copy
        for path, value in ((("messages_sha256",), "0" * 64), (("decoding", "mode"), "sampled"),
                            (("decoding", "seed"), 7), (("caps", "A"), 64),
                            (("models", "fp16", "shared_prefix_tokens"), 255)):
            tampered = copy.deepcopy(record)
            target = tampered
            for k in path[:-1]:
                target = target[k]
            target[path[-1]] = value
            with self.assertRaises(ValueError, msg=path):
                m6_trace.check_record(tampered)
        with self.assertRaises(ValueError):
            m6_trace.record_model("x", {"S": [1]})

    def test_ids_hash_is_compact_json(self):
        import hashlib
        self.assertEqual(m6_trace.ids_sha256([1, 22, 333]),
                         hashlib.sha256(b"[1,22,333]").hexdigest())


def fake_renders():
    system = list(range(m6_trace.SHARED_PREFIX_MIN))
    return {"S": system, "A1": system + [3], "A2": system + [3, 4], "A3": system + [3, 4, 5],
            "B": [9], "R": system + [3, 4, 5, 6]}


def good_controls():
    c = {"live": {"ids": [1, 2]}, "restore": {"ids": [1, 2], "reused": 7}, "fresh": {"ids": [3]},
         "B": {"ids": [4]}}
    return {m: {v: json.loads(json.dumps(c)) for v in views} for m, views in m6_reference.VIEWS.items()}


class ReferenceHarnessTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self._dir.name)

    def tearDown(self):
        self._dir.cleanup()

    def test_empty_files_meet_either_cache_condition(self):
        empty = self.dir / "empty"
        empty.touch()
        for kind in m6_abba.CACHES:
            self.assertEqual(m6_reference.condition([empty], kind), {str(empty): None})

    def test_short_response_stops_instead_of_rejecting(self):
        stream = types.SimpleNamespace(ids=[1, 2], stop="eos")
        self.assertIs(m6_reference.capped(stream, 2, "x"), stream)
        with self.assertRaises(m6_reference.EarlyStop):
            m6_reference.capped(stream, 3, "x")
        self.assertFalse(issubclass(m6_reference.EarlyStop, m6_reference.Failure))

    def test_control_problems(self):
        self.assertEqual(m6_reference.control_problems(good_controls()), [])
        bad = good_controls()
        bad["exl3"]["matched"]["restore"]["reused"] = 0
        self.assertEqual(len(m6_reference.control_problems(bad)), 1)
        bad = good_controls()
        bad["fp16"]["normal"]["restore"]["ids"] = [9, 9]
        self.assertEqual(len(m6_reference.control_problems(bad)), 1)
        bad = good_controls()
        del bad["fp16"]["normal"]
        self.assertEqual(len(m6_reference.control_problems(bad)), 1)

    def run_args(self, smoke, out_text):
        sizes = m6_trace.Sizes(4, 2, 2, 1, 1, 3)
        renders = fake_renders()
        trace = m6_trace.build_record(sizes, {m: m6_trace.record_model(m, renders) for m in ("fp16", "exl3")},
                                      {"fp16": "test", "exl3": "test"})
        (self.dir / "trace.json").write_text(json.dumps(trace))
        (self.dir / "token-arrays.json").write_text(json.dumps({"fp16": renders, "exl3": renders}))
        refs = [a.name for a in m6_abba.ARMS if a.engine == "reference"]
        (self.dir / "schedule.json").write_text(json.dumps(m6_abba.schedule(1, 1, refs)))
        (self.dir / "smoke.json").write_text(json.dumps(smoke(trace)))
        (self.dir / "out.jsonl").write_text(out_text)
        return types.SimpleNamespace(trace=self.dir / "trace.json", trace_dir=self.dir,
                                     schedule=self.dir / "schedule.json", controls=self.dir / "smoke.json",
                                     out=self.dir / "out.jsonl", work=self.dir / "work", max_reruns=0)

    def test_run_refuses_foreign_or_invalid_controls_and_existing_results(self):
        good = lambda t: {"trace_identity": m6_reference.trace_identity(t),  # noqa: E731
                          "controls": good_controls()}
        cases = {
            "another trace": lambda t: dict(good(t), trace_identity="0" * 64),
            "do not admit": lambda t: dict(good(t), controls={}),
        }
        for message, smoke in cases.items():
            with self.assertRaisesRegex(m6_reference.Failure, message):
                m6_reference.command_run(self.run_args(smoke, ""))
        with self.assertRaisesRegex(m6_reference.Failure, "already holds results"):
            m6_reference.command_run(self.run_args(good, "{}\n"))
        self.assertFalse((self.dir / "work").exists())

    def test_verified_ids_requires_every_traced_model(self):
        args = self.run_args(lambda t: {}, "")
        (self.dir / "token-arrays.json").write_text(json.dumps({"fp16": fake_renders()}))
        with self.assertRaisesRegex(m6_reference.Failure, "exl3"):
            m6_reference.verified_ids(args)

    def test_llmp_arm_params_and_budgets(self):
        bfile = self.dir / "budgets.json"
        bfile.write_text(json.dumps({"B_all": 4000, "B_half": 2000}))
        loaded = m6_reference.load_budgets(types.SimpleNamespace(budgets=bfile, b_all=None, b_half=None))
        self.assertEqual(loaded, {"B_all": 4000, "B_half": 2000})
        overridden = m6_reference.load_budgets(types.SimpleNamespace(budgets=bfile, b_all=5000, b_half=None))
        self.assertEqual(overridden, {"B_all": 5000, "B_half": 2000})
        self.assertEqual(m6_reference._llmp_arm_params("J-all", loaded),
                         {"budget_bytes": 4000, "retained_state_gib": 16,
                          "spill_budget_gib": 128, "whole_model_control": False})
        self.assertEqual(m6_reference._llmp_arm_params("J-partial", loaded),
                         {"budget_bytes": 2000, "retained_state_gib": 16,
                          "spill_budget_gib": 128, "whole_model_control": False})
        self.assertEqual(m6_reference._llmp_arm_params("J-spill", loaded),
                         {"budget_bytes": 2000, "retained_state_gib": 0,
                          "spill_budget_gib": 128, "whole_model_control": False})
        self.assertEqual(m6_reference._llmp_arm_params("J-whole", loaded),
                         {"budget_bytes": 2000, "retained_state_gib": 16,
                          "spill_budget_gib": 128, "whole_model_control": True})
        self.assertEqual(m6_reference._llmp_arm_params("J-whole-spill", loaded),
                         {"budget_bytes": 2000, "retained_state_gib": 0,
                          "spill_budget_gib": 128, "whole_model_control": True})
        with self.assertRaisesRegex(m6_reference.Failure, "pending"):
            m6_reference._llmp_arm_params("J-recompute", loaded)
        with self.assertRaisesRegex(m6_reference.Failure, "missing budget"):
            m6_reference._llmp_arm_params("J-partial", {"B_all": 4000})

    def test_schedule_filter_helper(self):
        sched = m6_abba.schedule(5, 4, arms=("J-partial", "J-spill", "J-all"))
        filtered = m6_reference._filter_schedule_order(
            sched, types.SimpleNamespace(repetitions=2, arms="J-partial,J-spill", orientations="o2"))
        self.assertEqual(len(filtered), 2)
        for rep in filtered:
            self.assertEqual(len(rep), 4)  # 1 ori * 2 caches * 2 arms
            self.assertTrue(all(c[0] == "o2" and c[2] in ("J-partial", "J-spill") for c in rep))
        with self.assertRaisesRegex(m6_reference.Failure, "exceeds schedule length"):
            m6_reference._filter_schedule_order(
                sched, types.SimpleNamespace(repetitions=5, arms=None, orientations=None))


if __name__ == "__main__":
    unittest.main()
