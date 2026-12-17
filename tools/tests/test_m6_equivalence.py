# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests of tools/m6_equivalence.py: captures, the truth comparison, its bounds,
the repeat spread and the exact invariants."""

import contextlib
import io
import json
import math
import pathlib
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import m6_equivalence as eq  # noqa: E402

PROMPT = [11, 12, 13]
ARRAYS = {"fp16": {"R": PROMPT}, "exl3": {"B": [21, 22]}}
TRUTH_TOP = [[5, math.log(0.7)], [6, math.log(0.2)], [7, math.log(0.05)]]


def request(output=None, top=None, *, key="fp16", name="R", cached=0, prompt=None):
    output = [5] * 4 if output is None else output
    top = TRUTH_TOP if top is None else top
    scores = dict((i, lp) for i, lp in top)
    ids = ARRAYS[key][name] if prompt is None else prompt
    return {"key": key, "request": name, "prompt_tokens": len(ids),
            "prompt_sha256": eq.m6_trace.ids_sha256(ids), "output": output,
            "rows": [{"logprob": scores[t], "top": [list(e) for e in top]} for t in output],
            "finish": "length", "cached_tokens": cached}


def cap(*requests, label="resident"):
    return {"format": eq.CAPTURE_FORMAT, "label": label, "requests": list(requests)}


def bounds(**overrides):
    return {"engine": "llama.cpp", "checkpoint": "ck", "near_tie": 0.5,
            "repeat": {"max_position_kld_nats": 1e-3, "max_tie_nats": 0.05},
            "requests": {"R": {"max_mean_kld_nats": 0.01, "max_position_kld_nats": 0.05,
                               "max_mean_abs_nll_diff": 0.05, "max_hard_mismatches": 0,
                               **overrides}}}


class Judge(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = pathlib.Path(temp.name)

    def judge(self, captures, limits=None, truth_top=TRUTH_TOP, engine="llama.cpp",
              drop_last_row=False, prompts_from=None):
        prompts = self.dir / "prompts.json"
        eq.logits.write_prompts(prompts, eq.documents(prompts_from or captures, ARRAYS, "fp16"),
                                "test")
        loaded, sha = eq.logits.load_prompts(prompts)
        dump = self.dir / "truth.jsonl"
        writer = eq.logits.DumpWriter(dump, engine=engine, engine_pin="pin", checkpoint="ck",
                                      image=None, top_k=20, prompts_sha256=sha)
        scores = dict((i, lp) for i, lp in truth_top)
        for d, doc in enumerate(loaded["documents"]):
            last = len(doc["ids"]) - (1 if drop_last_row else 0)
            for p in range(1, last):
                target = doc["ids"][p]
                writer.row(d, p, target, scores.get(target, -9.0),
                           [(i, lp) for i, lp in truth_top])
        writer.close()
        return eq.judge(captures, ARRAYS, "fp16", str(prompts), str(dump), limits or bounds())

    def test_output_at_the_truth_is_equivalent(self):
        report = self.judge([cap(request())])
        self.assertTrue(report["equivalent"])
        out = report["outputs"][0]
        self.assertEqual(out["positions"], 4)
        self.assertEqual(out["top1_agreement"], 1.0)
        self.assertAlmostEqual(out["mean_abs_nll_diff"], 0.0)
        self.assertAlmostEqual(out["mean_kld_nats"], 0.0, places=6)

    def test_different_bits_within_the_bounds_are_equivalent(self):
        near = [[5, math.log(0.69)], [6, math.log(0.21)], [7, math.log(0.05)]]
        report = self.judge([cap(request()), cap(request(top=near), label="restored")])
        self.assertTrue(report["equivalent"])
        self.assertGreater(report["outputs"][1]["mean_abs_nll_diff"], 0)

    def test_a_far_distribution_fails_on_kld_and_nll(self):
        far = [[5, math.log(0.4)], [6, math.log(0.35)], [7, math.log(0.2)]]
        report = self.judge([cap(request(top=far))])
        self.assertFalse(report["equivalent"])
        self.assertEqual(report["outputs"][0]["exceeded"],
                         ["max_mean_abs_nll_diff", "max_mean_kld_nats", "max_position_kld_nats"])

    def test_one_bad_position_fails_even_when_the_mean_holds(self):
        req = request(output=[5] * 128)
        req["rows"][60]["top"] = [[5, math.log(0.45)], [6, math.log(0.45)], [7, math.log(0.05)]]
        report = self.judge([cap(req)], bounds(max_position_kld_nats=0.05))
        self.assertIn("max_position_kld_nats", report["outputs"][0]["exceeded"])
        self.assertNotIn("max_mean_kld_nats", report["outputs"][0]["exceeded"])

    def test_near_tie_is_not_a_hard_mismatch(self):
        tied = [[5, math.log(0.46)], [6, math.log(0.44)]]
        loose = bounds(max_mean_kld_nats=9, max_position_kld_nats=9, max_mean_abs_nll_diff=9)
        report = self.judge([cap(request(output=[6] * 4, top=tied))], loose, truth_top=tied)
        self.assertEqual(report["outputs"][0]["top1_agreement"], 0.0)
        self.assertEqual(report["outputs"][0]["hard_mismatches"], 0)
        self.assertTrue(report["equivalent"])

    def test_a_token_the_truth_clearly_rejects_is_a_hard_mismatch(self):
        loose = bounds(max_mean_kld_nats=9, max_position_kld_nats=9, max_mean_abs_nll_diff=9)
        report = self.judge([cap(request(output=[5, 5, 7, 5]))], loose)
        self.assertEqual(report["outputs"][0]["hard_mismatches"], 1)
        self.assertEqual(report["outputs"][0]["exceeded"], ["max_hard_mismatches"])

    def test_one_failing_schedule_fails_the_set(self):
        far = [[5, math.log(0.4)], [6, math.log(0.35)], [7, math.log(0.2)]]
        report = self.judge([cap(request()), cap(request(top=far), label="restored")])
        self.assertFalse(report["equivalent"])
        self.assertEqual([bool(o["exceeded"]) for o in report["outputs"]], [False, True])

    def test_a_leak_capture_with_b2_does_not_stop_prompts_or_judge(self):
        b2 = request(key="exl3", name="B", prompt=[31, 32]) | {"request": "B2"}
        own_b2 = request() | {"request": "B2", "prompt_sha256": "0" * 64}
        report = self.judge([cap(request()), cap(b2, own_b2, request(), label="canary")])
        self.assertEqual([(o["label"], o["request"]) for o in report["outputs"]],
                         [("resident", "R"), ("canary", "R")])

    def test_an_unjudged_request_of_other_token_arrays_does_not_stop_judge(self):
        other = request(prompt=[1, 2, 3]) | {"request": "A1"}
        report = self.judge([cap(other, request())], prompts_from=[cap(request())])
        self.assertEqual([o["request"] for o in report["outputs"]], ["R"])

    def test_nothing_to_judge_is_refused(self):
        only_b = bounds() | {"requests": {"B": bounds()["requests"]["R"]}}
        with self.assertRaisesRegex(eq.Refused, "no captured fp16 request has declared bounds"):
            self.judge([cap(request())], only_b)

    def test_truth_of_another_engine_is_refused(self):
        with self.assertRaisesRegex(eq.Refused, "declared against"):
            self.judge([cap(request())], engine="exllamav3")

    def test_truth_missing_a_position_is_refused(self):
        with self.assertRaisesRegex(eq.Refused, "no row"):
            self.judge([cap(request())], drop_last_row=True)

    def test_an_output_the_truth_never_scored_is_refused(self):
        with self.assertRaisesRegex(eq.Refused, "no document for output"):
            self.judge([cap(request(output=[6] * 4))], prompts_from=[cap(request())])

    def test_documents_hold_each_distinct_output_once(self):
        docs = eq.documents([cap(request()), cap(request(), label="b"),
                             cap(request(output=[6] * 4), label="c")], ARRAYS, "fp16")
        self.assertEqual(sorted(ids for _, ids in docs), [PROMPT + [5] * 4, PROMPT + [6] * 4])

    def test_a_capture_of_other_token_arrays_is_refused(self):
        with self.assertRaisesRegex(eq.Refused, "not sent these token arrays"):
            eq.documents([cap(request(prompt=[1, 2, 3]))], ARRAYS, "fp16")


class Bounds(unittest.TestCase):
    def load(self, model):
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "b.json"
            path.write_text(json.dumps({"format": eq.BOUNDS_FORMAT, "models": {"fp16": model}}))
            return eq.load_bounds(path, "fp16")

    def test_complete_bounds_load(self):
        self.assertEqual(self.load(bounds()), bounds())

    def test_a_missing_bound_is_refused(self):
        partial = bounds()
        del partial["requests"]["R"]["max_position_kld_nats"]
        with self.assertRaises(eq.Refused):
            self.load(partial)

    def test_an_unknown_or_non_finite_bound_is_refused(self):
        for bad in (bounds(extra=1), bounds(max_mean_kld_nats=math.inf),
                    bounds() | {"near_tie": -1}, bounds() | {"requests": {}}):
            with self.assertRaises(eq.Refused):
                self.load(bad)

    def test_the_declared_bounds_file_loads_for_both_models(self):
        declared = (pathlib.Path(__file__).resolve().parents[2]
                    / "docs/experiments/m6-acceptance/equivalence-bounds.json")
        for key in ("fp16", "exl3"):
            eq.load_bounds(declared, key)


class Capture(unittest.TestCase):
    TABLE = {b"a": 5, b"b": 6}
    MESSAGES = {"R": [{"role": "user", "content": "r"}], "B": [{"role": "user", "content": "b"}]}

    def body(self, n, prompt=3, cached=0):
        token = {"bytes": [97], "logprob": -0.1,
                 "top_logprobs": [{"bytes": [98], "logprob": -2.5},
                                  {"bytes": [97], "logprob": -0.1}]}
        return {"choices": [{"finish_reason": "length", "logprobs": {"content": [token] * n}}],
                "usage": {"prompt_tokens": prompt, "prompt_tokens_details": {"cached_tokens": cached}}}

    def test_requests_go_in_order_to_their_models_with_the_trace_caps(self):
        sent = []

        def post(body):
            sent.append((body["model"], body["messages"], body["max_tokens"]))
            return self.body(body["max_tokens"], prompt=2 if body["model"] == "e" else 3, cached=2)

        out = eq.capture(self.MESSAGES, ARRAYS, self.TABLE, eq.parse_send("exl3:B,fp16:R"),
                         {"fp16": "f", "exl3": "e"}, "l", post)
        self.assertEqual(sent, [("e", self.MESSAGES["B"], 64), ("f", self.MESSAGES["R"], 128)])
        first = out["requests"][0]
        self.assertEqual(first["rows"][0], {"logprob": -0.1, "top": [[5, -0.1], [6, -2.5]]})
        self.assertEqual(first["cached_tokens"], 2)
        self.assertEqual(out["requests"][1]["prompt_sha256"], eq.m6_trace.ids_sha256(PROMPT))

    def capture(self, body):
        return eq.capture(self.MESSAGES, ARRAYS, self.TABLE, [("fp16", "R")], {"fp16": "f"}, "l",
                          lambda _: body)

    def test_a_short_response_is_refused(self):
        with self.assertRaisesRegex(eq.Refused, "not its cap"):
            self.capture(self.body(3))

    def test_another_rendering_is_refused(self):
        with self.assertRaisesRegex(eq.Refused, "the trace pins 3"):
            self.capture(self.body(128, prompt=4))

    def test_unknown_token_bytes_are_refused(self):
        with self.assertRaisesRegex(eq.Refused, "no token has the bytes"):
            eq.parse_completion(self.body(1), {b"b": 6})

    def test_token_table_decodes_byte_level_keys(self):
        table = eq.token_table({"model": {"vocab": {"\u0120a": 1, "\u010a": 2}},
                                "added_tokens": [{"content": "<|im_end|>", "id": 3}]})
        self.assertEqual(table, {b" a": 1, b"\n": 2, b"<|im_end|>": 3})

    def test_token_table_refuses_two_ids_with_the_same_bytes(self):
        with self.assertRaisesRegex(eq.Refused, "IDs 1 and 3 have the same bytes"):
            eq.token_table({"model": {"vocab": {"a": 1, "b": 2}},
                            "added_tokens": [{"content": "a", "id": 3}]})

    def test_b2_holds_the_same_incidents_in_another_order(self):
        record = json.loads((pathlib.Path(__file__).resolve().parents[2]
                             / "docs/experiments/m6-acceptance/trace.json").read_text())
        messages = eq.trace_messages(record)
        b, b2 = (messages[k][1]["content"] for k in ("B", "B2"))
        self.assertNotEqual(b, b2)
        self.assertEqual(sorted(b.split("\n")), sorted(b2.split("\n")))

    def test_a_non_finite_score_is_refused_on_load(self):
        bad = cap(request())
        bad["requests"][0]["rows"][0]["logprob"] = math.nan
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "c.json"
            path.write_text(json.dumps(bad))
            with self.assertRaises(eq.Refused):
                eq.load_capture(path)


class Floor(unittest.TestCase):
    def test_identical_repeats(self):
        row = eq.floor([cap(request()), cap(request()), cap(request())])["floor"][0]
        self.assertEqual((row["runs"], row["pairs"], row["identical_pairs"]), (3, 3, 3))
        self.assertEqual(row["diverged_pairs"], 0)
        self.assertEqual(row["max_abs_top1_logprob_diff"], 0.0)

    def test_same_tokens_different_scores(self):
        near = [[5, math.log(0.69)], [6, math.log(0.21)], [7, math.log(0.05)]]
        row = eq.floor([cap(request()), cap(request(top=near))])["floor"][0]
        self.assertEqual((row["identical_pairs"], row["diverged_pairs"]), (0, 0))
        self.assertAlmostEqual(row["max_abs_top1_logprob_diff"], math.log(0.7 / 0.69))
        self.assertGreater(row["max_position_kld_nats"], 0)

    def test_a_top_token_missing_from_either_run_is_recorded(self):
        a = request()
        b = request(top=[[5, math.log(0.7)], [8, math.log(0.2)]])
        b["rows"][1]["top"] = [[9, math.log(0.8)], [5, math.log(0.1)]]
        for pair in ([a, b], [b, a]):
            row = eq.floor([cap(r) for r in pair])["floor"][0]
            self.assertEqual(row["top1_missing"], 1)
            self.assertIsNone(row["max_abs_top1_logprob_diff"])

    def test_positions_after_a_divergence_are_not_compared(self):
        a, b = request(output=[5, 6, 5, 5]), request(output=[5, 5, 5, 5])
        b["rows"][3]["top"] = [[5, -5.0], [6, -0.01]]
        row = eq.floor([cap(a), cap(b)])["floor"][0]
        self.assertEqual(row["diverged_pairs"], 1)
        self.assertEqual(row["max_position_kld_nats"], 0.0)

    def test_schedules_are_grouped_apart(self):
        report = eq.floor([cap(request()), cap(request(output=[6] * 4), label="restored")])
        self.assertEqual([r["runs"] for r in report["floor"]], [1, 1])


class Repeat(unittest.TestCase):
    def check(self, *captures):
        return eq.repeat(list(captures), "fp16", "R", bounds())

    def test_holds_whatever_the_other_model_was_sent(self):
        a = cap(request(key="exl3", name="B"), request(), label="b1")
        b = cap(request(output=[6] * 4, key="exl3", name="B"), request(), label="b2")
        self.assertEqual(self.check(a, b), [])

    def test_scores_within_the_floor_hold(self):
        near = [[5, math.log(0.7001)], [6, math.log(0.1999)], [7, math.log(0.05)]]
        self.assertEqual(self.check(cap(request()), cap(request(top=near), label="b2")), [])

    def test_scores_past_the_floor_break_it(self):
        far = [[5, math.log(0.55)], [6, math.log(0.35)], [7, math.log(0.05)]]
        problems = self.check(cap(request()), cap(request(top=far), label="b2"))
        self.assertEqual(len(problems), 1)
        self.assertIn("over the repeat floor", problems[0])

    def test_another_token_at_a_near_tie_holds(self):
        tied = [[5, math.log(0.46)], [6, math.log(0.45)]]
        self.assertEqual(self.check(cap(request(top=tied)),
                                    cap(request(output=[5, 6, 5, 5], top=tied), label="b2")), [])

    def test_another_token_without_a_tie_breaks_it(self):
        problems = self.check(cap(request()), cap(request(output=[5, 6, 5, 5]), label="b2"))
        self.assertEqual(len(problems), 1)
        self.assertIn("at position 1, and it is no near tie", problems[0])

    def test_every_pair_is_compared(self):
        low = [[5, math.log(0.688)], [6, math.log(0.212)], [7, math.log(0.05)]]
        high = [[5, math.log(0.712)], [6, math.log(0.188)], [7, math.log(0.05)]]
        middle = cap(request())
        a, b = cap(request(top=low), label="low"), cap(request(top=high), label="high")
        self.assertEqual(self.check(middle, a), [])
        self.assertEqual(self.check(middle, b), [])
        problems = self.check(middle, a, b)
        self.assertEqual(len(problems), 1)
        self.assertRegex(problems[0], "^high: .* from low, over the repeat floor$")

    def test_outputs_of_different_lengths_are_refused(self):
        with self.assertRaisesRegex(eq.Refused, "different lengths"):
            self.check(cap(request()), cap(request(output=[5] * 3), label="b2"))

    def test_more_reuse_breaks_it(self):
        problems = self.check(cap(request()), cap(request(cached=2), label="b2"))
        self.assertEqual(problems, ["b2: fp16:R cached_tokens differs from resident"])

    def test_another_prompt_breaks_it(self):
        problems = self.check(cap(request()), cap(request(prompt=[1, 2, 3]), label="b2"))
        self.assertEqual(problems, ["b2: fp16:R prompt_sha256 differs from resident"])

    def test_one_capture_or_a_missing_request_is_refused(self):
        with self.assertRaises(eq.Refused):
            self.check(cap(request()))
        with self.assertRaises(eq.Refused):
            self.check(cap(request()), cap(request(key="exl3", name="B")))

    def test_cli_exit_status(self):
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for i, value in enumerate((bounds(), cap(request()), cap(request(cached=2), label="b2"))):
                paths.append(str(pathlib.Path(d) / f"{i}.json"))
                if i == 0:
                    value = {"format": eq.BOUNDS_FORMAT, "models": {"fp16": value}}
                pathlib.Path(paths[-1]).write_text(json.dumps(value))
            limits, a, b = paths
            args = ["repeat", "--bounds", limits, "--request", "fp16:R"]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(eq.main([*args, a, a]), 0)
                self.assertEqual(eq.main([*args, a, b]), 1)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(eq.main([*args, a]), 2)


if __name__ == "__main__":
    unittest.main()
