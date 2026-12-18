# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""tools/switching_bench.py: configuration, block order, trace parsing, cell metrics, summary."""

from __future__ import annotations

import pathlib
import sys
import tomllib
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import switching_bench as sb  # noqa: E402

A_ID = "a" * 64
B_ID = "b" * 64


def span(name: str, model: str, ts: float, dur: float, **args) -> dict:
    return {"ph": "X", "name": name, "ts": ts, "dur": dur, "args": {"model": model, **args}}


def request(model: str, ts: float, dur: float, *, queue=0, paging=0, paused=0, ttft=0,
            compute=0, read=0, written=0, pauses=0, swaps=0) -> list[dict]:
    us = 1e6
    return [span("breakdown", model, ts, dur, queue_us=queue * us, paging_us=paging * us,
                 first_token_us=0, compute_us=compute * us, paused_us=paused * us, other_us=0,
                 pauses=pauses, swaps=swaps),
            span("paged", model, ts, dur, restore_us=0, read_bytes=read, written_bytes=written,
                 ttft_us=ttft * us)]


def swap(to: str, frm: str, ts: float, *, read=0, spilled=0) -> dict:
    """A node `swap` span as serving_trace.cc records it (track `swap`)."""
    return {"ph": "X", "cat": "swap", "name": "swap", "ts": ts, "dur": 1e6,
            "args": {"model": to, "detail": frm, "read_bytes": read,
                     "evicted_weight_bytes": 0, "spilled_bytes": spilled}}


class ConfigTest(unittest.TestCase):
    def test_arms_render_a_valid_node_configuration(self):
        for arm in sb.ARMS.values():
            text = sb.node_config(arm, A_ID, B_ID, 8192, 2, 9001)
            config = tomllib.loads(sb.sg.render_config(text, pathlib.Path("/s"),
                                                       pathlib.Path("/d"), 9000))
            self.assertEqual(config["client"]["port"], 9000)
            self.assertEqual(config["management"]["port"], 9001)
            self.assertEqual(config["models"]["a"]["artifact"], A_ID)
            self.assertEqual(config["models"]["b"]["max_slots"], 2)
            for key, value in arm.client.items():
                self.assertEqual(config["client"][key], value)
            for key, value in arm.a_keys.items():
                self.assertEqual(config["models"]["a"][key], value)
                self.assertNotIn(key, config["models"]["b"])  # an override is A's alone
            for cell in arm.cells:
                self.assertIn(cell, sb.CELLS)

    def test_the_default_arm_sets_no_policy_key(self):
        config = tomllib.loads(sb.sg.render_config(
            sb.node_config(sb.ARMS["pa"], A_ID, B_ID, 8192, 2, 9001), pathlib.Path("/s"),
            pathlib.Path("/d"), 9000))
        for key in ("switching_policy", "model_turn_seconds", "minimum_run_seconds",
                    "starvation_bound_seconds"):
            self.assertNotIn(key, config["client"])

    def test_blocks_alternate_the_arm_order(self):
        arms = ["rtc", "ts", "pa"]
        self.assertEqual(sb.block_order(arms, 0), arms)
        self.assertEqual(sb.block_order(arms, 1), ["pa", "ts", "rtc"])
        self.assertEqual(sb.block_order(arms, 2), arms)

    def test_a_shape_names_two_artifacts_and_maybe_a_tokens(self):
        self.assertEqual(sb.parse_shape(f"over={A_ID},{B_ID}", 900), ("over", (A_ID, B_ID, 900)))
        self.assertEqual(sb.parse_shape(f"fit={A_ID},{B_ID},4000", 900)[1][2], 4000)
        for bad in ("over", f"={A_ID},{B_ID}", f"x={A_ID}", f"x={A_ID},abc"):
            with self.assertRaises(SystemExit):
                sb.parse_shape(bad, 900)

    def test_prompts_are_distinct_and_sized(self):
        self.assertEqual(len(sb.prompt_text(3, 500)), 500)
        self.assertNotEqual(sb.prompt_text(3, 500)[:20], sb.prompt_text(4, 500)[:20])


class TraceTest(unittest.TestCase):
    def test_breakdown_and_paged_spans_pair_per_request(self):
        trace = {"traceEvents": [
            {"ph": "M", "name": "thread_name", "args": {"name": "requests"}},
            *request("a", 100.0, 40e6, paging=0.5, paused=6.0, read=10, pauses=1, swaps=1),
            *request("b", 2.1e6, 5e6, queue=28.0, paging=3.0, ttft=31.5, read=100, written=7,
                     swaps=1),
            span("unit", "a", 5.0, 1.0)]}
        requests = sb.breakdowns(trace)
        self.assertEqual([r["model"] for r in requests], ["a", "b"])
        self.assertAlmostEqual(requests[0]["paused_s"], 6.0)
        self.assertAlmostEqual(requests[1]["ttft_s"], 31.5)
        self.assertEqual(requests[1]["written_bytes"], 7)

    def test_requests_with_one_arrival_and_end_pair_in_order(self):
        trace = {"traceEvents": [*request("b", 5.0, 7e6, ttft=3.0, read=8),
                                 *request("b", 5.0, 7e6, ttft=3.0, read=8)]}
        requests = sb.breakdowns(trace)
        self.assertEqual(len(requests), 2)
        self.assertEqual(sum(r["read_bytes"] for r in requests), 16)

    def test_a_lone_span_is_refused(self):
        with self.assertRaises(ValueError):
            sb.breakdowns({"traceEvents": request("a", 0, 1)[:1]})

    def test_cell_metrics(self):
        requests = sb.breakdowns({"traceEvents": [
            *request("a", 0, 40e6, paging=1.0, paused=6.0, compute=30.0, read=10, pauses=1),
            *request("a", 0.5e6, 41e6, paging=1.0, paused=6.0, compute=32.0, pauses=1),
            *request("b", 2e6, 8e6, ttft=4.0, read=100, written=20)]})
        swaps = sb.node_swaps({"traceEvents": [swap("b", "a", 2e6, read=100, spilled=20),
                                               swap("a", "b", 9e6, read=10)]})
        m = sb.cell_metrics(requests, swaps)
        self.assertAlmostEqual(m["b_ttft_s"], 4.0)
        self.assertAlmostEqual(m["b_done_s"], 8.0)
        self.assertAlmostEqual(m["a_added_s"], 7.0)
        self.assertAlmostEqual(m["wall_s"], 41.5)
        self.assertAlmostEqual(m["a_compute_s"], 31.0)
        self.assertAlmostEqual(m["wall_less_a_s"], 10.5)
        self.assertEqual(m["paged_bytes"], 130)
        self.assertEqual(m["swaps"], 2)
        self.assertEqual(m["a_pauses"], 2)
        self.assertIsNone(sb.cell_metrics(requests, None)["paged_bytes"])  # an older record
        with self.assertRaises(ValueError):
            sb.cell_metrics(requests[:2], [])

    def test_a_swap_shared_by_a_c2_cohort_counts_once(self):
        # C2: both B requests ride one swap (A to B), both A requests one return (B to A);
        # each member's breakdown carries its swap's whole bytes (NodeBackend::AccountUnit).
        trace = {"traceEvents": [
            *request("a", 0, 50e6, paging=0.8, paused=4.0, read=7, written=1, swaps=1),
            *request("a", 0, 50.1e6, paging=0.8, paused=4.0, read=7, written=1, swaps=1),
            *request("b", 3e6, 30e6, ttft=29.0, read=8, written=2, swaps=1),
            *request("b", 3e6, 30e6, ttft=29.0, read=8, written=2, swaps=1),
            swap("b", "a", 30e6, read=8, spilled=2), swap("a", "b", 33e6, read=7, spilled=1),
            span("page-in", "b", 30e6, 0.5e6)]}
        swaps = sb.node_swaps(trace)
        self.assertEqual([(s["to"], s["from"]) for s in swaps], [("b", "a"), ("a", "b")])
        m = sb.cell_metrics(sb.breakdowns(trace), swaps)
        self.assertEqual(m["paged_bytes"], 18)
        self.assertEqual(m["swaps"], 2)
        self.assertEqual(m["request_paged_bytes"], 36)  # each member's count: twice the node's


    def test_node_swaps_are_the_swap_spans_failed_ones_included(self):
        failed = swap("b", "a", 5e6, read=3)
        failed["name"] = "swap (failed)"
        displaced = {"ph": "X", "cat": "swap", "name": "displaced", "ts": 1e6, "dur": 0,
                     "args": {"model": "a", "detail": "b", "weight_bytes": 99}}
        trace = {"traceEvents": [swap("b", "a", 1e6, read=7, spilled=2), displaced,
                                 span("page-in", "b", 1e6, 5e5) | {"cat": "swap"}, failed,
                                 *request("b", 0, 9e6, read=7)]}
        swaps = sb.node_swaps(trace)
        self.assertEqual([(s["failed"], s["read_bytes"], s["spilled_bytes"]) for s in swaps],
                         [(False, 7, 2), (True, 3, 0)])
        self.assertAlmostEqual(swaps[0]["seconds"], 1.0)


class FinishCellTest(unittest.TestCase):
    CELL = sb.Cell("c1", 1)

    @staticmethod
    def results() -> list[dict]:
        return [{"error": None, "usage": {"completion_tokens": n}, "t_send": t, "t_first": t + 1,
                 "t_end": t + 9} for n, t in ((30, 0.0), (8, 2.0))]

    def test_a_clean_cell_gets_its_metrics_and_the_nodes_swaps(self):
        record = {"problems": []}
        trace = {"traceEvents": [*request("a", 0, 40e6), *request("b", 2e6, 8e6, ttft=4.0),
                                 swap("b", "a", 30e6, read=5)]}
        sb.finish_cell(record, self.CELL, self.results(), trace, 30, 8)
        self.assertEqual(record["problems"], [])
        self.assertEqual(record["paged_bytes"], 5)
        self.assertAlmostEqual(record["client"]["b_ttft_s"], 1.0)

    def test_a_lone_span_discards_the_cell_not_the_arm(self):
        record = {"problems": []}
        trace = {"traceEvents": [*request("a", 0, 40e6), *request("b", 2e6, 8e6)[:1]]}
        sb.finish_cell(record, self.CELL, self.results(), trace, 30, 8)  # no raise
        self.assertEqual(len(record["problems"]), 1)
        self.assertIn("one of its two spans", record["problems"][0])
        self.assertNotIn("b_ttft_s", record)

    def test_a_missing_request_or_short_reply_is_a_problem(self):
        record = {"problems": []}
        sb.finish_cell(record, self.CELL, self.results(), {"traceEvents": request("a", 0, 4e7)},
                       31, 8)
        self.assertEqual(len(record["problems"]), 2)  # 30 tokens, not 31; no B breakdown
        self.assertNotIn("b_ttft_s", record)


class SummaryTest(unittest.TestCase):
    def test_blocks_summarize_as_mean_min_max_in_gib(self):
        def cell(ttft: float, read: int) -> dict:
            trace = {"traceEvents": [*request("a", 0, 40e6), *request("b", 2e6, 8e6, ttft=ttft),
                                     swap("b", "a", 3e6, read=read)]}
            return {"cell": "c1", "problems": [], "requests": sb.breakdowns(trace),
                    "node_swaps": sb.node_swaps(trace)}
        record = {"format": sb.FORMAT, "blocks": [
            {"block": b, "shape": "over", "arm": "ts", "cells": [cell(t, r)]}
            for b, (t, r) in enumerate(((29.0, 2**30), (31.0, 3 * 2**30), (30.0, 2 * 2**30)))]}
        row = next(line for line in sb.summary_lines(record) if line.startswith("| over |"))
        cols = [c.strip() for c in row.strip("|").split("|")]
        self.assertEqual(cols[:4], ["over", "ts", "c1", "3"])
        self.assertEqual(cols[4], "30.00 [29.00, 31.00]")  # B TTFT
        self.assertEqual(cols[11], "2.00 [1.00, 3.00]")  # node paged, GiB
        self.assertEqual(cols[12], "1 [1, 1]")  # swaps

    def test_a_record_without_swap_spans_has_no_node_bytes(self):
        trace = {"traceEvents": [*request("a", 0, 40e6), *request("b", 2e6, 8e6)]}
        record = {"format": sb.FORMAT, "blocks": [{"block": 0, "shape": "over", "arm": "rtc",
            "cells": [{"cell": "c1", "problems": [], "requests": sb.breakdowns(trace)}]}]}
        row = sb.summary_lines(record)[2]
        self.assertTrue(row.endswith("| n/a | n/a |"))

    def test_clean_cells_summarize_and_problems_are_listed(self):
        requests = sb.breakdowns({"traceEvents": [*request("a", 0, 40e6),
                                                  *request("b", 2e6, 8e6, ttft=4.0)]})
        record = {"format": sb.FORMAT, "blocks": [
            {"block": 0, "shape": "fit", "arm": "rtc",
             "cells": [{"cell": "c1", "problems": [], "requests": requests},
                       {"cell": "c2", "problems": ["HTTP 500"]}]},
            {"block": 1, "shape": "fit", "arm": "rtc", "error": "RuntimeError: x", "cells": []}]}
        lines = sb.summary_lines(record)
        self.assertTrue(any(line.startswith("| fit | rtc | c1 | 1 |") for line in lines))
        self.assertTrue(any("HTTP 500" in line for line in lines))
        self.assertTrue(any("RuntimeError" in line for line in lines))


if __name__ == "__main__":
    unittest.main()
