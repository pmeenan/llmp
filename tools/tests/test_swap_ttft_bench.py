# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""tools/swap_ttft_bench.py: a request's swap and prefill units, the candidates' bounds."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import swap_ttft_bench as st  # noqa: E402

GIB = 1 << 30


def span(cat: str, name: str, ts: float, dur: float, **args) -> dict:
    return {"ph": "X", "cat": cat, "name": name, "ts": ts, "dur": dur, "args": args}


TRACE = {"traceEvents": [
    span("swap", "swap", 1e6, 2e6, model="b", detail="a", read_bytes=5),
    span("swap", "swap", 10e6, 2e6, model="a", detail="b", read_bytes=8 * GIB),
    span("swap", "evict", 10e6, 0.2e6, model="a"),
    span("swap", "restore", 10.2e6, 0.3e6, model="a"),
    span("swap", "page-in", 10.5e6, 0.7e6, model="a"),
    span("swap", "setup", 11.2e6, 0.8e6, model="a"),
    span("unit", "prefill", 12e6, 0.4e6, model="a", rows=4096),
    span("unit", "prefill", 12.4e6, 0.3e6, model="a", rows=2048),
    span("unit", "decode", 12.7e6, 0.1e6, model="a", members=1),
    span("unit", "prefill", 12.8e6, 0.3e6, model="b", rows=10),
    span("unit", "prefill", 30e6, 0.3e6, model="a", rows=10),
]}


class PartsTest(unittest.TestCase):
    def test_swap_in_takes_the_models_swap_inside_the_window(self):
        s = st.swap_in(TRACE, "a", 9e6, 20e6)
        self.assertEqual(s["read_bytes"], 8 * GIB)
        self.assertAlmostEqual(s["parts"]["setup"], 0.8)
        self.assertIsNone(st.swap_in(TRACE, "a", 13e6, 20e6))
        self.assertIsNone(st.swap_in(TRACE, "b", 9e6, 20e6))

    def test_prefill_units_are_the_models_own_in_order(self):
        u = st.prefill_units(TRACE, "a", 9e6, 20e6)
        self.assertEqual([x["rows"] for x in u], [4096, 2048])
        self.assertAlmostEqual(u[0]["seconds"], 0.4)


class LoweringTest(unittest.TestCase):
    def test_lowerings_inside_the_window_are_summed(self):
        trace = {"traceEvents": [span("plan", "lower", 11.3e6, 0.2e6, rows=4096),
                                 span("plan", "lower", 12.1e6, 0.1e6, rows=100),
                                 span("plan", "lower", 30e6, 0.5e6, rows=1),
                                 span("plan", "prewarm", 9.5e6, 1e6, model="a", stopped=1)]}
        self.assertEqual(st.lowerings(trace, 9e6, 20e6), {"count": 2, "seconds": 0.3})

    def test_prewarm_stall_is_the_call_in_flight_past_the_arrival(self):
        trace = {"traceEvents": [span("plan", "prewarm", 9e6, 1.25e6, model="a", stopped=1),
                                 span("plan", "lower", 9.5e6, 1e6),
                                 span("plan", "prewarm", 20e6, 1e6, model="a", stopped=0)]}
        self.assertAlmostEqual(st.prewarm_stall(trace, 10e6), 0.25)
        self.assertEqual(st.prewarm_stall(trace, 15e6), 0.0)
        self.assertEqual(st.prewarm_stall(trace, 21e6), 0.0)  # ended as the request arrived

    def test_first_unit_skips_reuse(self):
        units = [{"name": "prefill reuse", "rows": 0, "seconds": 0.01},
                 {"name": "prefill", "rows": 900, "seconds": 0.5}]
        self.assertEqual(st.first_unit(units), 0.5)


class BoundsTest(unittest.TestCase):
    def test_bounds_take_the_lesser_of_reads_and_the_overlapped_work(self):
        r = {"ttft_s": 3.0, "swap": st.swap_in(TRACE, "a", 9e6, 20e6),
             "units": st.prefill_units(TRACE, "a", 9e6, 20e6)}
        b = st.bounds(r)
        self.assertAlmostEqual(b["reads_s"], 1.0)
        self.assertAlmostEqual(b["overlap_s"], 0.4)  # the first unit, less than the reads
        self.assertAlmostEqual(b["overlap"], 3.0 / 2.6)
        self.assertAlmostEqual(b["setup_par_s"], 0.8)  # the setup, less than the reads
        self.assertAlmostEqual(b["setup_gone"], 3.0 / 2.2)

    def test_no_swap_bounds_nothing(self):
        b = st.bounds({"ttft_s": 1.0, "swap": None, "units": []})
        self.assertEqual((b["overlap"], b["setup_par"], b["setup_gone"]), (1.0, 1.0, 1.0))


class GateTest(unittest.TestCase):
    def test_gate_pairs_each_blocks_arms_by_case(self):
        def req(case, ttft, wall=2.0, problems=()):
            return {"case": case, "ttft_s": ttft, "wall_s": wall, "problems": list(problems)}
        record = {"blocks": [
            {"block": 0, "arm": "defer", "shape": "x", "requests": [req("new", 1.0), req("b", 2)]},
            {"block": 0, "arm": "sync", "shape": "x", "requests": [req("new", 2.0), req("b", 2)]},
            {"block": 1, "arm": "sync", "shape": "x", "requests": [req("new", 2.2)]},
            {"block": 1, "arm": "defer", "shape": "x", "requests": [req("new", 1.1, problems=["p"])]},
            {"block": 2, "arm": "sync", "shape": "x", "error": "boom", "requests": []},
        ]}
        cells = {c["name"]: c for c in st.gate_payload(record, "sync", "defer")["cells"]}
        self.assertEqual(cells["x/new/ttft"]["llmp"], [[1.0]])  # block 1's defer was discarded
        self.assertEqual(cells["x/new/ttft"]["ref"], [[2.0]])
        self.assertTrue(cells["x/new/ttft"]["required"])
        self.assertFalse(cells["x/b/wall"]["required"])
        self.assertEqual(cells["x/b/wall"]["metric"], "latency")


class LogTest(unittest.TestCase):
    def test_request_parts_flag_dropped_events_and_a_missing_swap(self):
        req = {"model": "a", "start_s": 9.0, "wall_s": 11.0, "ttft_s": 4.0, "case": "first"}
        r = st.request_parts(TRACE, req)
        self.assertEqual(r["problems"], [])
        self.assertIsNotNone(r["swap"])
        dropped = {**TRACE, "otherData": {"dropped": 3}}
        self.assertEqual(st.request_parts(dropped, req)["problems"],
                         ["the trace dropped events"])
        early = {**req, "start_s": 0.0, "wall_s": 0.5}
        self.assertEqual(st.request_parts(TRACE, early)["problems"],
                         ["no swap (the pair fits?)"])

    def test_summary_problems_name_the_arm(self):
        record = {"blocks": [
            {"block": 1, "arm": "defer", "shape": "q38-g4", "error": "HTTP 503", "requests": []},
            {"block": 0, "shape": "g4-q38", "requests": [
                {"case": "b", "problems": ["no swap"]}]}]}
        lines = [x for x in st.summary_lines(record) if x.startswith("problem:")]
        self.assertEqual(lines, ["problem: block 1 defer q38-g4: HTTP 503",
                                 "problem: block 0 base g4-q38 b: ['no swap']"])

    def test_prewarm_lines_are_parsed(self):
        with tempfile.TemporaryDirectory() as d:
            log = pathlib.Path(d) / "runtime.log"
            log.write_text("x\nllmp-runtime: model a: prewarmed 3 hot plans and 7 graphs "
                           "(1 skipped: plan headroom (1 > 0)) in 0.84 s\n")
            self.assertEqual(st.prewarms(log), [{"model": "a", "plans": 3, "graphs": 7,
                                                 "seconds": 0.84}])


if __name__ == "__main__":
    unittest.main()
