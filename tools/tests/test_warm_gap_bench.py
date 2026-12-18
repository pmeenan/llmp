# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""tools/warm_gap_bench.py: gap activity, the return swap, the cycle's decision numbers."""

from __future__ import annotations

import pathlib
import sys
import tomllib
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import warm_gap_bench as wg  # noqa: E402

GIB = 1 << 30


def span(cat: str, name: str, ts: float, dur: float, **args) -> dict:
    return {"ph": "X", "cat": cat, "name": name, "ts": ts, "dur": dur, "args": args}


class GapTest(unittest.TestCase):
    def test_union_clips_and_merges_overlaps(self):
        self.assertEqual(wg.union_within([(0, 10), (5, 15), (20, 30), (40, 50)], 8, 45), 7 + 10 + 5)
        self.assertEqual(wg.union_within([], 0, 10), 0)
        self.assertEqual(wg.union_within([(0, 5)], 5, 10), 0)

    def test_gap_activity_counts_only_busy_categories_inside(self):
        trace = {"traceEvents": [
            span("unit", "decode", 0, 2e6, model="b"),          # ends at the gap's start
            span("page-out", "write-back", 3e6, 1e6),            # inside
            span("reclaim", "reclaim", 3.5e6, 1e6),              # overlaps the page-out
            span("request", "breakdown", 0, 20e6, model="a"),    # not busy work
            span("unit", "prefill", 9e6, 3e6, model="a"),        # past the gap's end
        ]}
        g = wg.gap_activity(trace, 2e6, 10e6)
        self.assertAlmostEqual(g["gap_s"], 8.0)
        self.assertAlmostEqual(g["busy_s"], 1.5 + 1.0)
        self.assertEqual(g["spans"], 3)
        self.assertAlmostEqual(g["busy_by_s"]["page-out"], 1.0)


class ReturnTest(unittest.TestCase):
    def test_return_swap_takes_the_first_swap_to_the_model_and_its_parts(self):
        trace = {"traceEvents": [
            span("swap", "swap", 1e6, 2e6, model="b", detail="a", read_bytes=5),
            span("swap", "swap", 10e6, 2e6, model="a", detail="b", read_bytes=8 * GIB),
            span("swap", "evict", 10e6, 0.2e6, model="a"),
            span("swap", "restore", 10.2e6, 0.3e6, model="a"),
            span("swap", "page-in", 10.5e6, 0.7e6, model="a"),
            span("swap", "setup", 11.2e6, 0.1e6, model="a"),
            span("swap", "swap", 20e6, 2e6, model="a", detail="b", read_bytes=1),
        ]}
        s = wg.return_swap(trace, "a", 9e6)
        self.assertEqual(s["read_bytes"], 8 * GIB)
        self.assertAlmostEqual(s["parts"]["page-in"], 0.7)
        self.assertAlmostEqual(s["parts"]["restore"], 0.3)
        self.assertIsNone(wg.return_swap(trace, "a", 30e6))

    def test_warmable_bytes_are_bounded_by_the_free_room(self):
        gap = {"gap_s": 9.0, "busy_s": 0.5}
        start = {"read_bytes": 7 * GIB, "restore_bytes": 1 * GIB, "free_bytes": 2 * GIB}
        ret = {"ttft_s": 2.0, "paging_s": 1.0, "read_bytes": 8 * GIB}
        swap = {"seconds": 1.1, "read_bytes": 8 * GIB,
                "parts": {"restore": 0.2, "page-in": 0.8}}
        m = wg.cycle_metrics(gap, start, ret, swap)
        self.assertEqual(m["back_bytes"], 8 * GIB)
        self.assertEqual(m["warmable_bytes"], 2 * GIB)
        self.assertAlmostEqual(m["rate_bytes_per_s"], 8 * GIB)
        self.assertAlmostEqual(m["price_s"], 0.25)
        self.assertAlmostEqual(m["gain_bound"], 2.0 / 1.75)
        self.assertAlmostEqual(m["idle_s"], 8.5)
        # No free room: nothing to warm, no gain.
        m = wg.cycle_metrics(gap, {**start, "free_bytes": 0}, ret, swap)
        self.assertEqual(m["warmable_bytes"], 0)
        self.assertAlmostEqual(m["gain_bound"], 1.0)
        # Unknown free room counts as none.
        m = wg.cycle_metrics(gap, {**start, "free_bytes": None}, ret, swap)
        self.assertEqual(m["warmable_bytes"], 0)
        # No measured read rate: warmable bytes have no price, so no bound (never 1.0).
        m = wg.cycle_metrics(gap, start, ret, {**swap, "parts": {}})
        self.assertIsNone(m["rate_bytes_per_s"])
        self.assertIsNone(m["price_s"])
        self.assertIsNone(m["gain_bound"])
        self.assertIsNone(m["gain_all"])


class ConfigTest(unittest.TestCase):
    def test_the_node_configuration_is_the_default_policy(self):
        text = wg.node_config("a" * 64, "b" * 64, 8192, 2, 9001)
        config = tomllib.loads(wg.sg.render_config(text, pathlib.Path("/s"),
                                                   pathlib.Path("/d"), 9000))
        self.assertEqual(config["management"]["port"], 9001)
        self.assertEqual(set(config["client"]), {"bind", "port"})
        self.assertEqual(config["models"]["a"]["artifact"], "a" * 64)


if __name__ == "__main__":
    unittest.main()
