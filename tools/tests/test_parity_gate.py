# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/parity_gate.py (D-142 interleaved ABBA qualification gate)."""

import io
import json
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.dont_write_bytecode = True

TOOLS_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import parity_gate as pg


class StudentTTests(unittest.TestCase):
    def test_exact_critical_values(self) -> None:
        # Two-sided 95% (upper_tail_prob=0.025)
        self.assertAlmostEqual(pg.student_t_critical(1, 0.025), 12.706204736, places=6)
        self.assertAlmostEqual(pg.student_t_critical(2, 0.025), 4.302652730, places=6)
        self.assertAlmostEqual(pg.student_t_critical(5, 0.025), 2.570581836, places=6)
        self.assertAlmostEqual(pg.student_t_critical(10, 0.025), 2.228138852, places=6)
        # One-sided 95% (upper_tail_prob=0.05)
        self.assertAlmostEqual(pg.student_t_critical(1, 0.05), 6.313751515, places=6)
        self.assertAlmostEqual(pg.student_t_critical(5, 0.05), 2.015048373, places=6)


class CellClassificationTests(unittest.TestCase):
    def test_faster_throughput(self) -> None:
        blocks = [
            pg.BlockSample((105.0, 106.0), (100.0, 100.5)),
            pg.BlockSample((104.5, 105.5), (99.8, 100.2)),
            pg.BlockSample((105.2, 105.8), (100.1, 100.0)),
            pg.BlockSample((104.8, 105.4), (99.9, 100.1)),
        ]
        res = pg.evaluate_cell(
            name="8K_prefill",
            phase="prefill",
            metric="throughput",
            blocks=blocks,
            reference="llama.cpp v1.0.0",
        )
        self.assertEqual(res.status, "faster")
        self.assertGreater(res.ratio, 1.04)
        self.assertGreater(res.ci_low, 1.0)
        self.assertFalse(res.ranges_overlap)

    def test_slower_reproducible_small_loss_even_with_equiv_bound(self) -> None:
        # Reproducible -0.5% loss: CI upper bound is strictly < 1.000x.
        # Under D-142, ANY reproducible loss is 'slower', even if equiv_bound is 0.02!
        blocks = [
            pg.BlockSample((99.50,), (100.00,)),
            pg.BlockSample((99.48,), (100.00,)),
            pg.BlockSample((99.52,), (100.00,)),
            pg.BlockSample((99.49,), (100.00,)),
        ]
        res = pg.evaluate_cell(
            name="1K_C2_decode",
            phase="decode",
            metric="throughput",
            blocks=blocks,
            equiv_bound=0.02,
        )
        self.assertEqual(res.status, "slower")
        self.assertLess(res.ci_high, 1.0)

    def test_overlapping_ranges_never_establish_parity(self) -> None:
        # Raw ranges overlap ([99.5, 100.8] vs [99.8, 100.6]), mean ~1.001x,
        # CI spans 1.000x, NO predeclared equiv_bound -> MUST be 'unresolved'.
        blocks = [
            pg.BlockSample((100.8,), (100.2,)),
            pg.BlockSample((99.5,), (100.0,)),
            pg.BlockSample((100.4,), (99.8,)),
            pg.BlockSample((100.0,), (100.6,)),
        ]
        res = pg.evaluate_cell(
            name="8K_decode",
            phase="decode",
            metric="throughput",
            blocks=blocks,
        )
        self.assertTrue(res.ranges_overlap)
        self.assertEqual(res.status, "unresolved")
        self.assertIn("overlap", res.reason)

    def test_parity_requires_predeclared_equiv_bound_and_one_sided_ci(self) -> None:
        # Measurements centered at 1.000x (CI spans 1.000x, one-sided lower ~0.9985x).
        blocks = [
            pg.BlockSample((100.20,), (100.00,)),
            pg.BlockSample((99.80,), (100.00,)),
            pg.BlockSample((100.10,), (100.00,)),
            pg.BlockSample((99.90,), (100.00,)),
            pg.BlockSample((100.00,), (100.00,)),
        ]
        no_bound = pg.evaluate_cell(
            name="8K_decode",
            phase="decode",
            metric="throughput",
            blocks=blocks,
        )
        self.assertEqual(no_bound.status, "unresolved")

        tight_bound = pg.evaluate_cell(
            name="8K_decode",
            phase="decode",
            metric="throughput",
            blocks=blocks,
            equiv_bound=0.0005,
        )
        self.assertEqual(tight_bound.status, "unresolved")

        justified_bound = pg.evaluate_cell(
            name="8K_decode",
            phase="decode",
            metric="throughput",
            blocks=blocks,
            equiv_bound=0.005,
        )
        self.assertEqual(justified_bound.status, "parity")
        self.assertGreaterEqual(justified_bound.ci_low_one_sided, 0.995)

    def test_two_identical_blocks_never_qualify_as_parity(self) -> None:
        # Under D-142, --equiv-bound parity requires n >= 3 interleaved blocks.
        # Two identical blocks have zero sample variance (ci_low_one_sided == 1.0),
        # so without the n >= 3 guard they would falsely qualify as parity.
        two_blocks = [
            pg.BlockSample((100.0,), (100.0,)),
            pg.BlockSample((100.0,), (100.0,)),
        ]
        res2 = pg.evaluate_cell(
            name="8K_decode",
            phase="decode",
            metric="throughput",
            blocks=two_blocks,
            equiv_bound=0.01,
        )
        self.assertEqual(res2.status, "unresolved")
        self.assertIn("need >= 3", res2.reason)

        payload2 = {
            "model": "two-block-test",
            "equiv_bound": 0.01,
            "cells": [
                {
                    "name": "8K_decode",
                    "phase": "decode",
                    "metric": "throughput",
                    "blocks": [
                        {"llmp": [100.0], "ref": [100.0]},
                        {"llmp": [100.0], "ref": [100.0]},
                    ],
                }
            ],
        }
        gate2 = pg.evaluate_gate(payload2)
        self.assertEqual(gate2.verdict, "NOT_QUALIFIED")
        self.assertEqual(gate2.failing_cells, ("8K_decode",))

        three_blocks = two_blocks + [pg.BlockSample((100.0,), (100.0,))]
        res3 = pg.evaluate_cell(
            name="8K_decode",
            phase="decode",
            metric="throughput",
            blocks=three_blocks,
            equiv_bound=0.01,
        )
        self.assertEqual(res3.status, "parity")

    def test_latency_direction_inverted(self) -> None:
        # Lower latency is faster: llmp 40ms vs ref 50ms -> ratio 1.25x -> faster.
        fast_blocks = [
            pg.BlockSample((40.0,), (50.0,)),
            pg.BlockSample((40.2,), (50.1,)),
            pg.BlockSample((39.9,), (49.9,)),
        ]
        fast = pg.evaluate_cell(
            name="clip_latency",
            phase="decode",
            metric="latency",
            blocks=fast_blocks,
        )
        self.assertEqual(fast.status, "faster")
        self.assertAlmostEqual(fast.ratio, 1.25, places=2)

        # Higher latency is slower: llmp 55ms vs ref 50ms -> ratio 0.909x -> slower.
        slow_blocks = [
            pg.BlockSample((55.0,), (50.0,)),
            pg.BlockSample((55.2,), (50.1,)),
            pg.BlockSample((54.8,), (49.9,)),
        ]
        slow = pg.evaluate_cell(
            name="clip_latency",
            phase="decode",
            metric="latency",
            blocks=slow_blocks,
        )
        self.assertEqual(slow.status, "slower")
        self.assertLess(slow.ratio, 1.0)

    def test_unmeasured_and_single_block_unresolved(self) -> None:
        empty = pg.evaluate_cell(
            name="C4_decode", phase="decode", metric="throughput", blocks=[]
        )
        self.assertEqual(empty.status, "unmeasured")
        self.assertIsNone(empty.ratio)

        single = pg.evaluate_cell(
            name="C4_decode",
            phase="decode",
            metric="throughput",
            blocks=[pg.BlockSample((120.0,), (100.0,))],
        )
        self.assertEqual(single.status, "unresolved")
        self.assertAlmostEqual(single.ratio, 1.2)


class GateNoOffsettingTests(unittest.TestCase):
    def test_fast_prefill_cannot_offset_slow_decode(self) -> None:
        payload = {
            "model": "test-model",
            "reference": "ExLlamaV3 v1.6.6",
            "cells": [
                {
                    "name": "8K_prefill",
                    "phase": "prefill",
                    "metric": "throughput",
                    "llmp": [2000.0, 2010.0, 2005.0],
                    "ref": [1000.0, 1002.0, 1001.0],
                },
                {
                    "name": "8K_decode",
                    "phase": "decode",
                    "metric": "throughput",
                    "llmp": [97.0, 97.2, 96.8],
                    "ref": [100.0, 100.1, 99.9],
                },
            ],
        }
        res = pg.evaluate_gate(payload)
        self.assertEqual(res.verdict, "NOT_QUALIFIED")
        self.assertEqual(res.failing_cells, ("8K_decode",))

    def test_fast_c4_cannot_offset_slow_c2(self) -> None:
        payload = {
            "model": "test-model",
            "cells": [
                {
                    "name": "1K_C1_decode",
                    "phase": "decode",
                    "metric": "throughput",
                    "llmp": [110.0, 111.0, 109.5],
                    "ref": [100.0, 100.2, 99.8],
                },
                {
                    "name": "1K_C2_decode",
                    "phase": "decode",
                    "metric": "throughput",
                    "llmp": [196.0, 195.5, 196.5],
                    "ref": [200.0, 200.2, 199.8],
                },
                {
                    "name": "1K_C4_decode",
                    "phase": "decode",
                    "metric": "throughput",
                    "llmp": [440.0, 442.0, 438.0],
                    "ref": [380.0, 381.0, 379.0],
                },
            ],
        }
        res = pg.evaluate_gate(payload)
        self.assertEqual(res.verdict, "NOT_QUALIFIED")
        self.assertEqual(res.failing_cells, ("1K_C2_decode",))

    def test_wall_crosscheck_regression_blocks_qualification(self) -> None:
        # Both prefill and decode pass, but wall latency is reproducibly slower.
        payload = {
            "model": "test-model",
            "cells": [
                {
                    "name": "8K_prefill",
                    "phase": "prefill",
                    "metric": "throughput",
                    "llmp": [1100.0, 1105.0, 1098.0],
                    "ref": [1000.0, 1001.0, 999.0],
                },
                {
                    "name": "8K_decode",
                    "phase": "decode",
                    "metric": "throughput",
                    "llmp": [105.0, 105.5, 104.8],
                    "ref": [100.0, 100.2, 99.8],
                },
                {
                    "name": "8K_wall",
                    "phase": "wall",
                    "metric": "latency",
                    "llmp": [12.5, 12.6, 12.4],
                    "ref": [11.0, 11.1, 10.9],
                },
            ],
        }
        res = pg.evaluate_gate(payload)
        self.assertEqual(res.verdict, "NOT_QUALIFIED")
        self.assertEqual(res.failing_cells, ("8K_wall",))

    def test_qualified_when_all_required_pass_and_wall_clean(self) -> None:
        payload = {
            "model": "mistral-small-4-119b-ud-q4_k_xl",
            "reference": "llama.cpp v1.0.0",
            "cells": [
                {
                    "name": "7.68K_prefill",
                    "phase": "prefill",
                    "metric": "throughput",
                    "llmp": [1980.0, 1990.0, 1975.0],
                    "ref": [1000.0, 1002.0, 998.0],
                },
                {
                    "name": "7.68K_decode",
                    "phase": "decode",
                    "metric": "throughput",
                    "llmp": [106.0, 106.5, 105.8],
                    "ref": [100.0, 100.2, 99.9],
                },
                {
                    "name": "1K_C4_wall",
                    "phase": "wall",
                    "metric": "latency",
                    "llmp": [8.8, 8.9, 8.7],
                    "ref": [10.0, 10.1, 9.9],
                },
            ],
        }
        res = pg.evaluate_gate(payload)
        self.assertEqual(res.verdict, "QUALIFIED")
        self.assertEqual(res.failing_cells, ())

    def test_cli_json_and_exit_codes(self) -> None:
        payload = {
            "model": "cli-test",
            "cells": [
                {
                    "name": "8K_prefill",
                    "phase": "prefill",
                    "metric": "throughput",
                    "blocks": [
                        {"llmp": [110.0, 111.0], "ref": [100.0, 100.5]},
                        {"llmp": [110.5, 110.8], "ref": [100.2, 99.9]},
                        {"llmp": [110.2, 111.2], "ref": [100.1, 100.0]},
                    ],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "gate.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = pg.main([str(p), "--json"])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["verdict"], "QUALIFIED")
            self.assertEqual(out["cells"][0]["status"], "faster")

    def test_parse_blocks_rejects_non_list_llmp_or_ref(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be lists"):
            pg.parse_blocks({"name": "bad1", "llmp": 100.0, "ref": [100.0]})
        with self.assertRaisesRegex(ValueError, "must be lists"):
            pg.parse_blocks({"name": "bad2", "llmp": [100.0], "ref": "100.0"})
        with self.assertRaisesRegex(ValueError, "must be lists"):
            pg.parse_blocks({"name": "bad3", "llmp": {"a": 1}, "ref": [1.0]})


if __name__ == "__main__":
    unittest.main()
