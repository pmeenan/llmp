# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/bench_suite.py."""

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
TOOLS = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS))
import bench_suite  # noqa: E402


class BenchSuiteTest(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = bench_suite.main(list(argv))
        return rc, out.getvalue(), err.getvalue()

    def test_url_normalization(self):
        self.assertEqual(bench_suite.normalize_v1_url("http://127.0.0.1:8000"),
                         "http://127.0.0.1:8000/v1")
        self.assertEqual(bench_suite.normalize_v1_url("http://127.0.0.1:8000/v1/"),
                         "http://127.0.0.1:8000/v1")
        self.assertEqual(bench_suite.normalize_root_url("http://127.0.0.1:8000/v1"),
                         "http://127.0.0.1:8000")

    def test_spark_arena_dry_run_includes_cold_and_warm_100k(self):
        with tempfile.TemporaryDirectory() as d:
            rc, out, _ = self.run_cli(
                "spark-arena",
                "--base-url", "http://127.0.0.1:18080",
                "--model", "qwen4-35b-a3b-fp8",
                "--tokenizer", "/tok",
                "--depths", "0", "8192", "100000",
                "--concurrency", "1", "4",
                "--runs", "3",
                "--warm-100k",
                "--out", d,
                "--dry-run",
            )
            self.assertEqual(rc, 0)
            plan = json.loads(out)
            self.assertEqual(plan["format"], bench_suite.RECEIPT_FORMAT)
            self.assertEqual([s["name"] for s in plan["steps"]],
                             ["llama-benchy-cold", "llama-benchy-warm-100k"])
            self.assertIn("--no-cache", plan["steps"][0]["cmd"])
            self.assertIn("--enable-prefix-caching", plan["steps"][1]["cmd"])
            self.assertIn("http://127.0.0.1:18080/v1", plan["steps"][0]["cmd"])

    def test_agentic_dry_run_full_card_profile(self):
        with tempfile.TemporaryDirectory() as d:
            rc, out, _ = self.run_cli(
                "agentic",
                "--base-url", "http://127.0.0.1:18080/v1",
                "--mode", "hardmode",
                "--seed", "42",
                "--trials", "3",
                "--perf", "--perf-preset", "long",
                "--needle", "--gsm8k", "--mmlu-pro", "--ifeval",
                "--limit", "50",
                "--card",
                "--out", d,
                "--dry-run",
            )
            self.assertEqual(rc, 0)
            plan = json.loads(out)
            names = [s["name"] for s in plan["steps"]]
            self.assertEqual(names, [
                "probe",
                "teb-hardmode",
                "plugin-needle",
                "plugin-gsm8k",
                "plugin-mmlu-pro",
                "plugin-ifeval",
                "card-png",
            ])
            self.assertIn("--check-tools", plan["steps"][0]["cmd"])
            self.assertIn("--check-template", plan["steps"][0]["cmd"])
            self.assertIn("http://127.0.0.1:18080", plan["steps"][0]["cmd"])
            self.assertIn("--hardmode", plan["steps"][1]["cmd"])
            self.assertIn("--perf", plan["steps"][1]["cmd"])
            self.assertIn("--trials", plan["steps"][1]["cmd"])
            self.assertIn("--dataset", plan["steps"][4]["cmd"])
            self.assertIn("clean", plan["steps"][4]["cmd"])

    def test_compare_agentic_dry_run(self):
        with tempfile.TemporaryDirectory() as d:
            rc, out, _ = self.run_cli(
                "compare-agentic",
                "--run-a", "runA",
                "--run-b", "runB",
                "--retest-diffs", "--trials", "5",
                "--out", d,
                "--dry-run",
            )
            self.assertEqual(rc, 0)
            plan = json.loads(out)
            cmd = plan["steps"][0]["cmd"]
            self.assertIn("compare", cmd)
            self.assertIn("runA", cmd)
            self.assertIn("runB", cmd)
            self.assertIn("--retest-diffs", cmd)

    def test_relative_out_is_resolved_and_invalid_args_refused(self):
        rc, out, _ = self.run_cli(
            "spark-arena",
            "--base-url", "http://127.0.0.1:18080",
            "--model", "m",
            "--out", "./rel-out",
            "--dry-run",
        )
        self.assertEqual(rc, 0)
        plan = json.loads(out)
        step = plan["steps"][0]
        self.assertTrue(pathlib.Path(step["cwd"]).is_absolute())
        save_idx = step["cmd"].index("--save-result") + 1
        self.assertTrue(pathlib.Path(step["cmd"][save_idx]).is_absolute())

        rc_bad, _, _ = self.run_cli(
            "agentic", "--base-url", "http://127.0.0.1:18080", "--out", "/tmp/x",
            "--trials", "0", "--dry-run",
        )
        self.assertEqual(rc_bad, 2)


if __name__ == "__main__":
    unittest.main()
