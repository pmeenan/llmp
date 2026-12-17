# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""tools/models-split: the family partition across hosts (no host is contacted)."""

import importlib.machinery
import importlib.util
import argparse
import io
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest import mock

sys.dont_write_bytecode = True
TOOL = pathlib.Path(__file__).resolve().parent.parent / "models-split"
loader = importlib.machinery.SourceFileLoader("models_split", str(TOOL))
spec = importlib.util.spec_from_loader(loader.name, loader)
split = importlib.util.module_from_spec(spec)
loader.exec_module(split)

ALL = split.pinned_names()


class Partition(unittest.TestCase):
    TESTS = ["unit.ChatTokens.Qwen38OnTheNvfp4TokenizerJson", "unit.Dsv4EngineTarget",
             "unit.Dsv4EngineDspark", "unit.ComponentRunnerQwen38Gpu.gguf", "unit.Qwen38EngineServingGpu",
             "unit.Gemma2EngineServing", "unit.SomethingNew"]

    def families(self, shares):
        return {host: sorted(f[0] for f, _, _ in share) for host, share in shares.items()}

    def test_a_test_belongs_to_the_first_family_that_matches(self):
        self.assertEqual(split.family_of("unit.ChatTokens.Qwen38OnTheNvfp4TokenizerJson")[0], "tokenizer")
        self.assertEqual(split.family_of("unit.ImportSafetensorsModelsTest.Qwen38ModelOpt")[0], "importer")
        self.assertEqual(split.family_of("unit.Dsv4EngineDspark")[0], "dsv4")
        self.assertEqual(split.family_of("unit.SomethingNew")[0], "other")
        self.assertEqual(split.family_of("unit.ImageRequestImport")[0], "image")

    def test_families_go_whole_to_the_less_loaded_host(self):
        known = {"unit.Dsv4EngineTarget": 200, "unit.Dsv4EngineDspark": 250,
                 "unit.ComponentRunnerQwen38Gpu.gguf": 100, "unit.Qwen38EngineServingGpu": 150}
        shares = split.partition(self.TESTS, ["a", "b"], known, {"a": ALL, "b": ALL}, {})
        self.assertEqual(self.families(shares), {"a": ["dsv4"], "b": ["gemma23", "other", "qwen38", "tokenizer"]})
        every = sorted(n for share in shares.values() for _, members, _ in share for n in members)
        self.assertEqual(every, sorted(self.TESTS))

    def test_a_family_goes_only_where_its_artifacts_are(self):
        held = {"a": ALL - {"dspark"}, "b": ALL}
        known = {"unit.Dsv4EngineTarget": 10, "unit.Qwen38EngineServingGpu": 900}
        shares = split.partition(["unit.Dsv4EngineTarget", "unit.Qwen38EngineServingGpu"], ["a", "b"],
                                 known, held, {})
        self.assertEqual(self.families(shares), {"a": ["qwen38"], "b": ["dsv4"]})
        # No host holds them all: the group still runs, where the fewest are missing.
        held = {"a": ALL - {"deepseek", "dspark"}, "b": ALL - {"dspark"}}
        shares = split.partition(["unit.Dsv4EngineTarget"], ["a", "b"], known, held, {})
        self.assertEqual(self.families(shares), {"a": [], "b": ["dsv4"]})

    def test_pins_choose_the_host(self):
        shares = split.partition(["unit.Dsv4EngineTarget", "unit.Qwen38EngineServingGpu"], ["a", "b"],
                                 {}, {"a": ALL, "b": ALL}, {"dsv4": "b", "qwen38": "b"})
        self.assertEqual(self.families(shares), {"a": [], "b": ["dsv4", "qwen38"]})

    def test_a_suite_without_cost_data_sums_its_cases(self):
        known = {"unit.Dsv4EngineTarget.A": 10.0, "unit.Dsv4EngineTarget.B": 5.0,
                 "unit.*/ComponentRunnerQwen38Gpu.X/*": 7.0, "unit.Dsv4EngineTargetGpu.C": 100.0}
        self.assertEqual(split.cost_of("unit.Dsv4EngineTarget", known), 15.0)
        self.assertEqual(split.cost_of("unit.ComponentRunnerQwen38Gpu.gguf", known), 7.0)
        self.assertEqual(split.cost_of("unit.Unknown", known), split.UNKNOWN_COST)

    def test_other_tests_go_only_to_a_host_with_the_whole_store(self):
        held = {"a": ALL - {"glm-4.7-flash-q8_0"}, "b": ALL}
        shares = split.partition(["unit.SomethingNew"], ["a", "b"], {}, held, {})
        self.assertEqual(self.families(shares), {"a": [], "b": ["other"]})

    def test_split_runs_large_and_unmeasured_groups_exclusive_and_the_rest_functional(self):
        family = dict((f[0], f) for f in split.FAMILIES)
        small = ("small", "x", [], 20)
        share = {"a": [(family["dsv4"], ["d"], 10.0), (small, ["s1", "s2"], 5.0),
                       (("big", "y", [], 90), ["b"], 7.0), (("edge", "z", [], 80), ["e"], 1.0)]}
        jobs = split.plan_jobs(share, "split", "p")
        self.assertEqual([(j.name, j.flags, j.tests) for j in jobs],
                         [("p-a-large", ["--gpu"], ["b", "d"]),
                          ("p-a-small", ["--gpu-functional", "--mem", "25G"], ["s1", "s2"]),  # 20*1.15+2
                          ("p-a-edge", ["--gpu-functional", "--mem", "94G"], ["e"])])
        whole = split.plan_jobs(share, "gpu", "p")
        self.assertEqual([(j.name, j.flags) for j in whole], [("p-a", ["--gpu"])])
        self.assertEqual(sorted(whole[0].tests), ["b", "d", "e", "s1", "s2"])

    def test_needs_gb_keeps_a_small_measured_group_large(self):
        row = split._row({"name": "q", "match": "Q", "artifacts": [], "peak_gb": 30, "needs_gb": 110})
        self.assertTrue(split.is_large(row))
        self.assertTrue(split.is_large(dict((f[0], f) for f in split.FAMILIES)["qwen38"]))

    def test_the_table_is_the_cmake_regexes_and_covers_every_group_once(self):
        names = [f[0] for f in split.FAMILIES] + [split.OTHER[0]]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(split.OTHER[2], ["*"])
        for f in split.FAMILIES:
            self.assertTrue(f[1] and (f[3] is None or isinstance(f[3], int)), f)

    def test_skipped_cases_are_read_once(self):
        text = "12: [  SKIPPED ] A.b (0 ms)\n[  SKIPPED ] 1 test, listed below:\n[  SKIPPED ] A.b\n"
        self.assertEqual(split.skipped_cases(text), ["A.b"])

    def test_absent_models_are_their_own_category(self):
        text = ("[ RUN      ] A.gone\nx.cc:5: Skipped\nmodel absent: published v1 artifact gemma3 is not in /s\n\n"
                "[  SKIPPED ] A.gone (0 ms)\n[ RUN      ] A.other\nx.cc:9: Skipped\nno device\n"
                "[  SKIPPED ] A.other (0 ms)\n[ RUN      ] A.bad\nx.cc:7: Failure\n[  FAILED  ] A.bad (3 ms)\n")
        self.assertEqual(split.absent_cases(text),
                         {"A.gone": ["model absent: published v1 artifact gemma3 is not in /s"]})

    def test_a_suite_skipped_by_return_code_completed(self):
        xml = ('<testsuite><testcase name="unit.A" status="notrun"><skipped message="SKIP_RETURN_CODE=77"/>'
               '</testcase><testcase name="unit.B" status="notrun"><skipped message="Disabled"/></testcase>'
               '</testsuite>')
        self.assertEqual(split.completed_suites(xml), {"unit.A"})

    def test_a_failed_list_write_on_the_second_host_kills_the_first_hosts_job(self):
        jobs = [split.Job("a", "t-a", ["dsv4"], ["unit.Dsv4EngineTarget"], 600.0, ["--gpu"]),
                split.Job("b", "t-b", ["qwen38"], ["unit.Qwen38EngineServingGpu"], 600.0, ["--gpu"])]
        calls = []

        def fake_ssh(host, script, check=True):
            calls.append((host, script))
            if host == "b" and script.startswith("mkdir"):
                if check:
                    raise split.SetupError("b: mkdir failed")
            return mock.Mock(returncode=0, stdout="", stderr="")

        args = argparse.Namespace(cls="gpu", timeout=None, dry_run=False, name="t", tree="~/src/x")
        with mock.patch.object(split, "ssh", side_effect=fake_ssh), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertFalse(split.start_or_kill(jobs, args, []))
        started = [c for c in calls if "spark-job start" in c[1]]
        self.assertEqual([h for h, _ in started], ["a"])
        self.assertIn('-C "$PWD" --owner "$PWD"/t-a --name t-a --timeout 3600', started[0][1])
        self.assertIn("--output-junit", started[0][1])
        self.assertIn("LLMP_CTEST_TIMEOUT=2400 ~/.local/bin/mise run test -- spark-native --no-build -- --tests-from-file",
                      started[0][1])
        self.assertNotIn("--locked", started[0][1])
        self.assertIn(("a", "~/.local/bin/spark-job kill t-a"), calls)

    def test_timeouts_scale_with_the_share(self):
        self.assertEqual(split.share_timeout(600), 3600)
        self.assertEqual(split.share_timeout(3300), 7200)

    def test_summary_fails_when_selected_suite_did_not_run(self):
        job = split.Job("spark", "m-spark-dsv4", ["dsv4"],
                        ["unit.Dsv4EngineTarget", "unit.Dsv4EngineDspark"], 60.0, ["--gpu"])

        def run_summary(xml: str):
            def fake_ssh(host, script, check=True):
                if ".xml" in script:
                    return mock.Mock(returncode=0, stdout=xml, stderr="")
                return mock.Mock(returncode=0, stdout="100% tests passed, 0 tests failed out of 1\n", stderr="")

            with mock.patch.object(split, "wait_job", return_value=mock.Mock(returncode=0, stdout="", stderr="")), \
                    mock.patch.object(split, "job_status", return_value={"log": "/tmp/j.log"}), \
                    mock.patch.object(split, "ssh", side_effect=fake_ssh):
                return split.summary(job, "~/src/x")

        # Missing one selected suite completely -> must fail, never "done".
        partial_xml = '<testsuite tests="1"><testcase name="unit.Dsv4EngineTarget" status="run"/></testsuite>'
        state, text = run_summary(partial_xml)
        self.assertEqual(state, "failed")
        self.assertIn("unit.Dsv4EngineDspark", text)

        # Second suite present with status="notrun" -> must fail.
        notrun_xml = ('<testsuite tests="2">'
                      '<testcase name="unit.Dsv4EngineTarget" status="run"/>'
                      '<testcase name="unit.Dsv4EngineDspark" status="notrun"/>'
                      '</testsuite>')
        state2, text2 = run_summary(notrun_xml)
        self.assertEqual(state2, "failed")
        self.assertIn("unit.Dsv4EngineDspark", text2)

        # Both selected suites ran -> "done".
        full_xml = ('<testsuite tests="2">'
                    '<testcase name="unit.Dsv4EngineTarget" status="run"/>'
                    '<testcase name="unit.Dsv4EngineDspark" status="run"/>'
                    '</testsuite>')
        state3, _ = run_summary(full_xml)
        self.assertEqual(state3, "done")

    def test_measure_dry_run_starts_no_jobs_and_writes_no_table(self):
        family = dict((f[0], f) for f in split.FAMILIES)["dsv4"]
        shares = {"spark": [(family, ["unit.Dsv4EngineTarget"], 120.0)]}
        args = argparse.Namespace(
            name="meas", tree="~/src/x", timeout=None,
            exclusive=[], dry_run=True, write=True,
        )
        out = io.StringIO()
        with mock.patch.object(split, "start_job") as start_job, \
                mock.patch.object(split, "wait_job") as wait_job, \
                mock.patch.object(pathlib.Path, "write_text") as write_text, \
                redirect_stdout(out):
            rc = split.measure(shares, args, [])
        self.assertEqual(rc, 0)
        start_job.assert_not_called()
        wait_job.assert_not_called()
        write_text.assert_not_called()
        self.assertIn("meas-spark-dsv4", out.getvalue())
        self.assertIn("unit.Dsv4EngineTarget", out.getvalue())


class BuiltTree(unittest.TestCase):
    """check_built's remote script, run by a local shell against a fake tree and CTest."""

    def check(self, listing="Test #1: unit.A", missing=None, ctest_exit=0):
        with tempfile.TemporaryDirectory() as root:
            build = pathlib.Path(root) / "a tree" / "build" / "spark-native"
            build.mkdir(parents=True)
            ctest = pathlib.Path(root) / "ctest"
            ctest.write_text(f"#!/bin/sh\nprintf '%s\\n' '{listing}'\nexit {ctest_exit}\n")
            ctest.chmod(0o755)
            (build / "CMakeCache.txt").write_text(f"CMAKE_CTEST_COMMAND:INTERNAL={ctest}\n")
            (build / "CTestTestfile.cmake").touch()
            (build / "llmp-receipt.json").touch()
            if missing:
                (build / missing).unlink()

            def local_ssh(host, script, check=True):
                return subprocess.run(["sh", "-c", script], capture_output=True, text=True, check=True)

            with mock.patch.object(split, "ssh", side_effect=local_ssh):
                split.check_built("spark", os.path.join(root, "a tree"))

    def test_a_built_tree_passes(self):
        self.check()

    def test_an_unconfigured_tree_is_refused(self):
        for name in ("CMakeCache.txt", "CTestTestfile.cmake", "llmp-receipt.json"):
            with self.assertRaisesRegex(split.SetupError, f"no build/spark-native/{name}.*build the tree first"):
                self.check(missing=name)

    def test_an_unbuilt_test_binary_is_refused(self):
        with self.assertRaisesRegex(split.SetupError, "import_test_NOT_BUILT.*build the tree first"):
            self.check(listing="Test #2: import_test_NOT_BUILT")

    def test_a_tree_ctest_cannot_read_is_refused(self):
        with self.assertRaisesRegex(split.SetupError, "ctest -N failed.*build the tree first"):
            self.check(ctest_exit=8)

    def test_an_unbuilt_host_stops_the_run_before_any_job(self):
        stderr = io.StringIO()
        with mock.patch.object(sys, "argv", ["models-split", "--tree", "~/src/x"]), \
                mock.patch.object(split, "check_built", side_effect=split.SetupError("spark: build the tree first")), \
                mock.patch.object(split, "list_tests") as list_tests, \
                mock.patch.object(split, "start_job") as start_job, redirect_stderr(stderr):
            self.assertEqual(split.main(), 2)
        list_tests.assert_not_called()
        start_job.assert_not_called()
        self.assertIn("build the tree first", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
