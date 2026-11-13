# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""tools/models-split: the family partition across hosts (no host is contacted)."""

import importlib.machinery
import importlib.util
import argparse
import io
import pathlib
import sys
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
        with self.assertRaises(split.SetupError):
            split.partition(["unit.Dsv4EngineTarget"], ["a"], known, {"a": ALL - {"deepseek"}}, {})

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

    def test_only_measured_shares_run_functional(self):
        family = dict((f[0], f) for f in split.FAMILIES)
        share = lambda *names: [(family[n], [], 0.0) for n in names]
        self.assertEqual(split.job_flags(share("dsv4"), "functional"), ["--gpu"])
        self.assertEqual(split.job_flags(share("gemma23"), "functional"), ["--gpu"])  # unmeasured
        measured = [(("small", "", [], "20G"), [], 0.0), (("tiny", "", [], "4G"), [], 0.0)]
        self.assertEqual(split.job_flags(measured, "functional"), ["--gpu-functional", "--mem", "20G"])
        self.assertEqual(split.job_flags(measured, "gpu"), ["--gpu"])

    def test_skipped_cases_are_read_once(self):
        text = "12: [  SKIPPED ] A.b (0 ms)\n[  SKIPPED ] 1 test, listed below:\n[  SKIPPED ] A.b\n"
        self.assertEqual(split.skipped_cases(text), ["A.b"])

    def test_a_failed_list_write_on_the_second_host_kills_the_first_hosts_job(self):
        family = dict((f[0], f) for f in split.FAMILIES)
        shares = {"a": [(family["dsv4"], ["unit.Dsv4EngineTarget"], 600.0)],
                  "b": [(family["qwen38"], ["unit.Qwen38EngineServingGpu"], 600.0)]}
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
            self.assertIsNone(split.start_or_kill(shares, args, []))
        started = [c for c in calls if "spark-job start" in c[1]]
        self.assertEqual([h for h, _ in started], ["a"])
        self.assertIn('-C "$PWD" --name t-a --timeout 3600', started[0][1])
        self.assertIn(("a", "~/.local/bin/spark-job kill t-a"), calls)

    def test_timeouts_scale_with_the_share(self):
        self.assertEqual(split.share_timeout(600), 3600)
        self.assertEqual(split.share_timeout(3300), 7200)

    def test_sizes(self):
        self.assertEqual(split.size_of("110G"), 110 << 30)
        self.assertEqual(split.size_of("512M"), 512 << 20)


if __name__ == "__main__":
    unittest.main()
