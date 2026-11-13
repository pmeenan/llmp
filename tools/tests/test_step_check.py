# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""tools/step-check's jsonl, log and last-failed checks on small synthetic files."""

import contextlib
import importlib.machinery
import importlib.util
import io
import json
import pathlib
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
TOOL = pathlib.Path(__file__).resolve().parent.parent / "step-check"
loader = importlib.machinery.SourceFileLoader("step_check", str(TOOL))
spec = importlib.util.spec_from_loader("step_check", loader)
sc = importlib.util.module_from_spec(spec)
loader.exec_module(sc)


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = sc.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def write(self, name, text):
        path = self.dir / name
        path.write_text(text)
        return str(path)

    def jsonl(self, *records, raw=None):
        return self.write("r.jsonl", raw if raw is not None else
                          "".join(json.dumps(r) + "\n" for r in records))


class Jsonl(Case):
    def test_good_file(self):
        f = self.jsonl({"error": None, "problems": [], "x": 1.5, "metrics": {"a": 1, "b": 2.0}})
        self.assertEqual(run("jsonl", f, "--finite", "x", "--finite", "metrics.*",
                             "--no-key", "error", "--no-problems")[0], 0)

    def test_one_pretty_printed_object_is_one_record(self):
        f = self.write("p.json", json.dumps({"error": None, "metrics": {"a": 1}}, indent=1))
        self.assertEqual(run("jsonl", f, "--finite", "metrics.*", "--no-key", "error")[0], 0)
        f = self.write("q.json", json.dumps({"error": "x", "metrics": {"a": 1}}, indent=1))
        self.assertEqual(run("jsonl", f, "--no-key", "error")[0], 1)

    def test_missing_and_empty_files_fail(self):
        self.assertEqual(run("jsonl", str(self.dir / "none"))[0], 1)
        self.assertEqual(run("jsonl", self.write("e", ""))[0], 1)
        self.assertEqual(run("jsonl", self.write("b", "\n\n"))[0], 1)

    def test_min_lines(self):
        f = self.jsonl({"a": 1})
        self.assertEqual(run("jsonl", f, "--min-lines", "2")[0], 1)

    def test_unparseable_line(self):
        self.assertEqual(run("jsonl", self.jsonl(raw='{"a": 1}\n{oops\n'))[0], 1)
        self.assertEqual(run("jsonl", self.jsonl(raw='[1]\n'))[0], 1)

    def test_non_finite_values(self):
        for raw in ('{"x": NaN}\n', '{"x": Infinity}\n', '{"x": null}\n', '{"x": "1"}\n',
                    '{"x": true}\n', '{}\n'):
            with self.subTest(raw=raw):
                self.assertEqual(run("jsonl", self.jsonl(raw=raw), "--finite", "x")[0], 1)

    def test_nested_metrics(self):
        f = self.jsonl({"metrics": {"a": 1.0, "b": float("nan")}})
        code, _, err = run("jsonl", f, "--finite", "metrics.*")
        self.assertEqual(code, 1)
        self.assertIn("metrics.*", err)
        self.assertEqual(run("jsonl", f, "--finite", "metrics.a")[0], 0)
        self.assertEqual(run("jsonl", f, "--finite", "metrics.b")[0], 1)
        self.assertEqual(run("jsonl", f, "--finite", "metrics.zz")[0], 1)
        self.assertEqual(run("jsonl", self.jsonl({"metrics": {}}), "--finite", "metrics.*")[0], 1)

    def test_error_and_problems_only_when_asked(self):
        f = self.jsonl({"error": "boom", "problems": ["p"]})
        self.assertEqual(run("jsonl", f)[0], 0)
        self.assertEqual(run("jsonl", f, "--no-key", "error")[0], 1)
        self.assertEqual(run("jsonl", f, "--no-problems")[0], 1)
        self.assertEqual(run("jsonl", self.jsonl({"error": None, "problems": []}),
                             "--no-key", "error", "--no-problems")[0], 0)


class Log(Case):
    def test_default_patterns(self):
        for text in ("x FAILED y", "got non-finite logits", "Traceback (most recent",
                     "invalid_model_logits"):
            with self.subTest(text=text):
                self.assertEqual(run("log", self.write("l", f"ok\n{text}\n"))[0], 1)
        self.assertEqual(run("log", self.write("l", "all fine\n"))[0], 0)

    def test_extra_and_disabled_patterns(self):
        f = self.write("l", "warn: slow\nFAILED\n")
        self.assertEqual(run("log", f, "--no-default-patterns")[0], 0)
        self.assertEqual(run("log", f, "--no-default-patterns", "--fail-pattern", "slo+w")[0], 1)

    def test_missing_log(self):
        self.assertEqual(run("log", str(self.dir / "none"))[0], 1)


class LastFailed(Case):
    def test_record_then_order(self):
        out = str(self.dir / "out")
        self.assertEqual(run("last-failed", out, "--record", "c3", "c1")[0], 0)
        self.assertEqual((self.dir / "out" / "last-failed").read_text(), "c3\nc1\n")
        code, text, _ = run("last-failed", out, "--order", "c1", "c2", "c3", "c4")
        self.assertEqual((code, text.split()), (0, ["c3", "c1", "c2", "c4"]))

    def test_order_without_record_keeps_order(self):
        self.assertEqual(run("last-failed", str(self.dir), "--order", "b", "a")[1].split(),
                         ["b", "a"])

    def test_never_drops_a_case(self):
        out = str(self.dir)
        run("last-failed", out, "--record", "gone", "b")
        self.assertEqual(run("last-failed", out, "--order", "a", "b", "c")[1].split(),
                         ["b", "a", "c"])
        self.assertEqual(sc.order_cases(["a", "a", "b"], ["a"]), ["a", "a", "b"])

    def test_record_replaces_and_empty_clears(self):
        out = str(self.dir)
        run("last-failed", out, "--record", "x")
        run("last-failed", out, "--record")
        self.assertEqual(run("last-failed", out, "--order", "x", "y")[1].split(), ["x", "y"])


if __name__ == "__main__":
    unittest.main()
