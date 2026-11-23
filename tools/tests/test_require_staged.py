# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/require-staged."""

import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
import pathlib
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/require-staged"
loader = importlib.machinery.SourceFileLoader("require_staged", str(SCRIPT))
spec = importlib.util.spec_from_loader("require_staged", loader)
require_staged = importlib.util.module_from_spec(spec)
loader.exec_module(require_staged)


class RequireStagedTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dest = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, argv):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = require_staged.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def _write_staged(self, revision: str, files: dict[str, bytes], *, manifest_sizes=None):
        repo, _, commit = revision.partition("@")
        rev_dir = self.dest / f"{repo}@{commit[:8]}"
        rev_dir.mkdir(parents=True, exist_ok=True)
        entries = []
        for rel, data in files.items():
            path = rev_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            size = len(data) if manifest_sizes is None else manifest_sizes.get(rel, len(data))
            entries.append({"path": rel, "size": size})
        (rev_dir / require_staged.MANIFEST).write_text(json.dumps({"files": entries}))
        return rev_dir

    def test_valid_staged_revision_prints_directory(self):
        rev = "org/model@0123456789abcdef"
        rev_dir = self._write_staged(rev, {"config.json": b"{}", "weights.bin": b"12345"})
        code, out, err = self._run(
            [rev, "--dest", str(self.dest), "--file", "config.json", "--file", "weights.bin"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), str(rev_dir))
        self.assertEqual(err, "")

    def test_missing_revision_returns_2_with_stage_command(self):
        rev = "org/model@01234567"
        code, out, err = self._run([rev, "--dest", str(self.dest), "--file", "config.json"])
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("not staged on this host", err)
        self.assertIn("spark-job start --shared", err)
        self.assertIn(f"mise run stage -- {rev}", err)

    def test_missing_file_returns_2(self):
        rev = "org/model@01234567"
        self._write_staged(rev, {"config.json": b"{}"})
        code, out, err = self._run([rev, "--dest", str(self.dest), "--file", "missing.bin"])
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("missing.bin is not staged", err)

    def test_incomplete_file_size_mismatch_returns_2(self):
        rev = "org/model@01234567"
        self._write_staged(rev, {"config.json": b"{}"}, manifest_sizes={"config.json": 99})
        code, out, err = self._run([rev, "--dest", str(self.dest), "--file", "config.json"])
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("config.json is incomplete (2 of 99 bytes)", err)

    def test_corrupt_manifest_returns_2(self):
        rev = "org/model@01234567"
        rev_dir = self.dest / rev
        rev_dir.mkdir(parents=True)
        (rev_dir / require_staged.MANIFEST).write_text("{not json")
        code, out, err = self._run([rev, "--dest", str(self.dest)])
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("manifest is unreadable", err)

    def test_temp_marker_mtime_refreshed_on_success(self):
        rev = "org/model@01234567"
        rev_dir = self._write_staged(rev, {"config.json": b"{}"})
        marker = rev_dir / ".llmp-temp"
        marker.write_text("")
        old_time = 1_600_000_000
        os.utime(marker, (old_time, old_time))
        code, _, _ = self._run([rev, "--dest", str(self.dest), "--file", "config.json"])
        self.assertEqual(code, 0)
        self.assertGreater(marker.stat().st_mtime, old_time)

    def test_malformed_revision_exits_with_parser_error(self):
        for bad in ("no-at-sign", "missing-slash@01234567", "org/model@short"):
            with self.subTest(bad=bad):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
                    require_staged.main([bad, "--dest", str(self.dest)])
                self.assertEqual(ctx.exception.code, 2)
                self.assertIn("ORG/REPO@COMMIT", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
