# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/source_manifest.py: a commit and its checkout have one digest."""

import hashlib
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
TOOLS = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS))
import source_manifest as sm  # noqa: E402


def git(repo: pathlib.Path, *args: str) -> str:
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t", GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_SYSTEM="/dev/null")
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True, env=env).stdout.strip()


class Manifest(unittest.TestCase):
    def test_the_digest_is_sha256sum_of_the_sorted_listing(self):
        entries = {"b": "2" * 64, "a/x": "1" * 64}
        text = f"{'1' * 64}  a/x\n{'2' * 64}  b\n"
        self.assertEqual(sm.manifest_text(entries), text)
        self.assertEqual(sm.digest(entries), hashlib.sha256(text.encode()).hexdigest())

    def test_a_commit_and_its_copy_agree_and_build_outputs_do_not_count(self):
        with tempfile.TemporaryDirectory() as d:
            repo = pathlib.Path(d) / "repo"
            (repo / "src").mkdir(parents=True)
            (repo / "src/a.cc").write_text("int a;\n")
            (repo / "README.md").write_bytes(b"\xffbytes\n")
            os.symlink("src/a.cc", repo / "link")
            git(repo, "init", "-q")
            git(repo, "add", "-A")
            git(repo, "commit", "-q", "-m", "x")
            from_commit = sm.digest(sm.commit_entries(repo, "HEAD"))
            # What a sync excludes or a build adds is not source.
            (repo / "build").mkdir()
            (repo / "build/out.o").write_text("object")
            (repo / ".env").write_text("TOKEN=x")
            (repo / "src/__pycache__").mkdir()
            (repo / "src/__pycache__/m.pyc").write_text("c")
            self.assertEqual(sm.digest(sm.tree_entries(repo)), from_commit)
            (repo / "src/a.cc").write_text("int b;\n")
            self.assertNotEqual(sm.digest(sm.tree_entries(repo)), from_commit)


if __name__ == "__main__":
    unittest.main()
