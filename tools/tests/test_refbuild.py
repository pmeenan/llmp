# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/refbuild: one stored, checked export and build per commit, bounded retention."""

import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.dont_write_bytecode = True
TOOLS = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS))
import source_manifest as sm  # noqa: E402

loader = importlib.machinery.SourceFileLoader("refbuild", str(TOOLS / "refbuild"))
spec = importlib.util.spec_from_loader(loader.name, loader)
rb = importlib.util.module_from_spec(spec)
loader.exec_module(rb)

GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t", "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}

# The commit's own tools, faked: setup and build append their arguments to
# the log the test names, and build makes its build directory.
FAKE_SETUP = "import os, sys\nopen(os.environ['REFBUILD_LOG'], 'a').write('setup\\n')\n"
FAKE_BUILD = ("import os, pathlib, sys\n"
              "open(os.environ['REFBUILD_LOG'], 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
              "if os.environ.get('REFBUILD_FAIL'): sys.exit(2)\n"
              "pathlib.Path('build', sys.argv[2]).mkdir(parents=True, exist_ok=True)\n")


def git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True,
                          env=dict(os.environ, **GIT_ENV)).stdout.strip()


class Store(unittest.TestCase):
    def setUp(self):
        tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.dict(os.environ, GIT_ENV))
        self.log = tmp / "calls.log"
        self.enterContext(mock.patch.dict(os.environ, {"REFBUILD_LOG": str(self.log)}))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.enterContext(mock.patch.object(rb, "hold_prefix", return_value=[]))
        self.sdk_home = tmp / "sdk-home"
        self.enterContext(mock.patch.dict(os.environ, {"LLMP_SDK_HOME": str(self.sdk_home)}))
        self.repo = tmp / "repo"
        (self.repo / "tools").mkdir(parents=True)
        (self.repo / "tools/setup").write_text(FAKE_SETUP)
        (self.repo / "tools/build").write_text(FAKE_BUILD)
        (self.repo / "src.cc").write_text("int a;\n")
        os.symlink("src.cc", self.repo / "link")
        git(self.repo, "init", "-q")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "first")
        self.first = git(self.repo, "rev-parse", "HEAD")
        (self.repo / "src.cc").write_text("int b;\n")
        git(self.repo, "commit", "-q", "-am", "second")
        self.second = git(self.repo, "rev-parse", "HEAD")
        self.root = tmp / "store"

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []

    def build(self, ref, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rb.main(["--store", str(self.root), "build", ref, "--repo", str(self.repo), "--preset", "p", *args])
        return out.getvalue().strip().splitlines()[-1]

    def test_the_store_follows_the_sdk_cache_root(self):
        self.assertEqual(rb.store_root({"LLMP_CACHE_HOME": "/c", "XDG_CACHE_HOME": "/x", "HOME": "/h"}),
                         pathlib.Path("/c/refbuilds"))
        self.assertEqual(rb.store_root({"XDG_CACHE_HOME": "/x"}), pathlib.Path("/x/llmp/refbuilds"))
        with mock.patch.dict(os.environ, {"HOME": "/h"}):
            self.assertEqual(rb.store_root({}), pathlib.Path("/h/.cache/llmp/refbuilds"))
        with self.assertRaises(rb.RefbuildError):
            rb.store_root({"LLMP_CACHE_HOME": "relative"})
        for env, want in (({"LLMP_CACHE_HOME": "/c", "HOME": "/h"}, "/c/refbuilds"),
                          ({"XDG_CACHE_HOME": "/x", "HOME": "/h"}, "/x/llmp/refbuilds"),
                          ({"HOME": "/h"}, "/h/.cache/llmp/refbuilds")):
            got = subprocess.run(["sh", "-c", rb.REMOTE_STORE], env=env, capture_output=True, text=True).stdout
            self.assertEqual(got.strip(), want)

    def test_an_export_is_named_by_its_checked_digest_and_found_by_commit_or_digest(self):
        entry = rb.export_local(self.root, self.repo, self.first)
        digest = sm.digest(sm.commit_entries(self.repo, self.first))
        self.assertEqual(entry.id, digest[:rb.ID_LENGTH])
        self.assertEqual(sm.digest(sm.tree_entries(entry.src)), digest)
        self.assertTrue((entry.src / "link").is_symlink())
        data = entry.metadata()
        self.assertEqual((data["commit"], data["digest"], data["verified"]), (self.first, digest, True))
        self.assertEqual(rb.export_local(self.root, self.repo, self.first).dir, entry.dir)
        self.assertEqual(rb.find(self.root, self.first[:8]).dir, entry.dir)
        self.assertEqual(rb.find(self.root, digest[:10]).dir, entry.dir)
        self.assertIsNone(rb.find(self.root, self.second[:8]))
        self.assertIsNone(rb.find(self.root, "main"))
        self.assertEqual(list(self.root.glob(".incoming-*")), [])

    def test_a_commit_is_built_once_and_reused(self):
        first = self.build(self.first[:9])
        entry = rb.find(self.root, self.first)
        self.assertEqual(first, str(entry.build_dir("p")))
        self.assertEqual(self.calls(), ["setup", "build p --locked"])
        self.assertEqual(self.build(self.first), first)
        self.assertEqual(self.calls(), ["setup", "build p --locked"], "a stored build is not rebuilt")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rb.main(["--store", str(self.root), "path", self.first[:7], "--preset", "p", "--repo", str(self.repo)])
        self.assertEqual(out.getvalue().strip(), first)
        record = entry.metadata()["builds"]["p"]
        self.assertEqual((record["locked"], record["targets"]), (True, ["all"]))
        self.assertNotEqual(self.build(self.second), first)

    def test_targets_accumulate_and_a_failed_build_is_not_recorded(self):
        self.build(self.first, "--target", "a")
        self.build(self.first, "--target", "a")
        self.build(self.first, "--target", "b", "a")
        self.assertEqual(self.calls(), ["setup", "build p --locked --target a",
                                        "setup", "build p --locked --target b a"])
        entry = rb.find(self.root, self.first)
        self.assertEqual(entry.metadata()["builds"]["p"]["targets"], ["a", "b"])
        with mock.patch.dict(os.environ, {"REFBUILD_FAIL": "1"}), self.assertRaises(rb.RefbuildError):
            self.build(self.second)
        self.assertNotIn("p", rb.find(self.root, self.second).metadata()["builds"])
        with self.assertRaisesRegex(rb.RefbuildError, "built --locked"):
            self.build(self.first, "--unlocked")

    def test_path_needs_a_build_and_an_unknown_ref_is_refused(self):
        rb.export_local(self.root, self.repo, self.first)
        with self.assertRaisesRegex(rb.RefbuildError, "no p build"):
            rb.main(["--store", str(self.root), "path", self.first, "--preset", "p", "--repo", str(self.repo)])
        with self.assertRaisesRegex(rb.RefbuildError, "not stored"):
            rb.main(["--store", str(self.root), "path", "deadbeef", "--preset", "p", "--repo", str(self.root)])

    def test_a_copied_export_is_checked_before_its_first_build(self):
        digest = sm.digest(sm.commit_entries(self.repo, self.first))
        entry = rb.Entry(self.root, digest[:rb.ID_LENGTH])
        entry.src.mkdir(parents=True)
        subprocess.run(f"git -C {self.repo} archive {self.first} | tar -x -C {entry.src}", shell=True, check=True)
        entry.write_metadata(rb.new_metadata(digest, self.first, verified=False))
        (entry.src / "src.cc").write_text("int changed;\n")
        with self.assertRaisesRegex(rb.RefbuildError, "incomplete or changed"):
            self.build(self.first)
        self.assertEqual(self.calls(), [])
        (entry.src / "src.cc").write_text("int a;\n")
        self.build(self.first)
        self.assertTrue(entry.metadata()["verified"])

    def test_gc_keeps_the_recent_and_the_busy(self):
        old = rb.export_local(self.root, self.repo, self.first)
        recent = rb.export_local(self.root, self.repo, self.second)
        day = 86400
        clock = time.time()
        os.utime(old.dir / rb.LAST_USED, (clock - 30 * day, clock - 30 * day))
        # Within the age bound everything stays; among the kept count too.
        self.assertEqual(rb.gc(self.root, keep=0, max_age_days=60, dry_run=False), [])
        self.assertEqual(rb.gc(self.root, keep=2, max_age_days=1, dry_run=True), [])
        with old.lock():
            self.assertEqual(rb.gc(self.root, keep=1, max_age_days=14, dry_run=False), [])
        self.assertEqual(rb.gc(self.root, keep=1, max_age_days=14, dry_run=True), [old.dir])
        self.assertTrue(old.dir.exists())
        self.assertEqual(rb.gc(self.root, keep=1, max_age_days=14, dry_run=False, spare=old.id), [])
        staging = self.root / ".incoming-stale"
        staging.mkdir()
        os.utime(staging, (clock - 2 * day, clock - 2 * day))
        self.assertEqual(rb.gc(self.root, keep=1, max_age_days=14, dry_run=False), [old.dir, staging])
        self.assertFalse(old.dir.exists())
        self.assertTrue(recent.dir.exists())
        self.assertFalse(staging.exists())

    def test_gc_bounds_the_stores_total_size_least_recently_used_first(self):
        old = rb.export_local(self.root, self.repo, self.first)
        recent = rb.export_local(self.root, self.repo, self.second)
        clock = time.time()
        os.utime(old.dir / rb.LAST_USED, (clock - 60, clock - 60))
        (recent.dir / "blob").write_bytes(b"x" * 300_000)
        (old.dir / "blob").write_bytes(b"x" * 300_000)
        self.assertEqual(rb.gc(self.root, keep=5, max_age_days=14, dry_run=True, max_total_gb=0.001), [])
        self.assertEqual(rb.gc(self.root, keep=5, max_age_days=14, dry_run=False, max_total_gb=0.0005),
                         [old.dir])
        self.assertEqual(rb.gc(self.root, keep=5, max_age_days=14, dry_run=False, max_total_gb=0,
                               spare=recent.id), [])
        self.assertTrue(recent.dir.exists())
        self.assertTrue(old.lock_path.exists(), "a lock file outlives its entry, so no waiter holds a stale inode")

    def test_gc_deletes_only_sdks_a_deleted_entrys_build_created(self):
        for name in ("made-by-old", "shared", "preexisting"):
            (self.sdk_home / name).mkdir(parents=True)
        old = rb.export_local(self.root, self.repo, self.first)
        recent = rb.export_local(self.root, self.repo, self.second)
        for entry, sdks in ((old, {"made-by-old": True, "shared": True, "preexisting": False}),
                            (recent, {"shared": False})):
            data = entry.metadata()
            data["sdks"] = sdks
            entry.write_metadata(data)
        clock = time.time()
        os.utime(old.dir / rb.LAST_USED, (clock - 30 * 86400, clock - 30 * 86400))
        self.assertEqual(rb.gc(self.root, keep=1, max_age_days=14, dry_run=False), [old.dir],
                         "SDKs stay without --sdks")
        old = rb.export_local(self.root, self.repo, self.first)
        data = old.metadata()
        data["sdks"] = {"made-by-old": True, "shared": True, "preexisting": False}
        old.write_metadata(data)
        os.utime(old.dir / rb.LAST_USED, (clock - 30 * 86400, clock - 30 * 86400))
        removed = rb.gc(self.root, keep=1, max_age_days=14, dry_run=False, sdks=True, home=self.sdk_home)
        self.assertEqual(removed, [old.dir, self.sdk_home / "made-by-old"])
        self.assertTrue((self.sdk_home / "shared").is_dir())
        self.assertTrue((self.sdk_home / "preexisting").is_dir())

    def test_a_build_records_the_sdk_it_configured_with(self):
        (self.sdk_home / "before").mkdir(parents=True)
        build = (FAKE_BUILD + "import os\n"
                 "home = os.environ['LLMP_SDK_HOME']\n"
                 "os.makedirs(os.path.join(home, 'made'), exist_ok=True)\n"
                 "open(os.path.join('build', sys.argv[2], 'CMakeCache.txt'), 'w')"
                 ".write('LLMP_SDK:PATH=' + os.path.join(home, 'made') + '\\n')\n")
        (self.repo / "tools/build").write_text(build)
        git(self.repo, "commit", "-q", "-am", "third")
        self.build("HEAD")
        entry = rb.find(self.root, git(self.repo, "rev-parse", "HEAD"))
        self.assertEqual(entry.metadata()["sdks"], {"made": True})

    def test_identical_sources_under_another_commit_are_found_by_either(self):
        entry = rb.export_local(self.root, self.repo, self.first)
        git(self.repo, "commit", "-q", "--allow-empty", "-m", "same tree")
        alias = git(self.repo, "rev-parse", "HEAD")
        (self.repo / "src.cc").write_text("int a;\n")
        git(self.repo, "commit", "-q", "-am", "back to the first tree")
        again = git(self.repo, "rev-parse", "HEAD")
        self.assertEqual(rb.export_local(self.root, self.repo, again).dir, entry.dir)
        self.assertEqual(rb.find(self.root, again[:9]).dir, entry.dir)
        self.assertIn(again, entry.metadata()["aliases"])
        del alias

    def test_symlinked_entries_are_not_the_stores(self):
        entry = rb.export_local(self.root, self.repo, self.first)
        elsewhere = self.root.parent / "elsewhere"
        os.rename(entry.dir, elsewhere)
        os.symlink(elsewhere, entry.dir)
        self.assertEqual(rb.entries(self.root), [])
        rb.gc(self.root, keep=0, max_age_days=0, dry_run=False)
        self.assertTrue(elsewhere.is_dir())


class Hold(unittest.TestCase):
    def test_a_workstation_build_takes_the_shared_hold(self):
        self.assertEqual(rb.hold_prefix("llmp: refbuild x", which=lambda _: "/bin/hostlock", arch="x86_64"),
                         ["hostlock", "shared", "--label", "llmp: refbuild x", "--"])
        self.assertEqual(rb.hold_prefix("l", which=lambda _: None, arch="x86_64"), [])
        self.assertEqual(rb.hold_prefix("l", which=lambda _: "/bin/hostlock", arch="aarch64"), [])


if __name__ == "__main__":
    unittest.main()
