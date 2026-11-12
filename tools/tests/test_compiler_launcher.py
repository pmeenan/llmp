# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The compiler launcher sdk.cmake generates: what of the caller's environment reaches ccache.

ccache's key omits most of the environment, so the launcher must drop
inherited CCACHE_* settings and compile uncached when a variable that
changes a compile but not its command line is set (D-132). The test runs
the launcher's template from sdk.cmake with a fake ccache that records how
it was called.
"""

import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
REPO = pathlib.Path(__file__).resolve().parents[2]
SDK_CMAKE = REPO / "cmake" / "toolchains" / "sdk.cmake"


def launcher_template() -> str:
    text = SDK_CMAKE.read_text()
    match = re.search(r"string\(CONFIGURE \[=\[\n(.*?)\]=\] _llmp_launcher @ONLY\)", text, re.S)
    assert match, "sdk.cmake's launcher template moved"
    return match.group(1)


class Launcher(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.record = self.tmp / "record"
        fake = self.tmp / "ccache"
        fake.write_text(f"#!/bin/sh\nenv | grep '^CCACHE_' | sort > {shlex.quote(str(self.record))}\nexec \"$@\"\n")
        fake.chmod(0o755)
        settings = " ".join(shlex.quote(s) for s in (
            "CCACHE_CONFIGPATH=/dev/null", f"CCACHE_DIR={self.tmp}/cache", "CCACHE_SLOPPINESS="))
        script = (launcher_template().replace("@LLMP_PROFILE@", "test")
                  .replace("@_llmp_ccache_quoted@", shlex.quote(str(fake)))
                  .replace("@_llmp_cache_dir_quoted@", shlex.quote(f"{self.tmp}/cache"))
                  .replace("@_llmp_cache_settings@", " " + settings))
        self.launcher = self.tmp / "compiler-launcher"
        self.launcher.write_text(script)
        self.launcher.chmod(0o755)

    def run_launcher(self, **env):
        clean = {k: v for k, v in os.environ.items()
                 if not k.startswith("CCACHE_") and k not in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS",
                                                                "CCC_OVERRIDE_OPTIONS")}
        self.record.unlink(missing_ok=True)
        result = subprocess.run([str(self.launcher), "sh", "-c", "echo compiled"], env=clean | env,
                                capture_output=True, text=True)
        self.assertEqual((result.returncode, result.stdout), (0, "compiled\n"), result.stderr)
        return self.record.read_text().splitlines() if self.record.exists() else None

    def test_inherited_ccache_settings_never_reach_the_key(self):
        seen = self.run_launcher(CCACHE_SLOPPINESS="time_macros", CCACHE_EXTRAFILES="/x",
                                 CCACHE_NOHASHDIR="1", CCACHE_RECACHE="1")
        self.assertIn("CCACHE_SLOPPINESS=", seen)
        self.assertIn("CCACHE_RECACHE=1", seen)
        self.assertFalse([line for line in seen if line.startswith(("CCACHE_EXTRAFILES", "CCACHE_NOHASHDIR"))])

    def test_flags_from_the_environment_compile_uncached(self):
        self.assertIsNotNone(self.run_launcher())
        for name in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "CCC_OVERRIDE_OPTIONS"):
            with self.subTest(name):
                self.assertIsNone(self.run_launcher(**{name: "-DX=1"}))
        self.assertIsNotNone(self.run_launcher(NVCC_APPEND_FLAGS=""))

    def test_an_unusable_cache_directory_compiles_uncached(self):
        (self.tmp / "cache").write_text("a file, not a directory")
        self.assertIsNone(self.run_launcher())


if __name__ == "__main__":
    unittest.main()
