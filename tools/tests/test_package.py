# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The package's documents and inventory (tools/llmp_package.py, D-074)."""

import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import unittest

TOOLS = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS))
import llmp_package as package  # noqa: E402
import llmp_sdk as sdklib  # noqa: E402
import llmp_sources as srclib  # noqa: E402


class Extract(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.dir.name)
        (self.root / "header.h").write_text(
            "/*\n * Copyright (c) 1994\n * Someone\n *\n * Permission granted.\n * As is.\n */\nint x;\n")

    def tearDown(self):
        self.dir.cleanup()

    def test_from_to_plus_and_comment_prefix(self):
        spec = {"file": "sdk:header.h", "from": "Copyright", "to": "Permission", "plus": 1}
        self.assertEqual(package.extract(spec, self.root), "Copyright (c) 1994\nSomeone\n\nPermission granted.\nAs is.\n")

    def test_whole_file(self):
        self.assertTrue(package.extract({"file": "sdk:header.h"}, self.root).startswith("/*\n"))

    def test_missing_markers_fail(self):
        with self.assertRaises(package.PackageError):
            package.extract({"file": "sdk:header.h", "from": "nowhere"}, self.root)
        with self.assertRaises(package.PackageError):
            package.extract({"file": "sdk:header.h", "from": "Copyright", "to": "nowhere"}, self.root)
        with self.assertRaises(package.PackageError):
            package.extract({"file": "sdk:header.h", "from": "As is", "plus": 5}, self.root)
        with self.assertRaises(package.PackageError):
            package.extract({"file": "elsewhere:header.h"}, self.root)

    def test_component_notice_lines(self):
        (self.root / "u.hpp").write_text("a\n\t\t// Copyright (c) 2008 Someone <x@y>\nb\n")
        self.assertEqual(package.component_notice(self.root, "u.hpp:2-2"), "Copyright (c) 2008 Someone <x@y>\n")
        self.assertEqual(srclib.notice_range("LICENSE"), ("LICENSE", None))
        self.assertEqual(srclib.notice_range("a/b.h:3-9"), ("a/b.h", (3, 9)))
        self.assertEqual(srclib.notice_range("a/b.h:9-3"), ("a/b.h:9-3", None))

    def test_native_sdk_notice_fallback_and_fail_closed(self):
        sdk = self.root / "native-sdk"
        host = self.root / "host"
        gcc_rel = "sysroot/aarch64-linux-gnu/opt/gcc/include/c++/16/bits/stl_vector.h"
        native_gcc = sdk / "gcc/aarch64-linux-gnu/include/c++/16/bits/stl_vector.h"
        native_gcc.parent.mkdir(parents=True)
        native_gcc.write_text("/* Copyright (c) 1994 native */\n")
        self.assertEqual(
            package.extract({"file": f"sdk:{gcc_rel}"}, sdk, host_root=host),
            "/* Copyright (c) 1994 native */\n",
        )
        # Native x86_64 SDK layout (no aarch64 gcc dir, only x86_64 gcc dir).
        native_gcc.unlink()
        x86_gcc = sdk / "gcc/x86_64-linux-gnu/include/c++/16/bits/stl_vector.h"
        x86_gcc.parent.mkdir(parents=True)
        x86_gcc.write_text("/* Copyright (c) 1994 x86-native */\n")
        self.assertEqual(
            package.extract({"file": f"sdk:{gcc_rel}"}, sdk, host_root=host),
            "/* Copyright (c) 1994 x86-native */\n",
        )
        # Cross sysroot copy takes precedence when present.
        cross_gcc = sdk / gcc_rel
        cross_gcc.parent.mkdir(parents=True)
        cross_gcc.write_text("/* Copyright (c) 1994 cross */\n")
        self.assertEqual(
            package.extract({"file": f"sdk:{gcc_rel}"}, sdk, host_root=host),
            "/* Copyright (c) 1994 cross */\n",
        )
        # Missing everywhere fails closed.
        cross_gcc.unlink()
        x86_gcc.unlink()
        with self.assertRaises(package.PackageError):
            package.extract({"file": f"sdk:{gcc_rel}"}, sdk, host_root=host)

        libc_rel = "sysroot/aarch64-linux-gnu/usr/share/doc/libc6/copyright"
        host_libc = host / "usr/share/doc/libc6/copyright"
        host_libc.parent.mkdir(parents=True)
        host_libc.write_text("All code incorporated from 4.4 BSD\nSUCH DAMAGE.\n")
        # With sysroot/ present (cross SDK), missing libc6/copyright fails closed (no host fallback).
        with self.assertRaises(package.PackageError):
            package.extract({"file": f"sdk:{libc_rel}"}, sdk, host_root=host)
        # On a native SDK (no sysroot/), falls back to host_root /usr/share/doc/libc6/copyright.
        shutil.rmtree(sdk / "sysroot")
        self.assertEqual(
            package.extract({"file": f"sdk:{libc_rel}", "from": "4.4 BSD", "to": "SUCH DAMAGE."},
                            sdk, host_root=host),
            "All code incorporated from 4.4 BSD\nSUCH DAMAGE.\n",
        )
        cross_libc = sdk / libc_rel
        cross_libc.parent.mkdir(parents=True)
        cross_libc.write_text("All code incorporated from 4.4 BSD cross\nSUCH DAMAGE.\n")
        self.assertIn(
            "cross",
            package.extract({"file": f"sdk:{libc_rel}", "from": "4.4 BSD", "to": "SUCH DAMAGE."},
                            sdk, host_root=host),
        )


class ReadDeb(unittest.TestCase):
    def deb(self, members: dict[str, bytes]) -> pathlib.Path:
        out = io.BytesIO()
        out.write(b"!<arch>\n")
        for name, data in members.items():
            out.write(f"{name:<16}{0:<12}{0:<6}{0:<6}{100644:<8}{len(data):<10}`\n".encode())
            out.write(data + (b"\n" if len(data) % 2 else b""))
        fd, name = tempfile.mkstemp(suffix=".deb")
        os.close(fd)
        path = pathlib.Path(name)
        path.write_bytes(out.getvalue())
        self.addCleanup(path.unlink)
        return path

    @staticmethod
    def tar(files: dict[str, bytes]) -> bytes:
        out = io.BytesIO()
        with tarfile.open(fileobj=out, mode="w:gz") as tar:
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        return out.getvalue()

    def test_members(self):
        path = self.deb({"debian-binary": b"2.0\n", "control.tar.gz": self.tar({"./control": b"Package: x\n"}),
                         "data.tar.gz": self.tar({"./usr/bin/x": b"binary"})})
        parts = package.read_deb(path)
        self.assertEqual(parts["control"]["control"][1], b"Package: x\n")
        self.assertEqual(parts["data"]["usr/bin/x"][1], b"binary")

    def test_not_a_package(self):
        with self.assertRaises(package.PackageError):
            package.read_deb(self.deb({"debian-binary": b"3.0\n"}))


class Binaries(unittest.TestCase):
    """What a packaged executable may need and where it may look (D-060, D-076)."""

    RUNTIME = "usr/libexec/llmp/llmp-runtime"

    def facts(self, needed, runpath=()):
        return {"needed": list(needed), "glibc": (2, 38), "runpath": list(runpath)}

    def test_plain_executables_need_no_run_path(self):
        self.assertIsNone(package.binary_problem("usr/bin/llmp", self.facts(["libc.so.6", "libcuda.so.1"])))
        self.assertIn("run path", package.binary_problem(
            "usr/bin/llmp", self.facts(["libc.so.6"], ["$ORIGIN/../../lib/llmp"])))
        self.assertIn("no dependency provides", package.binary_problem(
            "usr/bin/llmp", self.facts(["libstdc++.so.6"])))

    def test_only_the_runtime_finds_cublas_and_only_privately(self):
        cublas = ["libc.so.6", "libcuda.so.1", "libcublas.so.13", "libcublasLt.so.13"]
        self.assertIsNone(package.binary_problem(self.RUNTIME, self.facts(cublas, ["$ORIGIN/../../lib/llmp"])))
        self.assertIn("no run path", package.binary_problem(self.RUNTIME, self.facts(cublas)))
        self.assertIn("other than", package.binary_problem(self.RUNTIME, self.facts(cublas, ["/usr/local/cuda/lib64"])))
        self.assertIn("other than", package.binary_problem(
            self.RUNTIME, self.facts(cublas, ["$ORIGIN/../../lib/llmp", "/tmp"])))
        self.assertIn("only the runtime", package.binary_problem(
            "usr/bin/llmp", self.facts(cublas, ["$ORIGIN/../../lib/llmp"])))
        # A run path with nothing private to find is refused too.
        self.assertIn("run path", package.binary_problem(
            self.RUNTIME, self.facts(["libc.so.6"], ["$ORIGIN/../../lib/llmp"])))

    def test_ffmpeg_is_private_like_cublas(self):
        ffmpeg = ["libc.so.6", "libm.so.6", *package.FFMPEG_SONAMES]
        self.assertIsNone(package.binary_problem(self.RUNTIME, self.facts(ffmpeg, ["$ORIGIN/../../lib/llmp"])))
        self.assertIn("no run path", package.binary_problem(self.RUNTIME, self.facts(ffmpeg)))
        # The llmp command must not link them: it has no run path to find them.
        self.assertIn("only the runtime", package.binary_problem(
            "usr/bin/llmp", self.facts(ffmpeg, ["$ORIGIN/../../lib/llmp"])))
        self.assertIn("only the runtime", package.binary_problem("usr/bin/llmp", self.facts(ffmpeg)))

    def test_media_packages_list_ffmpeg(self):
        self.assertEqual(package.expected_files(False), package.expected_files(False, False))
        media = package.expected_files(False, True)
        self.assertEqual(set(media) - set(package.expected_files(False)),
                         {f"usr/lib/llmp/{s}" for s in package.FFMPEG_SONAMES})
        self.assertNotIn("usr/lib/llmp/libcublas.so.13", media)
        both = package.expected_files(True, True)
        self.assertEqual(both["usr/lib/llmp/libavcodec.so.63"], 0o644)
        self.assertEqual(both["usr/lib/llmp/libcublasLt.so.13"], 0o644)
        self.assertEqual(set(package.private_libraries(True, True)), set(package.PRIVATE_LIBRARIES))

    def test_pdf_packages_list_the_extractor(self):
        self.assertEqual(package.expected_files(True, True), package.expected_files(True, True, False))
        pdf = package.expected_files(False, False, True)
        self.assertEqual(set(pdf) - set(package.expected_files(False)), {"usr/libexec/llmp/llmp-pdf"})
        self.assertEqual(pdf["usr/libexec/llmp/llmp-pdf"], 0o755)
        self.assertEqual(package.executables_for(["media"]), package.EXECUTABLES)
        self.assertEqual(package.executables_for(["media", "pdf"])[-1], package.PDF_EXECUTABLE)
        # Static but for glibc: no private libraries, no run path.
        self.assertIsNone(package.binary_problem("usr/libexec/llmp/llmp-pdf", self.facts(["libc.so.6", "libm.so.6"])))
        self.assertIn("run path", package.binary_problem(
            "usr/libexec/llmp/llmp-pdf", self.facts(["libc.so.6"], ["$ORIGIN/../../lib/llmp"])))
        self.assertIn("only the runtime", package.binary_problem(
            "usr/libexec/llmp/llmp-pdf", self.facts(["libavcodec.so.63"], ["$ORIGIN/../../lib/llmp"])))
        self.assertIn("The FreeType Project (https://freetype.org).  All rights reserved.", package.FREETYPE_CREDIT)

    def test_cuda_packages_list_cublas(self):
        self.assertNotIn("usr/lib/llmp/libcublas.so.13", package.expected_files(False))
        cuda = package.expected_files(True)
        self.assertEqual(cuda["usr/lib/llmp/libcublas.so.13"], 0o644)
        self.assertEqual(cuda["usr/lib/llmp/libcublasLt.so.13"], 0o644)
        self.assertIn("cublas", package.CUDA_UNITS)
        units = dict(package.shipped_units(tomllib.loads(package.PROVENANCE.read_text()), True))
        self.assertIn("nvidia-cuda-eula", units["cublas"]["notices"])
        self.assertNotIn("cublas", dict(package.shipped_units(tomllib.loads(package.PROVENANCE.read_text()), False)))


class InTreeUnits(unittest.TestCase):
    """llmpalooza's files with third-party data are listed exactly when an executable is built from them (D-088)."""

    def test_listed_only_when_built_from(self):
        tables = (package.REPO / "src/tokenizer/unicode_data.cc").resolve()
        other = (package.REPO / "src/tokenizer/unicode.cc").resolve()
        self.assertEqual([name for name, _ in package.in_tree_units({tables, other})], ["unicode-data"])
        self.assertEqual(package.in_tree_units({other}), [])
        self.assertEqual(package.in_tree_units(set()), [])

    def test_records_match_the_files_and_notices(self):
        notices = tomllib.loads(package.PROVENANCE.read_text())["notices"]
        license_tag = "SPDX-" + "License-Identifier:"  # split, so REUSE does not read it as this file's tag
        for name, unit in package.IN_TREE_UNITS.items():
            with self.subTest(unit=name):
                self.assertIn(unit["notice"], notices)
                self.assertTrue((package.REPO / "LICENSES" / f"{unit['license']}.txt").is_file())
                for path in (*unit["files"], *unit.get("headers", ())):
                    header = (package.REPO / path).read_text(encoding="utf-8").splitlines()[:10]
                    declared = next(line.split(":", 1)[1].strip() for line in header if license_tag in line)
                    self.assertIn(unit["license"], declared.split(" AND "))

    def test_license_pointer_names_unicode(self):
        self.assertIn("THIRD-PARTY-NOTICES", package.license_pointer("Unicode-3.0"))
        self.assertNotIn("Unicode", package.license_pointer("MIT"))

    def test_license_pointer_never_empty_and_points_to_notices(self):
        for expr in ("BSD-3-Clause", "BSD-2-Clause", "FTL", "FTL AND MIT", "Zlib", "IJG", "MIT-CMU",
                     "ICU", "ISC", "BSL-1.0", "BSD-3-Clause AND LicenseRef-AGG-2.3",
                     "GPL-3.0-or-later WITH GCC-exception-3.1"):
            with self.subTest(expr=expr):
                body = package.license_pointer(expr)
                self.assertTrue(body.strip(), f"empty pointer for {expr}")
                for line in body.splitlines():
                    self.assertTrue(line.startswith(" "), f"unindented line for {expr}: {line!r}")
                if expr != "GPL-3.0-or-later WITH GCC-exception-3.1":
                    self.assertIn("/usr/share/doc/llmp/THIRD-PARTY-NOTICES", body)
        self.assertIn("LicenseRef-AGG-2.3", package.license_pointer("BSD-3-Clause AND LicenseRef-AGG-2.3"))
        self.assertIn("FTL", package.license_pointer("FTL AND MIT"))

    def test_extracted_licensing_infos_collects_product_and_unit_refs(self):
        infos = package.extracted_licensing_infos([
            "Apache-2.0",
            "BSD-3-Clause AND MIT AND LicenseRef-AGG-2.3",
            "LicenseRef-NVIDIA-CUDA-EULA",
            "LicenseRef-AGG-2.3",
        ])
        self.assertEqual([i["licenseId"] for i in infos],
                         ["LicenseRef-AGG-2.3", "LicenseRef-NVIDIA-CUDA-EULA"])
        for info in infos:
            self.assertIn("THIRD-PARTY-NOTICES", info["extractedText"])

    def test_repository_files_are_all_listed(self):
        package.check_in_tree_units()

    def test_unlisted_third_party_copyright_holder_fails_loudly(self):
        listed = next(iter(package.IN_TREE_UNITS.values()))["files"][0]
        mixed = "Apache-2.0 AND Unicode-3.0"
        root = self.tree({listed: mixed})
        lic_tag = "SPDX-" + "License-Identifier:"
        copy_tag = "SPDX-" + "FileCopyrightText:"
        # Core lock component holder (NVIDIA / CUTLASS BSD-3-Clause) is allowed unlisted.
        cutlass_ok = root / "src/a/cutlass_ok.cu"
        cutlass_ok.parent.mkdir(parents=True, exist_ok=True)
        cutlass_ok.write_text(f"// {copy_tag} 2026 llmpalooza contributors\n"
                              f"// {copy_tag} Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES\n"
                              f"// {lic_tag} BSD-3-Clause AND Apache-2.0\nint x;\n")
        package.check_in_tree_units(root)
        # Unlisted third-party holder (e.g. Tri Dao) under BSD-3-Clause must fail.
        unlisted_holder = root / "src/a/other_fa.cu"
        unlisted_holder.write_text(f"// {copy_tag} 2026 llmpalooza contributors\n"
                                   f"// {copy_tag} 2024 Tri Dao\n"
                                   f"// {lic_tag} BSD-3-Clause AND Apache-2.0\nint y;\n")
        with self.assertRaisesRegex(package.PackageError, "Tri Dao"):
            package.check_in_tree_units(root)
        unlisted_holder.unlink()
        # Core lock holder paired with a license that component does not declare must fail.
        wrong_lic = root / "src/a/wrong_lic.cu"
        wrong_lic.write_text(f"// {copy_tag} 2026 llmpalooza contributors\n"
                             f"// {copy_tag} Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES\n"
                             f"// {lic_tag} MIT AND Apache-2.0\nint z;\n")
        with self.assertRaisesRegex(package.PackageError, "NVIDIA"):
            package.check_in_tree_units(root)

    def tree(self, files: dict[str, str]) -> pathlib.Path:
        """A synthetic repository root holding files, each with a header declaring its license."""
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = pathlib.Path(scratch.name)
        license_tag = "SPDX-" + "License-Identifier:"  # split, so REUSE does not read it as this file's tag
        # Every unit's files (plus unit 0's headers; cases vary unit 0's files[0]), as the tree holds them.
        units = list(package.IN_TREE_UNITS.values())
        files = {**{path: f"Apache-2.0 AND {units[0]['license']}"
                    for path in units[0].get("headers", ())},
                 **{path: f"Apache-2.0 AND {unit['license']}" for unit in units[1:]
                    for path in (*unit["files"], *unit.get("headers", ()))},
                 **files}
        for path, expression in files.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(f"// {license_tag} {expression}\nint x;\n" if expression else "int x;\n")
        return root

    def test_unlisted_or_missing_data_fails_loudly(self):
        listed = next(iter(package.IN_TREE_UNITS.values()))["files"][0]
        mixed = "Apache-2.0 AND Unicode-3.0"
        package.check_in_tree_units(self.tree({listed: mixed, "src/a/b.cc": "Apache-2.0", "src/a/c.h": "Apache-2.0",
                                               "src/a/adapted.cu": "MIT AND Apache-2.0"}))  # a lock component's
        for files in ({listed: mixed, "src/tokenizer/renamed_data.cc": mixed},  # moved or copied tables
                      {listed: mixed, "src/a/other.cc": "Apache-2.0 AND CC-BY-4.0"},  # any other data license
                      # Admitted by D-091, but no lock component or shipped unit records them yet, so no notice
                      # would ship: a CUB-derived file waits for the cccl unit's record.
                      {listed: mixed, "src/a/sort.cu": "Apache-2.0 AND BSD-3-Clause AND BSL-1.0"},
                      {listed: mixed, "src/a/hash.cc": "Apache-2.0 AND ISC"},  # not Zlib: libjpeg-turbo records it
                      {listed: mixed, "src/a/gpl.cc": "Apache-2.0 AND GPL-2.0-only"},  # copyleft (D-080)
                      {listed: mixed, "src/a/lgpl.cc": "Apache-2.0 AND LGPL-2.1-only"},
                      {listed: mixed, "src/a/nc.cc": "Apache-2.0 AND CC-BY-NC-4.0"},  # non-commercial
                      {listed: mixed, "src/a/dsl.cc": "Apache-2.0 AND LicenseRef-NVIDIA-cutlass-dsl"},  # proprietary
                      {listed: mixed, "src/a/ref.cc": "MIT AND LicenseRef-unknown"},  # unknown terms
                      {listed: mixed, "src/tokenizer/unicode_data.inc": mixed},  # tables in an included file
                      {listed: mixed, "src/a/no_header.cc": None},
                      {"src/tokenizer/renamed_data.cc": mixed}):  # the listed file is gone
            with self.subTest(files=sorted(files)), self.assertRaises(package.PackageError):
                package.check_in_tree_units(self.tree(files))

    def sidecar_tree(self, expression="Apache-2.0"):
        listed = next(iter(package.IN_TREE_UNITS.values()))["files"][0]
        root = self.tree({listed: "Apache-2.0 AND Unicode-3.0"})
        data = root / "src/metadata.json"
        data.write_text('{"schema":1}\n')
        sidecar = pathlib.Path(str(data) + ".license")
        tag = "SPDX-" + "License-Identifier:"
        copyright_tag = "SPDX-" + "FileCopyrightText:"
        sidecar.write_text(f"{copyright_tag} 2026 llmpalooza contributors\n{tag} {expression}\n")
        return root, data, sidecar

    def test_json_uses_its_sidecar_and_remains_in_the_inventory(self):
        root, data, sidecar = self.sidecar_tree()
        self.assertEqual(package.declared_license(data), "Apache-2.0")
        self.assertEqual(package.declared_license(sidecar), "Apache-2.0")
        package.check_in_tree_units(root)
        sidecar.unlink()
        self.assertIsNone(package.declared_license(data))
        with self.assertRaises(package.PackageError):
            package.check_in_tree_units(root)

    def test_malformed_and_unrecorded_sidecars_are_refused(self):
        for expression in ("", "Apache-2.0 garbage", "LicenseRef-unknown"):
            with self.subTest(expression=expression):
                root, _, _ = self.sidecar_tree(expression)
                with self.assertRaises(package.PackageError):
                    package.check_in_tree_units(root)
        root, _, sidecar = self.sidecar_tree()
        sidecar.write_text("copyright only\n")
        with self.assertRaises(package.PackageError):
            package.check_in_tree_units(root)
        sidecar.write_bytes(b"\xff\n")
        with self.assertRaises(package.PackageError):
            package.check_in_tree_units(root)

    def test_conflicting_sidecar_declarations_are_refused(self):
        for padding in ("", "\n" * 12):
            with self.subTest(padding=len(padding)):
                root, _, sidecar = self.sidecar_tree()
                tag = "SPDX-" + "License-Identifier:"
                sidecar.write_text(sidecar.read_text() + padding + f"{tag} MIT\n")
                with self.assertRaisesRegex(package.PackageError, "conflicting"):
                    package.check_in_tree_units(root)
        root, data, _ = self.sidecar_tree()
        tag = "SPDX-" + "License-Identifier:"
        data.write_text(f"// {tag} MIT\n{{}}\n")
        with self.assertRaisesRegex(package.PackageError, "conflicting"):
            package.check_in_tree_units(root)

    def test_a_sidecar_cannot_rescue_code_without_an_embedded_header(self):
        root, data, sidecar = self.sidecar_tree()
        code = data.with_suffix(".cc")
        data.rename(code)
        sidecar.rename(pathlib.Path(str(code) + ".license"))
        with self.assertRaisesRegex(package.PackageError, "can hold a comment"):
            package.check_in_tree_units(root)

    def test_built_from_reads_ninja_and_fails_loudly(self):
        root = self.tree({})
        build = root / "build"
        build.mkdir()
        (build / "llmp-receipt.json").write_text(json.dumps({"modules": ["media", "pdf"]}))
        ninja = root / "ninja"
        ninja.write_text("#!/bin/sh\n[ \"$3 $4 $5 $6\" = \"-t inputs -0 -E\" ] || exit 2\n"
                         "printf '%s\\0' /abs/src/x.cc src/lib.a\n")
        ninja.chmod(0o755)
        self.assertEqual(package.built_from(build, ninja),
                         {pathlib.Path("/abs/src/x.cc"), (build / "src/lib.a").resolve()})
        ninja.write_text("#!/bin/sh\necho \"ninja: error: loading 'build.ninja'\" >&2\nexit 1\n")
        with self.assertRaisesRegex(package.PackageError, "build.ninja"):
            package.built_from(build, ninja)


class Provenance(unittest.TestCase):
    """Every shipped unit's notices can be extracted from this SDK and repository."""

    def test_every_notice_extracts(self):
        try:
            sdk = sdklib.load()
        except sdklib.SdkError as e:
            self.skipTest(str(e))
        if not (sdk.root / "sysroot").is_dir():
            self.skipTest(f"no SDK at {sdk.root}; run `mise run setup`")
        records = tomllib.loads(package.PROVENANCE.read_text())
        for name, notice in records["notices"].items():
            with self.subTest(notice=name):
                self.assertGreater(len(package.extract(notice["extract"], sdk.root)), 100)


class Purge(unittest.TestCase):
    """Run the real purge script with scratch paths and credential-command shims."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = pathlib.Path(self._tmp.name)
        self.data = self.root / "data"
        self.spill = self.data / "spill"
        (self.spill / "conversations" / "a").mkdir(parents=True)
        (self.spill / "conversations" / "a" / "record").write_text("tokens")
        (self.data / "models").mkdir()
        (self.data / "models" / "keep").write_text("model")
        self.victim = self.root / "victim"
        (self.victim / "conversations").mkdir(parents=True)
        (self.victim / "conversations" / "keep").write_text("protected")
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.marker = self.root / "credentials"
        runuser = self.bin / "runuser"
        runuser.write_text(f"#!{sys.executable}\n"
                           "import os, pathlib, subprocess, sys\n"
                           "assert sys.argv[1:5] == ['-u', 'llmp', '--', 'rm']\n"
                           "pathlib.Path(os.environ['PURGE_CREDENTIALS']).write_text('llmp')\n"
                           "env = dict(os.environ, PURGE_DROPPED='1')\n"
                           "sys.exit(subprocess.run(sys.argv[4:], env=env).returncode)\n")
        runuser.chmod(0o755)
        rm = self.bin / "rm"
        rm.write_text(f"#!{sys.executable}\n"
                      "import os, pathlib, subprocess, sys\n"
                      "if os.environ.get('PURGE_RACE') == '1':\n"
                      "    spill = pathlib.Path(os.environ['PURGE_SPILL'])\n"
                      "    spill.rename(spill.with_name('oldspill'))\n"
                      "    spill.symlink_to(os.environ['PURGE_VICTIM'], target_is_directory=True)\n"
                      "    if os.environ.get('PURGE_DROPPED') == '1':\n"
                      "        sys.exit(1)  # simulate the protected directory refusing this user\n"
                      "sys.exit(subprocess.run(['/bin/rm', *sys.argv[1:]]).returncode)\n")
        rm.chmod(0o755)
        source = (TOOLS.parent / "packaging" / "debian" / "postrm").read_text()
        source = source.replace("/var/lib/llmp", str(self.data))
        source = source.replace("/usr/sbin/runuser", str(runuser))
        source = source.replace("/run/systemd/system", str(self.root / "no-systemd"))
        source = source.replace("/usr/bin/deb-systemd-helper", str(self.root / "no-helper"))
        self.script = self.root / "postrm"
        self.script.write_text(source)
        self.env = dict(os.environ, DPKG_ROOT="", PATH=f"{self.bin}:{os.environ['PATH']}",
                        PURGE_CREDENTIALS=str(self.marker), PURGE_SPILL=str(self.spill),
                        PURGE_VICTIM=str(self.victim))

    def purge(self, race=False):
        return subprocess.run(["sh", str(self.script), "purge"],
                              env=dict(self.env, PURGE_RACE="1" if race else "0"),
                              capture_output=True, text=True, timeout=10)

    def test_default_conversations_deleted_as_service_user_only(self):
        result = self.purge()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.marker.read_text(), "llmp")
        self.assertFalse((self.spill / "conversations").exists())
        self.assertTrue((self.data / "models" / "keep").exists())
        self.assertTrue((self.victim / "conversations" / "keep").exists())

    def test_parent_link_swap_cannot_gain_root_deletion(self):
        # rm's shim swaps the owner-controlled parent after postrm's link checks.
        # A privileged rm deletes the victim; the credential shim refuses it.
        result = self.purge(race=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.marker.read_text(), "llmp")
        self.assertTrue((self.victim / "conversations" / "keep").exists())


class TarballAndChecksums(unittest.TestCase):
    """Self-contained relocatable tarballs and SHA256SUMS.txt (M3.11)."""

    def test_tarball_layout_preserves_origin_rpath_and_private_libs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            build = root / "build"
            doc = root / "doc"
            for rel in ("src/cli/llmp", "src/runtime/llmp-runtime", "src/artifact/llmp-verify",
                        "src/mcp/llmp-mcp",
                        "lib/llmp/libcublas.so.13", "lib/llmp/libcublasLt.so.13",
                        *(f"lib/llmp/{s}" for s in package.FFMPEG_SONAMES)):
                path = build / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f"bytes:{rel}".encode())
            doc.mkdir(parents=True)
            for name in ("copyright", "THIRD-PARTY-NOTICES", "llmp.spdx.json"):
                (doc / name).write_text(f"doc:{name}\n")
            receipt = {
                "target": "aarch64-linux-gnu",
                "cuda": True,
                "modules": ["media"],
                "version": {"product": "0.2.0-beta.1"},
            }
            (build / "llmp-receipt.json").write_text(json.dumps(receipt))
            out_dir = root / "out"
            tarball = package.build_tarball(build, out_dir, doc=doc)
            self.assertEqual(tarball.name, "llmp-0.2.0-beta.1-linux-arm64.tar.gz")
            stem = "llmp-0.2.0-beta.1-linux-arm64"
            with tarfile.open(tarball, "r:gz") as tar:
                members = {m.name: m for m in tar.getmembers()}
                self.assertIn(f"{stem}/bin/llmp", members)
                self.assertEqual(members[f"{stem}/bin/llmp"].mode, 0o755)
                self.assertIn(f"{stem}/libexec/llmp/llmp-runtime", members)
                self.assertIn(f"{stem}/libexec/llmp/llmp-mcp", members)
                self.assertEqual(members[f"{stem}/libexec/llmp/llmp-mcp"].mode, 0o755)
                self.assertIn("usr/libexec/llmp/llmp-mcp", package.EXPECTED_FILES)
                self.assertIn(f"{stem}/lib/llmp/libcublas.so.13", members)
                self.assertEqual(members[f"{stem}/lib/llmp/libcublas.so.13"].mode, 0o644)
                for soname in package.FFMPEG_SONAMES:
                    self.assertIn(f"{stem}/lib/llmp/{soname}", members)
                self.assertIn(f"{stem}/share/doc/llmp/llmp.spdx.json", members)
                self.assertIn(f"{stem}/share/man/man1/llmp.1", members)
                self.assertEqual(members[f"{stem}/share/man/man1/llmp.1"].mode, 0o644)
                self.assertEqual(
                    tar.extractfile(f"{stem}/share/man/man1/llmp.1").read(),
                    (TOOLS.parent / "packaging" / "llmp.1").read_bytes(),
                )
                self.assertIn(f"{stem}/lib/systemd/system/llmp-update.timer", members)
                self.assertEqual(members[f"{stem}/bin/llmp"].uid, 0)
                self.assertEqual(members[f"{stem}/bin/llmp"].mtime, 0)

            sums = package.write_sha256sums([tarball], out_dir / "SHA256SUMS.txt")
            line = sums.read_text().strip()
            self.assertTrue(line.endswith(f"  {tarball.name}"))
            self.assertEqual(len(line.split()[0]), 64)


class AptRepo(unittest.TestCase):
    """Signed and unsigned Debian/Ubuntu apt repository generation (tools/build_apt_repo.py)."""

    @staticmethod
    def _make_deb(path: pathlib.Path, pkg: str, ver: str, arch: str, extra: str = "") -> pathlib.Path:
        stage = path.parent / f"stage-{pkg}-{arch}-{ver}"
        (stage / "DEBIAN").mkdir(parents=True, exist_ok=True)
        (stage / "usr" / "bin").mkdir(parents=True, exist_ok=True)
        (stage / "usr" / "bin" / pkg).write_text("#!/bin/sh\n")
        (stage / "DEBIAN" / "control").write_text(
            f"Package: {pkg}\nVersion: {ver}\nArchitecture: {arch}\n"
            f"Maintainer: Test <t@llmp.invalid>\nDescription: test package{extra}\n"
        )
        subprocess.run(["dpkg-deb", "--root-owner-group", "--build", str(stage), str(path)],
                       check=True, capture_output=True)
        return path

    @unittest.skipUnless(os.path.exists("/usr/bin/dpkg-deb"), "needs dpkg-deb")
    def test_unsigned_repo_and_fail_closed(self):
        import build_apt_repo as aptrepo

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            arm_deb = self._make_deb(root / "llmp_0.2.0~beta.1-1_arm64.deb", "llmp", "0.2.0~beta.1-1", "arm64")
            amd_deb = self._make_deb(root / "llmp_0.2.0~beta.1-1_amd64.deb", "llmp", "0.2.0~beta.1-1", "amd64")

            with self.assertRaisesRegex(aptrepo.RepoError, "unsigned"):
                aptrepo.build_repo([arm_deb], root / "refused")

            out = root / "repo"
            release = aptrepo.build_repo([arm_deb, amd_deb], out, suite="beta", no_sign=True)
            self.assertEqual(release, out / "dists" / "beta" / "Release")
            self.assertTrue((out / "pool/main/l/llmp" / arm_deb.name).is_file())
            self.assertTrue((out / "pool/main/l/llmp" / amd_deb.name).is_file())
            for arch in ("arm64", "amd64"):
                pkgs = (out / f"dists/beta/main/binary-{arch}/Packages").read_text()
                self.assertIn(f"Architecture: {arch}", pkgs)
                self.assertIn("SHA256:", pkgs)
                self.assertTrue((out / f"dists/beta/main/binary-{arch}/Packages.gz").is_file())
            release_text = release.read_text()
            self.assertIn("Suite: beta", release_text)
            self.assertIn("Architectures: arm64 amd64", release_text)
            self.assertIn("main/binary-arm64/Packages", release_text)
            self.assertIn("main/binary-amd64/Packages.gz", release_text)

            conflict_deb = self._make_deb(
                root / "llmp_0.2.0~beta.1-1_arm64_conflict.deb", "llmp", "0.2.0~beta.1-1", "arm64", extra=" v2"
            )
            with self.assertRaisesRegex(aptrepo.RepoError, "conflicting duplicate"):
                aptrepo.build_repo([arm_deb, conflict_deb], root / "conflict-out", no_sign=True)

            second_deb = self._make_deb(
                root / "llmp-extra_0.2.0~beta.1-1_arm64.deb", "llmp-extra", "0.2.0~beta.1-1", "arm64"
            )
            multi_out = root / "multi-repo"
            aptrepo.build_repo([arm_deb, second_deb], multi_out, suite="beta", no_sign=True)
            multi_pkgs = (multi_out / "dists/beta/main/binary-arm64/Packages").read_text()
            stanzas = [s for s in multi_pkgs.rstrip("\n").split("\n\n") if s.strip()]
            self.assertEqual(len(stanzas), 2, f"expected 2 stanzas separated by blank line, got:\n{multi_pkgs!r}")
            self.assertIn("Package: llmp\n", stanzas[0])
            self.assertIn("Package: llmp-extra\n", stanzas[1])

    @unittest.skipUnless(os.path.exists("/usr/bin/dpkg-deb") and os.path.exists("/usr/bin/gpg"),
                         "needs dpkg-deb and gpg")
    def test_signed_repo_verifies_with_gpg(self):
        import build_apt_repo as aptrepo

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            gpghome = root / "gnupg"
            gpghome.mkdir(mode=0o700)
            env = dict(os.environ, GNUPGHOME=str(gpghome))
            batch = (
                "%no-protection\n"
                "Key-Type: eddsa\n"
                "Key-Curve: ed25519\n"
                "Name-Real: llmp test key\n"
                "Name-Email: test@llmp.invalid\n"
                "Expire-Date: 0\n"
                "%commit\n"
            )
            subprocess.run(["gpg", "--batch", "--gen-key"], input=batch, text=True,
                           env=env, check=True, capture_output=True)
            fpr = subprocess.run(
                ["gpg", "--batch", "--with-colons", "--list-keys", "test@llmp.invalid"],
                env=env, check=True, capture_output=True, text=True,
            ).stdout
            key_fpr = next(line.split(":")[9] for line in fpr.splitlines() if line.startswith("fpr:"))

            arm_deb = self._make_deb(root / "llmp_0.2.0~beta.1-1_arm64.deb", "llmp", "0.2.0~beta.1-1", "arm64")
            out = root / "repo"
            pubkey = out / "llmp-archive-keyring.asc"
            old_gnupghome = os.environ.get("GNUPGHOME")
            os.environ["GNUPGHOME"] = str(gpghome)
            try:
                release = aptrepo.build_repo([arm_deb], out, suite="beta", gpg_key=key_fpr, export_pubkey=pubkey)
            finally:
                if old_gnupghome is None:
                    os.environ.pop("GNUPGHOME", None)
                else:
                    os.environ["GNUPGHOME"] = old_gnupghome

            self.assertTrue(pubkey.is_file())
            self.assertTrue(release.with_name("Release.gpg").is_file())
            self.assertTrue(release.with_name("InRelease").is_file())
            verify_sig = subprocess.run(
                ["gpg", "--batch", "--verify", str(release.with_name("Release.gpg")), str(release)],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(verify_sig.returncode, 0, verify_sig.stderr)
            verify_in = subprocess.run(
                ["gpg", "--batch", "--verify", str(release.with_name("InRelease"))],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(verify_in.returncode, 0, verify_in.stderr)


class InstallScriptAndOci(unittest.TestCase):
    """scripts/install.sh, systemd update units, conffiles, and OCI seccomp profile (M3.11)."""

    def test_install_script_syntax_and_dry_run(self):
        script = TOOLS.parent / "scripts" / "install.sh"
        syntax = subprocess.run(["sh", "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(syntax.returncode, 0, syntax.stderr)
        dry = subprocess.run(
            ["sh", str(script), "--version", "v0.2.0-beta.1", "--dir", "/tmp/llmp-test", "--dry-run"],
            capture_output=True, text=True,
        )
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("llmp-0.2.0-beta.1-linux-", dry.stdout)
        self.assertIn("SHA256SUMS.txt", dry.stdout)
        self.assertIn("Install dir: /tmp/llmp-test", dry.stdout)

    def test_install_script_refuses_foreign_dir_and_resolves_relative_dir(self):
        script = TOOLS.parent / "scripts" / "install.sh"
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            foreign = root / "foreign"
            foreign.mkdir()
            sentinel = foreign / "important.txt"
            sentinel.write_text("keep me")
            bin_dir = root / "bin"
            refused = subprocess.run(
                ["sh", str(script), "--version", "v0.2.0-beta.1", "--dir", str(foreign),
                 "--bin-dir", str(bin_dir), "--skip-checksum"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("not an existing llmp installation", refused.stderr)
            self.assertTrue(sentinel.is_file())
            self.assertEqual(sentinel.read_text(), "keep me")

            # Build a fake release tarball and a curl shim to test relative --dir resolution & marker.
            payload_dir = root / "payload" / "llmp-0.2.0-beta.1-linux-amd64" / "bin"
            payload_dir.mkdir(parents=True)
            fake_bin = payload_dir / "llmp"
            fake_bin.write_text("#!/bin/sh\n")
            fake_bin.chmod(0o755)
            tar_path = root / "fake.tar.gz"
            with tarfile.open(tar_path, "w:gz") as tar:
                tar.add(root / "payload" / "llmp-0.2.0-beta.1-linux-amd64",
                        arcname="llmp-0.2.0-beta.1-linux-amd64")
            shim_dir = root / "shim"
            shim_dir.mkdir()
            curl_shim = shim_dir / "curl"
            curl_shim.write_text(
                "#!/bin/sh\n"
                "dest=''\n"
                "while [ \"$#\" -gt 0 ]; do\n"
                "  if [ \"$1\" = '-o' ]; then dest=\"$2\"; shift 2; else shift; fi\n"
                "done\n"
                f"cp {tar_path} \"$dest\"\n"
            )
            curl_shim.chmod(0o755)
            env = dict(os.environ, PATH=f"{shim_dir}:{os.environ['PATH']}")
            rel_dir = "rel-install"
            ok = subprocess.run(
                ["sh", str(script), "--version", "v0.2.0-beta.1", "--dir", rel_dir,
                 "--bin-dir", str(bin_dir), "--skip-checksum"],
                cwd=str(root), env=env, capture_output=True, text=True,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr + ok.stdout)
            installed = (root / rel_dir).resolve()
            self.assertTrue((installed / ".llmp-install-marker").is_file())
            link_target = os.readlink(bin_dir / "llmp")
            self.assertTrue(os.path.isabs(link_target), f"symlink target not absolute: {link_target}")
            self.assertEqual(link_target, str(installed / "bin" / "llmp"))

            # Reinstall into the marked directory succeeds.
            reinstall = subprocess.run(
                ["sh", str(script), "--version", "v0.2.0-beta.1", "--dir", rel_dir,
                 "--bin-dir", str(bin_dir), "--skip-checksum"],
                cwd=str(root), env=env, capture_output=True, text=True,
            )
            self.assertEqual(reinstall.returncode, 0, reinstall.stderr + reinstall.stdout)

    def test_seccomp_profile_allows_io_uring_and_defaults_to_errno(self):
        profile = json.loads((TOOLS.parent / "packaging" / "oci" / "llmp-seccomp.json").read_text())
        self.assertEqual(profile["defaultAction"], "SCMP_ACT_ERRNO")
        arches = {entry["architecture"] for entry in profile["archMap"]}
        self.assertIn("SCMP_ARCH_X86_64", arches)
        self.assertIn("SCMP_ARCH_AARCH64", arches)
        allowed = {
            name for rule in profile["syscalls"] if rule["action"] == "SCMP_ACT_ALLOW"
            for name in rule["names"]
        }
        for syscall in ("io_uring_setup", "io_uring_enter", "io_uring_register"):
            self.assertIn(syscall, allowed)

    def test_update_units_conffiles_and_prerm(self):
        service = (TOOLS.parent / "packaging" / "llmp-update.service").read_text()
        timer = (TOOLS.parent / "packaging" / "llmp-update.timer").read_text()
        conffiles = (TOOLS.parent / "packaging" / "debian" / "conffiles").read_text()
        prerm = (TOOLS.parent / "packaging" / "debian" / "prerm").read_text()
        self.assertIn("ConditionVirtualization=!container", service)
        self.assertIn("ExecStart=/usr/bin/llmp service update --auto", service)
        self.assertIn("ConditionVirtualization=!container", timer)
        self.assertIn("RandomizedDelaySec=6h", timer)
        self.assertIn("Persistent=true", timer)
        self.assertEqual(conffiles.strip(), "/etc/llmp/llmp.toml")
        self.assertIn("upgrade|deconfigure", prerm)
        self.assertIn("remove", prerm)


if __name__ == "__main__":
    unittest.main()
