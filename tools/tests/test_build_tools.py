# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/build, tools/run-target and the presets they rely on (no SDK needed)."""

import contextlib
import importlib.machinery
import io
import importlib.util
import json
import os
import pathlib
import shlex
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.dont_write_bytecode = True
TOOLS = pathlib.Path(__file__).resolve().parent.parent
REPO = TOOLS.parent


def load_script(name: str):
    loader = importlib.machinery.SourceFileLoader(name.replace("-", "_"), str(TOOLS / name))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


build = load_script("build")
run_target = load_script("run-target")
PRESETS = json.loads((REPO / "CMakePresets.json").read_text())


def inherited(kind: str, name: str, key: str, default=None):
    """A preset's value for key, following `inherits` as CMake does (single inheritance here)."""
    presets = {p["name"]: p for p in PRESETS[kind]}
    preset = presets[name]
    while key not in preset and "inherits" in preset:
        preset = presets[preset["inherits"]]
    return preset.get(key, default)


def cache_variable(name: str, variable: str):
    """A configure preset's value for one cache variable: CMake merges cacheVariables per variable."""
    presets = {p["name"]: p for p in PRESETS["configurePresets"]}
    preset = presets[name]
    while variable not in preset.get("cacheVariables", {}) and "inherits" in preset:
        preset = presets[preset["inherits"]]
    return preset.get("cacheVariables", {}).get(variable)


def environment(test_preset: str) -> dict:
    return inherited("testPresets", test_preset, "environment", {})


class Presets(unittest.TestCase):
    def test_driver_names_existing_presets(self):
        configure = {p["name"] for p in PRESETS["configurePresets"]}
        tests = {p["name"]: p for p in PRESETS["testPresets"]}
        self.assertEqual(set(build.configure_presets()),
                         {"native", "native-local", "cpu", "cross", "spark-native", "spark-local",
                          "cpu-asan", "cross-asan", "cross-tsan"})
        self.assertLessEqual(set(build.DEFAULT_PRESET.values()), configure)
        for preset, remote in build.REMOTE_TEST_PRESET.items():
            self.assertIn(preset, configure)
            self.assertEqual(tests[remote]["configurePreset"], preset)

    def test_every_visible_preset_has_a_toolchain_file_and_build_and_test_presets(self):
        builds = {p["name"] for p in PRESETS["buildPresets"]}
        tests = set(build.test_presets())
        for preset in PRESETS["configurePresets"]:
            if preset.get("hidden"):
                continue
            name = preset["name"]
            toolchain = inherited("configurePresets", name, "toolchainFile").replace("${sourceDir}", str(REPO))
            self.assertTrue(pathlib.Path(toolchain).is_file(), toolchain)
            self.assertIn(name, builds)
            if name == "cross-tsan":  # ThreadSanitizer is untested under qemu-user (D-061): Spark only
                self.assertIn(name, build.REMOTE_TEST_PRESET)
                self.assertNotIn(name, tests)
            else:
                self.assertIn(name, tests)

    def test_sanitizer_presets_and_their_run_time_options(self):
        sanitize = lambda name: cache_variable(name, "LLMP_SANITIZE")  # noqa: E731
        self.assertEqual(sanitize("cpu-asan"), "address;undefined")
        self.assertEqual(sanitize("cross-asan"), "address;undefined")
        self.assertEqual(sanitize("cross-tsan"), "thread")
        for name in ("native", "cpu", "cross", "spark-native"):
            self.assertIsNone(sanitize(name))
        for name in ("cpu-asan", "cross-asan", "cross-tsan"):
            self.assertEqual(inherited("configurePresets", name, "binaryDir"), "${sourceDir}/build/${presetName}")
        # Leak detection is on natively and on a Spark, off only under qemu-user (RE-014).
        self.assertEqual(environment("cpu-asan")["ASAN_OPTIONS"], "detect_leaks=1")
        self.assertEqual(environment("cross-asan")["ASAN_OPTIONS"], "detect_leaks=0")
        self.assertEqual(environment("cross-asan-remote")["ASAN_OPTIONS"], "detect_leaks=1")
        self.assertIn("halt_on_error=1", environment("cross-tsan-remote")["TSAN_OPTIONS"])
        for name in ("cpu-asan", "cross-asan", "cross-asan-remote"):
            self.assertEqual(environment(name)["UBSAN_OPTIONS"], "print_stacktrace=1")
        # Only the options run-target forwards reach a Spark.
        for name in ("cross-asan-remote", "cross-tsan-remote"):
            self.assertLessEqual(set(environment(name)), set(run_target.FORWARD_NAMES))

    def test_libstdcxx_assertions_in_the_test_presets_and_not_the_package(self):
        # D-083: the test and development presets, spark-native (D-084's per-slice
        # test build) included, check libstdc++'s preconditions; only the package's build (cross) does not.
        visible = {p["name"] for p in PRESETS["configurePresets"] if not p.get("hidden")}
        on = {n for n in visible if cache_variable(n, "LLMP_LIBSTDCXX_ASSERTIONS") == "ON"}
        self.assertEqual(on, {"native", "native-local", "cpu", "spark-native", "spark-local",
                              "cpu-asan", "cross-asan", "cross-tsan"})
        self.assertEqual(visible - on, {"cross"})
        for name in visible - on:
            self.assertIsNone(cache_variable(name, "LLMP_LIBSTDCXX_ASSERTIONS"), name)

    def test_build_dir_matches_the_presets_binary_dir(self):
        base = next(p for p in PRESETS["configurePresets"] if p["name"] == "base")
        self.assertEqual(base["binaryDir"], "${sourceDir}/build/${presetName}")
        self.assertEqual(build.build_dir("cross"), REPO / "build" / "cross")

    def test_only_presets_with_a_gb10_run_gpu_tests(self):
        tests = {p["name"]: p for p in PRESETS["testPresets"]}

        def excludes_gpu(name):
            preset = tests[name]
            while True:
                if "gpu" in preset.get("filter", {}).get("exclude", {}).get("label", ""):
                    return True
                if "inherits" not in preset:
                    return False
                preset = tests[preset["inherits"]]

        self.assertEqual({n for n in tests if not tests[n].get("hidden") and not excludes_gpu(n)},
                         {"cross-remote", "cross-asan-remote", "cross-tsan-remote", "spark-native",
                          "spark-local", "native-gpu", "native-local-gpu"})
        # native-gpu runs only the discrete GPU's tests, with the host's
        # driver rather than the stub (D-082).
        gpu = tests["native-gpu"]
        self.assertEqual(gpu["configurePreset"], "native")
        self.assertEqual(gpu["filter"], {"include": {"label": "^gpu-discrete$"}})
        self.assertNotIn("environment", gpu)
        self.assertEqual(gpu["inherits"], "base")


class ConfiguredSdk(unittest.TestCase):
    def test_reads_the_cached_sdk_and_tolerates_a_missing_cache(self):
        tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        original = build.build_dir
        self.addCleanup(setattr, build, "build_dir", original)
        build.build_dir = lambda preset: tmp / preset
        self.assertIsNone(build.configured_sdk("native"))
        (tmp / "native").mkdir()
        (tmp / "native" / "CMakeCache.txt").write_text("X:BOOL=ON\nLLMP_SDK:PATH=/sdk/a\n")
        self.assertEqual(build.configured_sdk("native"), "/sdk/a")


class CtestArgs(unittest.TestCase):
    def test_arguments_after_the_separator_go_to_ctest(self):
        self.assertEqual(build.split_ctest_args(["test", "cross", "--", "-R", "x"]),
                         (["test", "cross"], ["-R", "x"]))
        self.assertEqual(build.split_ctest_args(["test"]), (["test"], []))


class CtestExclusions(unittest.TestCase):
    SDK = types.SimpleNamespace(root=pathlib.Path("/sdk"))

    def setUp(self):
        # spark-job sets it for every step; these tests name it themselves.
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("LLMP_CTEST_TIMEOUT", None)

    def test_a_per_test_timeout_from_the_environment_unless_the_caller_gives_one(self):
        os.environ["LLMP_CTEST_TIMEOUT"] = "900"
        captured, _ = self.invoke(["-R", "unit"])
        self.assertEqual(captured["command"][5:], ["--timeout", "900", "-R", "unit"])
        captured, _ = self.invoke(["--timeout", "30", "-R", "unit"])
        self.assertEqual(captured["command"][5:], ["--timeout", "30", "-R", "unit"])
        captured, _ = self.invoke(["-LE", "models|timing"], ["unit.timed"])
        self.assertEqual(captured["command"][5:7], ["--timeout", "900"])
        os.environ["LLMP_CTEST_TIMEOUT"] = "soon"
        with self.assertRaises(build.SdkError):
            self.invoke(["-R", "unit"])

    def invoke(self, args, names=(), *, code=0, report=None, reports=None):
        result = subprocess.CompletedProcess([], code, report if report is not None else
                                             json.dumps({"tests": [{"name": n} for n in names]}),
                                             "discovery failed" if code else "")
        captured = {}

        def run(command, env):
            captured.update(command=command, env=env)
            if "--exclude-from-file" in command:
                path = pathlib.Path(command[command.index("--exclude-from-file") + 1])
                captured.update(excluded=path.read_text(), path=path)

        results = ([subprocess.CompletedProcess([], 0, json.dumps({"tests": [{"name": n} for n in ns]}), "")
                    for ns in reports] if reports is not None else None)
        with mock.patch.object(build.subprocess, "run", return_value=result, side_effect=results) as discover, \
                mock.patch.object(build, "run", side_effect=run):
            build.run_ctest(self.SDK, "native", 8, args, {"LLMP_SDK": "/sdk"})
        return captured, discover

    def test_materializes_caller_exclusions_preserving_the_preset_and_environment(self):
        captured, discovery = self.invoke(["-LE", "models|timing", "-R", "unit"], ["unit.timed"])
        self.assertEqual(captured["excluded"], "unit.timed\n")
        self.assertEqual(captured["command"][:7],
                         [self.SDK.root / "bin/ctest", "--preset", "native", "--parallel", 8, "-R", "unit"])
        command = discovery.call_args.args[0]
        self.assertIn("--label-regex", command)
        self.assertIn("models|timing", command)
        self.assertIn("-FA", command)
        self.assertEqual(discovery.call_args.kwargs["env"], captured["env"])
        self.assertEqual(discovery.call_args.kwargs["cwd"], REPO)
        self.assertFalse(captured["path"].exists())

    def test_delegates_file_paths_and_last_file_semantics_and_repeated_labels_to_ctest(self):
        captured, discovery = self.invoke(
            ["--exclude-from-file", "first", "--exclude-from-file=last", "--label-exclude=timing", "-LEmodels"],
            reports=[["both.labels"], ["both.labels", "plain", "file.excluded"], ["both.labels", "plain"]])
        self.assertEqual(captured["excluded"], "both.labels\nfile.excluded\n")
        self.assertEqual(discovery.call_args_list[0].args[0][-4:],
                         ["--label-regex", "timing", "--label-regex", "models"])
        self.assertEqual(discovery.call_args_list[-1].args[0][-2:], ["--exclude-from-file", "last"])

    def test_preserves_tree_and_configuration_and_arguments_after_separator(self):
        args = ["--test-dir", "/other", "--preset=cpu", "-CDebug", "--build-config", "Release",
                "--presets-file=custom.json", "-LE", "timing", "--", "--label-exclude", "test-argument"]
        captured, discovery = self.invoke(args)
        command = discovery.call_args.args[0]
        self.assertEqual(command[3:10], args[:7])
        self.assertNotIn("test-argument", command)
        self.assertEqual(captured["command"][-3:], args[-3:])

    def test_no_label_exclusion_and_explicit_rerun_keep_ctest_semantics(self):
        for args in (["-R", "unit", "--", "-LE", "test-argument"],
                     ["--rerun-failed", "-LE", "timing"]):
            captured, discovery = self.invoke(args)
            discovery.assert_not_called()
            self.assertEqual(captured["command"][5:], args)

    def test_unmatched_labels_still_preserve_preset(self):
        captured, _ = self.invoke(["-LE", "nothing"])
        self.assertEqual(captured["excluded"], "")
        self.assertEqual(captured["command"][1:3], ["--preset", "native"])

    def test_discovery_errors_and_malformed_reports_fail(self):
        for kwargs in ({"code": 1}, {"report": "bad json"}, {"report": "{}"},
                       {"names": ["bad\nname"]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(build.SdkError):
                self.invoke(["-LE", "timing"], **kwargs)

    def test_missing_arguments_fail(self):
        for args in (["-LE"], ["--label-exclude"], ["--test-dir"], ["--exclude-from-file"]):
            with self.subTest(args=args), self.assertRaises(build.SdkError):
                self.invoke(args)


class FailedCases(unittest.TestCase):
    LOG = ("4956: [  FAILED  ] Dsv4EngineTarget.ASmallPrefill (12 ms)\n"
           "[  FAILED  ] 2 tests, listed below:\n"
           "[  FAILED  ] Dsv4EngineTarget.ASmallPrefill\n"
           "[  FAILED  ] Qwen38/Runner.Accept/gguf, where GetParam() = 4-byte object\n"
           "12: [  SKIPPED ] Gemma.NoCheckpoint (0 ms)\n")

    def run_with_log(self, text, *, fails, stale=False):
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = pathlib.Path(tmp) / "Testing" / "Temporary"
            log_dir.mkdir(parents=True)
            path = log_dir / "LastTest.log"
            path.write_text(text)
            if stale:
                os.utime(path, (1, 1))
            logged = []
            with mock.patch.object(build, "test_build_dir", return_value=pathlib.Path(tmp)), \
                    mock.patch.object(build, "run", side_effect=SystemExit(8) if fails else None), \
                    mock.patch.object(build, "log", side_effect=logged.append):
                if fails:
                    with self.assertRaises(SystemExit):
                        build.run_tests(["ctest"], {}, "spark-native")
                else:
                    build.run_tests(["ctest"], {}, "spark-native")
        return logged

    def test_a_failed_run_names_its_failed_and_skipped_cases_once(self):
        self.assertEqual(self.run_with_log(self.LOG, fails=True),
                         ["failed cases: Dsv4EngineTarget.ASmallPrefill, Qwen38/Runner.Accept/gguf",
                          "skipped cases: Gemma.NoCheckpoint"])

    def test_a_passing_run_still_names_skipped_cases(self):
        self.assertEqual(self.run_with_log("[  SKIPPED ] Gemma.NoCheckpoint\n", fails=False),
                         ["skipped cases: Gemma.NoCheckpoint"])

    def test_a_log_older_than_the_run_is_ignored(self):
        self.assertEqual(self.run_with_log(self.LOG, fails=True, stale=True), [])

    def test_test_presets_read_their_configure_presets_build_directory(self):
        self.assertEqual(build.test_build_dir("native-gpu"), build.build_dir("native"))
        self.assertEqual(build.test_build_dir("spark-native"), build.build_dir("spark-native"))


class ConfigureArgs(unittest.TestCase):
    SDK = types.SimpleNamespace(root=pathlib.Path("/sdk"))

    def test_locked_selects_the_default_modules_from_locked_sources(self):
        self.assertEqual(build.configure_args(self.SDK, "cpu", False, True),
                         ["--preset", "cpu", "-DLLMP_SDK=/sdk", "-DLLMP_REQUIRE_LOCKED_SOURCES=ON",
                          "-DLLMP_MODULES=default"])

    def test_locked_modules_can_name_the_core_profile(self):
        self.assertEqual(build.configure_args(self.SDK, "cpu", False, True, ""),
                         ["--preset", "cpu", "-DLLMP_SDK=/sdk", "-DLLMP_REQUIRE_LOCKED_SOURCES=ON",
                          "-DLLMP_MODULES="])
        self.assertEqual(build.configure_args(self.SDK, "cpu", False, True, "media")[-1], "-DLLMP_MODULES=media")

    def test_unlocked_clears_a_previous_checks_setting_and_keeps_modules(self):
        args = build.configure_args(self.SDK, "cpu", True, False)
        self.assertEqual(args, ["--preset", "cpu", "-DLLMP_SDK=/sdk", "-DLLMP_REQUIRE_LOCKED_SOURCES=OFF",
                                "--fresh"])


class HostCompilerChange(unittest.TestCase):
    SDK = types.SimpleNamespace(root=pathlib.Path("/sdk"), arch="aarch64")

    def configure(self, marker_after_first: bool, fresh: bool = False):
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "build" / "native"

            def run(cmd, env=None):
                calls.append([str(c) for c in cmd])
                if len(calls) == 1 and cmd[1] != "--build" and marker_after_first:
                    (out / "toolchain").mkdir(parents=True, exist_ok=True)
                    (out / "toolchain" / "needs-fresh").write_text("/new\n")
                    raise SystemExit(1)

            with mock.patch.object(build, "build_dir", return_value=out), \
                    mock.patch.object(build, "configured_sdk", return_value=None), \
                    mock.patch.object(build, "sdk_env", return_value={}), \
                    mock.patch.object(build, "run", side_effect=run), \
                    contextlib.redirect_stdout(io.StringIO()):
                build.build(self.SDK, "native", fresh)
        return calls

    def test_a_changed_cuda_host_compiler_configures_afresh_once(self):
        calls = self.configure(marker_after_first=True)
        self.assertEqual(len(calls), 3)
        self.assertNotIn("--fresh", calls[0])
        self.assertIn("--fresh", calls[1])
        self.assertEqual(calls[2][1], "--build")

    def test_any_other_configure_failure_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp)
            with mock.patch.object(build, "build_dir", return_value=out), \
                    mock.patch.object(build, "configured_sdk", return_value=None), \
                    mock.patch.object(build, "sdk_env", return_value={}), \
                    mock.patch.object(build, "run", side_effect=SystemExit(1)) as run, \
                    self.assertRaises(SystemExit):
                build.build(self.SDK, "native", False)
            self.assertEqual(run.call_count, 1)


class HostLimits(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = pathlib.Path(tmp.name)
        self.out = self.home / "build"

    def build(self, arch="x86_64", preset="native", fresh=False, **environ):
        """(configure command, build command, build environment) of one build()."""
        sdk = types.SimpleNamespace(root=pathlib.Path("/sdk"), arch=arch)
        calls = []
        with mock.patch.dict(os.environ, {"HOME": str(self.home)} | environ, clear=True), \
                mock.patch.object(build, "build_dir", return_value=self.out), \
                mock.patch.object(build, "run", side_effect=lambda cmd, env: calls.append(
                    ([str(c) for c in cmd], env))), \
                contextlib.redirect_stdout(io.StringIO()):
            build.build(sdk, preset, fresh)
        (configure, _), (command, env) = calls
        return configure, command, env

    def cache(self, value):
        self.out.mkdir(exist_ok=True)
        (self.out / "CMakeCache.txt").write_text(f"LLMP_CUDA_THREADS:STRING={value}\n")

    def test_workstation_defaults(self):
        for preset in ("native", "cross", "cross-asan"):
            with self.subTest(preset=preset):
                configure, command, env = self.build(preset=preset)
                self.assertIn("-DLLMP_CUDA_THREADS=1", configure)
                self.assertEqual(command[-2:], ["--parallel", "8"])
                self.assertEqual(env["TMPDIR"], str(self.home / "llmp-scratch" / "tmp"))
                self.assertTrue(pathlib.Path(env["TMPDIR"]).is_dir())

    def test_spark_defaults(self):
        with mock.patch.object(build, "host_ram_gib", return_value=128.0):
            configure, command, env = self.build(arch="aarch64", preset="spark-native")
        self.assertIn("-DLLMP_CUDA_THREADS=2", configure)
        self.assertNotIn("--parallel", command)
        self.assertNotIn("TMPDIR", env)

    def test_local_dev_presets_refused_for_package(self):
        sdk = types.SimpleNamespace(root=pathlib.Path("/sdk"), arch="x86_64")
        for preset in ("native-local", "spark-local"):
            with self.assertRaisesRegex(build.SdkError, "GPU-agnostic"):
                build.package_preset(sdk, preset, None)

    def test_remote_ccache_is_opt_in_and_propagates_overrides_and_disable(self):
        configure, _, _ = self.build(preset="cpu")
        self.assertFalse([arg for arg in configure if arg.startswith("-DLLMP_COMPILER_CACHE_REMOTE=")])
        configure, _, _ = self.build(preset="cpu", LLMP_COMPILER_CACHE_REMOTE="file:///mnt/llm/llmp-ccache")
        self.assertIn("-DLLMP_COMPILER_CACHE_REMOTE=file:///mnt/llm/llmp-ccache", configure)
        configure, _, _ = self.build(preset="cpu", LLMP_COMPILER_CACHE_REMOTE="")
        self.assertIn("-DLLMP_COMPILER_CACHE_REMOTE=", configure)

    def test_package_configure_forces_universal_cuda_and_disables_remote_cache(self):
        sdk = types.SimpleNamespace(root=pathlib.Path("/sdk"), arch="x86_64")
        calls = []
        with mock.patch.dict(os.environ, {"HOME": str(self.home),
                                          "LLMP_COMPILER_CACHE_REMOTE": "file:///mnt/llm/llmp-ccache"},
                             clear=True), \
                mock.patch.object(build, "build_dir", return_value=self.out), \
                mock.patch.object(build, "run", side_effect=lambda cmd, env: calls.append([str(c) for c in cmd])), \
                contextlib.redirect_stdout(io.StringIO()):
            build.configure_build(sdk, "native", fresh=False, locked=True, for_package=True)
        configure = calls[0]
        self.assertIn("-DLLMP_CUDA_ARCHITECTURES=", configure)
        self.assertIn("-DLLMP_CUDA_PTX=AUTO", configure)
        self.assertIn("-DLLMP_COMPILER_CACHE_REMOTE=", configure)

    def test_legacy_relwithdebinfo_cache_migrates_once_to_line_tables(self):
        self.out.mkdir(exist_ok=True)
        (self.out / "CMakeCache.txt").write_text(
            "CMAKE_C_FLAGS_RELWITHDEBINFO:STRING=-O2 -g -DNDEBUG\n"
            "CMAKE_CXX_FLAGS_RELWITHDEBINFO:STRING=-O2 -g -DNDEBUG\n"
            "CMAKE_CUDA_FLAGS_RELWITHDEBINFO:STRING=-O2 -g -DNDEBUG\n"
        )
        configure, _, _ = self.build(preset="native")
        self.assertIn("-DCMAKE_CXX_FLAGS_RELWITHDEBINFO:STRING=-O2 -gline-tables-only -DNDEBUG", configure)
        self.assertIn("-DCMAKE_CUDA_FLAGS_RELWITHDEBINFO:STRING=-O2 -Xcompiler=-gline-tables-only -lineinfo -DNDEBUG",
                      configure)
        # Second configure does not re-pass the migration flags.
        configure2, _, _ = self.build(preset="native")
        self.assertFalse([a for a in configure2 if a.startswith("-DCMAKE_CXX_FLAGS_RELWITHDEBINFO")])

    def test_low_ram_arm64_limits_cuda(self):
        with mock.patch.object(build, "host_ram_gib", return_value=16.0):
            configure, command, env = self.build(arch="aarch64", preset="spark-native")
        self.assertIn("-DLLMP_CUDA_THREADS=1", configure)
        self.assertNotIn("--parallel", command)
        self.assertEqual(env["TMPDIR"], str(self.home / "llmp-scratch" / "tmp"))

    def test_cpu_presets_get_jobs_only(self):
        for preset in ("cpu", "cpu-asan"):
            configure, command, env = self.build(preset=preset)
            self.assertNotIn("-DLLMP_CUDA_THREADS=1", configure)
            self.assertEqual(command[-2:], ["--parallel", "8"])
            self.assertNotIn("TMPDIR", env)

    def test_a_set_tmpdir_is_kept(self):
        self.assertEqual(self.build(TMPDIR="/elsewhere")[2]["TMPDIR"], "/elsewhere")

    def test_parallel_level_precedence(self):
        command = self.build(CMAKE_BUILD_PARALLEL_LEVEL="3")[1]
        self.assertNotIn("--parallel", command)
        command = self.build(CMAKE_BUILD_PARALLEL_LEVEL="3", LLMP_BUILD_JOBS="2")[1]
        self.assertEqual(command[-2:], ["--parallel", "2"])
        command = self.build(arch="aarch64", preset="spark-native", LLMP_BUILD_JOBS="9")[1]
        self.assertEqual(command[-2:], ["--parallel", "9"])

    def test_invalid_jobs_are_refused(self):
        for value in ("0", "-1", "many"):
            with self.assertRaisesRegex(build.SdkError, "LLMP_BUILD_JOBS"):
                self.build(LLMP_BUILD_JOBS=value)

    def test_an_existing_cache_with_the_old_default_is_migrated_once(self):
        self.cache("0")
        self.assertIn("-DLLMP_CUDA_THREADS=1", self.build()[0])
        # From then on 0 is the user's choice.
        self.assertNotIn("-DLLMP_CUDA_THREADS=1", self.build()[0])

    def test_an_explicit_cached_value_is_kept(self):
        self.cache("4")
        self.assertNotIn("-DLLMP_CUDA_THREADS=1", self.build()[0])
        self.cache("0")
        self.assertNotIn("-DLLMP_CUDA_THREADS=1", self.build()[0])

    def test_a_fresh_cache_gets_the_default_again(self):
        self.build()
        self.cache("0")
        self.assertIn("-DLLMP_CUDA_THREADS=1", self.build(fresh=True)[0])


class TestDriverEnvironment(unittest.TestCase):
    def run_driver(self, *args, preset="cross"):
        sdk = types.SimpleNamespace(root=pathlib.Path("/sdk"), arch="x86_64")
        ambient = {"LLMP_TARGET_HOST": "stale-host", "LLMP_TARGET_DIR": "/stale/build",
                   "LLMP_TARGET_SSH_CONTROL": "/stale/socket", "GTEST_FILTER": "Example.*"}
        out = tempfile.TemporaryDirectory()
        self.addCleanup(out.cleanup)
        with mock.patch.dict(os.environ, ambient | {"TMPDIR": out.name}), \
                mock.patch.object(build, "build_dir", return_value=pathlib.Path(out.name)), \
                mock.patch.object(sys, "argv", ["build", "test", preset, *args]), \
                mock.patch.object(build, "ready_sdk", return_value=sdk), \
                mock.patch.object(build, "configured_sdk", return_value=None), \
                mock.patch.object(build, "deploy", return_value="/new/build") as deploy, \
                mock.patch.object(build, "ssh_control_path", return_value=None), \
                mock.patch.object(build, "run") as run:
            self.assertEqual(build.main(), 0)
        return run.call_args_list, deploy

    def test_local_run_ignores_inherited_remote_controls(self):
        calls, deploy = self.run_driver()
        deploy.assert_not_called()
        self.assertEqual(calls[-1].args[0][1:3], ["--preset", "cross"])
        for call in calls:
            env = call.args[1]
            self.assertFalse(any(k.startswith("LLMP_TARGET_") for k in env))
            self.assertEqual(env["GTEST_FILTER"], "Example.*")

    def test_explicit_host_uses_only_the_new_deployment(self):
        calls, deploy = self.run_driver("--host", "new-host")
        self.assertEqual(deploy.call_args.args[2:], ("new-host", None))
        self.assertEqual(calls[-1].args[0][1:3], ["--preset", "cross-remote"])
        env = calls[-1].args[1]
        self.assertEqual(env["LLMP_TARGET_HOST"], "new-host")
        self.assertEqual(env["LLMP_TARGET_DIR"], "/new/build")
        self.assertNotIn("LLMP_TARGET_SSH_CONTROL", env)
        for call in calls[:-1]:
            self.assertNotIn("LLMP_TARGET_HOST", call.args[1])

    def test_sanitizer_cross_builds_use_their_remote_presets(self):
        for preset in ("cross-asan", "cross-tsan"):
            calls, _ = self.run_driver("--host", "new-host", "--locked", preset=preset)
            self.assertIn("-DLLMP_REQUIRE_LOCKED_SOURCES=ON", calls[0].args[0])
            self.assertEqual(calls[-1].args[0][1:3], ["--preset", f"{preset}-remote"])

    def test_gpu_runs_the_native_builds_discrete_gpu_tests_one_at_a_time(self):
        calls, deploy = self.run_driver("--gpu", preset="native")
        deploy.assert_not_called()
        self.assertEqual(calls[-1].args[0][1:5], ["--preset", "native-gpu", "--parallel", 1])

    def test_local_tests_run_the_hosts_job_count(self):
        with mock.patch.dict(os.environ, {"LLMP_BUILD_JOBS": ""}):
            calls, _ = self.run_driver()
        self.assertEqual(calls[-1].args[0][3:5], ["--parallel", 8])
        with mock.patch.dict(os.environ, {"LLMP_BUILD_JOBS": "3"}):
            calls, _ = self.run_driver()
        self.assertEqual(calls[-1].args[0][3:5], ["--parallel", 3])

    def test_gpu_needs_a_preset_with_discrete_gpu_tests_and_no_host(self):
        for argv, message in ((["cross", "--gpu"], "cross has no discrete GPU tests"),
                              (["native", "--gpu", "--host", "h"], "not allowed with argument")):
            stderr = io.StringIO()
            with mock.patch.object(sys, "argv", ["build", "test", *argv]), \
                    mock.patch.object(build, "ready_sdk", return_value=types.SimpleNamespace(arch="x86_64")), \
                    mock.patch.object(build, "run") as run, contextlib.redirect_stderr(stderr), \
                    self.assertRaises(SystemExit):
                build.main()
            run.assert_not_called()
            self.assertIn(message, stderr.getvalue())

    def test_thread_sanitizer_tests_need_a_spark(self):
        stderr = io.StringIO()
        with mock.patch.object(sys, "argv", ["build", "test", "cross-tsan"]), \
                mock.patch.object(build, "ready_sdk", return_value=types.SimpleNamespace(arch="x86_64")), \
                mock.patch.object(build, "run") as run, contextlib.redirect_stderr(stderr), \
                self.assertRaises(SystemExit):
            build.main()
        run.assert_not_called()
        self.assertIn("cross-tsan's tests run only on a Spark", stderr.getvalue())


class NoBuild(unittest.TestCase):
    SDK = types.SimpleNamespace(root=pathlib.Path("/sdk"), arch="aarch64")

    def drive(self, *argv, missing=None, configured="/sdk"):
        with tempfile.TemporaryDirectory() as root:
            for name in ("CMakeCache.txt", "CTestTestfile.cmake", "llmp-receipt.json"):
                if name != missing:
                    text = f"LLMP_SDK:PATH={configured}\n" if name == "CMakeCache.txt" else ""
                    (pathlib.Path(root) / name).write_text(text)
            with mock.patch.dict(os.environ, {"LLMP_CTEST_TIMEOUT": "2400"}), \
                    mock.patch.object(sys, "argv", ["build", "test", "spark-native", "--no-build", *argv]), \
                    mock.patch.object(build, "ready_sdk", return_value=self.SDK), \
                    mock.patch.object(build, "build_dir", return_value=pathlib.Path(root)), \
                    mock.patch.object(build, "run") as run:
                try:
                    self.assertEqual(build.main(), 0)
                except BaseException:
                    run.assert_not_called()
                    raise
        return run.call_args_list

    def test_runs_only_ctest_with_the_preset_timeout_and_caller_arguments(self):
        calls = self.drive("--", "--tests-from-file", "list.txt", "--output-junit", "out.xml")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].args[0],
                         [pathlib.Path("/sdk/bin/ctest"), "--preset", "spark-native", "--parallel", os.cpu_count() or 1,
                          "--timeout", "2400", "--tests-from-file", "list.txt", "--output-junit", "out.xml"])
        self.assertEqual(calls[0].args[1]["LLMP_SDK"], "/sdk")

    def test_refuses_a_directory_without_a_completed_configure(self):
        for name in ("CMakeCache.txt", "CTestTestfile.cmake", "llmp-receipt.json"):
            with self.assertRaisesRegex(build.SdkError, f"not configured \\(no {name}\\); build the tree first"):
                self.drive(missing=name)

    def test_refuses_a_directory_configured_with_another_sdk(self):
        with self.assertRaisesRegex(build.SdkError, "configured with /other, not /sdk; build the tree first"):
            self.drive(configured="/other")

    def test_takes_no_configure_build_or_deploy_options(self):
        for options in (["--fresh"], ["--locked"], ["--modules", ""], ["--target", "x"], ["--host", "h"]):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
                self.drive(*options)
            self.assertIn("--no-build configures and builds nothing", stderr.getvalue())


class PathMapping(unittest.TestCase):
    B, R = "/work/build/cross", "/home/u/.cache/llmp/deploy/cross-1"

    def test_prefixes_map_and_lookalikes_do_not(self):
        m = lambda v: run_target.map_path(v, self.B, self.R)  # noqa: E731
        self.assertEqual(m(self.B), self.R)
        self.assertEqual(m(self.B + "/tests/t"), self.R + "/tests/t")
        self.assertEqual(m("--gtest_output=xml:" + self.B + "/out.xml"), "--gtest_output=xml:" + self.R + "/out.xml")
        self.assertEqual(m("/work/build/cross2/t"), "/work/build/cross2/t")
        self.assertEqual(m("/other/work/build/cross/t"), "/other/work/build/cross/t")
        self.assertEqual(m("-x"), "-x")

    def test_remote_command_maps_cwd_and_forwards_test_variables_only(self):
        env = {"GTEST_FILTER": "A.*", "ASAN_OPTIONS": "a=1", "HOME": "/home/me", "LLMP_TEST_X": "it's"}
        cmd = run_target.remote_command(self.B, self.R, self.B + "/tests", [self.B + "/tests/t", "--flag"], env)
        self.assertEqual(shlex.split(cmd), [
            "cd", self.R + "/tests", "&&", "exec", "env", "ASAN_OPTIONS=a=1", "GTEST_FILTER=A.*",
            "LLMP_TEST_X=it's", self.R + "/tests/t", "--flag"])

    def test_a_cwd_outside_the_build_dir_starts_at_the_remote_root(self):
        cmd = run_target.remote_command(self.B, self.R, "/tmp", [self.B + "/t"], {})
        self.assertTrue(cmd.startswith(f"cd {self.R} && "))

    def test_paths_in_forwarded_environment_values_map_to_the_deployment(self):
        env = {"GTEST_OUTPUT": f"xml:{self.B}/results.xml",
               "ASAN_OPTIONS": f"suppressions={self.B}/suppressions:detect_leaks=1",
               "LLMP_TEST_DATA": f"{self.B}/data with spaces"}
        command = shlex.split(run_target.remote_command(self.B, self.R, self.B, [self.B + "/t"], env))
        self.assertIn(f"GTEST_OUTPUT=xml:{self.R}/results.xml", command)
        self.assertIn(f"ASAN_OPTIONS=suppressions={self.R}/suppressions:detect_leaks=1", command)
        self.assertIn(f"LLMP_TEST_DATA={self.R}/data with spaces", command)

    def test_ssh_shares_a_connection_only_when_asked(self):
        self.assertEqual(run_target.ssh_command("h", "c", None), ["ssh", "-o", "BatchMode=yes", "--", "h", "c"])
        self.assertIn("ControlPath=/run/x-%C", run_target.ssh_command("h", "c", "/run/x-%C"))


class RunTargetProcess(unittest.TestCase):
    """Runs tools/run-target with stand-ins for qemu and ssh on PATH."""

    def setUp(self):
        self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        self.log = self.tmp / "log.json"
        for name, status in (("fake-qemu", 0), ("ssh", 7)):
            tool = self.bin / name
            tool.write_text(f"#!{sys.executable}\nimport json, os, sys\n"
                            f"json.dump({{'argv': sys.argv[1:], 'ld': os.environ.get('QEMU_LD_PREFIX')}}, "
                            f"open({str(self.log)!r}, 'w'))\nsys.exit({status})\n")
            tool.chmod(0o755)
        self.build_dir = self.tmp / "build"
        (self.build_dir / "tests").mkdir(parents=True)

    def run_target(self, env: dict, *argv: str, qemu: str = "fake-qemu") -> subprocess.CompletedProcess:
        env = {"PATH": f"{self.bin}:{os.environ['PATH']}", **env}
        return subprocess.run([sys.executable, TOOLS / "run-target", "--build-dir", self.build_dir, "--sysroot",
                               "/sys/root", "--qemu", qemu, "--", *argv],
                              env=env, cwd=self.build_dir / "tests", capture_output=True, text=True)

    def test_local_runs_under_qemu_with_the_sysroot_loader(self):
        result = self.run_target({}, str(self.build_dir / "tests" / "t"), "-a")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(self.log.read_text()),
                         {"argv": [str(self.build_dir / "tests" / "t"), "-a"], "ld": "/sys/root"})

    def test_ubuntu_26_emulator_name_runs_an_older_configured_tree(self):
        (self.bin / "fake-qemu").rename(self.bin / "qemu-aarch64")
        result = self.run_target({"PATH": str(self.bin)}, "t", "-a", qemu="qemu-aarch64-static")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(self.log.read_text()), {"argv": ["t", "-a"], "ld": "/sys/root"})

    def test_original_emulator_is_preferred_when_both_names_exist(self):
        (self.bin / "fake-qemu").rename(self.bin / "qemu-aarch64-static")
        (self.bin / "qemu-aarch64").write_text("#!/bin/sh\nexit 99\n")
        (self.bin / "qemu-aarch64").chmod(0o755)
        result = self.run_target({"PATH": str(self.bin)}, "t", qemu="qemu-aarch64-static")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_explicit_emulator_path_does_not_select_another(self):
        (self.bin / "fake-qemu").rename(self.bin / "qemu-aarch64")
        result = self.run_target({"PATH": str(self.bin)}, "t", qemu=str(self.bin / "qemu-aarch64-static"))
        self.assertEqual(result.returncode, 127, result.stderr)
        self.assertFalse(self.log.exists())

    def test_remote_needs_the_deployed_directory(self):
        result = self.run_target({"LLMP_TARGET_HOST": "spark"}, "t")
        self.assertEqual(result.returncode, 2)
        self.assertIn("LLMP_TARGET_DIR", result.stderr)
        self.assertFalse(self.log.exists())

    def test_remote_runs_over_ssh_and_returns_its_status(self):
        result = self.run_target({"LLMP_TARGET_HOST": "spark", "LLMP_TARGET_DIR": "/r/x"},
                                 str(self.build_dir / "tests" / "t"))
        self.assertEqual(result.returncode, 7)
        argv = json.loads(self.log.read_text())["argv"]
        self.assertEqual(argv[:4], ["-o", "BatchMode=yes", "--", "spark"])
        self.assertEqual(argv[4], "cd /r/x/tests && exec env /r/x/tests/t")


class BuildDriverFixes(unittest.TestCase):
    SDK = types.SimpleNamespace(root=pathlib.Path("/sdk"))

    def test_configure_args_normalizes_comma_separated_modules(self):
        self.assertEqual(build.normalize_modules("default"), "default")
        self.assertEqual(build.normalize_modules(""), "")
        self.assertEqual(build.normalize_modules("media,pdf"), "media;pdf")
        self.assertEqual(build.normalize_modules("media, pdf ; extra"), "media;pdf;extra")
        args = build.configure_args(self.SDK, "cpu", fresh=False, locked=True, modules="media,pdf")
        self.assertIn("-DLLMP_MODULES=media;pdf", args)

    def test_deploy_passes_copy_unsafe_links_to_rsync(self):
        captured = []
        with mock.patch.object(build.shutil, "which", return_value="/usr/bin/ok"), \
                mock.patch.object(build.subprocess, "run",
                                  return_value=subprocess.CompletedProcess([], 0, "/home/u/.cache/llmp/deploy/x\n", "")), \
                mock.patch.object(build, "run", side_effect=lambda cmd, env=None: captured.append(cmd)), \
                contextlib.redirect_stdout(io.StringIO()):
            remote = build.deploy(self.SDK, "cross", "spark", None)
        self.assertEqual(remote, "/home/u/.cache/llmp/deploy/x")
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0][0], "rsync")
        self.assertIn("--copy-unsafe-links", captured[0])


if __name__ == "__main__":
    unittest.main()
