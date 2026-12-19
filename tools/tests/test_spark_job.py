# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of tools/spark-job: real supervisors and process groups, with short sleeps."""

import fcntl
import json
import os
import pathlib
import runpy
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock

sys.dont_write_bytecode = True
TOOL = pathlib.Path(__file__).resolve().parent.parent / "spark-job"


def write_atomic(path: pathlib.Path, value: dict) -> None:
    """As the tool writes its records: a supervisor reading meanwhile sees the old or the new file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value))
    os.replace(tmp, path)


def write_text_atomic(path: pathlib.Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def pid_alive(pid: int) -> bool:
    try:
        state = pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return state not in ("Z", "X")


@unittest.skipUnless(sys.platform.startswith("linux"), "spark-job reads /proc")
class SparkJobTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._tmp.name)
        # A GPU with no compute processes, so `busy` does not see this host's real GPU work.
        fake_bin = self.tmp / "bin"
        fake_bin.mkdir()
        (fake_bin / "nvidia-smi").write_text("#!/bin/sh\nexit 0\n")
        (fake_bin / "nvidia-smi").chmod(0o755)
        # A systemd-run that records its arguments and runs the command after `--`
        # ($FAKE_SCOPE_FAIL makes it refuse, as a host without a user manager does).
        self.scopes = self.tmp / "scopes"
        (fake_bin / "systemd-run").write_text(
            "#!/bin/sh\n"
            f"echo \"$*\" >> {self.scopes}\n"
            '[ -n "$FAKE_SCOPE_FAIL" ] && { echo "no user manager" >&2; exit 1; }\n'
            'while [ "$1" != "--" ]; do shift; done; shift; exec "$@"\n')
        (fake_bin / "systemd-run").chmod(0o755)
        self.env = dict(os.environ, LLMP_JOBS_DIR=str(self.tmp / "jobs"),
                        PATH=f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")
        self.home = self.tmp / "home"
        (self.home / ".local/share/llmp").mkdir(parents=True)
        self.env.update(HOME=str(self.home), LLMP_DROP_HELPER=str(self.tmp / "no-such-helper"))
        self.env.pop("LLMP_JOBS_SHARED", None)
        # Most tests queue more than the per-directory cap from one directory; the cap's tests set it.
        self.env["LLMP_JOBS_QUEUE_CAP"] = "0"
        for name in ("LLMP_JOBS_WINDOW_JOBS", "LLMP_JOBS_WINDOW_SECONDS", "LLMP_CTEST_TIMEOUT",
                     "LLMP_JOBS_FUNCTIONAL_MEM"):
            self.env.pop(name, None)
        self.env.pop("LLMP_JOB_OWNER", None)
        self.env.pop("FAKE_SCOPE_FAIL", None)
        # Unified memory is read from the (fake) nvidia-smi, and the supervisor samples at its usual pace.
        for name in ("LLMP_JOBS_SHARED_MEM", "LLMP_JOBS_MEM_HEADROOM", "LLMP_JOBS_UNIFIED_MEMORY",
                     "LLMP_JOBS_SAMPLE_SECONDS"):
            self.env.pop(name, None)
        # A host of 128 GiB with 8 GiB in use, so admission never depends on this host's memory.
        self.meminfo = self.tmp / "meminfo"
        self.set_memory(total_gib=128, available_gib=120)
        self.env["LLMP_JOBS_MEMINFO"] = str(self.meminfo)
        # The in-process Admission tests read it too.
        # In-process tests run on a host whose GPU has its own memory unless they say otherwise.
        patcher = unittest.mock.patch.dict(os.environ, {"LLMP_JOBS_MEMINFO": str(self.meminfo),
                                                        "LLMP_JOBS_UNIFIED_MEMORY": "0"})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.started = []

    def set_memory(self, total_gib: float, available_gib: float) -> None:
        kib = 1 << 20
        write_text_atomic(self.meminfo, f"MemTotal:       {int(total_gib * kib)} kB\n"
                                        f"MemFree:        {int(available_gib * kib) // 2} kB\n"
                                        f"Cached:         {int(available_gib * kib) // 4} kB\n"
                                        f"MemAvailable:   {int(available_gib * kib)} kB\n")

    def tearDown(self):
        for name in self.started:  # nothing a test started outlives it
            self.run_tool("kill", name)
        self._tmp.cleanup()

    def run_tool(self, *args, timeout=60) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-B", str(TOOL), *args], env=self.env, cwd=self.tmp,
                              capture_output=True, text=True, timeout=timeout)

    def start(self, name, *args) -> None:
        result = self.run_tool("start", "--name", name, *args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.started.append(name)

    def state(self, name) -> dict:
        result = self.run_tool("status", name, "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def wait(self, name, timeout=30) -> tuple[subprocess.CompletedProcess, float]:
        began = time.monotonic()
        result = self.run_tool("wait", name, "--timeout", str(timeout), timeout=timeout + 30)
        return result, time.monotonic() - began

    def test_help_and_no_args_include_best_practices(self):
        no_args = self.run_tool()
        self.assertEqual(no_args.returncode, 2)
        top_help = self.run_tool("--help")
        self.assertEqual(top_help.returncode, 0)
        self.assertEqual(no_args.stdout, top_help.stdout)
        for phrase in ("admission classes", "best practices:", "Job naming (--name):",
                       "--keep-cache", "--owner", "~/.local/bin/spark-job wait"):
            self.assertIn(phrase, top_help.stdout)
        start_help = self.run_tool("start", "--help")
        self.assertEqual(start_help.returncode, 0)
        for phrase in ("overlap protection", "start exit codes:", "best practices:",
                       "--gpu --keep-cache", "trailing digits"):
            self.assertIn(phrase, start_help.stdout)

    def test_normal_exit(self):
        self.start("ok", "--", "bash", "-c", "echo hello; echo oops >&2")
        result, _ = self.wait("ok")
        self.assertEqual(result.returncode, 0, result.stdout)
        info = self.state("ok")
        self.assertEqual((info["state"], info["rc"]), ("done", 0))
        log = pathlib.Path(info["log"]).read_text()
        self.assertIn("hello", log)
        self.assertIn("oops", log)
        self.assertIn("hello", self.run_tool("tail", "ok").stdout)
        self.assertIn("done (rc 0)", self.run_tool("status").stdout)

    def test_steps_run_with_umask_at_least_022(self):
        # A caller's group-writable umask (ssh sessions on the Sparks use 0002) must not reach the
        # steps: llmp-runtime refuses a process lock under a group- or world-writable directory.
        previous = os.umask(0o002)
        try:
            self.start("mask", "--", "bash", "-c", "umask; mkdir made")
        finally:
            os.umask(previous)
        result, _ = self.wait("mask")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("0022", pathlib.Path(self.state("mask")["log"]).read_text())
        self.assertEqual((self.tmp / "made").stat().st_mode & 0o777, 0o755)

    def test_nonzero_exit(self):
        self.start("bad", "--", "bash", "-c", "echo Traceback: HTTP 400; exit 3")
        result, _ = self.wait("bad")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("failed (rc 3)", result.stdout)
        self.assertIn("HTTP 400", result.stdout)  # the log's tail comes with a failure
        self.assertEqual(self.state("bad")["rc"], 3)

    def test_crash_by_signal(self):
        self.start("segv", "--", "bash", "-c", "ulimit -c 0; kill -SEGV $$")
        result, _ = self.wait("segv")
        self.assertNotEqual(result.returncode, 0)
        info = self.state("segv")
        self.assertEqual((info["state"], info["signal"]), ("failed", "SIGSEGV"))

    def test_timeout_kills_the_group_with_its_children(self):
        pids = self.tmp / "pids"
        # The children ignore SIGTERM, so the group needs the SIGKILL after the grace period.
        self.start("slow", "--timeout", "1", "--grace", "1", "--", "bash", "-c",
                   f"trap '' TERM; sleep 60 & echo $! >> {pids}; sleep 60 & echo $! >> {pids}; wait")
        result, took = self.wait("slow")
        self.assertNotEqual(result.returncode, 0)
        self.assertLess(took, 15)
        self.assertEqual(self.state("slow")["state"], "timed-out")
        children = [int(p) for p in pids.read_text().split()]
        self.assertEqual(len(children), 2)
        time.sleep(0.5)  # init reaps the killed orphans
        self.assertFalse([p for p in children if pid_alive(p)])

    def fake_docker(self):
        """A `docker` on PATH (and as $LLMP_JOB_DOCKER) that logs its calls and lists labelled containers."""
        calls = self.tmp / "docker-calls"
        containers = self.tmp / "containers"  # "label id" lines
        script = self.tmp / "bin" / "docker"
        script.write_text(
            "#!/bin/sh\n"
            f"echo \"$*\" >> {calls}\n"
            'if [ "$1" = ps ]; then\n'
            f"  while read -r l id; do [ \"label=$l\" = \"$4\" ] && echo $id; done < {containers} 2>/dev/null\n"
            "fi\nexit 0\n")
        script.chmod(0o755)
        containers.write_text("")
        self.env["LLMP_JOB_DOCKER"] = str(script)
        return calls, containers

    def test_a_timeout_removes_the_jobs_labelled_containers(self):
        calls, containers = self.fake_docker()
        containers.write_text("llmp.spark-job=dk c1\nllmp.spark-job=dk c2\nllmp.spark-job=other c3\n")
        self.start("dk", "--timeout", "1", "--grace", "1", "--", "sleep", "60")
        self.assertEqual(self.wait("dk")[0].returncode, 1)
        self.assertEqual(self.state("dk")["state"], "timed-out")
        self.assertIn("ps -aq --filter label=llmp.spark-job=dk", calls.read_text())
        self.assertIn("rm -f c1 c2\n", calls.read_text())
        self.assertNotIn("c3", calls.read_text())
        self.assertIn("removed docker container(s)", pathlib.Path(self.state("dk")["log"]).read_text())

    def test_kill_removes_the_jobs_labelled_containers(self):
        calls, containers = self.fake_docker()
        containers.write_text("llmp.spark-job=kd c9\n")
        self.start("kd", "--", "sleep", "60")
        self.run_tool("kill", "kd")
        self.assertEqual(self.state("kd")["state"], "killed")
        self.assertIn("rm -f c9\n", calls.read_text())

    def test_a_step_timeout_removes_containers_and_a_normal_end_leaves_them(self):
        calls, containers = self.fake_docker()
        containers.write_text("llmp.spark-job=st c5\n")
        steps = self.tmp / "steps"
        steps.write_text("sleep 60\n")
        self.start("st", "--steps", str(steps), "--step-timeout", "1", "--grace", "1")
        self.wait("st")
        self.assertIn("rm -f c5\n", calls.read_text())
        calls.write_text("")
        containers.write_text("llmp.spark-job=ok2 c6\n")
        self.start("ok2", "--", "true")
        self.assertEqual(self.wait("ok2")[0].returncode, 0)
        self.assertEqual(calls.read_text(), "")  # a job that ends by itself is left alone

    def test_the_path_shim_labels_docker_run_and_create_even_through_sudo(self):
        calls, _ = self.fake_docker()
        sudo = self.tmp / "bin" / "sudo"  # runs what follows its options, as the real one would
        sudo.write_text('#!/bin/sh\nwhile case "$1" in -*) true;; *) false;; esac; do shift; done\nexec "$@"\n')
        sudo.chmod(0o755)
        script = ('docker run --rm img; sudo -n docker run -d --name x img; docker create img; '
                  'docker ps; docker -H h run img; echo "$LLMP_JOB_NAME $LLMP_JOB_LABEL"')
        self.start("lb", "--", "bash", "-c", script)
        self.assertEqual(self.wait("lb")[0].returncode, 0)
        label = "--label llmp.spark-job=lb"
        self.assertEqual(calls.read_text().splitlines(), [
            f"run {label} --rm img", f"run {label} -d --name x img", f"create {label} img",
            "ps", f"-H h run {label} img"])
        self.assertIn("lb llmp.spark-job=lb", pathlib.Path(self.state("lb")["log"]).read_text())

    def test_sudo_for_other_programs_is_untouched(self):
        fake = self.tmp / "bin" / "sudo"
        fake.write_text(f"#!/bin/sh\necho \"sudo $*\" >> {self.tmp / 'sudo-calls'}\n")
        fake.chmod(0o755)
        self.start("sd", "--", "bash", "-c", "sudo -n ls /root")
        self.assertEqual(self.wait("sd")[0].returncode, 0)
        self.assertEqual((self.tmp / "sudo-calls").read_text(), "sudo -n ls /root\n")

    def test_supervisor_killed_is_lost(self):
        self.start("orphan", "--", "sleep", "60")
        info = self.state("orphan")
        self.assertEqual(info["state"], "running")
        child = pathlib.Path(info["dir"]) / "child.json"
        for _ in range(100):  # until the supervisor has started the sleep
            if child.exists():
                break
            time.sleep(0.05)
        os.kill(info["supervisor"]["pid"], signal.SIGKILL)
        result, took = self.wait("orphan")
        self.assertNotEqual(result.returncode, 0)
        self.assertLess(took, 10)
        info = self.state("orphan")
        self.assertEqual(info["state"], "lost")
        self.assertTrue(info["orphans"])  # the sleep outlived its supervisor
        self.assertEqual(self.run_tool("kill", "orphan").returncode, 0)
        self.assertFalse(self.state("orphan")["orphans"])

    def test_queue_continues_past_a_failed_step(self):
        steps = self.tmp / "steps"
        steps.write_text("# a comment\necho one\n\nexit 4\necho three\n")
        self.start("queue", "--steps", str(steps))
        result, _ = self.wait("queue")
        self.assertNotEqual(result.returncode, 0)
        info = self.state("queue")
        self.assertEqual(info["state"], "failed")
        self.assertEqual([(s["state"], s["rc"]) for s in info["steps"]],
                         [("done", 0), ("failed", 4), ("done", 0)])
        self.assertIn("three", pathlib.Path(info["log"]).read_text())

    def test_queue_stop_on_fail(self):
        steps = self.tmp / "steps"
        steps.write_text("echo one\nfalse\necho three\n")
        self.start("strict", "--steps", str(steps), "--stop-on-fail")
        result, _ = self.wait("strict")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual([s["state"] for s in self.state("strict")["steps"]], ["done", "failed", "skipped"])

    def test_queue_step_timeout_moves_on(self):
        steps = self.tmp / "steps"
        steps.write_text("sleep 60\necho after\n")
        self.start("stall", "--steps", str(steps), "--step-timeout", "1", "--grace", "1")
        result, took = self.wait("stall")
        self.assertNotEqual(result.returncode, 0)
        self.assertLess(took, 15)
        self.assertEqual([s["state"] for s in self.state("stall")["steps"]], ["timed-out", "done"])

    def test_duplicate_name_refused_while_running(self):
        self.start("dup", "--", "sleep", "60")
        again = self.run_tool("start", "--name", "dup", "--", "true")
        self.assertNotEqual(again.returncode, 0)
        self.assertIn("running", again.stderr)
        killed = self.run_tool("kill", "dup")
        self.assertEqual(killed.returncode, 0, killed.stdout)
        self.assertEqual(self.state("dup")["state"], "killed")
        self.start("dup", "--", "true")  # a finished name can be reused
        self.assertEqual(self.wait("dup")[0].returncode, 0)

    def test_busy_and_gc(self):
        self.start("gpu", "--gpu", "--", "sleep", "60")
        self.wait_for(lambda: self.state("gpu").get("admitted"))
        busy = self.run_tool("busy")
        self.assertEqual(busy.returncode, 1)
        self.assertIn("exclusive job gpu running", busy.stdout)
        self.assertIn(": busy (exclusive: 1 running, 0 waiting; shared: 0 of 6 running", busy.stdout)
        self.run_tool("kill", "gpu")
        free = self.run_tool("busy")
        self.assertEqual(free.returncode, 0, free.stdout)
        self.assertIn(": free (exclusive: 0 running, 0 waiting; shared: 0 of 6 running", free.stdout)
        self.assertEqual(self.run_tool("gc", "--older-than", "1").stdout, "")  # too recent
        self.run_tool("gc", "--older-than", "0")
        self.assertFalse((self.tmp / "jobs" / "gpu").exists())

    def wait_for(self, predicate, timeout=20) -> None:
        deadline = time.monotonic() + timeout
        while not predicate():
            self.assertLess(time.monotonic(), deadline, "condition never held")
            time.sleep(0.2)

    def test_gpu_jobs_run_one_at_a_time(self):
        marks = self.tmp / "marks"
        self.start("first", "--gpu", "--", "bash", "-c", f"echo first-start >> {marks}; sleep 3; "
                   f"echo first-end >> {marks}")
        self.wait_for(lambda: marks.exists())
        self.start("second", "--gpu", "--", "bash", "-c", f"echo second-start >> {marks}")
        self.wait_for(lambda: self.state("second").get("gpu_waiting"))
        self.assertIn("waiting for the GPU", self.run_tool("status").stdout)
        busy = self.run_tool("busy")
        self.assertEqual(busy.returncode, 1)
        self.assertIn("exclusive job second waiting for the GPU", busy.stdout)
        self.assertIn("exclusive: 1 running, 1 waiting", busy.stdout)
        self.assertEqual(self.wait("second")[0].returncode, 0)
        self.assertEqual(marks.read_text().split(), ["first-start", "first-end", "second-start"])
        self.assertIn("waiting for the GPU: held by first", pathlib.Path(self.state("second")["log"]).read_text())

    def test_gpu_no_wait_refuses_while_held(self):
        self.start("holder", "--gpu", "--", "sleep", "60")
        self.wait_for(lambda: (self.tmp / "jobs" / "holder" / "gpu.json").exists())
        refused = self.run_tool("start", "--name", "eager", "--gpu", "--no-wait", "--", "true")
        self.assertEqual(refused.returncode, 1)
        self.assertIn("held by holder", refused.stderr)
        self.assertFalse((self.tmp / "jobs" / "eager").exists())
        self.run_tool("kill", "holder")
        self.start("eager", "--gpu", "--no-wait", "--", "true")  # the lock passes to its supervisor
        self.assertEqual(self.wait("eager")[0].returncode, 0)
        self.assertNotEqual(self.run_tool("start", "--name", "x", "--no-wait", "--", "true").returncode, 0)

    def test_no_wait_lock_outlives_start(self):
        self.start("held", "--gpu", "--no-wait", "--", "sleep", "60")  # `start` has exited here
        refused = self.run_tool("start", "--name", "next", "--gpu", "--no-wait", "--", "true")
        self.assertEqual(refused.returncode, 1, refused.stdout)

    def test_kill_ends_a_wait_and_timeout_counts_from_the_gpu(self):
        self.start("long", "--gpu", "--", "sleep", "60")
        self.wait_for(lambda: (self.tmp / "jobs" / "long" / "gpu.json").exists())
        self.start("queued", "--gpu", "--", "true")
        self.start("patient", "--gpu", "--timeout", "3", "--", "sleep", "1")
        queued_at = time.monotonic()
        self.wait_for(lambda: self.state("queued").get("gpu_waiting"))
        killed = self.run_tool("kill", "queued")
        self.assertEqual(killed.returncode, 0, killed.stdout)
        self.assertEqual(self.state("queued")["state"], "killed")
        self.assertEqual(self.state("long")["state"], "running")
        # Hold admission longer than patient's timeout, independently of how
        # long the status/kill subprocesses take on a busy build host.
        time.sleep(max(0, 4 - (time.monotonic() - queued_at)))
        self.assertEqual(self.run_tool("kill", "long").returncode, 0)
        result, _ = self.wait("patient")  # waited >=4 s for the GPU, longer than its --timeout of 3
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_gpu_lock_outlives_a_lost_supervisor_until_its_child_exits(self):
        self.start("doomed", "--gpu", "--", "sleep", "60")
        self.wait_for(lambda: (self.tmp / "jobs" / "doomed" / "child.json").exists())
        child = json.loads((self.tmp / "jobs" / "doomed" / "child.json").read_text())["pid"]
        os.kill(self.state("doomed")["supervisor"]["pid"], signal.SIGKILL)
        self.wait_for(lambda: self.state("doomed")["state"] == "lost")
        self.assertTrue(pid_alive(child))
        busy = self.run_tool("busy")
        self.assertEqual(busy.returncode, 1, busy.stdout)
        self.assertIn("lost supervisor and a running child", busy.stdout)
        collected = self.run_tool("gc", "--older-than", "0")
        self.assertEqual(collected.returncode, 0, collected.stderr)
        self.assertTrue((self.tmp / "jobs" / "doomed").is_dir())
        self.assertTrue(self.state("doomed")["orphans"])
        refused = self.run_tool("start", "--name", "eager", "--gpu", "--no-wait", "--", "true")
        self.assertEqual(refused.returncode, 1, refused.stdout)
        self.start("after", "--gpu", "--", "true")
        self.wait_for(lambda: self.state("after").get("gpu_waiting"))
        self.assertTrue(pid_alive(child))
        self.assertEqual(self.run_tool("kill", "doomed").returncode, 0)
        self.assertFalse(pid_alive(child))
        self.assertEqual(self.wait("after")[0].returncode, 0)

    def test_gpu_admission_waits_for_a_lost_wrappers_descendants(self):
        # Child commands do not inherit lock descriptors (close_fds=True).
        # Once the wrapper exits, only the group guard keeps a second GPU job
        # from overlapping the worker.
        worker_file = self.tmp / "worker"
        release = self.tmp / "release"
        wrapper = ("import pathlib,subprocess,time; "
                   "worker=subprocess.Popen(['sleep','60'],close_fds=True); "
                   f"pathlib.Path({str(worker_file)!r}).write_text(str(worker.pid)); "
                   f"release=pathlib.Path({str(release)!r}); "
                   "\nwhile not release.exists(): time.sleep(.01)")
        self.start("wrapper", "--gpu", "--", sys.executable, "-B", "-c", wrapper)
        self.wait_for(worker_file.exists)
        child = json.loads((self.tmp / "jobs" / "wrapper" / "child.json").read_text())["pid"]
        worker = int(worker_file.read_text())
        os.kill(self.state("wrapper")["supervisor"]["pid"], signal.SIGKILL)
        self.wait_for(lambda: self.state("wrapper")["state"] == "lost")
        release.touch()
        self.wait_for(lambda: not pid_alive(child))
        self.assertTrue(pid_alive(worker))
        self.assertTrue(self.state("wrapper")["orphans"])
        refused = self.run_tool("start", "--name", "eager", "--gpu", "--no-wait", "--", "true")
        self.assertEqual(refused.returncode, 1, refused.stdout)
        self.assertIn("process group still runs", refused.stderr)
        self.start("after", "--gpu", "--", "true")
        self.wait_for(lambda: self.state("after").get("gpu_waiting"))
        self.assertTrue(pid_alive(worker))
        self.assertEqual(self.run_tool("kill", "wrapper").returncode, 0)
        self.assertFalse(pid_alive(worker))
        self.assertEqual(self.wait("after")[0].returncode, 0)

    def test_gpu_orphan_scan_tolerates_concurrent_completed_job_removal(self):
        helper = runpy.run_path(str(TOOL))["lock_orphans"]
        root = self.tmp / "jobs"
        directory = root / "completed"
        directory.mkdir(parents=True)
        original = helper.__globals__["job_state"]

        def removed_before_read(path):
            self.assertEqual(path, directory)
            directory.rmdir()
            return original(path)  # its initial directory stat now fails

        helper.__globals__["job_state"] = removed_before_read
        self.assertEqual(helper(root), [])

    # ------------------------------------------------------------ shared jobs

    def marks(self) -> list[str]:
        path = self.tmp / "marks"
        return path.read_text().split() if path.exists() else []

    def mark(self, word: str) -> str:
        return f"echo {word} >> {self.tmp / 'marks'}"

    def until(self, path: pathlib.Path) -> str:
        """A shell loop that ends once path exists (at most 30 s, then fails)."""
        return f"for i in $(seq 300); do [ -e {path} ] && break; sleep 0.1; done; [ -e {path} ]"

    def test_flags_are_checked(self):
        both = self.run_tool("start", "--name", "x", "--gpu", "--shared", "--", "true")
        self.assertNotEqual(both.returncode, 0)
        self.assertIn("exclusive of one another", both.stderr)
        bad = dict(self.env, LLMP_JOBS_SHARED="0")
        refused = subprocess.run([sys.executable, "-B", str(TOOL), "start", "--name", "x", "--shared",
                                  "--", "true"], env=bad, cwd=self.tmp, capture_output=True, text=True)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("LLMP_JOBS_SHARED", refused.stderr)
        self.assertFalse((self.tmp / "jobs" / "x").exists())

    def test_shared_jobs_overlap(self):
        # Each finishes only once the other has started: they must run together.
        for me, other in (("a", "b"), ("b", "a")):
            self.start(f"shared-{me}", "--shared", "--", "bash", "-c",
                       f"touch {self.tmp / me}; {self.until(self.tmp / other)}")
        self.assertEqual(self.wait("shared-a")[0].returncode, 0)
        self.assertEqual(self.wait("shared-b")[0].returncode, 0)
        self.assertEqual(self.state("shared-a")["class"], "shared")
        self.assertEqual({self.state("shared-a")["slot"], self.state("shared-b")["slot"]}, {0, 1})
        self.assertNotIn("waiting", pathlib.Path(self.state("shared-b")["log"]).read_text())

    def test_a_shared_job_past_the_slots_waits(self):
        release = self.tmp / "release"
        for name in ("one", "two"):
            self.start(name, "--shared", "--", "bash", "-c", self.until(release))
            self.wait_for(lambda n=name: self.state(n).get("admitted"))
        self.start("three", "--shared", "--", "bash", "-c", self.mark("three"))
        self.wait_for(lambda: self.state("three").get("gpu_waiting"))
        self.assertIn("waiting for a shared slot", self.run_tool("status").stdout)
        refused = self.run_tool("start", "--name", "eager", "--shared", "--no-wait", "--", "true")
        self.assertEqual(refused.returncode, 1, refused.stdout)
        self.assertIn("no shared slot", refused.stderr)
        busy = self.run_tool("busy")
        self.assertEqual(busy.returncode, 3, busy.stdout)
        self.assertIn(": shared (exclusive: 0 running, 0 waiting; shared: 2 of 6 running, 1 waiting",
                      busy.stdout)
        self.assertIn("shared job three waiting for a shared slot", busy.stdout)
        self.assertEqual(self.marks(), [])
        release.touch()
        self.assertEqual(self.wait("three")[0].returncode, 0)
        self.assertIn("held by one (shared", pathlib.Path(self.state("three")["log"]).read_text())

    def test_exclusive_waits_for_shared_jobs_and_keeps_new_ones_out(self):
        release = self.tmp / "release"
        self.start("build", "--shared", "--", "bash", "-c",
                   f"{self.mark('build-start')}; {self.until(release)}; {self.mark('build-end')}")
        self.wait_for(lambda: self.marks() == ["build-start"])
        self.start("measure", "--gpu", "--timeout", "20", "--", "bash", "-c",
                   f"{self.mark('measure-start')}; sleep 1; {self.mark('measure-end')}")
        self.wait_for(lambda: self.state("measure").get("gpu_waiting"))
        # While it waits, no shared job starts, though a slot is free.
        refused = self.run_tool("start", "--name", "eager", "--shared", "--no-wait", "--", "true")
        self.assertEqual(refused.returncode, 1, refused.stdout)
        self.assertIn("waiting ahead in arrival order: measure (exclusive, ticket 2)", refused.stderr)
        self.start("later", "--shared", "--", "bash", "-c", self.mark("later"))
        self.wait_for(lambda: self.state("later").get("gpu_waiting"))
        busy = self.run_tool("busy")
        self.assertEqual(busy.returncode, 1, busy.stdout)
        self.assertIn(": busy (exclusive: 0 running, 1 waiting; shared: 1 of 6 running, 1 waiting",
                      busy.stdout)
        time.sleep(1.5)  # a few admission rounds: neither may start
        self.assertEqual(self.marks(), ["build-start"])
        release.touch()
        self.assertEqual(self.wait("measure")[0].returncode, 0)
        self.assertEqual(self.wait("later")[0].returncode, 0)
        self.assertEqual(self.marks(), ["build-start", "build-end", "measure-start", "measure-end", "later"])
        self.assertIn("waiting for the GPU: held by build (shared",
                      pathlib.Path(self.state("measure")["log"]).read_text())

    def test_shared_waits_for_a_running_exclusive_job_and_its_timeout_counts_from_admission(self):
        self.start("measure", "--gpu", "--", "bash", "-c", f"{self.mark('measure')}; sleep 3")
        self.wait_for(lambda: self.state("measure").get("admitted"))
        refused = self.run_tool("start", "--name", "eager", "--shared", "--no-wait", "--", "true")
        self.assertEqual(refused.returncode, 1, refused.stdout)
        self.assertIn("measure (exclusive, running for", refused.stderr)
        # Waits ~3 s for its slot, longer than its --timeout of 2.
        self.start("build", "--shared", "--timeout", "2", "--", "bash", "-c",
                   f"sleep 1; {self.mark('build')}")
        self.wait_for(lambda: self.state("build").get("gpu_waiting"))
        result, _ = self.wait("build")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.marks(), ["measure", "build"])
        self.assertEqual(self.state("measure")["state"], "done")

    def test_shared_no_wait_lock_outlives_start(self):
        self.env["LLMP_JOBS_SHARED"] = "1"
        self.start("held", "--shared", "--no-wait", "--", "sleep", "60")  # `start` has exited here
        for flag in ("--shared", "--gpu"):
            refused = self.run_tool("start", "--name", "next", flag, "--no-wait", "--", "true")
            self.assertEqual(refused.returncode, 1, refused.stdout)
        self.assertEqual(self.state("held")["slot"], 0)

    def lose_supervisor(self, name: str) -> None:
        os.kill(self.state(name)["supervisor"]["pid"], signal.SIGKILL)
        self.wait_for(lambda: self.state(name)["state"] == "lost")

    def test_a_lost_shared_jobs_child_keeps_its_share(self):
        self.env["LLMP_JOBS_SHARED"] = "1"
        self.start("doomed", "--shared", "--", "sleep", "60")
        self.wait_for(lambda: (self.tmp / "jobs" / "doomed" / "child.json").exists())
        child = json.loads((self.tmp / "jobs" / "doomed" / "child.json").read_text())["pid"]
        self.lose_supervisor("doomed")
        self.assertTrue(pid_alive(child))
        for flag in ("--shared", "--gpu"):
            refused = self.run_tool("start", "--name", "eager", flag, "--no-wait", "--", "true")
            self.assertEqual(refused.returncode, 1, refused.stdout)
            self.assertIn("process group still runs", refused.stderr)
        busy = self.run_tool("busy")
        self.assertEqual(busy.returncode, 3, busy.stdout)
        self.assertIn("shared job doomed has a lost supervisor and a running child", busy.stdout)
        self.assertIn("shared: 1 of 1 running", busy.stdout)
        self.start("after", "--shared", "--", "true")
        self.wait_for(lambda: self.state("after").get("gpu_waiting"))
        self.assertEqual(self.run_tool("kill", "doomed").returncode, 0)
        self.assertFalse(pid_alive(child))
        self.assertEqual(self.wait("after")[0].returncode, 0)

    def test_a_lost_shared_wrappers_descendants_keep_its_slot(self):
        # Child commands do not inherit lock descriptors (close_fds=True), so
        # once its wrapper exits only the recorded slot keeps it counted.
        self.env["LLMP_JOBS_SHARED"] = "2"
        worker_file = self.tmp / "worker"
        release = self.tmp / "release"
        wrapper = ("import pathlib,subprocess,time; "
                   "worker=subprocess.Popen(['sleep','60'],close_fds=True); "
                   f"pathlib.Path({str(worker_file)!r}).write_text(str(worker.pid)); "
                   f"release=pathlib.Path({str(release)!r}); "
                   "\nwhile not release.exists(): time.sleep(.01)")
        self.start("wrapper", "--shared", "--", sys.executable, "-B", "-c", wrapper)
        self.wait_for(worker_file.exists)
        child = json.loads((self.tmp / "jobs" / "wrapper" / "child.json").read_text())["pid"]
        worker = int(worker_file.read_text())
        slot = self.state("wrapper")["slot"]
        self.lose_supervisor("wrapper")
        release.touch()
        self.wait_for(lambda: not pid_alive(child))
        self.assertTrue(pid_alive(worker))
        # Its slot is free as a lock but still taken: a new shared job gets the other one.
        self.start("other", "--shared", "--no-wait", "--", "sleep", "60")
        self.assertNotEqual(self.state("other")["slot"], slot)
        refused = self.run_tool("start", "--name", "third", "--shared", "--no-wait", "--", "true")
        self.assertEqual(refused.returncode, 1, refused.stdout)
        refused = self.run_tool("start", "--name", "measure", "--gpu", "--no-wait", "--", "true")
        self.assertEqual(refused.returncode, 1, refused.stdout)
        self.run_tool("kill", "other")
        refused = self.run_tool("start", "--name", "measure", "--gpu", "--no-wait", "--", "true")
        self.assertEqual(refused.returncode, 1, refused.stdout)  # the worker still runs
        self.assertIn("process group still runs", refused.stderr)
        self.assertEqual(self.run_tool("kill", "wrapper").returncode, 0)
        self.assertFalse(pid_alive(worker))
        self.start("measure", "--gpu", "--no-wait", "--", "true")
        self.assertEqual(self.wait("measure")[0].returncode, 0)

    def test_waiting_shared_jobs_never_exceed_the_slots(self):
        # Six supervisors race for two slots; each records how many run beside it.
        running = self.tmp / "running"
        running.mkdir()
        counts = self.tmp / "counts"
        names = [f"queue{i}" for i in range(6)]
        for name in names:
            self.start(name, "--shared", "--", "bash", "-c",
                       f"touch {running / name}; ls {running} | wc -l >> {counts}; sleep 0.5; "
                       f"rm {running / name}")
        for name in names:
            self.assertEqual(self.wait(name)[0].returncode, 0)
        seen = [int(n) for n in counts.read_text().split()]
        self.assertEqual(len(seen), 6)
        self.assertLessEqual(max(seen), 2)

    def test_racing_starts_never_exceed_the_slots(self):
        # Eight shared --no-wait starts at once: exactly two are admitted.
        procs = [subprocess.Popen([sys.executable, "-B", str(TOOL), "start", "--name", f"race{i}", "--shared",
                                   "--no-wait", "--", "sleep", "60"], env=self.env, cwd=self.tmp,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                 for i in range(8)]
        codes = [p.wait(timeout=60) for p in procs]
        for p in procs:
            p.stdout.close()
            p.stderr.close()
        self.started += [f"race{i}" for i, code in enumerate(codes) if code == 0]
        self.assertEqual(sorted(codes), [0, 0] + [1] * 6)
        slots = sorted(self.state(f"race{i}")["slot"] for i, code in enumerate(codes) if code == 0)
        self.assertEqual(slots, [0, 1])

    # ------------------------------------------------------------ interleavings

    def admission(self):
        """The tool's Admission class over this test's state directory, driven in this process."""
        root = self.tmp / "jobs"
        root.mkdir(exist_ok=True)
        cls = runpy.run_path(str(TOOL))["Admission"]
        made = []

        def make(kind, slots=2, ticket=None, name=None, mem=None, timeout=None):
            made.append(cls(root, kind, slots, ticket, name, mem=mem, timeout=timeout))
            return made[-1]

        self.addCleanup(lambda: [a.close() for a in made])
        return make, root

    def record(self, name, kind, ticket, pid=None, admitted=False, **extra) -> pathlib.Path:
        """A job record as `start` writes it, its supervisor a live process (this one by default)."""
        job_dir = self.tmp / "jobs" / name
        job_dir.mkdir(parents=True, exist_ok=True)
        pid = pid or os.getpid()
        ticks = int(pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
        job = {"name": name, "host": socket.gethostname(), "cwd": str(self.tmp), "log": str(job_dir / "log"),
               "command": ["true"], "class": kind, "gpu": kind == "exclusive", "start": time.time(),
               "supervisor": {"pid": pid, "start_ticks": ticks}, **extra}
        if ticket is not None:
            job["ticket"] = ticket
        write_atomic(job_dir / "job.json", job)
        if admitted:
            self.admitted(name)
        return job_dir

    def admitted(self, name) -> None:
        (self.tmp / "jobs" / name / "gpu.json").write_text(json.dumps({"acquired": time.time()}))

    def test_admission_interleavings_keep_arrival_order(self):
        make, _ = self.admission()
        build = make("shared", ticket=1, name="build")
        self.assertTrue(build.try_admit())
        self.record("build", "shared", 1, admitted=True)
        self.record("measure", "exclusive", 2)
        measure = make("exclusive", ticket=2, name="measure")
        self.assertFalse(measure.try_admit())  # the build runs
        self.assertEqual(measure.ahead, [])  # held by the lock, not by the queue
        self.record("later", "shared", 3)
        later = make("shared", ticket=3, name="later")
        self.assertFalse(later.try_admit())  # a slot is free, but an exclusive job waits ahead
        self.assertEqual([i["name"] for i in later.ahead], ["measure"])
        self.assertIsNone(later.slot_fd)
        self.record("second", "exclusive", 4)
        second = make("exclusive", ticket=4, name="second")
        self.assertFalse(second.try_admit())
        self.assertEqual([i["name"] for i in second.ahead], ["measure", "later"])
        build.close()
        shutil.rmtree(self.tmp / "jobs" / "build")
        self.assertFalse(second.try_admit())  # never past the jobs ahead, though the host is free
        self.assertFalse(later.try_admit())
        self.assertTrue(measure.try_admit())
        self.admitted("measure")
        self.assertFalse(later.try_admit())  # the exclusive job runs
        self.assertEqual(later.ahead, [])
        self.assertFalse(second.try_admit())  # behind the shared job now
        measure.close()
        shutil.rmtree(self.tmp / "jobs" / "measure")
        self.assertFalse(second.try_admit())
        self.assertTrue(later.try_admit())
        self.admitted("later")
        self.assertFalse(second.try_admit())  # the shared job runs
        later.close()
        self.assertTrue(second.try_admit())

    def test_consecutive_shared_tickets_are_admitted_together(self):
        make, _ = self.admission()
        for name, ticket in (("a", 1), ("b", 2)):
            self.record(name, "shared", ticket)
        self.record("e", "exclusive", 3)
        self.record("c", "shared", 4)
        a, b = make("shared", ticket=1, name="a"), make("shared", ticket=2, name="b")
        e, c = make("exclusive", ticket=3, name="e"), make("shared", ticket=4, name="c")
        self.assertFalse(b.try_admit())  # a first
        self.assertTrue(a.try_admit())
        self.admitted("a")
        self.assertTrue(b.try_admit())  # beside a: no exclusive ticket between them
        self.admitted("b")
        self.assertFalse(c.try_admit())  # behind e, though its slot count is not the reason
        self.assertEqual([i["name"] for i in c.ahead], ["e"])
        self.assertFalse(e.try_admit())  # held by a and b
        a.close()
        b.close()
        self.assertTrue(e.try_admit())

    def test_a_dead_supervisors_ticket_is_skipped(self):
        make, _ = self.admission()
        dead = subprocess.Popen(["sleep", "60"])
        self.record("dead", "exclusive", 1, pid=dead.pid)
        self.record("next", "shared", 2)
        nxt = make("shared", ticket=2, name="next")
        self.assertFalse(nxt.try_admit())
        self.assertEqual([i["name"] for i in nxt.ahead], ["dead"])
        dead.kill()
        dead.wait()
        self.assertTrue(nxt.try_admit())  # the lost job no longer holds its place

    def test_an_old_protocol_exclusive_waiter_keeps_new_jobs_out(self):
        # A waiting exclusive job of the tool before tickets holds .gate.lock
        # and has no ticket: new jobs of both classes wait for it.
        make, root = self.admission()
        gate = os.open(root / ".gate.lock", os.O_RDWR | os.O_CREAT, 0o644)
        self.addCleanup(os.close, gate)
        fcntl.flock(gate, fcntl.LOCK_EX)
        self.record("old", "exclusive", None)
        shared = make("shared", ticket=1, name="new-shared")
        excl = make("exclusive", ticket=2, name="new-excl")
        for job in (shared, excl):
            self.assertFalse(job.try_admit())
            self.assertEqual([i["name"] for i in job.ahead], ["old"])
        self.assertIn("old (exclusive, no ticket: old protocol)",
                      runpy.run_path(str(TOOL))["blockers"](root, "new-shared"))
        # With its record gone but its gate still held, a shared job still respects the gate;
        # an exclusive job of this tool never takes the gate at all.
        shutil.rmtree(root / "old")
        self.assertFalse(shared.try_admit())
        self.assertTrue(excl.try_admit())
        excl.close()
        fcntl.flock(gate, fcntl.LOCK_UN)
        self.assertTrue(shared.try_admit())

    def test_the_exclusive_head_holds_the_gate_against_old_protocol_shared_jobs(self):
        # A stream of shared jobs from a copy of the tool before tickets ignores
        # the queue; the gate, held by the exclusive head while it waits, keeps
        # them out, as that copy's own exclusive jobs did.
        make, root = self.admission()
        running = os.open(root / ".gpu.lock", os.O_RDWR | os.O_CREAT, 0o644)  # a running shared job
        self.addCleanup(os.close, running)
        fcntl.flock(running, fcntl.LOCK_SH)
        self.record("e", "exclusive", 1)
        e = make("exclusive", ticket=1, name="e")
        self.assertFalse(e.try_admit())
        self.assertIsNotNone(e.gate_fd)

        def old_shared_passes_the_gate() -> bool:
            gate = os.open(root / ".gate.lock", os.O_RDWR | os.O_CREAT, 0o644)
            try:
                return runpy.run_path(str(TOOL))["try_flock"](gate, fcntl.LOCK_SH)
            finally:
                os.close(gate)

        self.assertFalse(old_shared_passes_the_gate())
        # A ticketless job started later (a stale copy) does not get ahead of it.
        self.record("stale", "shared", None, start=time.time() + 1)
        self.assertFalse(e.try_admit())
        self.assertEqual(e.ahead, [])
        self.assertFalse(old_shared_passes_the_gate())
        # One that waited since before the deployment does: the head lets it through the gate.
        shutil.rmtree(root / "stale")
        self.record("before", "shared", None, start=time.time() - 3600)
        self.assertFalse(e.try_admit())
        self.assertEqual([i["name"] for i in e.ahead], ["before"])
        self.assertIsNone(e.gate_fd)
        self.assertTrue(old_shared_passes_the_gate())
        shutil.rmtree(root / "before")
        fcntl.flock(running, fcntl.LOCK_UN)
        self.assertTrue(e.try_admit())
        self.assertIsNone(e.gate_fd)  # dropped on admission
        self.assertTrue(old_shared_passes_the_gate())

    def test_a_shared_job_takes_any_free_slot_within_its_count(self):
        make, root = self.admission()
        held = os.open(root / ".shared.0.lock", os.O_RDWR | os.O_CREAT, 0o644)
        self.addCleanup(os.close, held)
        fcntl.flock(held, fcntl.LOCK_EX)
        one = make("shared", 1, 1, "one")
        self.assertFalse(one.try_admit())  # one slot taken: its count of 1 is used up
        two = make("shared", 2, 2, "two")
        self.assertTrue(two.try_admit())
        self.assertEqual(two.slot, 1)
        fcntl.flock(held, fcntl.LOCK_UN)
        two.close()
        # Slot 1 taken by a job of count 2, slot 0 free: a job of count 2 takes slot 0.
        other = os.open(root / ".shared.1.lock", os.O_RDWR)
        self.addCleanup(os.close, other)
        fcntl.flock(other, fcntl.LOCK_EX)
        again = make("shared", 2, 3, "again")
        self.assertTrue(again.try_admit())
        self.assertEqual(again.slot, 0)
        third = make("shared", 3, 4, "third")
        self.assertTrue(third.try_admit())  # a count of 3 sees both taken and a third index
        self.assertEqual(third.slot, 2)
        self.assertFalse(make("shared", 3, 5, "fourth").try_admit())

    def test_a_shared_job_waiting_for_a_slot_holds_no_lock(self):
        make, root = self.admission()
        first = make("shared", 1, 1, "first")
        self.assertTrue(first.try_admit())
        waiting = make("shared", 1, 2, "waiting")
        self.assertFalse(waiting.try_admit())
        self.assertIsNone(waiting.slot_fd)
        first.close()
        probe = os.open(root / ".gpu.lock", os.O_RDWR)
        self.addCleanup(os.close, probe)
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)  # the waiting job keeps nothing shared
        fcntl.flock(probe, fcntl.LOCK_UN)
        self.assertTrue(waiting.try_admit())

    def test_tickets_grow_and_survive_a_lost_counter(self):
        tool = runpy.run_path(str(TOOL))
        root = self.tmp / "jobs"
        root.mkdir()
        self.assertEqual([tool["next_ticket"](root) for _ in range(3)], [1, 2, 3])
        self.record("queued", "shared", 41)
        (root / ".ticket").unlink()
        self.assertEqual(tool["next_ticket"](root), 42)  # resumes above every recorded ticket
        (root / ".ticket").write_text("garbage")
        self.assertEqual(tool["next_ticket"](root), 42)
        self.assertEqual(tool["next_ticket"](root), 43)

    def overlap_script(self, name: str, hold: float) -> str:
        """A child that lists who runs beside it as it starts and before it ends.

        Each child marks itself before it lists, so of two that overlap at
        least one sees the other."""
        running, seen = self.tmp / "running", self.tmp / "seen"
        return (f"touch {running / name}; ls {running} > {seen / name}.start; sleep {hold}; "
                f"ls {running} > {seen / name}.end; rm {running / name}")

    def check_overlaps(self, names: list[str]) -> None:
        for name in names:
            for when in ("start", "end"):
                beside = set((self.tmp / "seen" / f"{name}.{when}").read_text().split()) - {name}
                if name.startswith("excl"):
                    self.assertEqual(beside, set(), f"{name} ran beside {beside} at its {when}")
                else:
                    self.assertFalse({b for b in beside if b.startswith("excl")},
                                     f"{name} ran beside an exclusive job at its {when}")
                    self.assertLessEqual(len(beside), 1, f"{name} ran beside {beside} at its {when}")

    def test_mixed_waiting_jobs_never_overlap_an_exclusive_one(self):
        # Exclusive and shared supervisors started together, all waiting for one another.
        (self.tmp / "running").mkdir()
        (self.tmp / "seen").mkdir()
        names = [f"excl{i}" for i in range(3)] + [f"shrd{i}" for i in range(6)]
        names = [names[i] for i in (3, 0, 4, 5, 1, 6, 7, 2, 8)]  # interleaved start order
        procs = [subprocess.Popen([sys.executable, "-B", str(TOOL), "start", "--name", name,
                                   "--gpu" if name.startswith("excl") else "--shared", "--",
                                   "bash", "-c", self.overlap_script(name, 0.3)],
                                  env=self.env, cwd=self.tmp, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL) for name in names]
        self.assertEqual([p.wait(timeout=60) for p in procs], [0] * len(names))
        self.started += names
        for name in names:
            self.assertEqual(self.wait(name, timeout=60)[0].returncode, 0, name)
        self.check_overlaps(names)

    def test_racing_no_wait_starts_of_both_classes_admit_a_valid_set(self):
        # Exclusive and shared --no-wait starts at once: one exclusive job, or
        # up to two shared ones, never a mix; and never nothing.
        for round_ in range(3):
            names = [f"excl{round_}x{i}" if i % 3 == 0 else f"shrd{round_}x{i}" for i in range(9)]
            procs = [subprocess.Popen([sys.executable, "-B", str(TOOL), "start", "--name", name,
                                       "--gpu" if name.startswith("excl") else "--shared", "--no-wait",
                                       "--", "sleep", "60"], env=self.env, cwd=self.tmp,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                     for name in names]
            admitted = [n for n, p in zip(names, procs) if p.wait(timeout=60) == 0]
            self.started += admitted
            exclusive = [n for n in admitted if n.startswith("excl")]
            self.assertTrue(admitted)
            self.assertTrue(admitted == exclusive[:1] or (not exclusive and len(admitted) <= 2), admitted)
            for name in admitted:
                self.assertEqual(self.run_tool("kill", name).returncode, 0)

    def test_a_no_wait_start_from_before_shared_jobs_keeps_its_lock(self):
        # A `start` already running as the tool is replaced passes `gpu_fd`, the
        # older name of `lock_fds`, to a supervisor from the new file.
        root = self.tmp / "jobs"
        job_dir = root / "old"
        job_dir.mkdir(parents=True)
        fd = os.open(root / ".gpu.lock", os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        job = {"name": "old", "host": socket.gethostname(), "cwd": str(self.tmp),
               "log": str(job_dir / "log"), "command": ["sleep", "60"], "steps_file": None,
               "gpu": True, "timeout": None, "step_timeout": None, "grace": 1.0,
               "stop_on_fail": False, "start": time.time(), "umask": 0o022, "gpu_fd": fd}
        write_atomic(job_dir / "job.json", job)
        with open(job_dir / "log", "ab") as out:
            sup = subprocess.Popen([sys.executable, "-B", str(TOOL), "_supervise", str(job_dir)],
                                   env=self.env, cwd=self.tmp, stdin=subprocess.DEVNULL, stdout=out,
                                   stderr=out, start_new_session=True, pass_fds=(fd,))
        os.close(fd)
        job["supervisor"] = {"pid": sup.pid, "start_ticks": int(pathlib.Path(f"/proc/{sup.pid}/stat")
                                                              .read_text().rsplit(")", 1)[1].split()[19])}
        write_atomic(job_dir / "job.json", job)
        self.started.append("old")
        self.wait_for(lambda: (job_dir / "child.json").exists())  # never waits on its own lock
        for flag in ("--gpu", "--shared"):
            refused = self.run_tool("start", "--name", "next", flag, "--no-wait", "--", "true")
            self.assertEqual(refused.returncode, 1, refused.stdout)
        self.assertEqual(self.run_tool("kill", "old").returncode, 0)
        sup.wait(timeout=30)

    def test_a_start_from_before_tickets_gets_its_ticket_from_the_supervisor(self):
        # A `start` from before tickets, still running as the tool is replaced,
        # writes no ticket; the new supervisor takes one before it waits.
        self.start("hold", "--gpu", "--", "bash", "-c", self.until(self.tmp / "release"))
        self.wait_for(lambda: self.state("hold").get("admitted"))
        root = self.tmp / "jobs"
        job_dir = root / "old"
        job_dir.mkdir()
        job = {"name": "old", "host": socket.gethostname(), "cwd": str(self.tmp),
               "log": str(job_dir / "log"), "command": ["bash", "-c", self.mark("old")], "steps_file": None,
               "class": "shared", "gpu": False, "shared_slots": 2, "timeout": None, "step_timeout": None,
               "grace": 1.0, "stop_on_fail": False, "start": time.time(), "umask": 0o022,
               "lock_fds": None, "lock_slot": None}
        write_atomic(job_dir / "job.json", job)
        with open(job_dir / "log", "ab") as out:
            sup = subprocess.Popen([sys.executable, "-B", str(TOOL), "_supervise", str(job_dir)],
                                   env=self.env, cwd=self.tmp, stdin=subprocess.DEVNULL, stdout=out,
                                   stderr=out, start_new_session=True)
        job["supervisor"] = {"pid": sup.pid, "start_ticks": int(pathlib.Path(f"/proc/{sup.pid}/stat")
                                                              .read_text().rsplit(")", 1)[1].split()[19])}
        write_atomic(job_dir / "job.json", job)
        self.started.append("old")
        self.wait_for(lambda: self.state("old").get("gpu_waiting"))
        self.assertEqual(self.state("old")["ticket"], 2)  # after hold's ticket 1
        self.start("new", "--shared", "--", "bash", "-c", self.mark("new"))
        self.assertEqual(self.state("new")["ticket"], 3)
        (self.tmp / "release").touch()
        self.assertEqual(self.wait("old")[0].returncode, 0)
        self.assertEqual(self.wait("new")[0].returncode, 0)
        sup.wait(timeout=30)

    def test_a_supervisor_whose_start_died_records_itself(self):
        # `start` killed between launching the supervisor and recording it:
        # the supervisor records itself, so the queue and `kill` see it.
        job_dir = self.tmp / "jobs" / "orphaned-start"
        job_dir.mkdir(parents=True)
        write_atomic(job_dir / "job.json", {
            "name": "orphaned-start", "host": socket.gethostname(), "cwd": str(self.tmp),
            "log": str(job_dir / "log"), "command": ["sleep", "60"], "steps_file": None, "class": "shared",
            "gpu": False, "shared_slots": 2, "ticket": 1, "timeout": None, "step_timeout": None,
            "grace": 1.0, "stop_on_fail": False, "start": time.time(), "umask": 0o022,
            "lock_fds": None, "lock_slot": None})
        with open(job_dir / "log", "ab") as out:
            sup = subprocess.Popen([sys.executable, "-B", str(TOOL), "_supervise", str(job_dir)],
                                   env=self.env, cwd=self.tmp, stdin=subprocess.DEVNULL, stdout=out,
                                   stderr=out, start_new_session=True)
        self.started.append("orphaned-start")
        self.wait_for(lambda: self.state("orphaned-start").get("admitted"))
        self.assertEqual(self.state("orphaned-start")["supervisor"]["pid"], sup.pid)
        self.assertEqual(self.run_tool("kill", "orphaned-start").returncode, 0)
        sup.wait(timeout=30)

    def test_a_corrupt_record_never_stops_the_queue(self):
        release = self.tmp / "release"
        self.start("hold", "--gpu", "--", "bash", "-c", self.until(release))
        self.wait_for(lambda: self.state("hold").get("admitted"))
        self.start("queued", "--shared", "--", "bash", "-c", self.mark("queued"))
        self.wait_for(lambda: self.state("queued").get("gpu_waiting"))
        for name, data in (("undecodable", b"\xff{not utf-8"), ("array", b"[1]"), ("garbage", b"{")):
            (self.tmp / "jobs" / name).mkdir()
            (self.tmp / "jobs" / name / "job.json").write_bytes(data)
        unreadable = self.tmp / "jobs" / "unreadable"
        unreadable.mkdir()
        (unreadable / "job.json").write_text("{}")
        (unreadable / "job.json").chmod(0)
        (self.tmp / "jobs" / "queued" / "steps.json").write_bytes(b"[2]")
        time.sleep(2.5)  # waiting rounds over the bad records
        status = self.run_tool("status")
        self.assertEqual(status.returncode, 0, status.stderr)
        self.assertIn("undecodable", status.stdout)
        self.assertEqual(self.run_tool("busy").returncode, 1)
        release.touch()
        result, _ = self.wait("queued")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.marks(), ["queued"])

    def test_kill_ends_a_stopped_waiting_supervisor(self):
        release = self.tmp / "release"
        self.start("hold", "--gpu", "--", "bash", "-c", self.until(release))
        self.wait_for(lambda: self.state("hold").get("admitted"))
        self.start("stuck", "--gpu", "--grace", "1", "--", "true")
        self.start("next", "--shared", "--", "bash", "-c", self.mark("next"))
        self.wait_for(lambda: self.state("next").get("gpu_waiting"))
        os.kill(self.state("stuck")["supervisor"]["pid"], signal.SIGSTOP)  # a hung head
        killed = self.run_tool("kill", "stuck")
        self.assertEqual(killed.returncode, 0, killed.stdout)
        info = self.state("stuck")
        self.assertEqual(info["state"], "killed")
        self.assertIn("SIGKILL", info["reason"])
        release.touch()
        self.assertEqual(self.wait("next")[0].returncode, 0)
        self.assertEqual(self.marks(), ["next"])

    # ------------------------------------------------------------ arrival order

    def ordered_job(self, name: str, cls: str, *flags: str, partner: str | None = None) -> None:
        """A job that marks its start and end; with a partner, it ends only once the partner started."""
        meet = f"touch {self.tmp / name}; {self.until(self.tmp / partner)}; " if partner else "sleep 0.3; "
        self.start(name, cls, *flags, "--timeout", "60", "--", "bash", "-c",
                   f"{self.mark(name + '-start')}; {meet}{self.mark(name + '-end')}")

    def test_jobs_are_admitted_in_arrival_order_across_classes(self):
        # One exclusive job holds the host while six more queue behind it;
        # shared jobs with consecutive tickets run together, and nothing overtakes
        # (with timing windows off: test_a_timing_window_runs_queued_exclusive_jobs_back_to_back).
        self.env["LLMP_JOBS_WINDOW_JOBS"] = "0"
        release = self.tmp / "release"
        self.start("hold", "--gpu", "--", "bash", "-c", self.until(release))
        self.wait_for(lambda: self.state("hold").get("admitted"))
        order = [("s1", "--shared", None), ("e1", "--gpu", None), ("s2", "--shared", "s3"),
                 ("s3", "--shared", "s2"), ("e2", "--gpu", None), ("s4", "--shared", None)]
        for name, cls, partner in order:
            self.ordered_job(name, cls, partner=partner)
        for name, _, _ in order:
            self.wait_for(lambda n=name: self.state(n).get("gpu_waiting"))
        for position, (name, _, _) in enumerate(order, 1):
            info = self.state(name)
            self.assertEqual((info["ticket"], info["queue_position"]), (position + 1, position))
        self.assertIn("ticket 3, #2 in the queue", self.run_tool("status", "e1").stdout)
        busy = self.run_tool("busy")
        self.assertEqual(busy.returncode, 1, busy.stdout)
        waiting = [line.split()[2] for line in busy.stdout.splitlines() if " waiting for " in line]
        self.assertEqual(waiting, [name for name, _, _ in order])
        self.assertIn("shared job s1 waiting for a shared slot", busy.stdout)
        self.assertIn("(#1 in the queue, ticket 2;", busy.stdout)
        self.assertIn("exclusive: 1 running, 2 waiting; shared: 0 of 6 running, 4 waiting", busy.stdout)
        time.sleep(1.5)  # a few admission rounds: nothing starts beside the exclusive job
        self.assertEqual(self.marks(), [])
        release.touch()
        for name, _, _ in order:
            self.assertEqual(self.wait(name, timeout=60)[0].returncode, 0, name)
        marks = self.marks()
        # s2 and s3 overlap (each ends only after the other started); everything else is in turn.
        self.assertEqual(marks[:4], ["s1-start", "s1-end", "e1-start", "e1-end"])
        self.assertEqual(sorted(marks[4:6]), ["s2-start", "s3-start"])
        self.assertEqual(sorted(marks[6:8]), ["s2-end", "s3-end"])
        self.assertEqual(marks[8:], ["e2-start", "e2-end", "s4-start", "s4-end"])
        admitted = [self.state(name)["admitted"] for name, _, _ in order]
        # s2 and s3 start together: s3 may be resource-backfilled a poll before s2, since it delays
        # nothing s2 needs (slice backfill); no job overtakes one outside its pair.
        admitted[2:4] = sorted(admitted[2:4])
        self.assertEqual(admitted, sorted(admitted))
        self.assertIn("waiting ahead in arrival order: s1 (shared, ticket 2)",
                      pathlib.Path(self.state("e1")["log"]).read_text())

    def test_a_waiting_job_with_a_dead_supervisor_leaves_the_queue(self):
        release = self.tmp / "release"
        self.start("hold", "--gpu", "--", "bash", "-c", self.until(release))
        self.wait_for(lambda: self.state("hold").get("admitted"))
        self.start("doomed", "--gpu", "--", "bash", "-c", self.mark("doomed"))
        self.start("next", "--shared", "--", "bash", "-c", self.mark("next"))
        self.wait_for(lambda: self.state("next").get("gpu_waiting"))
        self.assertEqual(self.state("next")["queue_position"], 2)
        self.lose_supervisor("doomed")  # it waited: no child, no orphans
        self.assertFalse(self.state("doomed").get("orphans"))
        self.assertEqual(self.state("next")["queue_position"], 1)
        release.touch()
        self.assertEqual(self.wait("next")[0].returncode, 0)
        self.assertEqual(self.marks(), ["next"])

    def test_an_orphaned_group_blocks_the_queue_head(self):
        self.start("doomed", "--gpu", "--", "sleep", "60")
        self.wait_for(lambda: (self.tmp / "jobs" / "doomed" / "child.json").exists())
        self.lose_supervisor("doomed")
        self.assertTrue(self.state("doomed")["orphans"])
        self.ordered_job("s1", "--shared")
        self.ordered_job("e1", "--gpu")
        for name in ("s1", "e1"):
            self.wait_for(lambda n=name: self.state(n).get("gpu_waiting"))
        time.sleep(1.5)
        self.assertEqual(self.marks(), [])  # neither the head nor the job behind it starts
        self.assertEqual(self.run_tool("kill", "doomed").returncode, 0)
        for name in ("s1", "e1"):
            self.assertEqual(self.wait(name)[0].returncode, 0)
        self.assertEqual(self.marks(), ["s1-start", "s1-end", "e1-start", "e1-end"])

    def old_exclusive_waiter(self, name: str) -> subprocess.Popen:
        """A waiting exclusive job of the tool before tickets: it holds .gate.lock while it waits for
        .gpu.lock, then records its admission and runs; its record has no ticket."""
        root = self.tmp / "jobs"
        job_dir = root / name
        job_dir.mkdir()
        ready = self.tmp / f"{name}.ready"
        script = (
            "import fcntl,json,os,sys,time\n"
            f"root={str(root)!r}; d={str(job_dir)!r}\n"
            "gate=os.open(root+'/.gate.lock',os.O_RDWR|os.O_CREAT,0o644); fcntl.flock(gate,fcntl.LOCK_EX)\n"
            f"open({str(ready)!r},'w').close()\n"
            "gpu=os.open(root+'/.gpu.lock',os.O_RDWR|os.O_CREAT,0o644)\n"
            "while True:\n"
            "    try: fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB); break\n"
            "    except OSError: time.sleep(0.1)\n"
            "os.close(gate)\n"
            "open(d+'/gpu.json','w').write(json.dumps({'acquired':time.time()}))\n"
            f"open({str(self.tmp / 'marks')!r},'a').write('{name}-start\\n'); time.sleep(0.5)\n"
            f"open({str(self.tmp / 'marks')!r},'a').write('{name}-end\\n')\n"
            "open(d+'/final.json','w').write(json.dumps({'state':'done','rc':0,'end':time.time()}))\n")
        proc = subprocess.Popen([sys.executable, "-B", "-c", script], start_new_session=True)
        self.addCleanup(lambda: (proc.kill(), proc.wait()))
        self.record(name, "exclusive", None, pid=proc.pid)
        self.wait_for(ready.exists)
        return proc

    def test_jobs_wait_behind_an_old_protocol_waiter(self):
        # Deployed while a job of the tool before tickets waits: it keeps its
        # place ahead of every new job, and nothing overlaps it.
        release = self.tmp / "release"
        self.start("hold", "--shared", "--", "bash", "-c", self.until(release))
        self.wait_for(lambda: self.state("hold").get("admitted"))
        old = self.old_exclusive_waiter("old")
        self.ordered_job("s1", "--shared")  # a slot is free, but the old job waits ahead
        self.ordered_job("e1", "--gpu")
        for name in ("s1", "e1"):
            self.wait_for(lambda n=name: self.state(n).get("gpu_waiting"))
        busy = self.run_tool("busy")
        self.assertIn("exclusive job old waiting for the GPU", busy.stdout)
        self.assertIn("(#1 in the queue, ticket none (old protocol);", busy.stdout)
        self.assertIn("old (exclusive, no ticket: old protocol)",
                      pathlib.Path(self.state("s1")["log"]).read_text())
        time.sleep(1.5)
        self.assertEqual(self.marks(), [])
        release.touch()
        old.wait(timeout=30)
        for name in ("s1", "e1"):
            self.assertEqual(self.wait(name)[0].returncode, 0)
        self.assertEqual(self.marks(), ["old-start", "old-end", "s1-start", "s1-end", "e1-start", "e1-end"])

    # ------------------------------------------------------------ functional GPU jobs

    def test_functional_flags_are_checked(self):
        cases = [(["--gpu-functional", "--mem", "lots"], "not a size"),
                 (["--gpu-functional", "--mem", "129G"], "exceeds this host"),
                 (["--gpu", "--mem", "8G"], "--mem applies"),
                 (["--mem", "8G"], "--mem applies"),
                 (["--gpu-functional", "--shared", "--mem", "8G"], "exclusive of one another")]
        for flags, error in cases:
            refused = self.run_tool("start", "--name", "x", *flags, "--", "true")
            self.assertNotEqual(refused.returncode, 0, flags)
            self.assertIn(error, refused.stderr, flags)
        self.assertFalse((self.tmp / "jobs" / "x").exists())
        self.start("fits", "--gpu-functional", "--mem", "112G", "--", "true")  # 8 in use + 112 + 8 = 128
        self.assertEqual(self.wait("fits")[0].returncode, 0)
        self.assertEqual(self.state("fits")["mem"], 112 << 30)

    def test_functional_jobs_overlap_each_other_and_shared_jobs_while_memory_fits(self):
        # Each finishes only once the other two have started: all three run together.
        # Each arrives once the one before it was admitted, so none waits behind an
        # earlier arrival its supervisor has not admitted yet (a loaded host's
        # admission lag, F70): any wait left in a log is one for a resource.
        names = ("model-a", "model-b", "build")
        for me in names:
            others = "; ".join(self.until(self.tmp / o) for o in names if o != me)
            flags = ["--shared"] if me == "build" else ["--gpu-functional", "--mem", "40G"]
            self.start(me, *flags, "--", "bash", "-c", f"touch {self.tmp / me}; {others}")
            self.wait_for(lambda: self.state(me).get("admitted"))
        for me in names:
            self.assertEqual(self.wait(me)[0].returncode, 0, me)
            self.assertNotIn("waiting", pathlib.Path(self.state(me)["log"]).read_text())
        info = self.state("model-a")
        self.assertEqual((info["class"], info.get("slot")), ("functional", None))
        self.assertEqual(self.state("build")["mem"], 16 << 30)  # the shared default

    def test_a_functional_job_waits_for_memory_and_keeps_its_place(self):
        release = self.tmp / "release"
        self.start("big", "--gpu-functional", "--mem", "60G", "--", "bash", "-c",
                   f"{self.mark('big-start')}; {self.until(release)}; {self.mark('big-end')}")
        self.wait_for(lambda: self.marks() == ["big-start"])
        # 60 reserved + 70 + 8 headroom > 128: it waits, though no lock holds it.
        self.ordered_job("next", "--gpu-functional", "--mem", "70G")
        self.wait_for(lambda: self.state("next").get("gpu_waiting"))
        self.assertIn("waiting for memory", self.run_tool("status").stdout)
        # A build would fit beside "big", but arrived after "next": it waits behind it.
        self.ordered_job("build", "--shared")
        self.wait_for(lambda: self.state("build").get("gpu_waiting"))
        busy = self.run_tool("busy")
        self.assertEqual(busy.returncode, 3, busy.stdout)
        self.assertIn("functional job big running for", busy.stdout)
        self.assertIn("60.0G reserved", busy.stdout)
        self.assertIn("functional job next waiting for memory", busy.stdout)
        self.assertIn("functional: 1 running, 1 waiting", busy.stdout)
        self.assertIn("memory: 60.0G reserved, 120.0G of 128.0G available", busy.stdout)
        refused = self.run_tool("start", "--name", "eager", "--gpu-functional", "--mem", "1G", "--no-wait",
                                "--", "true")
        self.assertEqual(refused.returncode, 1, refused.stdout)
        self.assertIn("waiting ahead in arrival order: next (functional", refused.stderr)
        time.sleep(1.5)  # a few admission rounds: neither starts
        self.assertEqual(self.marks(), ["big-start"])
        release.touch()
        self.assertEqual(self.wait("next")[0].returncode, 0)
        self.assertEqual(self.wait("build")[0].returncode, 0)
        # Once big ends both fit: build may be resource-backfilled a poll before next (it delays nothing).
        self.assertEqual(self.marks()[:2], ["big-start", "big-end"])
        marks = self.marks()
        self.assertGreater(min(marks.index("build-start"), marks.index("next-start")), marks.index("big-end"))
        log = pathlib.Path(self.state("next")["log"]).read_text()
        self.assertIn("memory: needs 70.0G with 60.0G of 128.0G committed (60.0G reserved by 1 job(s)", log)

    def hold_memory(self, name="hold", mem="1G") -> pathlib.Path:
        """A functional job holding `mem` until the returned path exists, so the host is not idle."""
        release = self.tmp / f"release-{name}"
        self.start(name, "--gpu-functional", "--mem", mem, "--", "bash", "-c", self.until(release))
        self.wait_for(lambda: self.state(name).get("admitted"))
        return release

    def test_memory_in_use_outside_the_reservations_counts(self):
        self.hold_memory()
        self.set_memory(total_gib=128, available_gib=50)  # 78 GiB used by work outside spark-job
        self.start("model", "--gpu-functional", "--mem", "60G", "--", "bash", "-c", self.mark("model"))
        self.wait_for(lambda: self.state("model").get("gpu_waiting"))
        refused = self.run_tool("start", "--name", "small", "--shared", "--no-wait", "--mem", "1G", "--", "true")
        self.assertEqual(refused.returncode, 1, refused.stdout)  # behind "model" in the queue
        time.sleep(1.5)
        self.assertEqual(self.marks(), [])
        self.set_memory(total_gib=128, available_gib=70)  # 58 used: 58 + 60 + 8 <= 128
        self.assertEqual(self.wait("model")[0].returncode, 0)
        self.assertEqual(self.marks(), ["model"])

    def test_an_idle_host_admits_any_need(self):
        # 78 GiB in use outside spark-job and nothing running: waiting frees nothing.
        self.set_memory(total_gib=128, available_gib=50)
        self.start("big", "--gpu-functional", "--mem", "100G", "--", "bash", "-c", "sleep 1")
        self.wait_for(lambda: self.state("big").get("admitted"))
        refused = self.run_tool("start", "--name", "next", "--gpu-functional", "--mem", "30G", "--no-wait",
                                "--", "true")
        self.assertEqual(refused.returncode, 1, refused.stdout)  # 100 reserved + 30 + 8 > 128
        self.assertIn("memory: needs 30.0G with 100.0G of 128.0G committed", refused.stderr)
        self.assertEqual(self.wait("big")[0].returncode, 0)

    def test_a_shared_job_waits_for_memory_too(self):
        self.hold_memory()
        self.set_memory(total_gib=128, available_gib=20)
        refused = self.run_tool("start", "--name", "build", "--shared", "--no-wait", "--", "true")
        self.assertEqual(refused.returncode, 1, refused.stdout)
        self.assertIn("no shared slot: hold (functional, running for", refused.stderr)
        self.assertIn("memory: needs 16.0G with 108.0G of 128.0G committed", refused.stderr)
        self.start("build", "--shared", "--", "bash", "-c", self.mark("build"))
        self.wait_for(lambda: self.state("build").get("gpu_waiting"))
        self.assertEqual(self.state("build").get("slot"), None)  # no slot held while it waits
        self.set_memory(total_gib=128, available_gib=40)
        self.assertEqual(self.wait("build")[0].returncode, 0)

    def test_functional_and_exclusive_jobs_never_overlap(self):
        self.ordered_job("model", "--gpu-functional", "--mem", "20G")
        self.ordered_job("measure", "--gpu")
        self.ordered_job("model2", "--gpu-functional", "--mem", "20G")
        for name in ("model", "measure", "model2"):
            self.assertEqual(self.wait(name)[0].returncode, 0, name)
        self.assertEqual(self.marks(), ["model-start", "model-end", "measure-start", "measure-end",
                                        "model2-start", "model2-end"])

    def test_admission_counts_reservations_of_admitted_and_orphaned_jobs(self):
        make, _ = self.admission()
        self.record("build", "shared", 1, admitted=True)  # no --mem: 16 GiB
        self.record("model", "functional", 2, admitted=True, mem=50 << 30)
        self.record("waiting", "functional", 3, mem=90 << 30)  # waits: reserves nothing
        dead = subprocess.Popen(["sleep", "60"])
        self.addCleanup(dead.kill)
        lost_dir = self.record("lost", "functional", 4, pid=dead.pid, admitted=True, mem=10 << 30)
        (lost_dir / "child.json").write_text(json.dumps({"pid": dead.pid, "pgid": os.getpgid(os.getpid())}))
        dead.kill()
        dead.wait()
        self.assertTrue(self.state("lost")["orphans"])  # this process's group survives
        fits = runpy.run_path(str(TOOL))["memory_room"]
        # 16 + 50 + 10 reserved; 128 - 76 - 8 = 44 left.
        self.assertTrue(fits(self.tmp / "jobs", 44 << 30)[0])
        ok, detail = fits(self.tmp / "jobs", (44 << 30) + 1)
        self.assertFalse(ok)
        self.assertIn("76.0G reserved by 3 job(s)", detail)
        self.set_memory(total_gib=128, available_gib=28)  # 100 in use: more than reserved
        self.assertTrue(fits(self.tmp / "jobs", 20 << 30)[0])
        self.assertFalse(fits(self.tmp / "jobs", (20 << 30) + 1)[0])
        # The waiting job comes first in the queue, whatever memory says.
        self.set_memory(total_gib=128, available_gib=120)
        later = make("functional", ticket=5, name="later", mem=1 << 30)
        self.record("later", "functional", 5, mem=1 << 30)
        self.assertFalse(later.try_admit())
        self.assertEqual([i["name"] for i in later.ahead], ["waiting"])

    # ------------------------------------------------------------ one waiting exclusive job per owner

    def test_an_owner_has_one_waiting_exclusive_job_per_host(self):
        release = self.hold_memory()  # a running functional job keeps exclusive jobs waiting
        self.start("gate1", "--gpu", "--owner", "d3ai", "--", "true")
        self.wait_for(lambda: self.state("gate1").get("gpu_waiting"))
        self.assertEqual(self.state("gate1")["owner"], "d3ai")
        refused = self.run_tool("start", "--name", "gate2", "--gpu", "--owner", "d3ai", "--", "true")
        self.assertEqual(refused.returncode, 4, refused.stdout)
        self.assertIn("d3ai already has a waiting --gpu or --gpu-functional job here: gate1 (exclusive, ticket",
                      refused.stderr)
        self.assertIn("--steps", refused.stderr)
        self.assertFalse((self.tmp / "jobs" / "gate2").exists())
        # From the environment, and a functional job too: the same owner, the same one ticket.
        self.env["LLMP_JOB_OWNER"] = "d3ai"
        self.assertEqual(self.run_tool("start", "--name", "gate2", "--gpu", "--", "true").returncode, 4)
        self.assertEqual(self.run_tool("start", "--name", "gate2", "--gpu-functional", "--mem", "2G", "--",
                                       "true").returncode, 4)
        del self.env["LLMP_JOB_OWNER"]
        # -C names the owner by its full path: another tree of the same basename is another owner.
        tree = self.tmp / "a" / "wt"
        tree.mkdir(parents=True)
        self.start("tree1", "--gpu", "-C", str(tree), "--", "true")
        self.assertEqual(self.state("tree1")["owner"], str(tree))
        self.assertEqual(self.run_tool("start", "--name", "tree2", "--gpu", "-C", str(tree), "--",
                                       "true").returncode, 4)
        other = self.tmp / "b" / "wt"
        other.mkdir(parents=True)
        self.start("tree3", "--gpu", "-C", str(other), "--", "true")
        # Other owners, no owner, and other classes are not limited.
        self.start("other", "--gpu", "--owner", "d5", "--", "true")
        self.start("anon", "--gpu", "--", "true")
        self.start("build", "--shared", "--owner", "d3ai", "--", "true")
        release.touch()
        self.assertEqual(self.wait("gate1")[0].returncode, 0)
        # Once it ran, the owner may queue the next.
        self.start("gate2", "--gpu", "--owner", "d3ai", "--", "true")
        for name in ("other", "anon", "build", "gate2", "tree1", "tree3"):
            self.assertEqual(self.wait(name)[0].returncode, 0, name)

    def test_fixed_name_overlap_guard_and_no_wait_preserve_finished_record(self):
        # First finish a run of `prod-batch`, then hold the host so a refused `--no-wait`
        # replacement must leave the finished record intact and a waiting `prod-batch`
        # re-submitted with the same `--name` and `--owner` exits 1 (active name), not 4.
        self.start("prod-batch", "--", "bash", "-c", "echo first-run")
        self.assertEqual(self.wait("prod-batch")[0].returncode, 0)
        release = self.hold_memory()
        no_wait = self.run_tool("start", "--name", "prod-batch", "--owner", "prod-batch",
                                "--gpu", "--no-wait", "--", "true")
        self.assertEqual(no_wait.returncode, 1, no_wait.stderr)
        self.assertEqual(self.state("prod-batch")["state"], "done")
        self.assertIn("first-run", pathlib.Path(self.state("prod-batch")["log"]).read_text())
        self.start("prod-batch", "--owner", "prod-batch", "--gpu", "--", "true")
        self.wait_for(lambda: self.state("prod-batch").get("gpu_waiting"))
        overlap = self.run_tool("start", "--name", "prod-batch", "--owner", "prod-batch",
                                "--gpu", "--", "true")
        self.assertEqual(overlap.returncode, 1, overlap.stderr)
        self.assertIn("pick another name or kill it", overlap.stderr)
        release.touch()
        self.assertEqual(self.wait("prod-batch")[0].returncode, 0)

    def test_functional_steps_run_in_a_memory_scope_and_see_their_declaration(self):
        self.start("model", "--gpu-functional", "--mem", "2G", "--", "bash", "-c", "echo mem=$LLMP_JOB_MEM")
        self.assertEqual(self.wait("model")[0].returncode, 0)
        log = pathlib.Path(self.state("model")["log"]).read_text()
        self.assertIn(f"mem={2 << 30}", log)
        self.assertIn("user scope with MemoryMax=2.0G", log)
        self.assertIn(f"--user --scope --quiet -p MemoryMax={2 << 30} -p MemorySwapMax=0 -- bash -c", self.scopes.read_text())
        # A shared job is held to its --mem only when it gave one.
        self.start("build", "--shared", "--", "bash", "-c", "echo mem=$LLMP_JOB_MEM")
        self.assertEqual(self.wait("build")[0].returncode, 0)
        self.assertNotIn("MemoryMax", pathlib.Path(self.state("build")["log"]).read_text())
        self.assertIn(f"mem={16 << 30}", pathlib.Path(self.state("build")["log"]).read_text())

    def test_without_a_user_scope_the_declaration_is_not_enforced_and_says_so(self):
        self.env["FAKE_SCOPE_FAIL"] = "1"
        self.start("model", "--gpu-functional", "--mem", "2G", "--", "true")
        self.assertEqual(self.wait("model")[0].returncode, 0)
        self.assertIn("declared, not enforced", pathlib.Path(self.state("model")["log"]).read_text())

    def test_mem_needs_a_unit_and_at_least_1g(self):
        for value in ("100", "512M", "0.5G"):
            refused = self.run_tool("start", "--name", "x", "--gpu-functional", "--mem", value, "--", "true")
            self.assertNotEqual(refused.returncode, 0, value)
            self.assertIn("at least 1G with its unit", refused.stderr)
        self.start("ok", "--gpu-functional", "--mem", "1536M", "--", "true")
        self.assertEqual(self.state("ok")["mem"], 1536 << 20)


    # ------------------------------------------------------------ backfill

    def running_record(self, name, kind, ticket, admitted_at, timeout, grace=10.0, **extra) -> None:
        """A running job admitted at `admitted_at` with the given --timeout and --grace."""
        job_dir = self.record(name, kind, ticket, timeout=timeout, grace=grace, **extra)
        write_atomic(job_dir / "gpu.json", {"acquired": admitted_at, "ticket": ticket})

    def test_the_2026_11_13_scenario_backfills_one_build_into_the_free_slot(self):
        # One shared CPU test runs (admitted 17 minutes ago, --timeout 3600), an
        # exclusive job waits behind it, and two later builds (--timeout 1800)
        # wait behind the exclusive job. One slot is free and the GPU idle.
        make, root = self.admission()
        test = make("shared", ticket=1, name="cpu-test")
        self.assertTrue(test.try_admit())
        self.running_record("cpu-test", "shared", 1, time.time() - 17 * 60, 3600)
        self.record("gate", "exclusive", 2, timeout=600)
        gate = make("exclusive", ticket=2, name="gate")
        self.assertFalse(gate.try_admit())
        for name, ticket in (("build-a", 3), ("build-b", 4)):
            self.record(name, "shared", ticket, timeout=1800)
        a = make("shared", ticket=3, name="build-a", timeout=1800)
        b = make("shared", ticket=4, name="build-b", timeout=1800)
        self.assertFalse(b.try_admit())  # build-a is backfilled first: it arrived first
        self.assertIn("build-a (shared, ticket 3) is backfilled first", b.no_backfill)
        self.assertTrue(a.try_admit())
        self.assertEqual(a.backfill["ahead_of"], "gate")
        self.assertEqual(a.backfill["passed"], ["gate"])
        bound = a.backfill["head_starts_by"]
        self.assertAlmostEqual(bound, time.time() - 17 * 60 + 3610, delta=5)
        self.assertLessEqual(a.backfill["ends_by"] + 5, bound)
        self.assertFalse(b.try_admit())  # one backfill is decided at a time, until it is recorded
        self.assertEqual(b.no_backfill, "another job is being backfilled")
        write_atomic(root / "build-a" / "gpu.json", {"acquired": time.time(), "slot": a.slot, "ticket": 3,
                                                     "backfill": a.backfill})
        a.recorded()
        self.assertFalse(b.try_admit())  # both slots are taken now
        self.assertEqual(b.no_backfill, "no free slot or memory for it")
        self.assertFalse(gate.try_admit())  # the exclusive job waits for both
        info = next(i for i in runpy.run_path(str(TOOL))["scan_jobs"](root) if i["name"] == "build-a")
        self.assertIn("backfilled ahead of gate until", runpy.run_path(str(TOOL))["describe"](info))
        test.close()
        a.close()
        shutil.rmtree(root / "cpu-test")
        shutil.rmtree(root / "build-a")
        self.assertFalse(b.try_admit())  # nothing runs: the exclusive job goes first now
        self.assertIn("about to start", b.no_backfill)
        self.assertTrue(gate.try_admit())

    def test_backfill_needs_a_timeout_that_ends_before_the_heads_latest_start(self):
        make, root = self.admission()
        test = make("shared", ticket=1, name="cpu-test")
        self.assertTrue(test.try_admit())
        self.running_record("cpu-test", "shared", 1, time.time(), 600)
        self.record("gate", "exclusive", 2)
        self.record("long", "shared", 3, timeout=3600)
        long = make("shared", ticket=3, name="long", timeout=3600)
        self.assertFalse(long.try_admit())
        self.assertIn("would end it by", long.no_backfill)
        self.assertIsNone(long.slot_fd)
        none = make("shared", ticket=4, name="none")  # no --timeout: no bound
        self.record("none", "shared", 4)
        self.assertFalse(none.try_admit())
        self.assertIn("it has no --timeout", none.no_backfill)
        # The 3600 s job is not a candidate, so a short one behind it passes it too.
        self.record("short", "shared", 5, timeout=60)
        short = make("shared", ticket=5, name="short", timeout=60)
        self.assertTrue(short.try_admit())
        self.assertEqual(short.backfill["passed"], ["gate", "long", "none"])
        short.close()
        # A running job without a --timeout leaves the head's start unbounded: no backfill.
        self.running_record("cpu-test", "shared", 1, time.time(), None)
        self.assertFalse(short.try_admit())
        self.assertIn("cpu-test runs without a --timeout", short.no_backfill)

    def test_exclusive_jobs_keep_their_order_and_are_never_backfilled(self):
        make, _ = self.admission()
        test = make("shared", ticket=1, name="cpu-test")
        self.assertTrue(test.try_admit())
        self.running_record("cpu-test", "shared", 1, time.time(), 3600)
        self.record("first", "exclusive", 2, timeout=10)
        self.record("second", "exclusive", 3, timeout=10)
        first = make("exclusive", ticket=2, name="first", timeout=10)
        second = make("exclusive", ticket=3, name="second", timeout=10)
        self.assertFalse(second.try_admit())
        self.assertEqual([i["name"] for i in second.ahead], ["first"])
        self.assertIsNone(second.no_backfill)  # exclusive jobs are never backfilled, and say nothing of it
        test.close()
        shutil.rmtree(self.tmp / "jobs" / "cpu-test")
        self.assertFalse(second.try_admit())  # the host is free, but first is ahead
        self.assertTrue(first.try_admit())

    def test_a_shared_job_ahead_of_the_exclusive_one_is_never_passed_by_it(self):
        # A shared job waiting for a slot before an exclusive ticket keeps its place:
        # no backfill past a head that is not exclusive, and the exclusive job waits for it.
        make, _ = self.admission()
        holders = [make("shared", ticket=t, name=f"run{t}") for t in (1, 2)]
        for t, holder in zip((1, 2), holders):
            self.assertTrue(holder.try_admit())
            self.running_record(f"run{t}", "shared", t, time.time(), 3600)
        self.record("early", "shared", 3, timeout=60)
        self.record("gate", "exclusive", 4)
        self.record("late", "functional", 5, timeout=60, mem=1 << 30)
        early = make("shared", ticket=3, name="early", timeout=60)
        gate = make("exclusive", ticket=4, name="gate")
        late = make("functional", ticket=5, name="late", timeout=60, mem=1 << 30)
        self.assertFalse(early.try_admit())  # no slot
        self.assertFalse(gate.try_admit())
        self.assertEqual([i["name"] for i in gate.ahead], ["early"])
        self.assertFalse(late.try_admit())
        self.assertIn("an exclusive job waits ahead", late.no_backfill)

    def big_and_head(self, make, big_mem=48, head_mem=90):
        """A running 48G functional job (--timeout 3600) and a waiting 90G functional head that cannot fit beside it."""
        big = make("functional", ticket=1, name="big", mem=big_mem << 30)
        self.assertTrue(big.try_admit())
        self.running_record("big", "functional", 1, time.time(), 3600, mem=big_mem << 30)
        self.record("head", "functional", 2, timeout=600, mem=head_mem << 30)
        head = make("functional", ticket=2, name="head", timeout=600, mem=head_mem << 30)
        self.assertFalse(head.try_admit())
        self.assertIsNotNone(head.memory)
        return big, head

    def test_a_job_is_backfilled_behind_a_head_waiting_for_memory(self):
        # 2026-11-15: a 48G job ran, a 90G functional job waited for memory, and a shared build
        # that fit beside the 48G job waited behind it for two hours.
        make, root = self.admission()
        big, head = self.big_and_head(make)
        self.record("build", "shared", 3, timeout=600)
        build = make("shared", ticket=3, name="build", timeout=600)
        self.assertTrue(build.try_admit(), build.no_backfill)
        self.assertEqual(build.backfill["ahead_of"], "head")
        self.assertEqual(build.backfill["passed"], ["head"])
        self.assertLess(build.backfill["ends_by"], build.backfill["head_starts_by"])
        self.assertAlmostEqual(build.backfill["head_starts_by"], time.time() + 3610, delta=5)
        build.close()
        shutil.rmtree(root / "build")
        # A job that would not delay it (its 16G leaves room for the head after the 48G job ends)
        # may run longer than the head waits: it holds nothing the head needs then.
        self.record("long", "shared", 4, timeout=7200)
        long = make("shared", ticket=4, name="long", timeout=7200)
        self.assertTrue(long.try_admit(), long.no_backfill)

    def test_a_backfill_that_would_delay_the_head_is_refused(self):
        make, _ = self.admission()
        self.big_and_head(make)
        # 50G fits beside the 48G job now, but held past its end it leaves the head 90G+8G short.
        self.record("fat", "shared", 3, timeout=7200, mem=50 << 30)
        fat = make("shared", ticket=3, name="fat", timeout=7200, mem=50 << 30)
        self.assertFalse(fat.try_admit())
        self.assertIn("it would delay head (functional, ticket 2)", fat.no_backfill)
        self.assertIsNone(fat.slot_fd)
        # The same 50G with a --timeout that ends before the 48G job does is fine, and no --timeout is not.
        self.record("brief", "shared", 4, timeout=60, mem=50 << 30)
        brief = make("shared", ticket=4, name="brief", timeout=60, mem=50 << 30)
        self.assertTrue(brief.try_admit(), brief.no_backfill)
        brief.close()
        self.record("open", "shared", 5, mem=1 << 30)
        unbounded = make("shared", ticket=5, name="open", mem=1 << 30)
        self.assertFalse(unbounded.try_admit())
        self.assertIn("no --timeout", unbounded.no_backfill)

    def test_a_job_that_needs_no_slot_passes_a_head_waiting_for_a_slot(self):
        make, _ = self.admission()
        for t, timeout in ((1, 3600), (2, 600)):
            holder = make("shared", ticket=t, name=f"run{t}")
            self.assertTrue(holder.try_admit())
            self.running_record(f"run{t}", "shared", t, time.time(), timeout)
        self.record("head", "shared", 3, timeout=600)
        self.assertFalse(make("shared", ticket=3, name="head", timeout=600).try_admit())
        # A shared job has no slot left; a functional one, though it outlasts the slot, takes none.
        self.record("build", "shared", 4, timeout=60)
        self.assertFalse(make("shared", ticket=4, name="build", timeout=60).try_admit())
        self.record("model", "functional", 5, timeout=7200, mem=8 << 30)
        model = make("functional", ticket=5, name="model", timeout=7200, mem=8 << 30)
        self.assertTrue(model.try_admit(), model.no_backfill)
        self.assertEqual(model.backfill["ahead_of"], "head")
        # With its memory the head no longer fits: a functional job that takes it is refused.
        self.record("huge", "functional", 6, timeout=7200, mem=100 << 30)
        huge = make("functional", ticket=6, name="huge", timeout=7200, mem=100 << 30)
        self.assertFalse(huge.try_admit())

    def test_nothing_is_backfilled_beside_or_ahead_of_an_exclusive_job(self):
        make, root = self.admission()
        big, head = self.big_and_head(make)
        # An exclusive job waiting behind the head: nothing is admitted past it.
        self.record("gate", "exclusive", 3)
        self.assertFalse(make("exclusive", ticket=3, name="gate").try_admit())
        self.record("build", "shared", 4, timeout=60)
        build = make("shared", ticket=4, name="build", timeout=60)
        self.assertFalse(build.try_admit())
        self.assertIn("an exclusive job waits ahead", build.no_backfill)
        self.assertIsNone(build.slot_fd)
        # An exclusive job running: no backfill, and the class lock refuses it anyway.
        big.close()
        for gone in ("big", "gate"):
            shutil.rmtree(root / gone)
        run = make("exclusive", ticket=0, name="run")  # as if it ran before them all
        self.assertTrue(run.try_admit())
        self.running_record("run", "exclusive", 0, time.time(), 3600)
        self.record("late", "shared", 6, timeout=60)
        late = make("shared", ticket=6, name="late", timeout=60)
        self.assertFalse(late.try_admit())
        self.assertIn("run runs exclusive", late.no_backfill)

    def test_nothing_is_backfilled_when_a_running_or_waiting_job_has_no_bound(self):
        make, root = self.admission()
        big, head = self.big_and_head(make)
        self.running_record("big", "functional", 1, time.time(), None, mem=48 << 30)
        self.record("build", "shared", 3, timeout=60)
        build = make("shared", ticket=3, name="build", timeout=60)
        self.assertFalse(build.try_admit())
        self.assertIn("big runs without a --timeout", build.no_backfill)
        self.running_record("big", "functional", 1, time.time(), 3600, mem=48 << 30)
        self.record("head", "functional", 2, mem=90 << 30)  # the head has no --timeout
        self.assertFalse(build.try_admit())
        self.assertIn("a job ahead has no --timeout", build.no_backfill)

    def test_a_backfilled_job_runs_beside_a_head_waiting_for_memory(self):
        release = self.tmp / "release"
        self.start("big", "--gpu-functional", "--mem", "60G", "--timeout", "600", "--", "bash", "-c",
                   f"{self.mark('big-start')}; {self.until(release)}")
        self.wait_for(lambda: self.marks() == ["big-start"])
        self.ordered_job("head", "--gpu-functional", "--mem", "70G")  # 60 + 70 + 8 > 128
        self.wait_for(lambda: self.state("head").get("gpu_waiting"))
        self.start("build", "--shared", "--timeout", "60", "--", "bash", "-c", self.mark("build"))
        self.assertEqual(self.wait("build")[0].returncode, 0)
        self.assertEqual(self.marks(), ["big-start", "build"])  # before "head", which still waits
        state = self.state("build")
        self.assertEqual(state["backfill"]["ahead_of"], "head")
        self.assertIn("backfilled ahead of head", self.run_tool("status", "build").stdout)
        self.assertIn("backfilled", self.run_tool("busy").stdout + pathlib.Path(state["log"]).read_text())
        release.touch()
        self.assertEqual(self.wait("head")[0].returncode, 0)
        self.assertEqual(self.marks()[-2:], ["head-start", "head-end"])

    def test_a_functional_job_is_backfilled_beside_shared_ones_while_memory_fits(self):
        make, _ = self.admission()
        test = make("shared", ticket=1, name="cpu-test")
        self.assertTrue(test.try_admit())
        self.running_record("cpu-test", "shared", 1, time.time(), 3600)
        self.record("gate", "exclusive", 2)
        self.record("model", "functional", 3, timeout=600, mem=200 << 30)
        model = make("functional", ticket=3, name="model", timeout=600, mem=200 << 30)
        self.assertFalse(model.try_admit())  # fits by time, not by memory
        self.assertIsNotNone(model.memory)
        self.assertEqual(model.no_backfill, "no free slot or memory for it")
        fits = make("functional", ticket=3, name="model", timeout=600, mem=8 << 30)
        self.assertTrue(fits.try_admit())
        self.assertEqual(fits.backfill["ahead_of"], "gate")

    def test_backfill_no_wait_and_status(self):
        make, root = self.admission()
        test = make("shared", ticket=1, name="cpu-test")
        self.assertTrue(test.try_admit())
        self.running_record("cpu-test", "shared", 1, time.time(), 3600)
        self.record("gate", "exclusive", 2)
        refused = self.run_tool("start", "--name", "long", "--shared", "--no-wait", "--timeout", "7200",
                                "--", "true")
        self.assertEqual(refused.returncode, 1, refused.stderr)
        self.assertIn("not backfilled: its --timeout, --grace and teardown would end it by", refused.stderr)
        self.assertFalse((root / "long").exists())
        self.start("quick", "--shared", "--no-wait", "--timeout", "60", "--", "sleep", "30")
        self.assertIn("backfilled", self.run_tool("status", "quick").stdout)
        info = self.state("quick")
        self.assertEqual((info["backfill"]["ahead_of"], info["ticket"]), ("gate", 4))
        self.assertIn("backfilled ahead of gate", self.run_tool("status").stdout)
        busy = self.run_tool("busy").stdout
        self.assertIn("shared job quick running for", busy)
        self.assertIn("; backfilled ahead of gate: ends by", busy)
        self.assertIn("exclusive job gate waiting for the GPU", busy)
        self.assertIn("at the latest; later shared and functional jobs", busy)
        # Both slots are taken now: a third --no-wait start is refused.
        refused = self.run_tool("start", "--name", "third", "--shared", "--no-wait", "--timeout", "60",
                                "--", "true")
        self.assertEqual(refused.returncode, 1, refused.stderr)
        self.assertIn("not backfilled: no free slot or memory for it", refused.stderr)
        # The waiting exclusive job is refused --no-wait, as before.
        self.assertEqual(self.run_tool("start", "--name", "g2", "--gpu", "--no-wait", "--", "true").returncode, 1)

    def test_a_waiting_supervisor_is_backfilled_and_the_exclusive_job_starts_after_it(self):
        # End to end: a running shared job with a bound, an exclusive job behind it,
        # then a short shared job that is backfilled and ends before the exclusive one starts.
        release = self.tmp / "release"
        self.start("cpu-test", "--shared", "--timeout", "600", "--", "bash", "-c",
                   f"{self.mark('cpu-start')}; {self.until(release)}; {self.mark('cpu-end')}")
        self.wait_for(lambda: self.state("cpu-test").get("admitted"))
        self.start("gate", "--gpu", "--timeout", "60", "--", "bash", "-c", self.mark("gate-start"))
        self.wait_for(lambda: self.state("gate").get("gpu_waiting"))
        self.start("build", "--shared", "--timeout", "30", "--", "bash", "-c",
                   f"{self.mark('build-start')}; sleep 1; {self.mark('build-end')}")
        self.assertEqual(self.wait("build")[0].returncode, 0)
        self.assertIn("backfilled ahead of gate", pathlib.Path(self.state("build")["log"]).read_text())
        self.assertNotIn("admitted", self.state("gate"))
        release.touch()
        self.assertEqual(self.wait("gate")[0].returncode, 0)
        self.assertEqual(self.marks(), ["cpu-start", "build-start", "build-end", "cpu-end", "gate-start"])

    def test_timeouts_and_grace_must_be_finite_and_in_range(self):
        for flags in (("--timeout", "nan"), ("--timeout", "inf"), ("--timeout", "0"), ("--timeout", "-1"),
                      ("--step-timeout", "nan"), ("--grace", "-86400"), ("--grace", "nan")):
            refused = self.run_tool("start", "--name", "odd", "--shared", *flags, "--", "true")
            self.assertNotEqual(refused.returncode, 0, flags)
            self.assertIn("is not a finite number of seconds", refused.stderr)
        self.assertFalse((self.tmp / "jobs" / "odd").exists())

    def drop_log(self, name) -> str:
        return "".join(l for l in pathlib.Path(self.state(name)["log"]).read_text().splitlines(True)
                       if "page cache drop" in l)

    def fake_helper(self, rc=0) -> pathlib.Path:
        helper = self.tmp / "helper"
        helper.write_text(f"#!/bin/sh\necho dropped >> {self.tmp}/drops\nexit {rc}\n")
        helper.chmod(0o755)
        return helper

    def test_the_helper_runs_through_absolute_sudo_n_and_a_refusal_is_reported(self):
        helper = self.fake_helper()
        run = runpy.run_path(str(TOOL))
        with unittest.mock.patch.dict(os.environ, {"LLMP_DROP_HELPER": str(helper)}), \
                unittest.mock.patch.object(run["subprocess"], "run") as sub:
            sub.return_value = subprocess.CompletedProcess([], 0, "", "")
            self.assertIsNone(run["drop_with_helper"]())
            self.assertEqual(sub.call_args.args[0], ["/usr/bin/sudo", "-n", str(helper)])
            sub.return_value = subprocess.CompletedProcess([], 1, "", "sudo: a password is required")
            self.assertIn("refused", run["drop_with_helper"]())

    def test_gpu_job_without_the_helper_falls_back_and_logs_it(self):
        (self.tmp / "build").mkdir()
        (self.tmp / "build/f").write_text("x")
        self.start("cold", "--gpu", "--", "true")
        self.assertEqual(self.wait("cold")[0].returncode, 0)
        line = self.drop_log("cold")
        self.assertIn("fallback POSIX_FADV_DONTNEED on 1 files", line)
        self.assertIn("is not installed", line)
        self.assertRegex(line, r"before MemFree .*Cached .*after MemFree")

    def test_keep_cache_and_other_classes_do_not_drop(self):
        for name, flags in (("warm", ["--gpu", "--keep-cache"]), ("sh", ["--shared"]),
                            ("fn", ["--gpu-functional", "--mem", "8G"])):
            self.start(name, *flags, "--", "true")
            self.assertEqual(self.wait(name)[0].returncode, 0)
            self.assertEqual(self.drop_log(name), "", name)
        refused = self.run_tool("start", "--name", "bad", "--shared", "--keep-cache", "--", "true")
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("--keep-cache applies to --gpu", refused.stderr)

    def test_meminfo_fields_and_cache_state(self):
        run = runpy.run_path(str(TOOL))
        (self.tmp / "mi").write_text("MemTotal: 2097152 kB\nMemFree: 1048576 kB\nCached: 524288 kB\nHugePages_Total: 0\n")
        self.assertEqual(run["meminfo_fields"](self.tmp / "mi")["Cached"], 524288 * 1024)
        self.assertEqual(run["cache_state"](self.tmp / "mi"), "MemFree 1.0G Cached 0.5G")
        (self.tmp / "bad").write_text("MemTotal: 1 kB\n")
        self.assertEqual(run["cache_state"](self.tmp / "bad"), "meminfo unreadable")
        self.assertEqual(run["cache_state"](self.tmp / "absent"), "meminfo unreadable")

    def test_drop_files_skips_fifos_symlinks_and_survives_errors(self):
        root = self.tmp / "tree"
        (root / "sub").mkdir(parents=True)
        (root / "a").write_text("a")
        (root / "sub/b").write_text("b")
        os.mkfifo(root / "fifo")  # an open of this without O_NONBLOCK would block forever
        (root / "link").symlink_to(root / "a")
        (root / "dangling").symlink_to(root / "nowhere")
        (root / "unreadable").write_text("u")
        (root / "unreadable").chmod(0)
        srv = socket.socket(socket.AF_UNIX)
        srv.bind(str(root / "sock"))
        self.addCleanup(srv.close)
        n = runpy.run_path(str(TOOL))["drop_files"]([root, self.tmp / "absent"], limit=30)
        self.assertEqual(n, 2 + (1 if os.geteuid() == 0 else 0))

    # ------------------------------------------------------------ SchedFill (2026-11-17)

    def test_the_2026_11_17_spark_scenario_backfills_a_build_by_its_expected_length(self):
        # A 24G functional job ends by 25 minutes from now at the latest; an exclusive job waits; a
        # build with --timeout 3600 that took 5 minutes before (expected 5 x 1.5 + 2 = 9.5 minutes)
        # waits behind it. Its --timeout does not fit; its expected length does.
        make, root = self.admission()
        self.running_record("fn", "functional", 1, time.time() - 1490, 3000 - 10, mem=24 << 30, protocol=2)
        self.record("gate", "exclusive", 2, timeout=600, protocol=2)
        self.record("bt", "shared", 3, timeout=3600, protocol=2, expected=570.0)
        bt = make("shared", ticket=3, name="bt", timeout=3600)
        bt.me.update(expected=570.0, protocol=2)
        self.assertTrue(bt.try_admit(), bt.no_backfill)
        fill = bt.backfill
        bound = time.time() - 1490 + 3000  # its --timeout and --grace
        self.assertAlmostEqual(fill["head_starts_by"], bound, delta=5)
        self.assertAlmostEqual(fill["deadline"], bound + 600, delta=5)
        self.assertLessEqual(fill["ends_by"] + 5, fill["head_starts_by"])
        self.assertIn("expected to end by", fill["reason"])
        write_atomic(root / "bt" / "gpu.json", {"acquired": time.time(), "slot": bt.slot, "ticket": 3,
                                                "backfill": fill})
        bt.recorded()
        # The head's latest start does not move later for it, though its --timeout runs past it.
        tool = runpy.run_path(str(TOOL))
        infos = tool["scan_jobs"](root, unfinished=True)
        head = next(i for i in infos if i["name"] == "gate")
        self.assertAlmostEqual(tool["head_bound"](infos, head)[0], fill["head_starts_by"], delta=0.01)
        bt.close()
        # Without history, or while a job from an older spark-job waits, the --timeout rules.
        shutil.rmtree(root / "bt")
        self.record("plain", "shared", 4, timeout=3600, protocol=2)
        plain = make("shared", ticket=4, name="plain", timeout=3600)
        self.assertFalse(plain.try_admit())
        self.assertIn("would end it by", plain.no_backfill)
        self.record("old", "shared", 5, timeout=3600)  # no protocol: an older supervisor
        self.record("bt2", "shared", 6, timeout=3600, protocol=2, expected=570.0)
        bt2 = make("shared", ticket=6, name="bt2", timeout=3600)
        bt2.me.update(expected=570.0)
        self.assertFalse(bt2.try_admit())
        self.assertIn("expected lengths are off", bt2.no_backfill)
        self.assertIn("old", bt2.no_backfill)

    def test_the_2026_11_17_spark_b_scenario_a_job_waiting_for_memory_holds_no_backfill_behind_it(self):
        # A 90G functional job runs for 3 hours; an exclusive job waits; a 48G shared job that fits the
        # head's latest start but not the memory waited first, and held four 16G builds behind it.
        self.set_memory(total_gib=121.7, available_gib=70)
        make, root = self.admission()
        self.running_record("ref", "functional", 1, time.time(), 3 * 3600, mem=90 << 30)
        self.record("gate", "exclusive", 2, timeout=600)
        self.record("big", "shared", 3, timeout=6000, mem=48 << 30)
        self.record("build", "shared", 4, timeout=3600)
        big = make("shared", ticket=3, name="big", mem=48 << 30, timeout=6000)
        build = make("shared", ticket=4, name="build", timeout=3600)
        self.assertFalse(big.try_admit())
        self.assertEqual(big.no_backfill, "no free slot or memory for it")
        self.assertTrue(build.try_admit(), build.no_backfill)
        self.assertEqual(build.backfill["passed"], ["gate", "big"])

    def test_cores_limit_how_many_shared_jobs_run(self):
        # 4 cores, so 8 expected cores at most: two builds without history (4 each) fill them; a job
        # measured at 1 core does not fit beside them, but fits beside one of them.
        os.environ["LLMP_JOBS_CPUS"] = "4"
        self.addCleanup(os.environ.pop, "LLMP_JOBS_CPUS", None)
        make, root = self.admission()
        a, b = make("shared", slots=6, ticket=1, name="a"), make("shared", slots=6, ticket=2, name="b")
        self.assertTrue(a.try_admit())
        self.running_record("a", "shared", 1, time.time(), 600)
        self.assertTrue(b.try_admit())
        self.running_record("b", "shared", 2, time.time(), 600)
        light = make("shared", slots=6, ticket=3, name="light")
        light.me["expected_cores"] = 1.0
        self.assertFalse(light.try_admit())
        self.assertIn("cores: expects 1", light.memory)
        b.close()
        shutil.rmtree(root / "b")
        self.assertTrue(light.try_admit(), light.memory)
        self.running_record("light", "shared", 3, time.time(), 600, expected_cores=1.0)
        third = make("shared", slots=6, ticket=4, name="third")
        third.me["expected_cores"] = 2.0
        self.assertTrue(third.try_admit(), third.memory)  # 4 + 1 + 2 <= 8: three shared jobs

    def test_estimate_from_history_and_history_outlives_gc(self):
        tool = runpy.run_path(str(TOOL))
        root = self.tmp / "jobs"
        root.mkdir()
        t = time.time() - 3600
        lines = [{"name": "x-t1", "class": "shared", "admitted": t, "end": t + 100, "state": "done", "timeout": 900,
                  "cpu_seconds": 400.0},
                 {"name": "x-t2", "class": "shared", "admitted": t, "end": t + 200, "state": "done", "timeout": 900,
                  "cpu_seconds": 200.0},
                 {"name": "x-t5", "class": "shared", "admitted": t, "end": t + 2, "state": "failed", "timeout": 900},
                 {"name": "x-t6", "class": "shared", "admitted": t, "end": t + 9, "state": "timed-out", "timeout": None},
                 {"name": "x-t7", "class": "shared", "admitted": "odd", "end": t + 9, "state": "done"},
                 {"name": "x-t3", "class": "shared", "admitted": t, "end": t + 5, "state": "killed", "timeout": 900},
                 {"name": "x-t4", "class": "functional", "admitted": t, "end": t + 800, "state": "done"},
                 {"name": "y-t1", "class": "shared", "admitted": t, "end": t + 50, "state": "done", "timeout": 900}]
        (root / ".history.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines) + "junk\n")
        os.environ["LLMP_JOBS_CPUS"] = "20"
        self.addCleanup(os.environ.pop, "LLMP_JOBS_CPUS", None)
        guess = tool["estimate"](root, "x-t9", "shared", 3600)
        self.assertEqual(guess["expected"], 200 * 1.5 + 120)
        self.assertEqual(guess["expected_cores"], 6.0)  # 4 cores on average, x 1.5
        self.assertNotIn("expected", tool["estimate"](root, "x-t9", "shared", 300))  # not below its --timeout
        self.assertEqual(tool["estimate"](root, "z", "shared", 3600), {})
        self.assertEqual(tool["estimate"](root, "x-t9", "exclusive", 3600), {})
        # A finished job's line is appended when it ends, and kept when gc removes its directory.
        self.start("hist-1", "--shared", "--timeout", "60", "--", "true")
        self.wait("hist-1")
        rows = [json.loads(line) for line in (root / ".history.jsonl").read_text().splitlines()[-1:]]
        self.assertEqual((rows[0]["name"], rows[0]["state"], rows[0]["class"]), ("hist-1", "done", "shared"))
        self.assertIn("cpu_seconds", rows[0])
        self.assertEqual(self.state("hist-1")["protocol"], 3)
        self.assertEqual(self.run_tool("gc", "--older-than", "0").returncode, 0)
        self.assertFalse((root / "hist-1").exists())
        self.assertEqual(sum('"hist-1"' in line for line in (root / ".history.jsonl").read_text().splitlines()), 1)
        # A finished job without a line (a supervisor killed after final.json, or an older tool) gets one.
        old = self.record("old-1", "shared", 7, timeout=60)
        write_atomic(old / "gpu.json", {"acquired": t, "ticket": 7})
        write_atomic(old / "final.json", {"state": "done", "end": t + 30})
        self.assertEqual(self.run_tool("gc", "--older-than", "0").returncode, 0)
        self.assertFalse(old.exists())
        self.assertIn('"old-1"', (root / ".history.jsonl").read_text())
        report = self.run_tool("report", "--json")
        self.assertEqual(report.returncode, 0, report.stderr)
        self.assertGreaterEqual(json.loads(report.stdout)["classes"]["shared"]["jobs"], 1)

    def test_a_backfill_past_its_deadline_is_stopped_while_the_job_it_passed_waits(self):
        tool = runpy.run_path(str(TOOL))
        root = self.tmp / "jobs"
        self.record("gate", "exclusive", 2, timeout=600)
        job_dir = self.record("bt", "shared", 3, timeout=3600, grace=10.0, steps_file=None)
        sup = tool["Supervisor"](job_dir)
        self.addCleanup(sup.log.close)
        sup.fill = {"deadline": time.time() - 1, "ahead_of": "gate", "expected": 570.0}
        stop = sup.job_stop()
        self.assertEqual(stop["state"], "timed-out")
        self.assertIn("backfill deadline", stop["reason"])
        sup.fill_checked = 0.0
        shutil.rmtree(root / "gate")  # what it passed has started (or gone): it runs on
        self.assertIsNone(sup.job_stop())
        self.assertIsNone(sup.fill)

    def test_an_exclusive_job_with_build_steps_is_warned(self):
        result = self.run_tool("start", "--name", "g", "--gpu", "--timeout", "60", "--",
                               "bash", "-c", "echo tools/build build spark-native")
        self.started.append("g")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("look like builds", result.stderr)
        self.wait("g")


    # ------------------------------------------------------------ slice sjtune (owner, 2026-11-21)

    def history(self, *rows) -> None:
        root = self.tmp / "jobs"
        root.mkdir(exist_ok=True)
        with open(root / ".history.jsonl", "a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    def test_mem_defaults_from_the_recorded_peak_of_the_same_work(self):
        tool = runpy.run_path(str(TOOL))
        key = tool["mem_key"](["bash", "-c", "work"], None)
        t = time.time() - 3600
        run = {"class": "functional", "admitted": t, "end": t + 300, "state": "done", "mem": 80 * (1 << 30)}
        self.history(dict(run, name="a-1", mem_key=key, job_peak=10 * (1 << 30)),
                     dict(run, name="a-2", mem_key=key, job_peak=6 * (1 << 30)),
                     dict(run, name="a-3", mem_key=key, job_peak=50 * (1 << 30), state="killed"),  # not counted
                     dict(run, name="a-4", mem_key=key, job_peak=70 * (1 << 30), end=t + 5),  # too short to count
                     dict(run, name="b-1", mem_key="other", host_peak_used=20 * (1 << 30)))
        # The same command under another name: 10G x 1.3, rounded up to whole GiB.
        self.start("x1", "--gpu-functional", "--timeout", "60", "--", "bash", "-c", "work")
        info = self.state("x1")
        self.assertEqual(info["mem"], 13 * (1 << 30))
        self.assertIn("own peak 10.0G x 1.3", info["mem_default"])
        self.assertFalse(info["mem_given"])
        self.wait("x1")
        # Not enforced: a defaulted reservation never runs a step in a MemoryMax scope.
        self.assertFalse(self.scopes.exists() and "MemoryMax" in self.scopes.read_text())
        # Another command, by name (older records: the host's peak), and the class defaults without history.
        self.start("b-2", "--gpu-functional", "--timeout", "60", "--", "true")
        self.assertEqual(self.state("b-2")["mem"], 26 * (1 << 30))
        self.start("c-1", "--gpu-functional", "--timeout", "60", "--", "true")
        self.assertEqual(self.state("c-1")["mem"], 48 * (1 << 30))
        self.start("c-2", "--shared", "--timeout", "60", "--", "true")
        self.assertEqual(self.state("c-2")["mem"], 16 * (1 << 30))
        # A tiny peak reserves the floor.
        self.history(dict(run, name="d-1", class_="x", mem_key=tool["mem_key"](["true", "d"], None),
                          job_peak=1 << 20))
        self.start("d-2", "--gpu-functional", "--timeout", "60", "--", "true", "d")
        self.assertEqual(self.state("d-2")["mem"], 4 * (1 << 30))
        # A --mem over 3x the recorded peak warns and is recorded; admission uses it.
        result = self.run_tool("start", "--name", "x2", "--gpu-functional", "--mem", "40G", "--timeout", "60",
                               "--", "bash", "-c", "work")
        self.started.append("x2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("4.0x the recorded peak", result.stderr)
        info = self.state("x2")
        self.assertEqual(info["mem"], 40 * (1 << 30))
        self.assertIn("4.0x", info["mem_warning"])
        for name in ("b-2", "c-1", "c-2", "d-2", "x2"):
            self.wait(name)
        report = json.loads(self.run_tool("report", "--json").stdout)
        self.assertGreaterEqual(report["classes"]["functional"]["mem_defaulted"], 4)
        self.assertEqual(report["classes"]["functional"]["mem_warnings"], 1)

    def test_a_job_records_its_own_peak(self):
        self.start("big", "--shared", "--timeout", "60", "--", sys.executable, "-c",
                   "import time; x = bytearray(256 << 20); x[::4096] = b'1' * len(x[::4096]); time.sleep(7)")
        self.assertEqual(self.wait("big")[0].returncode, 0)
        final = json.loads((self.tmp / "jobs" / "big" / "final.json").read_text())
        self.assertGreater(final["job_peak"], 200 << 20)
        self.assertLess(final["job_peak"], 2 << 30)

    def test_queue_cap_per_owner_and_directory(self):
        self.env.pop("LLMP_JOBS_QUEUE_CAP")
        release = self.tmp / "release"
        self.start("hold", "--gpu", "--", "bash", "-c", self.until(release))
        self.wait_for(lambda: self.state("hold").get("admitted"))
        self.start("q1", "--shared", "--", "true")
        self.start("q2", "--gpu-functional", "--mem", "2G", "--", "true")
        self.wait_for(lambda: self.state("q2").get("gpu_waiting"))
        refused = self.run_tool("start", "--name", "q3", "--shared", "--", "true")
        self.assertEqual(refused.returncode, 5, refused.stdout)
        self.assertIn("2 jobs from", refused.stderr)
        self.assertIn("--allow-queue", refused.stderr)
        self.assertFalse((self.tmp / "jobs" / "q3").exists())
        # A job without a class never waits, so it is not capped; nor is the orchestrator, or another tree.
        self.start("plain", "--", "true")
        self.start("q3", "--shared", "--allow-queue", "--", "true")
        tree = self.tmp / "wt2"
        tree.mkdir()
        self.start("t1", "--shared", "-C", str(tree), "--", "true")
        release.touch()
        for name in ("q1", "q2", "q3", "t1"):
            self.assertEqual(self.wait(name)[0].returncode, 0, name)
        # Once they ran, the directory may queue again.
        self.start("q4", "--shared", "--", "true")

    def test_queue_timeout_bounds_the_wait_and_timeout_counts_from_admission(self):
        release = self.tmp / "release"
        self.start("hold", "--gpu", "--", "bash", "-c", self.until(release))
        self.wait_for(lambda: self.state("hold").get("admitted"))
        self.start("late", "--shared", "--queue-timeout", "2", "--timeout", "1", "--", "bash", "-c", self.mark("late"))
        result, took = self.wait("late")
        self.assertEqual(result.returncode, 1)
        info = self.state("late")
        self.assertEqual(info["state"], "timed-out")
        self.assertIn("--queue-timeout of 2s: never admitted", info["reason"])
        self.assertIsNone(info.get("admitted"))
        self.assertEqual(self.marks(), [])
        # A --timeout shorter than the wait: it counts from admission, so the job still runs.
        self.start("patient", "--shared", "--timeout", "3", "--", "bash", "-c", "sleep 1; " + self.mark("patient"))
        time.sleep(4)
        release.touch()
        self.assertEqual(self.wait("patient")[0].returncode, 0)
        self.assertEqual(self.marks(), ["patient"])
        refused = self.run_tool("start", "--name", "x", "--queue-timeout", "5", "--", "true")
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("--queue-timeout applies", refused.stderr)

    def test_steps_see_a_per_test_ctest_timeout(self):
        steps = self.tmp / "steps"
        out = self.tmp / "out"
        steps.write_text(f"echo plain $LLMP_CTEST_TIMEOUT >> {out}\n"
                         f"echo models $LLMP_CTEST_TIMEOUT -L 'models|timing' >> {out}\n")
        self.start("ct", "--shared", "--steps", str(steps))
        self.assertEqual(self.wait("ct")[0].returncode, 0)
        self.assertEqual(out.read_text().split("\n")[:2], ["plain 900", "models 2400 -L models|timing"])
        out.unlink()
        self.start("ct2", "--shared", "--test-timeout", "50", "--steps", str(steps))
        self.wait("ct2")
        self.assertEqual([line.split()[1] for line in out.read_text().splitlines()], ["50", "50"])
        out.unlink()
        self.env["LLMP_CTEST_TIMEOUT"] = "77"  # the caller's wins
        self.start("ct3", "--shared", "--steps", str(steps))
        self.wait("ct3")
        self.assertEqual([line.split()[1] for line in out.read_text().splitlines()], ["77", "77"])

    def window_jobs(self, *flags_by_name):
        """hold (exclusive) runs; then, in this order, each (name, class) queues behind it."""
        release = self.tmp / "release"
        self.start("hold", "--gpu", "--timeout", "60", "--", "bash", "-c", self.until(release) + "; sleep 0.5")
        self.wait_for(lambda: self.state("hold").get("admitted"))
        for name, cls in flags_by_name:
            self.ordered_job(name, cls)
            self.wait_for(lambda n=name: self.state(n).get("gpu_waiting"))
        return release

    def test_a_timing_window_runs_queued_exclusive_jobs_back_to_back(self):
        order = [("s1", "--shared"), ("f1", "--gpu-functional"), ("e1", "--gpu"), ("s2", "--shared"), ("e2", "--gpu")]
        release = self.window_jobs(*order)
        time.sleep(1.5)  # a few admission rounds of the waiting jobs, which now say what they wait for
        busy = self.run_tool("busy").stdout
        self.assertIn("shared job s1 waiting", busy)
        release.touch()
        for name, _ in order:
            self.assertEqual(self.wait(name, timeout=60)[0].returncode, 0, name)
        marks = self.marks()
        # e1 and e2 run right after hold, in their order; then the shared and functional work.
        self.assertEqual(marks[:4], ["e1-start", "e1-end", "e2-start", "e2-end"])
        self.assertEqual(sorted(marks[4:]), sorted(f"{n}-{w}" for n in ("s1", "f1", "s2") for w in ("start", "end")))
        windows = [json.loads((self.tmp / "jobs" / n / "gpu.json").read_text())["window"] for n in ("hold", "e1", "e2")]
        self.assertEqual([w["count"] for w in windows], [1, 2, 3])
        self.assertEqual(len({w["start"] for w in windows}), 1)
        self.assertEqual(windows[1]["jumped"], ["s1", "f1"])
        self.assertIn("admitted ahead of s1, f1", pathlib.Path(self.state("e1")["log"]).read_text())
        report = json.loads(self.run_tool("report", "--json").stdout)["classes"]["exclusive"]
        self.assertEqual((report["windows"], report["windowed_jobs"], report["largest_window"],
                          report["window_jumps"]), (1, 3, 3, 2))
        self.assertIn("timing windows 1 (3 jobs", self.run_tool("report").stdout)

    def test_a_timing_window_is_bounded_by_its_job_cap(self):
        self.env["LLMP_JOBS_WINDOW_JOBS"] = "2"
        order = [("s1", "--shared"), ("e1", "--gpu"), ("e2", "--gpu")]
        release = self.window_jobs(*order)
        release.touch()
        for name, _ in order:
            self.assertEqual(self.wait(name, timeout=60)[0].returncode, 0, name)
        # hold and e1 fill the window; s1 runs before e2, which opens the next.
        self.assertEqual(self.marks(), ["e1-start", "e1-end", "s1-start", "s1-end", "e2-start", "e2-end"])
        self.assertEqual(json.loads((self.tmp / "jobs" / "e2" / "gpu.json").read_text())["window"]["count"], 1)

    def test_a_timing_window_is_bounded_by_its_age(self):
        self.env["LLMP_JOBS_WINDOW_SECONDS"] = "1"
        order = [("s1", "--shared"), ("e1", "--gpu")]
        release = self.window_jobs(*order)
        time.sleep(1.5)
        release.touch()
        for name, _ in order:
            self.assertEqual(self.wait(name, timeout=60)[0].returncode, 0, name)
        self.assertEqual(self.marks(), ["s1-start", "s1-end", "e1-start", "e1-end"])

    def test_window_state_closes_after_its_gap_or_once_other_work_was_admitted(self):
        tool = runpy.run_path(str(TOOL))
        root = self.tmp / "jobs"
        root.mkdir()
        now = time.time()
        (root / "e").mkdir()
        write_atomic(root / ".window.json", {"name": "e", "acquired": now - 100, "start": now - 100, "count": 1})
        write_atomic(root / "e" / "final.json", {"state": "done", "end": now - 10})
        self.assertIsNotNone(tool["window_state"](root, [], now))
        self.assertIsNone(tool["window_state"](root, [], now + 60))  # past WINDOW_GAP
        shared = {"name": "s", "class": "shared", "state": "running", "admitted": now - 5}
        self.assertIsNone(tool["window_state"](root, [shared], now))
        self.assertIsNotNone(tool["window_state"](root, [dict(shared, admitted=now - 200)], now))
        write_atomic(root / ".window.json", {"name": "e", "acquired": now - 100, "start": now - 100, "count": 1,
                                             "closed": now - 5})
        self.assertIsNone(tool["window_state"](root, [], now))  # a shared job ran and ended since
        write_atomic(root / ".window.json", {"name": "e", "acquired": now - 100, "start": now - 100, "count": 1})
        # A candidate needs shared or functional work ahead of it, protocol 3 and room in the window.
        window = tool["window_state"](root, [], now)
        waiting = [{"name": "s", "class": "shared", "state": "running", "ticket": 5},
                   {"name": "x", "class": "exclusive", "state": "running", "ticket": 6, "protocol": 3}]
        self.assertEqual(tool["window_candidate"](waiting, window, now)[0]["name"], "x")
        self.assertIsNone(tool["window_candidate"](waiting[1:], window, now)[0])
        old = [waiting[0], dict(waiting[1], protocol=2)]
        self.assertIsNone(tool["window_candidate"](old, window, now)[0])
        self.assertIsNone(tool["window_candidate"](waiting, dict(window, count=4), now)[0])

    # ------------------------------------------------------------ sjtune review

    def test_concurrent_writers_of_one_record_never_fail(self):
        # Two shared jobs admitted together each close .window.json: a shared temporary name let one
        # writer move or truncate the other's, and its os.replace failed (a supervisor error).
        target = self.tmp / "shared.json"
        code = ("import pathlib, runpy, sys; t = runpy.run_path(sys.argv[1]); p = pathlib.Path(sys.argv[2])\n"
                "for i in range(400): t['write_json'](p, {'i': i, 'pad': 'x' * 4096})")
        procs = [subprocess.Popen([sys.executable, "-B", "-c", code, str(TOOL), str(target)],
                                  stderr=subprocess.PIPE, text=True) for _ in range(3)]
        for proc in procs:
            _, err = proc.communicate(timeout=60)
            self.assertEqual(proc.returncode, 0, err)
        self.assertEqual(json.loads(target.read_text())["i"], 399)

    def test_recorded_peak_distrusts_partial_and_failed_only_runs(self):
        tool = runpy.run_path(str(TOOL))
        g = 1 << 30
        t = time.time() - 3600
        run = {"class": "functional", "admitted": t, "end": t + 300, "state": "done"}
        key = tool["mem_key"](["docker-ref"], None)
        # A run that started containers: its session's 1G is not its peak; the host's 70G is (under --mem).
        self.history(dict(run, name="r-1", mem_key=key, mem=90 * g, mem_given=False, host_peak_used=70 * g,
                          job_peak_partial="the job ran docker containers (sessions' own 1.0G)"))
        self.assertEqual(tool["recorded_peak"](self.tmp / "jobs", key, "r-1", "functional")[0], 70 * g)
        # An old row's host peak is capped at the --mem it was held to.
        old = tool["mem_key"](["old"], None)
        self.history(dict(run, name="o-1", mem_key=old, mem=20 * g, host_peak_used=100 * g))
        self.assertEqual(tool["recorded_peak"](self.tmp / "jobs", old, "o-1", "functional")[0], 20 * g)
        # Failed runs alone (perhaps early) are not enough; with a done run they count.
        early = tool["mem_key"](["early"], None)
        self.history(dict(run, name="f-1", mem_key=early, state="failed", job_peak=1 * g))
        self.assertIsNone(tool["recorded_peak"](self.tmp / "jobs", early, "zz-1", "functional")[0])
        self.history(dict(run, name="f-2", mem_key=early, job_peak=3 * g))
        self.assertEqual(tool["recorded_peak"](self.tmp / "jobs", early, "zz-1", "functional")[0], 3 * g)
        # A class default never exceeds the host less its headroom (a smaller host does not refuse).
        self.set_memory(total_gib=32, available_gib=30)
        self.assertEqual(tool["default_mem"](self.tmp / "jobs", "none", "n-1", "functional")[0], 24 * g)

    def test_gpu_memory_unknown_when_nvidia_smi_gives_no_number(self):
        tool = runpy.run_path(str(TOOL))
        fake = self.tmp / "smi"
        fake.mkdir()
        (fake / "nvidia-smi").write_text(f"#!/bin/sh\necho '{os.getpid()}, [N/A]'\n")
        (fake / "nvidia-smi").chmod(0o755)
        with unittest.mock.patch.dict(os.environ, {"PATH": f"{fake}{os.pathsep}{os.environ['PATH']}"}):
            self.assertIsNone(tool["gpu_memory"]({os.getpid()}))
            (fake / "nvidia-smi").write_text(f"#!/bin/sh\necho '{os.getpid()}, 512'\necho '1, [N/A]'\n")
            self.assertEqual(tool["gpu_memory"]({os.getpid()}), 512 << 20)
            (fake / "nvidia-smi").write_text("#!/bin/sh\nexit 9\n")
            self.assertIsNone(tool["gpu_memory"]({os.getpid()}))

    # ------------------------------------------------------------ F77: unified memory

    def test_unified_memory_is_read_from_nvidia_smi_or_the_environment(self):
        tool = runpy.run_path(str(TOOL))
        fake = self.tmp / "smi"
        fake.mkdir()
        smi = fake / "nvidia-smi"
        cases = [("echo '[N/A]'", True),  # GB10: no memory.total
                 ("echo 12288", False),  # a discrete GPU's own memory
                 ("echo 12288; echo '[N/A]'", True),
                 ("exit 0", False),  # no GPU
                 ("exit 9", False)]
        for script, unified in cases:
            smi.write_text(f"#!/bin/sh\n{script}\n")
            smi.chmod(0o755)
            with unittest.mock.patch.dict(os.environ, {"PATH": f"{fake}{os.pathsep}{os.environ['PATH']}"}):
                os.environ.pop("LLMP_JOBS_UNIFIED_MEMORY", None)
                tool["unified_memory"].cache_clear()
                self.assertEqual(tool["unified_memory"](), unified, script)
                for value, expected in (("1", True), ("0", False)):
                    os.environ["LLMP_JOBS_UNIFIED_MEMORY"] = value
                    tool["unified_memory"].cache_clear()
                    self.assertEqual(tool["unified_memory"](), expected)
                os.environ.pop("LLMP_JOBS_UNIFIED_MEMORY", None)
        tool["unified_memory"].cache_clear()

    def test_a_unified_memory_host_counts_a_jobs_measured_peak_past_its_declaration(self):
        # F77 (RE-154): on GB10 a job's GPU memory is the host's RAM but outside its memory scope. A
        # functional job declared 48G and grew to 85G beside a shared job whose GPU tests then could not
        # create a CUDA context, and later builds were admitted against the 48G. Here a 40G job's
        # process holds 100G of GPU memory, as nvidia-smi reports it.
        pidfile = self.tmp / "gpu-pid"
        self.fake_gpu(pidfile)
        self.env["LLMP_JOBS_SAMPLE_SECONDS"] = "0.1"
        release = self.tmp / "release"
        self.start("model", "--gpu-functional", "--mem", "40G", "--timeout", "60", "--", "bash", "-c",
                   f"echo $$ > {pidfile}; {self.until(release)}")
        self.wait_for(lambda: (self.state("model").get("usage") or {}).get("peak", 0) >= 100 << 30)
        log = pathlib.Path(self.state("model")["log"]).read_text()
        self.assertIn("measured 100.0G (GPU 100.0G) past its 40.0G declaration", log)
        # 40 declared + 30 + 8 headroom fits 128, but 100 measured does not: refused, and says why.
        refused = self.run_tool("start", "--name", "small", "--gpu-functional", "--mem", "30G", "--no-wait",
                                "--", "true")
        self.assertEqual(refused.returncode, 1, refused.stdout)
        self.assertIn("memory: needs 30.0G with 100.0G of 128.0G committed (100.0G reserved by 1 job(s), "
                      "60.0G of it measured past their declarations", refused.stderr)
        busy = self.run_tool("busy")
        self.assertIn("40.0G reserved, 100.0G measured (counted)", busy.stdout)
        # A host whose GPU has its own memory counts the declaration only, as before.
        self.env["LLMP_JOBS_UNIFIED_MEMORY"] = "0"
        admitted = self.run_tool("start", "--name", "beside", "--gpu-functional", "--mem", "30G", "--no-wait",
                                 "--", "true")
        self.assertEqual(admitted.returncode, 0, admitted.stderr)
        self.started.append("beside")
        self.assertEqual(self.wait("beside")[0].returncode, 0)
        release.touch()
        self.assertEqual(self.wait("model")[0].returncode, 0)
        # The run's own peak, GPU memory included, is what the next run's default reservation reads.
        self.assertGreaterEqual(json.loads((self.tmp / "jobs" / "model" / "final.json").read_text())["job_peak"],
                                100 << 30)

    def fake_gpu(self, pidfile: pathlib.Path, mib: int = 102400) -> None:
        """A unified-memory nvidia-smi whose one compute process, the pid in pidfile, holds `mib`."""
        smi = self.tmp / "bin" / "nvidia-smi"
        smi.write_text("#!/bin/sh\n"
                       'case "$*" in\n'
                       "  *memory.total*) echo '[N/A]' ;;\n"
                       f"  *query-compute-apps*) [ -e {pidfile} ] && echo \"$(cat {pidfile}), {mib}\" ;;\n"
                       "esac\nexit 0\n")
        smi.chmod(0o755)

    def test_a_steps_gpu_sample_does_not_count_in_the_next_step(self):
        # Sampling each second reads GPU memory every 3 s: without a fresh read at each step's start, the
        # first step's 100G would count with the second's resident memory until the next read.
        pidfile = self.tmp / "gpu-pid"
        self.fake_gpu(pidfile)
        self.env["LLMP_JOBS_SAMPLE_SECONDS"] = "1"
        steps = self.tmp / "steps"
        steps.write_text(f"echo $$ > {pidfile}; sleep 0.2\n"
                         f"rm {pidfile}; {sys.executable} -c 'import time; b = bytearray(400 << 20); time.sleep(1.5)'\n")
        self.start("two", "--gpu-functional", "--mem", "120G", "--timeout", "60", "--steps", str(steps))
        self.assertEqual(self.wait("two")[0].returncode, 0)
        peak = json.loads((self.tmp / "jobs" / "two" / "final.json").read_text())["job_peak"]
        self.assertGreaterEqual(peak, 100 << 30)
        self.assertLess(peak, (100 << 30) + (200 << 20))  # step 1's GPU and resident memory, never step 2's
        self.assertEqual(json.loads((self.tmp / "jobs" / "two" / "usage.json").read_text())["gpu"], 0)

    def test_a_scoped_steps_resident_memory_counts_at_most_its_declaration(self):
        # Resident memory counts shared pages once per process; a step its scope holds to 1G is counted at
        # most 1G of it, so only GPU memory takes it past its declaration (and the log says so).
        pidfile = self.tmp / "gpu-pid"
        self.fake_gpu(pidfile, mib=2048)
        self.env["LLMP_JOBS_SAMPLE_SECONDS"] = "0.1"
        alloc = f"{sys.executable} -c 'import time; b = bytearray(1200 << 20); time.sleep(1.5)'"
        self.start("scoped", "--gpu-functional", "--mem", "1G", "--timeout", "60", "--", "bash", "-c", alloc)
        self.assertEqual(self.wait("scoped")[0].returncode, 0)
        self.assertEqual(json.loads((self.tmp / "jobs" / "scoped" / "final.json").read_text())["job_peak"],
                         1 << 30)
        self.assertNotIn("past its", pathlib.Path(self.state("scoped")["log"]).read_text())
        self.start("gpu", "--gpu-functional", "--mem", "1G", "--timeout", "60", "--", "bash", "-c",
                   f"echo $$ > {pidfile}; {alloc}")
        self.assertEqual(self.wait("gpu")[0].returncode, 0)
        self.assertEqual(json.loads((self.tmp / "jobs" / "gpu" / "final.json").read_text())["job_peak"], 3 << 30)
        self.assertRegex(pathlib.Path(self.state("gpu")["log"]).read_text(),
                         r"measured [23]\.\dG \(GPU 2\.0G\) past its 1\.0G declaration: GPU memory is this host's RAM")
        # Held by no scope (the default --mem is declared, not enforced), resident memory counts in full.
        self.start("unscoped", "--shared", "--timeout", "60", "--", "bash", "-c", alloc)
        self.assertEqual(self.wait("unscoped")[0].returncode, 0)
        self.assertGreater(json.loads((self.tmp / "jobs" / "unscoped" / "final.json").read_text())["job_peak"],
                           1 << 30)

    def test_measured_memory_counts_only_for_jobs_that_hold_memory_and_in_the_backfill_models(self):
        tool = runpy.run_path(str(TOOL))
        root = self.tmp / "jobs"
        peak = {"now": 90 << 30, "peak": 100 << 30, "gpu": 96 << 30, "at": time.time()}
        model = self.record("model", "functional", 1, admitted=True, mem=40 << 30, timeout=600)
        (model / "usage.json").write_text(json.dumps(peak))
        # A finished job's last usage.json, and a dead one's (lost supervisor, no process left): neither holds.
        done = self.record("done", "functional", 2, admitted=True, mem=40 << 30, timeout=600)
        (done / "usage.json").write_text(json.dumps(peak))
        (done / "final.json").write_text(json.dumps({"state": "done", "rc": 0, "end": time.time()}))
        gone = subprocess.Popen(["sleep", "60"], start_new_session=True)
        dead = self.record("dead", "functional", 3, pid=gone.pid, admitted=True, mem=40 << 30, timeout=600)
        (dead / "child.json").write_text(json.dumps({"pid": gone.pid, "pgid": gone.pid}))
        (dead / "usage.json").write_text(json.dumps(peak))
        gone.kill()
        gone.wait()
        waiting = {"name": "next", "class": "functional", "mem": 30 << 30, "state": "waiting"}
        capacity = (128 << 30, 8 << 30, 8 << 30)
        for unified, counted, text in (("1", 100 << 30, "100.0G"), ("0", 40 << 30, "40.0G")):
            with unittest.mock.patch.dict(os.environ, {"LLMP_JOBS_UNIFIED_MEMORY": unified}):
                tool["unified_memory"].cache_clear()
                infos = tool["scan_jobs"](root, unfinished=True)
                self.assertEqual({i["name"]: i["state"] for i in infos if i["name"] != "model"},
                                 {"dead": "lost"})
                self.assertFalse(self.state("dead").get("orphans"))
                ok, detail = tool["memory_room"](root, 30 << 30)
                self.assertIn(f"{text} reserved by 1 job(s)", detail)
                self.assertEqual(ok, unified == "0")  # 100 + 30 + 8 > 128; 40 + 30 + 8 fits
                holders, why = tool["running_holders"](infos)
                self.assertEqual([h[2] for h in holders], [counted], why)
                self.assertEqual(tool["room_now"](waiting, infos, 2, capacity, cpu=1000.0), unified == "0")
        tool["unified_memory"].cache_clear()

    def test_a_job_running_containers_records_a_partial_peak(self):
        fake = self.tmp / "bin" / "docker"
        fake.write_text("#!/bin/sh\nexit 0\n")
        fake.chmod(0o755)
        self.start("ref", "--gpu-functional", "--mem", "2G", "--timeout", "60", "--", "bash", "-c",
                   "docker run --rm image true; sleep 1")
        self.assertEqual(self.wait("ref")[0].returncode, 0)
        final = json.loads((self.tmp / "jobs" / "ref" / "final.json").read_text())
        self.assertNotIn("job_peak", final)
        self.assertIn("docker containers", final["job_peak_partial"])

    def test_detached_daemon_with_close_fds_false_does_not_hold_locks(self):
        self.env["LLMP_JOBS_SHARED"] = "1"
        daemon_file = self.tmp / "daemon_pid"
        spawner = ("import pathlib, subprocess; "
                   "p = subprocess.Popen(['sleep', '60'], start_new_session=True, close_fds=False); "
                   f"pathlib.Path({str(daemon_file)!r}).write_text(str(p.pid))")
        self.start("spawner", "--shared", "--", sys.executable, "-B", "-c", spawner)
        res, _ = self.wait("spawner")
        self.assertEqual(res.returncode, 0, res.stdout)
        daemon_pid = int(daemon_file.read_text())

        def kill_daemon():
            try:
                os.kill(daemon_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        self.addCleanup(kill_daemon)
        self.assertTrue(pid_alive(daemon_pid))
        # The detached daemon must not hold .gpu.lock or .shared.0.lock.
        next_shared = self.run_tool("start", "--name", "next-shared", "--shared", "--no-wait", "--", "true")
        self.assertEqual(next_shared.returncode, 0, next_shared.stderr)
        self.started.append("next-shared")
        self.assertEqual(self.wait("next-shared")[0].returncode, 0)
        next_gpu = self.run_tool("start", "--name", "measure", "--gpu", "--no-wait", "--", "true")
        self.assertEqual(next_gpu.returncode, 0, next_gpu.stderr)
        self.started.append("measure")
        self.assertEqual(self.wait("measure")[0].returncode, 0)

    def test_bazel_shim_shuts_down_touched_workspaces_on_exit_and_kill(self):
        calls = self.tmp / "bazel-calls"
        for tool_name in ("bazel", "bazelisk"):
            script = self.tmp / "bin" / tool_name
            script.write_text(
                "#!/bin/sh\n"
                f'printf "%s|%s|%s\\n" "$(basename "$0")" "$PWD" "$*" >> {calls}\n'
                "exit 0\n")
            script.chmod(0o755)
        ws1, ws2, ws3 = ((self.tmp / n) for n in ("ws1", "ws2", "ws3"))
        for ws in (ws1, ws2, ws3):
            ws.mkdir()
        ws1, ws2, ws3 = ws1.resolve(), ws2.resolve(), ws3.resolve()
        # Normal exit: bazel build (repeated in ws1) shuts down once; --batch and explicit shutdown are skipped.
        self.start(
            "bz-done", "--shared", "--", "bash", "-c",
            f"cd {ws1} && bazel build //foo && bazel build //foo2 && "
            f"cd {ws3} && bazel --batch info && bazel shutdown")
        res, _ = self.wait("bz-done")
        self.assertEqual(res.returncode, 0, res.stdout)
        self.assertEqual(calls.read_text().splitlines(), [
            f"bazel|{ws1}|build //foo",
            f"bazel|{ws1}|build //foo2",
            f"bazel|{ws3}|--batch info",
            f"bazel|{ws3}|shutdown",
            f"bazel|{ws1}|shutdown",
        ])
        self.assertIn(f"shut down bazel server in {ws1}", pathlib.Path(self.state("bz-done")["log"]).read_text())
        # Killed job: bazelisk test in ws2 still gets shut down on kill.
        calls.write_text("")
        ready = self.tmp / "bz-ready"
        self.start(
            "bz-kill", "--shared", "--", "bash", "-c",
            f"cd {ws2} && bazelisk test //bar && touch {ready} && sleep 60")
        self.wait_for(ready.exists)
        killed = self.run_tool("kill", "bz-kill")
        self.assertEqual(killed.returncode, 0, killed.stdout)
        self.assertEqual(self.state("bz-kill")["state"], "killed")
        self.assertEqual(calls.read_text().splitlines(), [
            f"bazelisk|{ws2}|test //bar",
            f"bazelisk|{ws2}|shutdown",
        ])
        self.assertIn(f"shut down bazel server in {ws2}", pathlib.Path(self.state("bz-kill")["log"]).read_text())
        # Failed exit: also shuts down touched workspace.
        calls.write_text("")
        self.start("bz-fail", "--shared", "--", "bash", "-c", f"cd {ws1} && bazel build //bad && exit 2")
        self.assertEqual(self.wait("bz-fail")[0].returncode, 1)
        self.assertEqual(self.state("bz-fail")["state"], "failed")
        self.assertEqual(calls.read_text().splitlines(), [
            f"bazel|{ws1}|build //bad",
            f"bazel|{ws1}|shutdown",
        ])
        # retire_bazel ignores missing cwd, missing binary, and timeouts.
        retire = runpy.run_path(str(TOOL))["retire_bazel"]
        manual = self.tmp / "manual-job"
        manual.mkdir()
        gone = self.tmp / "gone-ws"
        (manual / "bazel_workspaces").write_text(
            f"/no/such/bazel\t{ws1}\n{self.tmp / 'bin' / 'bazel'}\t{gone}\n")
        notes = []
        self.assertEqual(retire(manual, notes.append), [])
        self.assertTrue(any("could not shut down bazel server" in n for n in notes), notes)
        slow = self.tmp / "bin" / "slow-bazel"
        slow.write_text("#!/bin/sh\nsleep 5\n")
        slow.chmod(0o755)
        (manual / "bazel_workspaces").write_text(f"{slow}\t{ws1}\n")
        timeout_notes = []
        with unittest.mock.patch.dict(retire.__globals__, {"BAZEL_SHUTDOWN_TIMEOUT": 0.2}):
            self.assertEqual(retire(manual, timeout_notes.append), [])
        self.assertTrue(any("could not shut down bazel server" in n for n in timeout_notes), timeout_notes)
        # Non-zero shutdown exit code is logged as failure and not added to retired.
        bad = self.tmp / "bin" / "bad-bazel"
        bad.write_text("#!/bin/sh\necho 'shutdown error' >&2\nexit 2\n")
        bad.chmod(0o755)
        (manual / "bazel_workspaces").write_text(f"{bad}\t{ws1}\n")
        fail_notes = []
        self.assertEqual(retire(manual, fail_notes.append), [])
        self.assertTrue(any("could not shut down bazel server" in n and "rc 2" in n for n in fail_notes), fail_notes)

    def test_bazel_shim_preserves_startup_flags_and_parses_subcommands(self):
        calls = self.tmp / "bazel-calls"
        for tool_name in ("bazel", "bazelisk"):
            script = self.tmp / "bin" / tool_name
            script.write_text(
                "#!/bin/sh\n"
                f'printf "%s|%s|%s|%s\\n" "$(basename "$0")" "$PWD" "${{USE_BAZEL_VERSION:-}}" "$*" >> {calls}\n'
                "exit 0\n")
            script.chmod(0o755)
        ws1, ws2 = ((self.tmp / n) for n in ("ws-flags-1", "ws-flags-2"))
        for ws in (ws1, ws2):
            ws.mkdir()
        ws1, ws2 = ws1.resolve(), ws2.resolve()
        ob1 = (self.tmp / "ob1").resolve()
        ob2 = (self.tmp / "ob2").resolve()
        rc_file = (self.tmp / "custom.bazelrc").resolve()
        rc_file.write_text("")
        self.start(
            "bz-flags", "--shared", "--", "bash", "-c",
            f"cd {ws1} && "
            f"bazel --output_base={ob1} build //a && "
            f"bazel --max_idle_secs 10 --output_base ob2 --bazelrc={rc_file} --nohome_rc test //b && "
            f"USE_BAZEL_VERSION=7.4.0 bazelisk run //tool -- shutdown && "
            f"cd {ws2} && bazel --version && bazel --help && bazel help build && "
            f"bazel test //c --test_arg=--batch")
        res, _ = self.wait("bz-flags")
        self.assertEqual(res.returncode, 0, res.stdout)
        lines = calls.read_text().splitlines()
        self.assertEqual(lines, [
            f"bazel|{ws1}||--output_base={ob1} build //a",
            f"bazel|{ws1}||--max_idle_secs 10 --output_base ob2 --bazelrc={rc_file} --nohome_rc test //b",
            f"bazelisk|{ws1}|7.4.0|run //tool -- shutdown",
            f"bazel|{ws2}||--version",
            f"bazel|{ws2}||--help",
            f"bazel|{ws2}||help build",
            f"bazel|{ws2}||test //c --test_arg=--batch",
            f"bazel|{ws1}||--output_base={ob1} shutdown",
            f"bazel|{ws1}||--output_base={ws1 / 'ob2'} --bazelrc={rc_file} --nohome_rc shutdown",
            f"bazelisk|{ws1}|7.4.0|shutdown",
            f"bazel|{ws2}||shutdown",
        ])

    def test_concurrent_jobs_in_same_bazel_workspace_defer_shutdown_to_last_job(self):
        calls = self.tmp / "bazel-calls"
        for tool_name in ("bazel", "bazelisk"):
            script = self.tmp / "bin" / tool_name
            script.write_text(
                "#!/bin/sh\n"
                f'printf "%s|%s|%s\\n" "$(basename "$0")" "$PWD" "$*" >> {calls}\n'
                "exit 0\n")
            script.chmod(0o755)
        ws = (self.tmp / "shared-ws")
        sub = ws / "pkg"
        sub.mkdir(parents=True)
        (ws / "MODULE.bazel").write_text('module(name = "demo")\n')
        ws, sub = ws.resolve(), sub.resolve()
        b_touched = self.tmp / "b-touched"
        release_b = self.tmp / "release-b"
        # job-a touches ws with bazel; job-b touches ws/pkg with bazelisk and keeps running.
        # Also test parallel bazel invocations inside job-a, plus an isolated --output_base.
        iso_ob = (self.tmp / "iso-ob").resolve()
        self.start(
            "bz-b", "--shared", "--", "bash", "-c",
            f"cd {sub} && bazelisk test //pkg:all && touch {b_touched} && {self.until(release_b)}")
        self.wait_for(b_touched.exists)
        self.start(
            "bz-a", "--shared", "--", "bash", "-c",
            f"cd {ws}; bazel build //a & bazel build //b & wait && bazel --output_base={iso_ob} build //c")
        res_a, _ = self.wait("bz-a")
        self.assertEqual(res_a.returncode, 0, res_a.stdout)
        # bz-a must shut down its isolated --output_base immediately, while leaving the shared server running for bz-b.
        calls_after_a = calls.read_text().splitlines()
        self.assertIn(f"bazel|{ws}|--output_base={iso_ob} shutdown", calls_after_a)
        self.assertNotIn(f"bazel|{ws}|shutdown", calls_after_a)
        log_a = pathlib.Path(self.state("bz-a")["log"]).read_text()
        self.assertIn("leaving bazel server in", log_a)
        self.assertIn("bz-b", log_a)
        # Once bz-b exits, bz-b shuts down the shared workspace server.
        release_b.touch()
        res_b, _ = self.wait("bz-b")
        self.assertEqual(res_b.returncode, 0, res_b.stdout)
        self.assertIn(f"bazelisk|{sub}|shutdown", calls.read_text().splitlines())

    def test_queue_cap_counts_fresh_jobs_behind_a_waiting_one_and_skips_no_wait(self):
        self.env.pop("LLMP_JOBS_QUEUE_CAP")
        release = self.tmp / "release"
        self.start("hold", "--gpu", "--", "bash", "-c", self.until(release))
        self.wait_for(lambda: self.state("hold").get("admitted"))
        self.start("q1", "--shared", "--", "true")
        self.wait_for(lambda: self.state("q1").get("gpu_waiting"))
        # q2 is younger than QUEUE_GRACE and its supervisor may not have tried yet, but it waits behind q1.
        self.start("q2", "--shared", "--", "true")
        refused = self.run_tool("start", "--name", "q3", "--shared", "--", "true")
        self.assertEqual(refused.returncode, 5, refused.stderr)
        # --no-wait never waits: refused for the held GPU, not for the cap.
        nowait = self.run_tool("start", "--name", "q4", "--shared", "--no-wait", "--", "true")
        self.assertEqual(nowait.returncode, 1, nowait.stderr)
        self.assertIn("not started (--no-wait)", nowait.stderr)
        release.touch()
        for name in ("hold", "q1", "q2"):
            self.assertEqual(self.wait(name)[0].returncode, 0, name)


class BackfillSimulationTest(unittest.TestCase):
    """The admission rule driven over simulated time: no stream of shared jobs delays the head."""

    @classmethod
    def setUpClass(cls):
        cls.tool = runpy.run_path(str(TOOL))

    def job(self, name, kind, ticket, timeout, grace=10.0, admitted=None, state="running"):
        info = {"name": name, "class": kind, "ticket": ticket, "timeout": timeout, "grace": grace,
                "state": state, "start": float(ticket)}
        if admitted is not None:
            info["admitted"] = admitted
        return info

    def simulate(self, blockers, arrivals, slots=2, until=5000.0):
        """Admits arrivals by backfill_decision each second, slots permitting; returns when the head starts.

        blockers: (name, admitted, timeout, real length); arrivals: (time, timeout, real length).
        A job runs for its real length; one that overruns its --timeout holds its locks to the worst
        case, its --timeout, --grace and the supervisor's teardown. The head starts once nothing runs.
        """
        decide = self.tool["backfill_decision"]
        teardown = self.tool["teardown_bound"]

        def ends(job, at, real):
            if real <= job["timeout"]:
                return at + real
            return at + job["timeout"] + job["grace"] + teardown(job)

        running = [(job, ends(job, a, r)) for i, (n, a, t, r) in enumerate(blockers)
                   for job in [self.job(n, "shared", i + 1, t, admitted=a)]]
        head = self.job("head", "exclusive", 100, 600)
        waiting = []
        backfilled = []
        for step in range(int(until)):
            at = float(step)
            ended = [(i, end) for i, end in running if end <= at]
            running = [(i, end) for i, end in running if end > at]
            if not running:
                return at, backfilled
            arrived = [(k, timeout, real) for k, (when, timeout, real) in enumerate(arrivals) if when == at]
            for k, timeout, real in arrived:
                waiting.append((self.job(f"s{k}", "shared", 101 + k, timeout), real))
            if not ended and not arrived and step:
                continue  # a candidate that did not fit fits no better later until something ends or arrives
            for job, real in list(waiting):  # in arrival order
                ahead = [head] + [w for w, _ in waiting if w["ticket"] < job["ticket"]]
                record, _ = decide(job, ahead, [i for i, _ in running] + [head] + [w for w, _ in waiting], at)
                if record is None:
                    continue
                if len(running) >= slots:
                    break  # no slot: later candidates wait behind this one
                waiting.remove((job, real))
                job["admitted"] = at
                running.append((job, ends(job, at, real)))
                backfilled.append((job["name"], at, record["ends_by"], record["head_starts_by"]))
        self.fail("the head never started")

    def test_a_stream_of_shared_jobs_never_delays_the_head(self):
        # The blocker runs its full --timeout (the head's latest start is 3610 s, its bound);
        # a 300 s job arrives every 60 s.
        arrivals = [(float(t), 300.0, 300.0) for t in range(0, 5000, 60)]
        start, backfilled = self.simulate([("cpu-test", 0.0, 3600.0, 3600.0)], arrivals)
        self.assertLessEqual(start, 3610.0)
        self.assertGreater(len(backfilled), 5)
        for _, at, ends_by, head_by in backfilled:
            self.assertLessEqual(ends_by + 5, head_by)
            self.assertLessEqual(head_by, 3610.0)  # the bound only shrinks

    def test_overrunning_backfills_never_delay_the_head_past_an_overrunning_blockers_release(self):
        # Every job overruns its --timeout and holds its locks through grace and teardown:
        # the head starts when the blocker's supervisor lets go, never later.
        arrivals = [(float(t), 300.0, float("inf")) for t in range(0, 5000, 60)]
        start, backfilled = self.simulate([("cpu-test", 0.0, 3600.0, float("inf"))], arrivals)
        self.assertGreater(len(backfilled), 5)
        release = 3600.0 + 10.0 + self.tool["teardown_bound"]({"grace": 10.0})
        self.assertLessEqual(start, release + 1)

    def test_a_stream_of_backfills_never_delays_a_head_waiting_for_memory(self):
        # A 48G blocker runs its full 3600 s --timeout; a 90G head waits for memory; 50G shared jobs
        # (--timeout 300, real length 300 or an overrun) arrive every 60 s. The head starts when
        # the blocker's supervisor lets go, never later, though many jobs were backfilled.
        tool, decide, teardown = self.tool, self.tool["backfill_decision"], self.tool["teardown_bound"]
        gib = 1 << 30
        capacity = (128 * gib, 0, 8 * gib)
        blocker = dict(self.job("blocker", "functional", 1, 3600.0, admitted=0.0), mem=48 * gib)
        head = dict(self.job("head", "functional", 2, 600.0), mem=90 * gib)
        release = 3610.0  # the blocker's end bound; it ends exactly there
        for real in (300.0, float("inf")):
            running = [(blocker, release)]
            waiting, filled = [], 0
            for step in range(4000):
                at = float(step)
                running = [(j, end) for j, end in running if end > at]
                if step % 60 == 0:
                    waiting.append(dict(self.job(f"s{step}", "shared", 10 + step, 300.0), mem=50 * gib))
                for job in list(waiting):
                    reserved = sum(j["mem"] for j, _ in running)
                    ahead = [head] + [w for w in waiting if w["ticket"] < job["ticket"]]
                    record, _ = decide(job, ahead, [j for j, _ in running] + [head] + waiting, at,
                                       2, (capacity[0], reserved, capacity[2]))
                    fits = reserved + job["mem"] + capacity[2] <= capacity[0] and len(running) < 2
                    if record and fits:
                        waiting.remove(job)
                        job["admitted"] = at
                        end = at + 300.0 if real == 300.0 else at + 300.0 + 10.0 + teardown(job)
                        running.append((job, end))
                        filled += 1
                if at >= release and not any(end > at for _, end in running):
                    break
                if at == release:  # the head fits once the blocker is gone and the backfills ended
                    self.assertTrue(all(end <= release for _, end in running), (real, running))
            self.assertGreater(filled, 3)

    def test_odd_records_have_no_bound(self):
        end_bound = self.tool["end_bound"]
        for timeout, grace in ((float("nan"), 10), (float("inf"), 10), (-5, 10), (0, 10), (60, -100),
                               (60, float("nan")), ("x", 10), (None, 10)):
            self.assertIsNone(end_bound({"timeout": timeout, "grace": grace, "admitted": 100.0}), (timeout, grace))
        self.assertEqual(end_bound({"timeout": 60, "grace": None, "admitted": 100.0}), 170.0)

    def test_when_the_blocker_ends_early_the_head_waits_at_most_to_its_bound(self):
        arrivals = [(float(t), 1000.0, 1000.0) for t in range(0, 5000, 60)]
        start, backfilled = self.simulate([("cpu-test", 0.0, 3600.0, 100.0)], arrivals)
        self.assertEqual(len(backfilled), 1)  # one slot was free; the blocker's ended at 100 s
        self.assertLessEqual(start, 3610.0)
        self.assertEqual(start, 1000.0)  # the backfilled job ran its full 1000 s

    def test_jobs_whose_timeout_does_not_fit_are_never_backfilled(self):
        arrivals = [(float(t), 4000.0, 10.0) for t in range(0, 1000, 10)]
        start, backfilled = self.simulate([("cpu-test", 0.0, 3600.0, 3600.0)], arrivals)
        self.assertEqual((start, backfilled), (3600.0, []))

    def test_no_backfill_without_a_bound(self):
        decide = self.tool["backfill_decision"]
        head = self.job("head", "exclusive", 2, 600)
        me = self.job("me", "shared", 3, 60)
        for running, why in ((self.job("r", "shared", 1, None, admitted=0.0), "without a --timeout"),
                             (self.job("r", "exclusive", 1, 60, admitted=0.0), "runs exclusive"),
                             (dict(self.job("r", "shared", 1, 60, admitted=0.0, state="lost"), orphans=True),
                              "supervisor is lost")):
            record, reason = decide(me, [head], [running, head], 10.0)
            self.assertIsNone(record)
            self.assertIn(why, reason)
        record, reason = decide(me, [head], [head], 10.0)
        self.assertIsNone(record)
        self.assertIn("about to start", reason)
        old = dict(head, ticket=None)
        record, reason = decide(me, [old], [self.job("r", "shared", 1, 3600, admitted=0.0), old], 10.0)
        self.assertIn("not a ticketed exclusive job", reason)
        record, _ = decide(me, [head], [self.job("r", "shared", 1, 3600, admitted=0.0), head], 10.0)
        # From 10 s: --timeout 60, --grace 10, then the supervisor's teardown.
        self.assertAlmostEqual(record["ends_by"], 80.0 + self.tool["teardown_bound"](me), places=3)
        self.assertEqual(record["head_starts_by"], 3610.0)

    def test_expected_length_backfills_delay_the_head_at_most_by_the_overrun(self):
        # The blocker may run 1500 s; jobs (--timeout 3600, expected 300 s) arrive every 60 s and either
        # take 300 s or never end. Admitted by expected length, each is stopped at the head's latest
        # start plus the overrun while the head waits, so the head starts by then plus grace and teardown,
        # and the latest start never grows as they are admitted.
        decide, teardown = self.tool["backfill_decision"], self.tool["teardown_bound"]
        overrun = self.tool["BACKFILL_OVERRUN"]
        cap = (128 << 30, 0, 8 << 30)
        for real in (300.0, float("inf")):
            blocker = self.job("blocker", "functional", 1, 1490.0, admitted=0.0)
            blocker.update(mem=24 << 30, protocol=2)
            head = dict(self.job("head", "exclusive", 2, 600.0), protocol=2)
            running, waiting, filled, bounds = [(blocker, 1500.0)], [], 0, set()
            for step in range(6000):
                at = float(step)
                # A supervisor stops its job past the deadline while the head waits.
                running = [(j, min(e, (j.get("backfill") or {}).get("deadline", e) + j["grace"] + teardown(j)))
                           for j, e in running]
                running = [(j, e) for j, e in running if e > at]
                if not running:
                    break
                if step % 60 == 0:
                    waiting.append(dict(self.job(f"s{step}", "shared", 10 + step, 3600.0), expected=300.0,
                                        protocol=2))
                for job in list(waiting):
                    if len(running) >= 6:
                        break
                    infos = [j for j, _ in running] + [head] + waiting
                    ahead = [head] + [w for w in waiting if w["ticket"] < job["ticket"]]
                    record, _ = decide(job, ahead, infos, at, 6, cap)
                    if record:
                        waiting.remove(job)
                        job.update(admitted=at, backfill=record)
                        running.append((job, at + real))
                        bounds.add(record["head_starts_by"])
                        filled += 1
            self.assertGreater(filled, 3)
            self.assertEqual(bounds, {1500.0})
            self.assertLessEqual(at, 1500.0 + overrun + 10.0 + teardown({"grace": 10.0}) + 1, real)

    def test_short_functional_burst_slips_between_long_exclusive_jobs(self):
        pick = self.tool["short_functional_candidate"]
        long_ex = self.job("abba", "exclusive", 2, 3600.0)
        short_fn = self.job("verify", "functional", 3, 300.0)
        long_fn = self.job("bigfn", "functional", 4, 1800.0)
        # While an exclusive job is running, short functional burst does not fire.
        running_ex = self.job("cur", "exclusive", 1, 3600.0, admitted=0.0)
        self.assertIsNone(pick([running_ex, long_ex, short_fn])[0])
        # Once no exclusive job is running and the head is a long exclusive job, the short
        # functional job is picked ahead of it; a long functional job is not.
        cand, why = pick([long_ex, short_fn, long_fn])
        self.assertEqual(cand["name"], "verify")
        self.assertIn("short functional burst", why)
        self.assertIsNone(pick([long_ex, long_fn])[0])
        # Short exclusive head (< 1200 s) keeps strict FIFO order.
        short_ex = self.job("micro", "exclusive", 2, 600.0)
        self.assertIsNone(pick([short_ex, short_fn])[0])

    def test_short_functional_admission_uses_backfill_lock_and_bypasses_gate(self):
        Admission = self.tool["Admission"]
        gate_lock_path = self.tool["gate_lock_path"]
        gpu_lock_path = self.tool["gpu_lock_path"]
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # Record a waiting long exclusive job at ticket 1 holding .gate.lock exclusively.
            ex_dir = root / "abba"
            ex_dir.mkdir()
            (ex_dir / "job.json").write_text(json.dumps({
                "name": "abba", "class": "exclusive", "gpu": True, "ticket": 1,
                "start": time.time(), "timeout": 3600.0, "protocol": self.tool["PROTOCOL"],
                "host": socket.gethostname(),
                "supervisor": {"pid": os.getpid(), "start_ticks": self.tool["proc_stat"](os.getpid())[1]},
            }))
            gate_fd = os.open(gate_lock_path(root), os.O_RDWR | os.O_CREAT, 0o644)
            fcntl.flock(gate_fd, fcntl.LOCK_EX)
            try:
                # While an exclusive job ALSO holds .gpu.lock, short_fn must be refused.
                gpu_fd = os.open(gpu_lock_path(root), os.O_RDWR | os.O_CREAT, 0o644)
                fcntl.flock(gpu_fd, fcntl.LOCK_EX)
                try:
                    adm_blocked = Admission(root, "functional", 4, ticket=2, name="verify",
                                            mem=1 << 30, timeout=300.0)
                    try:
                        self.assertFalse(adm_blocked.try_admit())
                        self.assertIsNone(adm_blocked.fill_fd)
                    finally:
                        os.close(adm_blocked.gpu_fd)
                finally:
                    os.close(gpu_fd)
                # Once .gpu.lock is free (even while .gate.lock is still held by the exclusive head),
                # short_fn is admitted under .backfill.lock with gate=False.
                adm = Admission(root, "functional", 4, ticket=2, name="verify",
                                mem=1 << 30, timeout=300.0)
                try:
                    self.assertTrue(adm.try_admit())
                    self.assertIsNotNone(adm.fill_fd)
                    adm.recorded()
                    self.assertIsNone(adm.fill_fd)
                finally:
                    os.close(adm.gpu_fd)
            finally:
                os.close(gate_fd)


if __name__ == "__main__":
    unittest.main()
