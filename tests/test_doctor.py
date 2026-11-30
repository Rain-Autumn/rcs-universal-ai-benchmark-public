"""`rcsbench doctor` with a SIMULATED engine and system (output formats of llama.cpp 1715275).
The real engine was checked by hand (validation report); these tests are not that evidence."""

import os
import shutil
import stat
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rcsbench import doctor  # noqa: E402
from rcsbench.executor import ExecResult  # noqa: E402
from rcsbench.model import FAILED, SUCCESS  # noqa: E402
from rcsbench.system import CmdResult  # noqa: E402
from test_inventory import FIXTURE, FakeSystem, make_root  # noqa: E402

REAL_VERSION = ("ggml_cuda_init: found 1 CUDA devices (Total VRAM: 8187 MiB):\n"
                "version: 1.1.0-dev (build 1, commit 1715275)\nbuilt with GNU 14.2.0 for Linux x86_64\n")
REAL_HELP = "\n".join(f"  {f} <n>   option" for f in doctor.REQUIRED_BENCH_FLAGS)
CUDA_DEV = "Available devices:\n  CUDA0: NVIDIA GeForce RTX 4060 Laptop GPU (8187 MiB, 7096 MiB free)\n"


class FakeEngine:
    def __init__(self, version=REAL_VERSION, help_text=REAL_HELP, devices=CUDA_DEV):
        self.version, self.help, self.devices, self.calls = version, help_text, devices, []

    def run(self, argv, limits, timeout, redact=None):
        self.calls.append(argv[1:])
        out = {"--version": self.version, "--help": self.help, "--list-devices": self.devices}[argv[1]]
        if out is None:
            return ExecResult(FAILED, "", 1, 0.1, "tool_error", "exit code 1")
        if argv[1] == "--list-devices":                                   # stdout, as llama-bench does
            return ExecResult(SUCCESS, out, 0, 0.1, extra={"stderr": ""})
        return ExecResult(SUCCESS, "", 0, 0.1, extra={"stderr": out})   # version/help: either stream


@mock.patch("rcsbench.doctor.sys.platform", "linux")
class TestDoctor(unittest.TestCase):
    def setUp(self):
        self.root = make_root({**FIXTURE, "proc/meminfo": "MemTotal: 16777216 kB\nMemAvailable: 12582912 kB\n"})
        self.dir = tempfile.mkdtemp(prefix="rcsbench-doctor-")
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.addCleanup(shutil.rmtree, self.root, True)
        self.engine = os.path.join(self.dir, "llama-bench")
        for p in (self.engine, os.path.join(self.dir, "llama-simple")):
            with open(p, "w") as f:
                f.write("#!/bin/sh\n")
            os.chmod(p, os.stat(p).st_mode | stat.S_IEXEC)
        self.system = FakeSystem(self.root)

    def report(self, eng=None, **kw):
        with mock.patch("rcsbench.doctor.os.access", return_value=True):
            return doctor.run(self.system, eng or FakeEngine(), engine=self.engine, **kw)

    def by_id(self, rep):
        out = {}
        for c in rep["checks"]:
            out.setdefault(c["id"], c)
        return out

    def test_ready_with_validated_engine(self):
        eng = FakeEngine()
        rep = self.report(eng)
        c = self.by_id(rep)
        self.assertEqual((rep["ready"], rep["ready_for"]), (1, "CPU + CUDA"))
        self.assertEqual(c["engine"]["status"], "ok")
        self.assertIn("commit 1715275", c["engine"]["detail"])
        self.assertEqual(c["engine_flags"]["status"], "ok")
        self.assertEqual(c["smoke_engine"]["status"], "ok")
        self.assertEqual(eng.calls, [["--version"], ["--help"], ["--list-devices"]])   # nothing else run
        self.assertIn("ready: 1 (CPU + CUDA)", doctor.render(rep))

    def test_missing_engine_is_a_failure_with_instructions(self):
        rep = doctor.run(self.system, FakeEngine(), engine=os.path.join(self.dir, "nope"))
        c = self.by_id(rep)
        self.assertEqual((rep["ready"], c["engine"]["status"]), (0, "fail"))
        self.assertIn("QUICKSTART", c["engine"]["hint"])
        self.assertIn("fix the FAIL lines", doctor.render(rep))

    def test_unvalidated_build_is_a_warning(self):
        v = REAL_VERSION.replace("1715275", "abcdef1")
        rep = self.report(FakeEngine(version=v))
        c = self.by_id(rep)
        self.assertEqual((rep["ready"], c["engine"]["status"]), (1, "warn"))
        self.assertIn("not used for rcsbench's real validation", c["engine"]["hint"])

    def test_unrecognised_version_and_missing_flags_fail(self):
        rep = self.report(FakeEngine(version=None))
        self.assertEqual(self.by_id(rep)["engine"]["status"], "fail")
        old_help = REAL_HELP.replace("  -dev <n>   option", "").replace("  --list-devices <n>   option", "")
        rep = self.report(FakeEngine(help_text=old_help))
        c = self.by_id(rep)["engine_flags"]
        self.assertEqual((rep["ready"], c["status"]), (0, "fail"))
        self.assertIn("-dev", c["detail"])
        self.assertIn("--list-devices", c["detail"])

    def test_gpu_present_but_cpu_only_engine_warns(self):
        self.system.commands = {"nvidia-smi --query-gpu=index": CmdResult(
            SUCCESS, "0, NVIDIA GeForce RTX 4060 Laptop GPU, 8188, 1500, 6688, 592.82\n", 0, None)}
        rep = self.report(FakeEngine(devices="Available devices:\n  (none)\n"))
        c = self.by_id(rep)
        self.assertEqual((rep["ready"], rep["ready_for"]), (1, "CPU"))
        self.assertEqual(c["gpu_backend"]["status"], "warn")
        self.assertIn("GGML_CUDA", c["gpu_backend"]["hint"])
        self.assertIn("RTX 4060", c["gpu"]["detail"])

    def test_memory_and_cpu_are_reported(self):
        c = self.by_id(self.report())
        self.assertEqual(c["memory"]["status"], "ok")
        self.assertIn("usable after reserves", c["memory"]["detail"])
        self.assertIn("usable threads", c["cpu"]["detail"])

    def test_no_local_path_in_report(self):
        import json
        text = json.dumps(self.report()) + doctor.render(self.report())
        self.assertNotIn(self.dir, text)

    def test_non_linux_does_not_execute_the_engine(self):
        eng = FakeEngine()
        with mock.patch("rcsbench.doctor.sys.platform", "win32"):
            rep = self.report(eng)
        c = self.by_id(rep)
        self.assertEqual(eng.calls, [])
        self.assertEqual((c["platform"]["status"], c["engine"]["status"]), ("warn", "warn"))
        self.assertIn("not run on win32", c["gpu"]["detail"])

    def test_cli(self):
        import contextlib
        import io
        from rcsbench import cli
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch("rcsbench.doctor.run",
                                                         return_value={**self.report(), "ready": 0}):
            rc = cli.main(["doctor", "--json"])
        self.assertEqual(rc, 1)
        self.assertIn('"schema": "rcsbench.doctor"', out.getvalue())


class TestVersionConsistency(unittest.TestCase):
    """v1.0.0rc1: one version, PEP 440, announced consistently in the README and the CHANGELOG."""

    def test_version_is_pep440_and_documented(self):
        from rcsbench import __version__
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        pep440 = r"(0|[1-9]\d*)(\.(0|[1-9]\d*))*((a|b|rc)(0|[1-9]\d*))?(\.post(0|[1-9]\d*))?(\.dev(0|[1-9]\d*))?"
        self.assertRegex(__version__, "^" + pep440 + "$")
        with open(os.path.join(root, "CHANGELOG.md"), encoding="utf-8") as f:
            first = next(line for line in f if line.startswith("## "))
        self.assertIn(f"v{__version__}" if "dev" not in __version__ else __version__, first)
        with open(os.path.join(root, "README.md"), encoding="utf-8") as f:
            self.assertIn(__version__, f.read(3000))
        with open(os.path.join(root, "pyproject.toml"), encoding="utf-8") as f:
            text = f.read()
        self.assertIn('dynamic = ["version"]', text)                      # single source of truth
        self.assertNotRegex(text, r'(?m)^version\s*=\s*"')                # no literal version
        self.assertIn('version = {attr = "rcsbench.__version__"}', text)


if __name__ == "__main__":
    unittest.main()
