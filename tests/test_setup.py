"""`rcsbench setup` with SIMULATED network, git, CMake and engine (no GitHub access, no download,
no GPU). The engine outputs follow llama.cpp 1715275 (v1.1.0). Not evidence of a real install."""

import contextlib
import io
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rcsbench import cli, doctor  # noqa: E402
from rcsbench import engine_setup as es  # noqa: E402
from rcsbench.executor import ExecResult  # noqa: E402
from rcsbench.model import FAILED, SUCCESS  # noqa: E402

V110 = es.VALIDATED_RELEASE["commit"]
V120 = "a" * 40
HELP = "\n".join(f"  {f} <n>   option" for f in doctor.REQUIRED_BENCH_FLAGS)
CPU_DEVICES = "Available devices:\n  (none)\n"
CUDA_DEVICES = "Available devices:\n  CUDA0: NVIDIA GeForce RTX 4060 Laptop GPU (8187 MiB, 7096 MiB free)\n"
API = es.API_BASE


def releases(latest="v1.1.0", commit=V110, prerelease=False):
    return {f"{API}/releases/latest": {"tag_name": latest, "prerelease": prerelease, "draft": False,
                                       "published_at": "2026-11-26T09:16:47Z", "html_url": "https://github.com/x"},
            f"{API}/releases/tags/v1.1.0": {"tag_name": "v1.1.0", "prerelease": False, "draft": False,
                                            "published_at": "2026-11-26T09:16:47Z"},
            f"{API}/commits/{latest}": {"sha": commit},
            f"{API}/commits/v1.1.0": {"sha": V110}}


def fake_fetch(table):
    def fetch(url):
        v = table.get(url)
        if isinstance(v, Exception):
            raise v
        if v is None:
            raise urllib.error.HTTPError(url, 404, "not found", None, None)
        return v
    return fetch


class FakeEngineExec:
    """git, cmake and llama-bench, simulated. `engines` maps an executable path (or '*built*' for
    what the simulated build produces) to its behaviour."""

    def __init__(self, engines=None, clone_commit=V110, built_commit="1715275", built_devices=CPU_DEVICES,
                 fail=None, built_help=HELP, built_version_ok=True):
        self.engines = {os.path.normpath(k): v for k, v in (engines or {}).items()}
        self.calls = []
        self.clone_commit, self.fail = clone_commit, fail
        self.built = {"commit": built_commit, "devices": built_devices, "help": built_help,
                      "version_ok": built_version_ok}

    def run(self, argv, limits, timeout, redact=None):
        self.calls.append(argv)
        exe = argv[0]
        if exe == "git" and argv[1] == "clone":
            if self.fail == "clone":
                return ExecResult(FAILED, "", 128, 1.0, "tool_error", "exit code 128: connection reset")
            os.makedirs(os.path.join(argv[-1], ".git"))
            open(os.path.join(argv[-1], "CMakeLists.txt"), "w").close()
            return ExecResult(SUCCESS, "", 0, 1.0)
        if exe == "git":
            return ExecResult(SUCCESS, self.clone_commit + "\n", 0, 0.1)
        if exe == "cmake" and argv[1] == "-S":
            if self.fail == "configure":
                return ExecResult(FAILED, "", 1, 1.0, "tool_error", "exit code 1: CUDA Toolkit not found")
            return ExecResult(SUCCESS, "", 0, 1.0)
        if exe == "cmake":
            if self.fail == "build":
                return ExecResult(FAILED, "", 1, 1.0, "tool_error", "exit code 1: compilation error")
            if self.fail == "interrupt_build":
                raise KeyboardInterrupt
            if self.fail != "no_binary":
                bindir = os.path.join(argv[2], "bin")
                os.makedirs(bindir, exist_ok=True)
                for name in ("llama-bench", "llama-simple"):
                    p = os.path.join(bindir, name)
                    with open(p, "w") as f:
                        f.write("#!/bin/sh\n# built\n")
                    os.chmod(p, os.stat(p).st_mode | stat.S_IEXEC)
            return ExecResult(SUCCESS, "", 0, 5.0)
        beh = self.engines.get(os.path.normpath(exe))
        if beh is None and "built" in open(exe).read():
            beh = self.built
        if beh is None:
            return ExecResult(FAILED, "", 1, 0.1, "tool_error", "exit code 1")
        if argv[1] == "--version":
            if not beh.get("version_ok", True):
                return ExecResult(SUCCESS, "", 0, 0.1, extra={"stderr": "usage: llama-bench [options]"})
            return ExecResult(SUCCESS, "", 0, 0.1, extra={"stderr": f"version: 1.1.0-dev (build 1, commit {beh['commit']})\n"})
        if argv[1] == "--help":
            return ExecResult(SUCCESS, "", 0, 0.1, extra={"stderr": beh.get("help", HELP)})
        if argv[1] == "--list-devices":
            return ExecResult(SUCCESS, beh.get("devices", CPU_DEVICES), 0, 0.1)
        return ExecResult(FAILED, "", 1, 0.1, "tool_error", "unexpected")


class Base(unittest.TestCase):
    def setUp(self):
        guard = mock.patch("urllib.request.urlopen", side_effect=AssertionError("network access in a test"))
        guard.start()
        self.addCleanup(guard.stop)
        self.dir = tempfile.mkdtemp(prefix="rcsbench-setup-")
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.root = os.path.join(self.dir, "managed")
        self.which = lambda name: f"/usr/bin/{name}"            # every tool present by default

    def exe(self, rel, text="#!/bin/sh\n"):
        p = os.path.join(self.dir, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text)
        os.chmod(p, os.stat(p).st_mode | stat.S_IEXEC)
        return p

    def plan(self, engines=(), fetch=None, backend="cpu", gpus=(), which=None, reinstall=False, tag=None,
             executor=None, linux=True):
        which = which or self.which
        executor = executor or FakeEngineExec()
        found = es.discover(list(engines), executor, self.root, linux, which=lambda n: None)
        try:
            rel, err = es.stable_release(fetch or fake_fetch(releases()), tag=tag), None
        except es.SetupError as e:
            rel, err = None, str(e)
        b = es.choose_backend(backend, list(gpus), linux, which=which, env={})
        pre = es.prerequisites(b["backend"], which=which, env={}) if b["backend"] else None
        return es.make_plan(found, rel, err, b, pre, self.root, linux, reinstall=reinstall)


class TestDetection(Base):
    def test_absent(self):
        p = self.plan()
        self.assertEqual((p["engines"], p["current"], p["action"]), ([], None, "install"))

    def test_present_compatible_and_validated(self):
        e = self.exe("bin/llama-bench")
        ex = FakeEngineExec({e: {"commit": "1715275", "devices": CUDA_DEVICES}})
        info = es.check_engine(e, ex, linux=True)
        self.assertEqual((info["status"], info["commit"], info["validated_by_rcs"]), ("compatible", "1715275", 1))
        self.assertEqual(info["backends"], ["cpu", "cuda"])

    def test_present_incompatible_and_version_unknown(self):
        e = self.exe("old/llama-bench")
        old_help = HELP.replace("  -dev <n>   option", "")
        info = es.check_engine(e, FakeEngineExec({e: {"commit": "0123456", "help": old_help}}), linux=True)
        self.assertEqual(info["status"], "incompatible")
        self.assertIn("-dev", info["detail"])
        info = es.check_engine(e, FakeEngineExec({e: {"commit": "x", "version_ok": False}}), linux=True)
        self.assertEqual(info["status"], "version_unknown")
        info = es.check_engine(os.path.join(self.dir, "nope"), FakeEngineExec(), linux=True)
        self.assertEqual(info["status"], "absent")

    def test_several_engines_listed_once_with_origin(self):
        a, b = self.exe("a/llama-bench"), self.exe("b/llama-bench")
        managed = self.exe("managed/v1.1.0-cpu/bin/llama-bench")
        ex = FakeEngineExec({a: {"commit": "1715275"}, b: {"commit": "0123456", "help": ""}, managed: {"commit": "1715275"}})
        found = es.discover([a, b, a], ex, self.root, True, which=lambda n: None)
        self.assertEqual([(os.path.basename(os.path.dirname(f["path"])), f["origin"], f["status"]) for f in found],
                         [("a", "explicit", "compatible"), ("b", "explicit", "incompatible"), ("bin", "managed", "compatible")])

    def test_no_disk_wide_search(self):
        self.exe("somewhere/else/llama-bench")
        self.assertEqual(es.discover([], FakeEngineExec(), self.root, True, which=lambda n: None), [])

    def test_windows_detection_without_execution(self):
        e = self.exe("bin/llama-bench")
        ex = FakeEngineExec({e: {"commit": "1715275"}})
        info = es.check_engine(e, ex, linux=False)
        self.assertEqual(info["status"], "unchecked")
        self.assertEqual(ex.calls, [])
        p = self.plan(engines=[e], linux=False)
        self.assertEqual(p["action"], "blocked")
        self.assertTrue(any("WSL2" in b for b in p["blocked_by"]))


class TestStableRelease(Base):
    def test_latest_stable_found(self):
        rel = es.stable_release(fake_fetch(releases()))
        self.assertEqual((rel["tag"], rel["commit"], rel["validated_by_rcs"]), ("v1.1.0", V110, 1))

    def test_newer_release_available(self):
        e = self.exe("bin/llama-bench")
        p = self.plan(engines=[e], fetch=fake_fetch(releases("v1.2.0", V120)),
                      executor=FakeEngineExec({e: {"commit": "1715275"}}))
        self.assertEqual((p["release"]["tag"], p["action"]), ("v1.2.0", "install"))
        self.assertTrue(any("not yet validated by RCS" in n for n in p["notes"]))
        self.assertIn("Latest stable release: v1.2.0", es.render_plan(p))

    def test_already_up_to_date(self):
        e = self.exe("bin/llama-bench")
        p = self.plan(engines=[e], executor=FakeEngineExec({e: {"commit": "1715275"}}))
        self.assertEqual(p["action"], "none")
        self.assertTrue(any("nothing to do" in n for n in p["notes"]))
        no_cmake = self.plan(engines=[e], executor=FakeEngineExec({e: {"commit": "1715275"}}),
                             which=lambda n: None if n == "cmake" else f"/usr/bin/{n}")
        self.assertEqual(no_cmake["action"], "none")
        self.assertNotIn("Cannot install", es.render_plan(no_cmake))   # up to date: no confusing blocker

    def test_api_unreachable_malformed_or_unverifiable(self):
        cases = [
            {f"{API}/releases/latest": urllib.error.URLError("network unreachable")},
            {f"{API}/releases/latest": ValueError("not json")},
            {f"{API}/releases/latest": ["not", "a", "dict"]},
            {**releases(), f"{API}/commits/v1.1.0": {"sha": "not-a-sha"}},
            {**releases(), f"{API}/commits/v1.1.0": urllib.error.HTTPError("u", 403, "rate", None, None)},
        ]
        for table in cases:
            with self.assertRaises(es.SetupError):
                es.stable_release(fake_fetch(table))
            p = self.plan(fetch=fake_fetch(table))
            self.assertIsNone(p["release"])
            self.assertNotIn(p["action"], ("install", "reinstall"))

    def test_prerelease_builds_are_never_offered(self):
        for t in (releases("b12858", V120, prerelease=True), releases("b12858", V120), releases("v1.2.0-rc1", V120)):
            with self.assertRaises(es.SetupError) as cm:
                es.stable_release(fake_fetch(t))
            self.assertIn("not a stable release", str(cm.exception))

    def test_tag_with_trailing_newline_is_refused(self):
        """Regression: `re.match` with `$` accepted 'v1.1.0\\n'."""
        for bad in ("v1.1.0\n", "v1.1.0\r\n", " v1.1.0", "v1.1.0 "):
            t = releases(bad, V110)
            with self.assertRaises(es.SetupError, msg=repr(bad)):
                es.stable_release(fake_fetch(t))

    def test_explicit_validated_version(self):
        rel = es.stable_release(fake_fetch(releases("v1.2.0", V120)), tag="v1.1.0")
        self.assertEqual((rel["tag"], rel["validated_by_rcs"]), ("v1.1.0", 1))


class TestConsent(Base):
    def test_default_is_no(self):
        for answer in ("", "n", "no", "maybe", "N"):
            self.assertFalse(es.confirm("?", input_fn=lambda _p, a=answer: a))
        for exc in (EOFError, KeyboardInterrupt):
            def raiser(_p, e=exc):
                raise e
            self.assertFalse(es.confirm("?", input_fn=raiser))
        self.assertTrue(es.confirm("?", input_fn=lambda _p: "y"))
        self.assertFalse(es.confirm("?", input_fn=lambda _p: "y", interactive=False))

    def run_cli(self, *argv, stdin_tty=False, answer=None, fetch=None):
        out, err = io.StringIO(), io.StringIO()
        ex = FakeEngineExec(clone_commit=V120, built_commit=V120[:7])
        patches = [mock.patch("rcsbench.engine_setup.fetch_json", fake_fetch(fetch or releases("v1.2.0", V120))),
                   mock.patch("rcsbench.engine_setup.managed_root", return_value=self.root),
                   mock.patch("rcsbench.engine_setup.shutil.which", self.which),
                   mock.patch("rcsbench.cli._platform", return_value="linux"),
                   mock.patch("rcsbench.executor.ProcessExecutor.run", lambda _s, *a, **k: ex.run(*a, **k)),
                   mock.patch("rcsbench.accel.detect_gpus", return_value={"gpus": [], "device_nodes": {}, "notes": []}),
                   mock.patch("sys.stdin.isatty", return_value=stdin_tty),
                   mock.patch("builtins.input", side_effect=(answer if isinstance(answer, list) else [answer]))]
        with contextlib.ExitStack() as st:
            for p in patches:
                st.enter_context(p)
            st.enter_context(contextlib.redirect_stdout(out))
            st.enter_context(contextlib.redirect_stderr(err))
            rc = cli.main(["setup", "--backend", "cpu", *argv])
        return rc, out.getvalue(), err.getvalue(), ex

    def assert_nothing_installed(self, ex):
        self.assertFalse(any(c[0] in ("git", "cmake") for c in ex.calls))
        self.assertFalse(os.path.exists(os.path.join(self.root, "v1.2.0-cpu")))

    def test_explicit_refusal(self):
        rc, out, _, ex = self.run_cli(stdin_tty=True, answer="n")
        self.assertEqual(rc, 0)
        self.assertIn("Declined: nothing was changed.", out)
        self.assert_nothing_installed(ex)

    def test_no_answer(self):
        rc, out, _, ex = self.run_cli(stdin_tty=True, answer=EOFError())
        self.assertIn("Declined", out)
        self.assert_nothing_installed(ex)

    def test_interrupt_before_install(self):
        rc, out, _, ex = self.run_cli(stdin_tty=True, answer=KeyboardInterrupt())
        self.assertIn("Declined", out)
        self.assert_nothing_installed(ex)

    def test_non_interactive_needs_yes(self):
        rc, _, err, ex = self.run_cli(stdin_tty=False)
        self.assertEqual(rc, 2)
        self.assertIn("add --yes", err)
        self.assert_nothing_installed(ex)

    def test_plan_only(self):
        rc, out, _, ex = self.run_cli("--plan-only", stdin_tty=True)
        self.assertEqual(rc, 0)
        self.assertIn("Plan only: nothing was downloaded or changed.", out)
        self.assert_nothing_installed(ex)

    def test_authorized_install(self):
        rc, out, _, ex = self.run_cli(stdin_tty=True, answer="y")
        self.assertEqual(rc, 0, out)
        exe = os.path.join(self.root, "v1.2.0-cpu", "bin", "llama-bench")
        self.assertIn("Installed and checked", out)
        self.assertTrue(os.path.isfile(exe))
        self.assertIn("not the revision validated by RCS", out)

    def test_other_commands_never_install(self):
        import inspect
        for mod in ("rcsbench.inference", "rcsbench.probe", "rcsbench.doctor", "rcsbench.adaptive"):
            src = inspect.getsource(__import__(mod, fromlist=["x"]))
            self.assertNotIn("install(", src.replace("installed", ""), mod)
            self.assertNotIn("stable_release", src, mod)


class TestInstall(Base):
    def make(self, ex=None, fetch=None, backend="cpu", gpus=(), reinstall=False, tag=None):
        p = self.plan(fetch=fetch or fake_fetch(releases("v1.2.0", V120)), backend=backend, gpus=gpus,
                      reinstall=reinstall, tag=tag)
        return p, ex or FakeEngineExec(clone_commit=V120, built_commit=V120[:7])

    def leftovers(self):
        return sorted(n for n in os.listdir(self.root) if n.startswith(".")) if os.path.isdir(self.root) else []

    def test_successful_install_records_provenance(self):
        p, ex = self.make()
        man = es.install(p, ex, jobs=2)
        dest = os.path.join(self.root, "v1.2.0-cpu")
        self.assertEqual(es.read_manifest(dest), man)
        self.assertEqual((man["tag"], man["commit"], man["backend"], man["status"]), ("v1.2.0", V120, "cpu",
                                                                                       "installed_not_validated"))
        self.assertIn("-DBUILD_SHARED_LIBS=OFF", man["cmake"])
        self.assertTrue(all(a.startswith("-D") for a in man["cmake"]))  # no (deleted) staging path recorded
        self.assertFalse(any(".staging-" in a for a in man["cmake"]))
        self.assertEqual(self.leftovers(), [])                          # no staging, no lock
        clone = next(c for c in ex.calls if c[:2] == ["git", "clone"])
        self.assertIn(es.CLONE_URL, clone)
        self.assertIn("v1.2.0", clone)
        self.assertTrue(es.CLONE_URL.startswith("https://github.com/ggml-org/"))

    def test_failures_change_nothing(self):
        for fail in ("clone", "configure", "build", "no_binary"):
            p, ex = self.make(FakeEngineExec(clone_commit=V120, built_commit=V120[:7], fail=fail))
            with self.assertRaises(es.SetupError, msg=fail):
                es.install(p, ex)
            self.assertFalse(os.path.exists(p["destination"]), fail)
            self.assertEqual(self.leftovers(), [], fail)

    def test_wrong_commit_after_clone_is_refused(self):
        p, ex = self.make(FakeEngineExec(clone_commit="b" * 40))
        with self.assertRaises(es.SetupError) as cm:
            es.install(p, ex)
        self.assertIn("refused", str(cm.exception))

    def test_validation_failure_keeps_previous_install_and_proposes_validated_revision(self):
        p, ex = self.make()
        es.install(p, ex)                                                # v1.2.0 installed once
        before = es.read_manifest(p["destination"])
        p2, _ = self.make(reinstall=True)
        bad = FakeEngineExec(clone_commit=V120, built_commit=V120[:7],
                             built_help=HELP.replace("  --list-devices <n>   option", ""))   # option removed upstream
        with self.assertRaises(es.SetupError) as cm:
            es.install(p2, bad)
        self.assertIn("v1.1.0", str(cm.exception))                       # validated revision proposed, not installed
        self.assertEqual(es.read_manifest(p["destination"]), before)     # previous engine intact
        self.assertEqual(self.leftovers(), [])

    def test_cuda_engine_must_expose_a_cuda_device(self):
        gpus = [{"vendor": "NVIDIA", "name": "RTX 4060"}]
        p, _ = self.make(backend="cuda", gpus=gpus)
        self.assertEqual(p["backend"]["backend"], "cuda")
        with self.assertRaises(es.SetupError) as cm:                     # GPU present, CUDA backend not working
            es.install(p, FakeEngineExec(clone_commit=V120, built_commit=V120[:7], built_devices=CPU_DEVICES))
        self.assertIn("no CUDA device", str(cm.exception))
        man = es.install(p, FakeEngineExec(clone_commit=V120, built_commit=V120[:7], built_devices=CUDA_DEVICES))
        self.assertEqual(man["checks"]["backends"], ["cpu", "cuda"])
        self.assertIn("-DGGML_CUDA=ON", man["cmake"])

    def test_concurrent_install_is_refused(self):
        p, ex = self.make()
        os.makedirs(self.root, exist_ok=True)
        open(os.path.join(self.root, ".setup.lock"), "w").close()
        with self.assertRaises(es.SetupError) as cm:
            es.install(p, ex)
        self.assertIn("another `rcsbench setup`", str(cm.exception))
        self.assertFalse(os.path.exists(p["destination"]))

    def test_interrupted_build_cleans_up(self):
        p, _ = self.make()
        with self.assertRaises(KeyboardInterrupt):
            es.install(p, FakeEngineExec(clone_commit=V120, built_commit=V120[:7], fail="interrupt_build"))
        self.assertEqual(self.leftovers(), [])
        self.assertFalse(os.path.exists(p["destination"]))

    def test_interrupted_activation_restores_previous_engine(self):
        p, ex = self.make()
        es.install(p, ex)
        before = es.read_manifest(p["destination"])
        p2, ex2 = self.make(reinstall=True)
        real_rename, calls = os.rename, []

        def rename(a, b):
            calls.append(b)
            if len(calls) == 2:                                          # moving the new engine in
                raise KeyboardInterrupt
            return real_rename(a, b)
        with mock.patch("rcsbench.engine_setup.os.rename", side_effect=rename):
            with self.assertRaises(KeyboardInterrupt):
                es.install(p2, ex2)
        self.assertEqual(es.read_manifest(p["destination"]), before)
        self.assertEqual(self.leftovers(), [])

    def test_reinstall_of_existing_version(self):
        p, ex = self.make()
        es.install(p, ex)
        again, _ = self.make()
        self.assertEqual(again["action"], "none")                        # already installed: nothing to do
        forced, ex2 = self.make(reinstall=True)
        self.assertEqual(forced["action"], "reinstall")
        self.assertEqual(es.install(forced, ex2)["tag"], "v1.2.0")

    def test_missing_dependencies_block_with_instructions(self):
        which = lambda n: None if n in ("cmake", "nvcc") else f"/usr/bin/{n}"  # noqa: E731
        p = self.plan(fetch=fake_fetch(releases("v1.2.0", V120)), which=which)
        self.assertEqual(p["action"], "blocked")
        text = es.render_plan(p)
        self.assertIn("missing prerequisites: cmake", text)
        self.assertIn("pip install cmake", text)
        gp = self.plan(fetch=fake_fetch(releases("v1.2.0", V120)), backend="cuda",
                       gpus=[{"vendor": "NVIDIA", "name": "RTX"}], which=which)
        self.assertIn("nvcc (CUDA toolkit)", gp["prerequisites"]["missing"])
        self.assertIn("never installs it", es.render_plan(gp))

    def test_existing_unmanaged_engine_is_never_touched(self):
        e = self.exe("system/llama-bench", "#!/bin/sh\n# external\n")
        p = self.plan(engines=[e], fetch=fake_fetch(releases("v1.2.0", V120)),
                      executor=FakeEngineExec({e: {"commit": "1715275"}}))
        es.install(p, FakeEngineExec(clone_commit=V120, built_commit=V120[:7]))
        with open(e) as f:
            self.assertIn("external", f.read())
        self.assertFalse(es.is_managed(e, self.root))


class TestBackendChoice(Base):
    def test_auto_and_experimental(self):
        nvidia = [{"vendor": "NVIDIA", "name": "RTX 4060"}]
        self.assertEqual(es.choose_backend("auto", nvidia, True, which=self.which, env={})["backend"], "cuda")
        self.assertEqual(es.choose_backend("auto", nvidia, True, which=lambda n: None, env={})["backend"], "cpu")
        self.assertEqual(es.choose_backend("auto", [], True, which=self.which, env={})["backend"], "cpu")
        self.assertIsNone(es.choose_backend("cuda", [], True, which=self.which, env={})["backend"])
        for b in ("hip", "vulkan"):
            c = es.choose_backend(b, [{"vendor": "AMD"}], True, which=self.which, env={})
            self.assertIsNone(c["backend"])
            self.assertIn("experimental", c["reason"])


class TestDoctorIntegration(Base):
    def test_origin_statuses(self):
        ext = self.exe("ext/llama-bench")
        managed = self.exe("managed/v1.2.0-cpu/bin/llama-bench")
        with open(os.path.join(self.root, "v1.2.0-cpu", es.MANIFEST), "w") as f:
            json.dump({"tag": "v1.2.0", "backend": "cpu", "commit": V120, "status": "installed_not_validated"}, f)
        with mock.patch("rcsbench.engine_setup.managed_root", return_value=self.root):
            self.assertEqual(doctor._engine_origin(ext)["detail"], "external engine (not managed by rcsbench setup)")
            c = doctor._engine_origin(managed)
            self.assertEqual(c["status"], "warn")
            self.assertIn("not yet validated by RCS", c["detail"])
        self.assertIn("rcsbench setup", doctor.INSTALL_HINT)


if __name__ == "__main__":
    unittest.main()
