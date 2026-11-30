"""Tests for `rcsbench infer` with SIMULATED engine output (llama-bench JSON fields as in
llama.cpp v1.1.0). These tests never run a model; a real run is required to validate
the feature."""

import contextlib
import io
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rcsbench import cli, validate  # noqa: E402
from rcsbench.executor import ExecResult  # noqa: E402
from rcsbench.inference import InferConfig, Inference, parse_bench_json  # noqa: E402
from rcsbench.inventory import collect  # noqa: E402
from rcsbench.model import FAILED, SUCCESS, TIMEOUT  # noqa: E402
from rcsbench.runner import ConfigError, Interrupted  # noqa: E402
from test_inventory import FIXTURE, FakeSystem, make_root  # noqa: E402

CGROUP = "sys/fs/cgroup/user.slice/user-1000.slice/session-3.scope/memory.events"


def bench_entry(n_prompt, n_gen, ts, model_path, ngl=0):
    ns = [int(1e9 * max(n_prompt, n_gen) / t) for t in ts]
    return {"build_commit": "1715275", "build_number": 1, "cpu_info": "Test CPU 9000",
            "gpu_info": "", "backends": "CPU", "model_filename": model_path,
            "model_type": "qwen2 1B Q4_K - Medium", "model_size": 491400032,
            "model_n_params": 630167424, "n_batch": 2048, "n_ubatch": 512, "n_threads": 2,
            "cpu_mask": "0x0", "cpu_strict": False, "poll": 50, "type_k": "f16", "type_v": "f16",
            "n_gpu_layers": ngl, "flash_attn": "auto", "load_mode": "mmap", "repack": True,
            "n_prompt": n_prompt, "n_gen": n_gen, "n_depth": 0,
            "test_time": "2026-11-28T18:30:00Z", "avg_ns": sum(ns) // len(ns), "stddev_ns": 0,
            "avg_ts": sum(ts) / len(ts), "stddev_ts": 0.0, "samples_ns": ns, "samples_ts": ts}


class FakeEngine:
    def __init__(self, model_path, hook=None, pp=(100.0, 110.0, 105.0), tg=(30.0, 31.0, 29.0), stderr=""):
        self.model_path, self.hook, self.pp, self.tg, self.calls = model_path, hook, pp, tg, []
        self.stderr = stderr

    def run(self, argv, limits, timeout, redact=None):
        self.calls.append((argv, limits, timeout))
        if self.hook:
            r = self.hook(argv)
            if r is not None:
                return r
        if argv[1] == "--version":
            return ExecResult(SUCCESS, "", 0, 0.1)
        if argv[1] == "--list-devices":
            return ExecResult(SUCCESS, "Available devices:\n  (none)\n", 0, 0.1)
        if os.path.basename(argv[0]) == "llama-simple":
            return ExecResult(SUCCESS, "The capital of France is Paris.", 0, 2.0)
        ngl = int(argv[argv.index("-ngl") + 1]) if "-ngl" in argv else 0   # as reported by llama-bench
        npp = int(argv[argv.index("-p") + 1]) if "-p" in argv else 128
        ntg = int(argv[argv.index("-n") + 1]) if "-n" in argv else 32
        out = json.dumps([bench_entry(npp, 0, list(self.pp), self.model_path, ngl),
                          bench_entry(0, ntg, list(self.tg), self.model_path, ngl)], indent=2)
        return ExecResult(SUCCESS, out, 0, 5.0, extra={"stderr": self.stderr})


class Base(unittest.TestCase):
    def setUp(self):
        self.root = make_root({**FIXTURE, CGROUP: "low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\n"})
        self.dir = tempfile.mkdtemp(prefix="rcsbench-infer-")
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.addCleanup(shutil.rmtree, self.root, True)
        self.model = self._file("models/qwen2.5-0.5b-instruct-q4_k_m.gguf", b"GGUF" + b"\0" * 1020)
        self.engine = self._file("bin/llama-bench", b"#!/bin/sh\n", exe=True)
        self.smoke = self._file("bin/llama-simple", b"#!/bin/sh\n", exe=True)
        self.system = FakeSystem(self.root)

    def _file(self, rel, data, exe=False):
        p = os.path.join(self.dir, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)
        if exe:
            os.chmod(p, os.stat(p).st_mode | stat.S_IEXEC)
        return p

    def cfg(self, **kw):
        base = dict(model=self.model, engine=self.engine, smoke_engine=self.smoke)
        base.update(kw)
        return InferConfig(**base)

    def job(self, cfg=None, hook=None, clock=None, **eng):
        self.eng = FakeEngine(self.model, hook, **eng)
        kw = {"clock": clock} if clock else {}
        return Inference(cfg or self.cfg(), system=self.system, executor=self.eng,
                         inventory=collect(self.system), campaign_id="t-infer",
                         maxrss=iter([10 * 2 ** 20, 700 * 2 ** 20] * 5).__next__, **kw)

    def assertValid(self, doc):
        self.assertEqual(validate.check_document(doc), [])

    def bench_calls(self):
        return [c for c in self.eng.calls if os.path.basename(c[0][0]) == "llama-bench"
                and c[0][1] not in ("--version", "--list-devices")]


class TestSuccess(Base):
    def test_real_shaped_success(self):
        doc = self.job().run()
        self.assertValid(doc)
        o = doc["outcome"]
        self.assertEqual((o["status"], o["model_loaded"], o["inference_ok"], o["model_run_verified"]),
                         (SUCCESS, 1, 1, 1))
        tests = {t["test"]: t for t in doc["tests"]}
        self.assertEqual(set(tests), {"pp", "tg"})
        self.assertEqual(tests["pp"]["stats"]["unit"], "tokens/s")
        self.assertEqual(tests["pp"]["stats"]["n"], 3)
        self.assertAlmostEqual(tests["pp"]["stats"]["mean"], 105.0)
        self.assertEqual(tests["tg"]["stats"]["median"], 30.0)
        self.assertEqual(tests["tg"]["complete"], 1)
        self.assertEqual(doc["bench"]["build_commit"], "1715275")
        self.assertEqual(doc["memory"]["peak_rss_bytes"], 700 * 2 ** 20)
        self.assertEqual(doc["memory"]["oom_kill_events_delta"], 0)
        self.assertEqual(doc["smoke"]["status"], SUCCESS)
        self.assertIn("Paris", doc["smoke"]["output_excerpt"])
        self.assertEqual(len(doc["model"]["sha256"]), 64)
        self.assertEqual(doc["model"]["gguf_magic"], 1)

    def test_command_and_limits(self):
        self.job().run()
        argv, limits, timeout = self.bench_calls()[0]
        self.assertEqual(argv[1:], ["-m", self.model, "-p", "128", "-n", "32", "-t", "2", "-r", "3",
                                    "-ngl", "0", "-o", "json"])
        self.assertEqual(limits.affinity, {0, 1})
        self.assertEqual(limits.cpu_seconds, 2 * 600 + 30)
        self.assertEqual(timeout, 600)
        self.job(self.cfg(warmup=False)).run()
        self.assertIn("--no-warmup", self.bench_calls()[0][0])

    def test_paths_and_personal_data_not_exported(self):
        def hook(argv):
            if argv[1] != "--version" and os.path.basename(argv[0]) == "llama-bench":
                return ExecResult(FAILED, "", 1, 1.0, "tool_error",
                                  f"exit code 1: error loading model {self.model} from "
                                  f"{os.path.dirname(self.model)} for /home/alice")
        doc = self.job(hook=hook).run()
        self.assertValid(doc)
        text = json.dumps(doc)
        self.assertNotIn(self.dir, text)
        self.assertNotIn("/home/alice", text)
        self.assertIn("<model-file>", doc["bench"]["reason"])
        self.assertEqual(doc["outcome"]["model_loaded"], 0)
        self.assertEqual(doc["outcome"]["reason_code"], "engine_error")
        ok = self.job().run()
        self.assertNotIn(self.dir, json.dumps(ok))
        self.assertEqual(ok["bench"]["engine_output"][0]["model_filename"], "<model-file>")

    def test_incomplete_samples_flagged(self):
        doc = self.job(pp=(100.0, 110.0)).run()
        self.assertValid(doc)
        pp = [t for t in doc["tests"] if t["test"] == "pp"][0]
        self.assertEqual((pp["complete"], pp["stats"]["n"]), (0, 2))

    @unittest.skipUnless(__import__("importlib").util.find_spec("jsonschema"),
                         "jsonschema not installed: reference validation not run")
    def test_jsonschema(self):
        import jsonschema
        doc = self.job().run()
        for name in validate.INFERENCE_SCHEMA_FILES.values():
            jsonschema.Draft202012Validator.check_schema(validate.load_schema(name))
        jsonschema.validate(doc, validate.load_schema("inference-1.2.0.schema.json"))
        jsonschema.validate(doc["inventory"], validate.load_schema())


class TestFailures(Base):
    def run_case(self, **kw):
        doc = self.job(**kw).run() if "cfg" not in kw else self.job(**kw).run()
        self.assertValid(doc)
        return doc

    def test_model_missing(self):
        doc = self.run_case(cfg=self.cfg(model=os.path.join(self.dir, "none.gguf")))
        self.assertEqual((doc["outcome"]["status"], doc["outcome"]["reason_code"]),
                         ("unavailable", "model_missing"))
        self.assertEqual(self.eng.calls, [])
        self.assertEqual(doc["bench"]["executed"], 0)

    def test_model_invalid_and_checksum(self):
        bad = self._file("models/bad.gguf", b"XXXX" + b"\0" * 10)
        doc = self.run_case(cfg=self.cfg(model=bad))
        self.assertEqual((doc["outcome"]["status"], doc["outcome"]["reason_code"]),
                         ("incompatible", "model_invalid"))
        doc = self.run_case(cfg=self.cfg(model_sha256="0" * 64))
        self.assertEqual((doc["outcome"]["status"], doc["outcome"]["reason_code"]),
                         (FAILED, "model_invalid"))
        self.assertEqual(self.bench_calls(), [])

    def test_engine_missing_and_incompatible(self):
        doc = self.run_case(cfg=self.cfg(engine=os.path.join(self.dir, "bin", "nope")))
        self.assertEqual(doc["outcome"]["reason_code"], "engine_missing")
        hook = lambda argv: ExecResult(FAILED, "", 1, 0.1, "tool_error", "exit code 1")  # noqa
        doc = self.run_case(hook=hook)
        self.assertEqual((doc["outcome"]["status"], doc["outcome"]["reason_code"]),
                         ("incompatible", "engine_incompatible"))
        self.assertEqual(self.bench_calls(), [])

    def test_malformed_and_incomplete_json(self):
        def bad_json(argv):
            if argv[1] != "--version":
                return ExecResult(SUCCESS, "[{not json", 0, 1.0)
        doc = self.run_case(hook=bad_json)
        self.assertEqual((doc["outcome"]["reason_code"], doc["outcome"]["inference_ok"]),
                         ("parse_error", 0))

        def no_tg(argv):
            if argv[1] != "--version":
                return ExecResult(SUCCESS, json.dumps([bench_entry(128, 0, [1.0, 2.0, 3.0], "m")]), 0, 1)
        doc = self.run_case(hook=no_tg)
        self.assertEqual((doc["outcome"]["reason_code"], doc["outcome"]["model_loaded"]),
                         ("parse_error", 1))
        self.assertEqual(doc["smoke"]["reason_code"], "not_run")

    def test_timeout(self):
        def hook(argv):
            if argv[1] != "--version":
                return ExecResult(TIMEOUT, "", None, 600, "timeout", "no completion within 600 s")
        doc = self.run_case(hook=hook)
        self.assertEqual((doc["outcome"]["status"], doc["outcome"]["reason_code"]), (TIMEOUT, "timeout"))
        self.assertIsNone(doc["outcome"]["model_loaded"])

    def test_out_of_memory(self):
        def hook(argv):
            if argv[1] not in ("--version", "--list-devices"):
                with open(os.path.join(self.root, CGROUP), "w") as f:
                    f.write("oom 1\noom_kill 1\n")
                return ExecResult(FAILED, "", -9, 3.0, "tool_error", "killed by signal 9")
        doc = self.run_case(hook=hook)
        self.assertEqual(doc["outcome"]["reason_code"], "out_of_memory")
        self.assertEqual(doc["memory"]["oom_kill_events_delta"], 1)

    def test_sigkill_without_oom_evidence_is_not_a_memory_or_cpu_verdict(self):
        reason = ("killed by SIGKILL; cause not determined (possible: the RLIMIT_CPU hard limit "
                  "(1235 s of CPU), the OOM killer, or a stop from outside)")

        def hook(argv):
            if argv[1] not in ("--version", "--list-devices"):
                return ExecResult(FAILED, "", -9, 3.0, "tool_error", reason)
        doc = self.run_case(hook=hook)
        self.assertValid(doc)
        o = doc["outcome"]
        self.assertEqual((o["status"], o["reason_code"], o["inference_ok"]), (FAILED, "engine_error", 0))
        self.assertIn("cause not determined", o["reason"])
        self.assertEqual(doc["memory"]["oom_kill_events_delta"], 0)    # no OOM observed: no OOM claimed

    def test_insufficient_memory_no_run(self):
        doc = self.run_case(cfg=self.cfg(memory_margin=1000 * 2 ** 30))
        self.assertEqual((doc["outcome"]["status"], doc["outcome"]["reason_code"]),
                         ("incompatible", "insufficient_resources"))
        self.assertEqual(self.bench_calls(), [])

    def test_time_budget_admission(self):
        t = iter(range(0, 10_000, 50))
        doc = self.run_case(cfg=self.cfg(smoke_engine=None, timeout_s=600, time_budget_s=600),
                            clock=lambda: next(t))
        self.assertEqual(doc["outcome"]["reason_code"], "time_budget_exhausted")
        self.assertEqual(self.bench_calls(), [])

    def test_interrupt(self):
        def hook(argv):
            if argv[1] != "--version":
                raise Interrupted("signal 2")
        doc = self.run_case(hook=hook)
        self.assertEqual((doc["outcome"]["reason_code"], doc["outcome"]["user_interrupted"]),
                         ("user_interrupt", 1))

    def test_config_validation(self):
        with self.assertRaises(ConfigError):
            InferConfig(model="rel.gguf", engine=self.engine).validate()
        with self.assertRaises(ConfigError):
            self.cfg(timeout_s=800, smoke_timeout_s=200, time_budget_s=900).validate()
        with self.assertRaises(ConfigError):
            self.cfg(model_sha256="xyz").validate()

    def test_parser(self):
        self.assertEqual(len(parse_bench_json("log line\n" + json.dumps([{"a": 1}]))), 1)
        with self.assertRaises(ValueError):
            parse_bench_json("{}")


class TestAuditV020(Base):
    """Regressions for the v0.2.0 general audit."""

    def split(self, n=2, sizes=(1000, 500)):
        paths = []
        for i in range(1, n + 1):
            paths.append(self._file(f"models/qwen-7b-q4_k_m-{i:05d}-of-{n:05d}.gguf",
                                    b"GGUF" + b"\0" * (sizes[i - 1] - 4)))
        return paths

    def test_split_model_counts_all_shards(self):
        paths = self.split()
        doc = self.job(self.cfg(model=paths[0], memory_margin=0)).run()
        self.assertValid(doc)
        m = doc["model"]
        self.assertEqual(m["size_bytes"], 1500)
        self.assertEqual([x["size_bytes"] for x in m["shards"]], [1000, 500])
        self.assertEqual(m["sha256"], m["shards"][0]["sha256"])
        self.assertEqual(doc["memory_check"]["required_bytes"], 1500)
        self.assertEqual(doc["outcome"]["status"], SUCCESS)

    def test_split_model_missing_or_wrong_shard(self):
        paths = self.split()
        os.unlink(paths[1])
        doc = self.job(self.cfg(model=paths[0])).run()
        self.assertEqual(doc["outcome"]["reason_code"], "model_missing")
        self.assertIn("shard 2 of 2", doc["model"]["reason"])
        p3 = self.split(n=2)[1]
        doc = self.job(self.cfg(model=p3)).run()
        self.assertEqual((doc["outcome"]["status"], doc["outcome"]["reason_code"]),
                         ("incompatible", "model_invalid"))
        self.assertEqual(self.bench_calls(), [])

    def test_interrupt_during_prechecks_writes_partial_result(self):
        def hook(argv):
            if argv[1] == "--version":
                raise Interrupted("signal 2")
        doc = self.job(hook=hook).run()
        self.assertValid(doc)
        self.assertEqual((doc["outcome"]["reason_code"], doc["outcome"]["user_interrupted"]),
                         ("user_interrupt", 1))
        self.assertEqual(doc["engine"]["status"], "interrupted")
        self.assertEqual(doc["memory_check"]["status"], "interrupted")
        self.assertEqual(doc["model"]["status"], SUCCESS)  # finished before the signal

    def test_schema_versions(self):
        doc = self.job().run()
        v11 = json.loads(json.dumps(doc))
        v11["schema_version"] = "1.1.0"
        del v11["accelerator"], v11["vram"]
        self.assertEqual(validate.check_document(v11), [])           # 1.1.0 format still valid
        old = json.loads(json.dumps(v11))
        old["schema_version"] = "1.0.0"
        del old["model"]["shards"]
        self.assertEqual(validate.check_document(old), [])           # historical format still valid
        old["model"]["shards"] = doc["model"]["shards"]
        self.assertTrue(validate.check_document(old))                # 1.0.0 stays strict
        bad = json.loads(json.dumps(doc)); bad["schema_version"] = "9.9.9"
        self.assertTrue(validate.check_document(bad))
        bad = json.loads(json.dumps(doc)); bad["model"]["size_bytes"] += 1
        self.assertTrue(any("shards" in e for e in validate.check_document(bad)))


class CliMixin:
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                rc = cli.main(list(argv))
            except SystemExit as e:
                rc = e.code
        return rc, out.getvalue(), err.getvalue()


class TestCliAndPlan(CliMixin, Base):
    def test_plan_runs_nothing(self):
        job = self.job()
        p = job.plan()
        # only a device query (no model loaded): no inference, no --version, no smoke test
        self.assertEqual([c[0][1] for c in self.eng.calls], ["--list-devices"])
        self.assertEqual(p["commands"]["bench"][:3], ["<engine>", "-m", "<model-file>"])
        self.assertEqual(p["upper_bound_s"], 600 + 120)
        self.assertEqual(p["model"]["gguf_magic"], 1)

    def test_cli_dry_run_and_errors(self):
        rc, out, _ = self.run_cli("infer", "--model", self.model, "--engine", self.engine, "--dry-run")
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["schema"], "rcsbench.inference.plan")
        self.assertEqual(self.run_cli("infer", "--engine", self.engine)[0], 2)          # no --model
        self.assertEqual(self.run_cli("infer", "--model", "rel.gguf", "--engine", self.engine,
                                      "--dry-run")[0], 2)
        rc, out, _ = self.run_cli("run", "--dry-run", "--scenarios", "cpu.st.v1")      # old command
        self.assertEqual(rc, 0)


class TestStabilizationJ1(CliMixin, Base):
    """Jalon 1 (v1.0 stabilization): platform gate and business invariants of the validator."""

    def test_non_linux_platform_is_refused_clearly(self):
        from unittest import mock
        with mock.patch("rcsbench.cli._platform", return_value="win32"):
            rc, _, err = self.run_cli("infer", "--model", self.model, "--engine", self.engine)
            self.assertEqual(rc, 2)
            self.assertIn("not supported on win32", err)
            self.assertIn("WSL2", err)
            for cmd in (["run", "--scenarios", "cpu.st.v1"], ["probe", "--manifest", "/x.json"]):
                rc, _, err = self.run_cli(*cmd)
                self.assertEqual(rc, 2, cmd)
                self.assertIn("not supported on win32", err)
            rc, out, _ = self.run_cli("infer", "--model", self.model, "--engine", self.engine, "--dry-run")
        self.assertNotIn("not supported", out)

    def test_executor_refuses_non_posix_with_a_clear_error(self):
        from unittest import mock
        from rcsbench.executor import Limits, ProcessExecutor, UnsupportedPlatform
        with mock.patch("rcsbench.executor.os.name", "nt"), \
                mock.patch("rcsbench.executor.shutil.which", return_value="/bin/true"):
            with self.assertRaises(UnsupportedPlatform) as cm:
                ProcessExecutor().run(["true"], Limits(), 5)
        self.assertIn("Linux or WSL2", str(cm.exception))

    def tampered(self, fn):
        doc = json.loads(json.dumps(self.job().run()))
        self.assertValid(doc)
        fn(doc)
        return validate.check_document(doc)

    def test_stats_must_match_individual_measurements(self):
        def mean(d):
            d["tests"][0]["stats"]["mean"] *= 1.10
        errs = self.tampered(mean)
        self.assertTrue(any("mean inconsistent with the individual measurements" in e for e in errs), errs)

        def cv(d):
            d["tests"][1]["stats"]["cv"] = 0.0
        self.assertTrue(any("cv" in e for e in self.tampered(cv)))

    def test_executed_parameters_must_match_configuration(self):
        def npp(d):
            d["tests"][0]["n_prompt"] = 64
        self.assertTrue(any("differ from the configuration" in e for e in self.tampered(npp)))

        def thr(d):
            d["tests"][1]["n_threads"] = 7
        self.assertTrue(any("n_threads" in e for e in self.tampered(thr)))

        def reps(d):
            d["config"]["repetitions"] = 5
        self.assertTrue(any("expected_samples differs" in e for e in self.tampered(reps)))

    def test_gpu_layers_must_match_backend(self):
        def ngl(d):
            d["bench"]["engine_params"]["n_gpu_layers"] = 99
        self.assertTrue(any("on a CPU run" in e for e in self.tampered(ngl)))


if __name__ == "__main__":
    unittest.main()
