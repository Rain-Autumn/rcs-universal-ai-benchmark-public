"""Tests for `rcsbench probe` with a SIMULATED engine. Each simulated `rcsbench infer`
subprocess produces a genuine rcsbench.inference document (the real Inference class fed
by the fake llama-bench of test_inference). These tests are not evidence of a real
inference: a real run on an authorized infrastructure is still required."""

import contextlib
import hashlib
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
from rcsbench.inference import InferConfig, Inference  # noqa: E402
from rcsbench.inventory import collect  # noqa: E402
from rcsbench.model import FAILED, SUCCESS, TIMEOUT  # noqa: E402
from rcsbench.probe import Probe, load_manifest  # noqa: E402
from rcsbench.runner import ConfigError, Interrupted  # noqa: E402
from test_inference import CGROUP, FakeEngine  # noqa: E402
from test_inventory import FIXTURE, FakeSystem, make_root  # noqa: E402

CG_DIR = os.path.dirname(CGROUP)
MIB = 2 ** 20


def opt(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


class FakeInferRunner:
    """Stands for the `python -m rcsbench infer` subprocess. behaviour[model_id] selects
    what the simulated llama-bench does; the document is written by the real Inference."""

    def __init__(self, test, behaviour):
        self.t, self.behaviour, self.calls = test, behaviour, []

    def run(self, argv, limits, timeout, redact=None):
        self.calls.append(argv)
        if argv[1] == "--list-devices":
            return ExecResult(SUCCESS, "Available devices:\n" + (self.t.devices or "  (none)") + "\n", 0, 0.1)
        model, out = opt(argv, "--model"), opt(argv, "-o")
        mid = os.path.basename(os.path.dirname(model)) if self.t.local else \
            os.path.basename(os.path.dirname(model))
        mode = self.behaviour.get(mid, "ok")
        if mode == "interrupt":
            raise Interrupted("signal 2")
        if mode == "garbage":
            with open(out, "w") as f:
                f.write("{not json")
            return ExecResult(FAILED, "", 1, 1.0, "tool_error", "exit code 1")
        if mode == "no_result":
            return ExecResult(TIMEOUT, "", None, timeout, "timeout", "no completion")

        def hook(a):
            if a[1] == "--version":
                return None
            if a[1] == "--list-devices":
                return ExecResult(SUCCESS, "Available devices:\n" + (self.t.devices or "  (none)") + "\n", 0, 0.1)
            if mode == "oom":
                with open(os.path.join(self.t.root, CGROUP), "w") as f:
                    f.write("oom 1\noom_kill %d\n" % (self.t.oom_count + 1))
                self.t.oom_count += 1
                return ExecResult(FAILED, "", -9, 3.0, "tool_error", "killed by signal 9")
            if mode == "timeout":
                return ExecResult(TIMEOUT, "", None, 600, "timeout", "no completion within 600 s")
            if mode == "sigkill" and os.path.basename(a[0]) == "llama-bench":   # cause unknown, no OOM event
                return ExecResult(FAILED, "", -9, 3.0, "tool_error",
                                  "killed by SIGKILL; cause not determined (possible: the OOM killer, or a stop from outside)")
            if mode == "load_error" and os.path.basename(a[0]) == "llama-bench":
                return ExecResult(FAILED, "", 1, 1.0, "tool_error", "exit code 1: error loading model")
            return None
        tg = (2.0, 2.1, 1.9) if mode == "slow" else (30.0, 31.0, 29.0)
        eng = FakeEngine(model, hook, tg=tg, stderr=self.t.gpu_log)
        gl = opt(argv, "--gpu-layers")
        cfg = InferConfig(model=model, engine=opt(argv, "--engine"),
                          smoke_engine=opt(argv, "--smoke-engine"),
                          threads=int(opt(argv, "--threads")), n_prompt=int(opt(argv, "--n-prompt")),
                          n_gen=int(opt(argv, "--n-gen")), repetitions=int(opt(argv, "--repetitions")),
                          timeout_s=int(opt(argv, "--timeout")), time_budget_s=int(opt(argv, "--time-budget")),
                          memory_margin=int(opt(argv, "--memory-margin")),
                          model_sha256=opt(argv, "--model-sha256"), backend=opt(argv, "--backend") or "cpu",
                          device=opt(argv, "--device"), gpu_layers=None if gl is None else int(gl),
                          vram_reserve=int(opt(argv, "--vram-reserve") or 2 ** 30))
        doc = Inference(cfg, system=self.t.system, executor=eng, inventory=self.t.inv,
                        campaign_id=opt(argv, "--campaign-id"),
                        maxrss=iter([MIB, 600 * MIB] * 5).__next__).run()
        if doc["bench"].get("model_n_params") is not None:  # simulated engine: report the
            doc["bench"]["model_n_params"] = int(self.t.params[mid] * 1e9)  # manifest size
        # what can go wrong between infer and probe (final audit, fix B)
        rc = 0
        if mode == "exit1_doc":                  # infer wrote a document but exited with an error
            rc = 1
        elif mode == "stats_tampered":           # well-formed, statistically inconsistent
            doc["tests"][0]["stats"]["mean"] *= 3
        elif mode == "backend_mismatch":         # document of another run than the one asked
            doc["config"]["backend"] = "cuda"
        elif mode == "infer_interrupted":        # legitimate partial result of an interrupted infer
            doc["outcome"].update(status="interrupted", reason_code="user_interrupt", inference_ok=0,
                                  model_run_verified=0, reason="interrupted while running",
                                  user_interrupted=1)
            doc["bench"].update(status="interrupted", reason_code="user_interrupt", reason="interrupted")
            doc["tests"] = []
            rc = 130
        if mode != "exit0_nodoc":
            with open(out, "w") as f:
                json.dump(doc, f)
        if self.t.on_infer:
            self.t.on_infer(mid)
        if mode == "hard_timeout_doc":           # killed by the probe's hard timeout after writing
            return ExecResult(TIMEOUT, "", -15, timeout, "timeout", "no completion")
        return ExecResult(SUCCESS if rc == 0 else FAILED, "", rc, 4.0)


class Base(unittest.TestCase):
    local = True

    def setUp(self):
        self.root = make_root({**FIXTURE, CGROUP: "oom 0\noom_kill 0\n",
                               CG_DIR + "/memory.current": "123456789\n",
                               CG_DIR + "/memory.peak": "987654321\n"})
        self.dir = tempfile.mkdtemp(prefix="rcsbench-probe-")
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.addCleanup(shutil.rmtree, self.root, True)
        self.system = FakeSystem(self.root)
        self.inv = collect(self.system)
        self.oom_count = 0
        self.on_infer = None
        self.devices, self.gpu_log = "", ""
        self.engine = self._exe("bin/llama-bench")
        self.smoke = self._exe("bin/llama-simple")
        self.out = os.path.join(self.dir, "out")

    def _exe(self, rel):
        p = os.path.join(self.dir, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write("#!/bin/sh\n")
        os.chmod(p, os.stat(p).st_mode | stat.S_IEXEC)
        return p

    def model(self, mid, params, size=4096, write=True, shards=1):
        d = os.path.join(self.dir, "models", mid)
        os.makedirs(d, exist_ok=True)
        files = []
        for i in range(1, shards + 1):
            name = f"{mid}.gguf" if shards == 1 else f"{mid}-{i:05d}-of-{shards:05d}.gguf"
            data = b"GGUF" + bytes([i]) * (size - 4)
            if write:
                with open(os.path.join(d, name), "wb") as f:
                    f.write(data)
            files.append({"name": name, "size_bytes": size, "sha256": hashlib.sha256(data).hexdigest()})
        self.params = getattr(self, "params", {})
        self.params[mid] = params
        return {"id": mid, "parameters_b": params, "quantization": "Q4_K_M", "license": "test",
                "local_dir": d, "files": files}

    def manifest(self, models, **over):
        man = {"schema": "rcsbench.probe-manifest", "schema_version": "1.0.0", "probe_id": "t-probe",
               "engine": {"bench": self.engine, "smoke": self.smoke},
               "inference": {"threads": 2, "n_prompt": 128, "n_gen": 32, "repetitions": 3, "timeout_s": 300},
               "limits": {"global_budget_s": 3600, "max_threads": 2, "memory_margin_bytes": MIB,
                          "disk_margin_bytes": MIB, "stop_on": ["out_of_memory"]},
               "thresholds": {}, "downloads": {"allowed": False}, "models": models}
        for k, v in over.items():
            man[k] = v
        return man

    def probe(self, man, behaviour=None, clock=None, fetch=None, out=None):
        path = os.path.join(self.dir, "manifest.json")
        with open(path, "w") as f:
            json.dump(man, f)
        man2, sha = load_manifest(path)
        self.runner = FakeInferRunner(self, behaviour or {})
        kw = {"clock": clock} if clock else {}
        if fetch:
            kw["fetch"] = fetch
        return Probe(man2, sha, out or self.out, system=self.system, executor=self.runner,
                     inventory=self.inv, python=sys.executable, **kw)

    def statuses(self, doc):
        return [(m["id"], m["status"], m["reason_code"]) for m in doc["models"]]

    def assertValid(self, doc):
        self.assertEqual(validate.check_document(doc), [])


class TestSequences(Base):
    def three(self):
        return [self.model("q-0.5b", 0.5), self.model("q-3b", 3), self.model("q-7b", 7, shards=2)]

    def test_full_sequence_all_succeed(self):
        doc = self.probe(self.manifest(self.three())).run()
        self.assertValid(doc)
        self.assertEqual([s for _, s, _ in self.statuses(doc)], ["succeeded"] * 3)
        s = doc["summary"]
        self.assertEqual((s["largest_completed"], s["largest_loaded"], s["first_failure"]),
                         ("q-7b", "q-7b", None))
        self.assertEqual(s["upper_limit_reached"], 0)
        self.assertTrue(any("upper limit was not reached" in c for c in s["conclusion"]))
        self.assertTrue(any("no absolute limit is claimed" in c for c in s["conclusion"]))
        m = doc["models"][2]["measured"]
        self.assertEqual((m["tg"]["n"], m["tg"]["unit"]), (3, "tokens/s"))
        self.assertAlmostEqual(m["tg"]["mean"], 30.0)
        self.assertEqual(m["peak_rss_bytes"], 600 * MIB)
        self.assertEqual(m["cgroup_memory_max_sampled_bytes"], 123456789)
        self.assertEqual(m["cgroup_memory_peak_after_bytes"], 987654321)
        files = sorted(os.listdir(self.out))
        self.assertIn("probe.json", files)
        self.assertIn("probe-report.md", files)
        self.assertNotIn(".probe.lock", files)
        self.assertNotIn("probe.partial.json", files)
        self.assertEqual(len([f for f in files if f.startswith("infer-")]), 3)
        argv = self.runner.calls[2]
        self.assertEqual(opt(argv, "--threads"), "2")
        self.assertTrue(opt(argv, "--model").endswith("-00001-of-00002.gguf"))
        with open(os.path.join(self.out, "probe-report.md"), encoding="utf-8") as f:
            self.assertIn("q-7b", f.read())

    def test_oom_then_controlled_stop(self):
        doc = self.probe(self.manifest(self.three()), {"q-3b": "oom"}).run()
        self.assertValid(doc)
        self.assertEqual(self.statuses(doc), [("q-0.5b", "succeeded", None),
                                              ("q-3b", "failed", "out_of_memory"),
                                              ("q-7b", "not_tested", "stopped_by_policy")])
        s = doc["summary"]
        self.assertEqual((s["first_failure"], s["last_success_before_first_failure"],
                          s["upper_limit_reached"]), ("q-3b", "q-0.5b", 1))
        self.assertEqual(doc["models"][1]["measured"]["oom_kill_events_delta"], 1)
        self.assertEqual(len(self.runner.calls), 2)

    def test_incompatible_model_continues_and_non_monotonic(self):
        doc = self.probe(self.manifest(self.three()), {"q-0.5b": "load_error"}).run()
        self.assertValid(doc)
        self.assertEqual(self.statuses(doc)[0], ("q-0.5b", "failed", "engine_error"))
        self.assertEqual(doc["models"][0]["measured"]["model_loaded"], 0)
        self.assertEqual([s for _, s, _ in self.statuses(doc)[1:]], ["succeeded", "succeeded"])
        self.assertEqual(doc["summary"]["non_monotonic"], 1)
        self.assertEqual(doc["summary"]["upper_limit_reached"], 0)   # incompatibility != resource limit

    def test_timeout_and_garbage_and_no_result(self):
        doc = self.probe(self.manifest(self.three()),
                         {"q-0.5b": "timeout", "q-3b": "garbage", "q-7b": "no_result"}).run()
        self.assertValid(doc)
        self.assertEqual([c for _, _, c in self.statuses(doc)], ["timeout", "no_result", "infer_timeout"])
        self.assertEqual(doc["summary"]["upper_limit_reached"], 1)
        self.assertIsNone(doc["summary"]["largest_completed"])

    def test_missing_files_and_bad_checksum_are_not_tested(self):
        a = self.model("q-0.5b", 0.5, write=False)
        b = self.model("q-3b", 3)
        b["files"][0]["sha256"] = "0" * 64
        doc = self.probe(self.manifest([a, b])).run()
        self.assertValid(doc)
        self.assertEqual(self.statuses(doc), [("q-0.5b", "not_tested", "files_missing"),
                                              ("q-3b", "not_tested", "checksum_mismatch")])
        self.assertEqual(self.runner.calls, [])
        self.assertEqual(doc["summary"]["upper_limit_reached"], 0)
        self.assertTrue(any("No inference was attempted" in c for c in doc["summary"]["conclusion"]))

    def test_insufficient_memory_prevalidation(self):
        man = self.manifest(self.three())
        man["limits"]["memory_margin_bytes"] = 10 ** 15
        doc = self.probe(man).run()
        self.assertEqual({c for _, _, c in self.statuses(doc)}, {"prevalidation_memory_cgroup"})
        self.assertEqual(self.runner.calls, [])
        pv = doc["models"][0]["prevalidation"]
        self.assertIn("prediction", pv["estimate_basis"])

    def test_global_budget_exhausted(self):
        ticks = iter(range(0, 10 ** 6, 400))
        man = self.manifest(self.three())
        man["limits"]["global_budget_s"] = 1000
        doc = self.probe(man, clock=lambda: next(ticks)).run()
        self.assertValid(doc)
        self.assertIn(("q-7b", "not_tested", "prevalidation_time"), self.statuses(doc))
        self.assertEqual(doc["outcome"]["budget_exhausted"], 1)

    def test_user_interrupt_keeps_partial_results(self):
        seen = {}
        self.on_infer = lambda mid: seen.setdefault(mid, os.path.exists(
            os.path.join(self.out, "probe.partial.json")))
        doc = self.probe(self.manifest(self.three()), {"q-3b": "interrupt"}).run()
        self.assertValid(doc)
        self.assertEqual(self.statuses(doc), [("q-0.5b", "succeeded", None),
                                              ("q-3b", "interrupted", "user_interrupt"),
                                              ("q-7b", "not_tested", "user_interrupt")])
        self.assertEqual(doc["models"][1]["reason"], "interrupted during inference")
        self.assertEqual(doc["outcome"]["user_interrupted"], 1)
        self.assertNotIn(".probe.lock", os.listdir(self.out))

    def test_partial_file_written_after_each_model(self):
        snapshots = []

        def look(mid):
            p = os.path.join(self.out, "probe.partial.json")
            if os.path.exists(p):
                with open(p) as f:
                    snapshots.append([m["status"] for m in json.load(f)["models"]])
        self.on_infer = look
        self.probe(self.manifest(self.three())).run()
        self.assertEqual(snapshots[0], ["pending", "pending", "pending"])   # written at start
        self.assertEqual(snapshots[1][:2], ["succeeded", "pending"])        # saved before the 3B ran
        self.assertEqual(snapshots[2][:2], ["succeeded", "succeeded"])

    def test_no_model(self):
        doc = self.probe(self.manifest([])).run()
        self.assertValid(doc)
        self.assertEqual(doc["outcome"]["models_total"], 0)
        self.assertIsNone(doc["summary"]["largest_completed"])

    def test_thresholds(self):
        man = self.manifest(self.three(), thresholds={"min_tg_tokens_per_s": 10.0})
        doc = self.probe(man, {"q-7b": "slow"}).run()
        self.assertValid(doc)
        self.assertEqual([m["meets_thresholds"] for m in doc["models"]], [1, 1, 0])
        self.assertEqual(doc["models"][2]["status"], "succeeded")     # threshold != failure
        self.assertEqual(doc["summary"]["largest_meeting_thresholds"], "q-3b")
        self.assertEqual(doc["summary"]["largest_completed"], "q-7b")

    def test_privacy_of_paths(self):
        doc = self.probe(self.manifest(self.three())).run()
        text = json.dumps(doc)
        self.assertNotIn(self.dir, text)
        self.assertNotIn("/home/alice", text)
        self.assertEqual(doc["manifest"]["models"][0]["local_dir"], "<local-dir>")
        self.assertEqual(doc["manifest"]["engine"]["bench"], "llama-bench")

    def test_reuse_of_output_dir_refused(self):
        self.probe(self.manifest(self.three())).run()
        with self.assertRaises(ConfigError):
            self.probe(self.manifest(self.three())).run()
        other = os.path.join(self.dir, "out2")
        os.makedirs(other)
        open(os.path.join(other, ".probe.lock"), "w").close()
        with self.assertRaises(ConfigError):
            self.probe(self.manifest(self.three()), out=other).run()

    @unittest.skipUnless(__import__("importlib").util.find_spec("jsonschema"),
                         "jsonschema not installed: reference validation not run")
    def test_jsonschema(self):
        import jsonschema
        man = self.manifest(self.three())
        partials = []
        self.on_infer = lambda mid: partials.append(json.load(open(os.path.join(self.out, "probe.partial.json"))))
        doc = self.probe(man, {"q-3b": "oom"}).run()
        for name in validate.PROBE_SCHEMA_FILES.values():
            jsonschema.Draft202012Validator.check_schema(validate.load_schema(name))
        jsonschema.validate(doc, validate.load_schema("probe-1.2.0.schema.json"))
        for part in partials:                     # partial documents, as written during the run
            jsonschema.validate(part, validate.load_schema("probe-1.2.0.schema.json"))
            self.assertEqual(validate.check_document(part), [])
        jsonschema.validate(man, validate.load_schema("probe-manifest-1.0.0.schema.json"))
        jsonschema.validate(doc["inventory"], validate.load_schema())


class DownloadHelpers:
    local = False

    def remote(self, mid, params):
        m = self.model(mid, params, write=False)
        m["local_dir"] = None
        m["url_base"] = f"https://example.invalid/{mid}/resolve/rev/"
        return m

    def fetch_ok(self, url, dst, max_bytes=None):
        self.fetched.append(url)
        data = b"GGUF" + bytes([1]) * (4096 - 4)
        with open(dst, "wb") as f:
            f.write(data)


class TestDownloadsAndDryRun(DownloadHelpers, Base):
    def test_dry_run_downloads_nothing(self):
        self.fetched = []
        dl = os.path.join(self.dir, "dl")
        man = self.manifest([self.remote("q-0.5b", 0.5)], downloads={"allowed": True, "dir": dl})
        plan = self.probe(man, fetch=self.fetch_ok).plan()
        self.assertEqual(self.fetched, [])
        self.assertEqual(self.runner.calls, [])
        self.assertFalse(os.path.exists(dl))
        self.assertFalse(os.path.exists(self.out))
        self.assertEqual(plan["models"][0]["download_planned"], 1)
        self.assertIn("no inference and no download", plan["actions"])

    def test_downloads_disabled_by_default(self):
        self.fetched = []
        doc = self.probe(self.manifest([self.remote("q-0.5b", 0.5)]), fetch=self.fetch_ok).run()
        self.assertEqual(self.statuses(doc), [("q-0.5b", "not_tested", "download_not_allowed")])
        self.assertEqual(self.fetched, [])

    def test_allowed_download_runs_and_cleans(self):
        self.fetched = []
        dl = os.path.join(self.dir, "dl")
        os.makedirs(dl)
        man = self.manifest([self.remote("q-0.5b", 0.5)], downloads={"allowed": True, "dir": dl,
                                                                      "delete_after": True})
        doc = self.probe(man, fetch=self.fetch_ok).run()
        self.assertValid(doc)
        self.assertEqual(doc["models"][0]["status"], "succeeded")
        self.assertEqual(len(self.fetched), 1)
        self.assertEqual(doc["models"][0]["download"]["performed"], 1)
        self.assertEqual(os.listdir(dl), [])                     # files deleted after the test

    def test_failed_download_not_tested(self):
        dl = os.path.join(self.dir, "dl")
        os.makedirs(dl)

        def boom(url, dst, max_bytes=None):
            raise OSError("network down")
        man = self.manifest([self.remote("q-0.5b", 0.5)], downloads={"allowed": True, "dir": dl})
        doc = self.probe(man, fetch=boom).run()
        self.assertEqual(self.statuses(doc), [("q-0.5b", "not_tested", "download_failed")])


class TestManifestAndCli(Base):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                rc = cli.main(list(argv))
            except SystemExit as e:
                rc = e.code
        return rc, out.getvalue(), err.getvalue()

    def write(self, man):
        p = os.path.join(self.dir, "m.json")
        with open(p, "w") as f:
            json.dump(man, f)
        return p

    def test_invalid_manifests(self):
        m = self.model("q-0.5b", 0.5)
        for bad in (self.manifest([m, m]),                                     # duplicate id
                    self.manifest([m], inference={"threads": 4, "n_prompt": 1, "n_gen": 1,
                                                  "repetitions": 1, "timeout_s": 10}),
                    self.manifest([dict(m, local_dir=None)])):                 # no source
            with self.assertRaises(ConfigError):
                load_manifest(self.write(bad))
        p = self.write({"schema": "x"})
        self.assertEqual(self.run_cli("probe", "--manifest", p, "--dry-run")[0], 2)

    def test_cli_dry_run_and_validate_manifest(self):
        p = self.write(self.manifest([self.model("q-0.5b", 0.5)]))
        rc, out, _ = self.run_cli("probe", "--manifest", p, "--dry-run")
        self.assertEqual(rc, 0)
        plan = json.loads(out)
        self.assertEqual(plan["schema"], "rcsbench.probe.plan")
        if sys.platform.startswith("linux"):          # real host memory facts are readable
            self.assertEqual(plan["models"][0]["predicted_decision"], "run")
        else:                                         # no /proc: memory cannot be assessed
            self.assertIn("cannot be assessed", plan["models"][0]["predicted_reason"])
        self.assertEqual(self.run_cli("validate", p)[0], 0)
        self.assertEqual(self.run_cli("probe", "--manifest", p)[0], 2)          # no --output-dir

    @unittest.skipUnless(sys.platform.startswith("linux"), "example manifest uses Linux paths")
    def test_example_manifest_is_valid(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ex = os.path.join(root, "examples", "probe-manifest.qwen2.5-q4_k_m.json")
        man, _ = load_manifest(ex)
        self.assertEqual([m["id"] for m in man["models"]][0], "qwen2.5-0.5b-instruct-q4_k_m")
        self.assertFalse(man["downloads"]["allowed"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "process executor is POSIX-only")
    def test_infer_subprocess_runs_without_pythonpath(self):
        # Regression: the executor passes a minimal environment (no PYTHONPATH); probe must
        # still start `rcsbench infer` from this copy of rcsbench, from any directory.
        from rcsbench.executor import Limits, ProcessExecutor
        from rcsbench.probe import infer_command
        cwd = os.getcwd()
        os.chdir(self.dir)
        try:
            r = ProcessExecutor().run(infer_command(sys.executable) + ["--help"], Limits(), 60)
        finally:
            os.chdir(cwd)
        self.assertEqual(r.status, SUCCESS, r.reason)
        self.assertIn("--model", r.stdout)

    def test_old_commands_still_work(self):
        self.assertEqual(self.run_cli("run", "--dry-run", "--scenarios", "cpu.st.v1")[0], 0)
        self.assertEqual(self.run_cli("infer", "--model", "rel.gguf", "--engine", self.engine,
                                      "--dry-run")[0], 2)


class TestPathSafetyAudit(DownloadHelpers, Base):
    """J6 audit (critical, reproduced): a model id '..' made the download land outside
    downloads.dir and delete_after removed the PARENT directory with everything in it."""

    def hostile(self, mid):
        box = os.path.join(self.dir, "box")
        os.makedirs(os.path.join(box, "downloads"), exist_ok=True)
        with open(os.path.join(box, "SENTINEL.txt"), "w") as f:
            f.write("user data")
        m = self.remote("q-x", 0.5)
        m["id"] = mid
        return box, self.manifest([m], downloads={"allowed": True, "dir": os.path.join(box, "downloads"),
                                                  "delete_after": True})

    def test_dot_ids_rejected_by_manifest_and_validate(self):
        for mid in ("..", ".", ".hidden"):
            _, man = self.hostile(mid)
            path = os.path.join(self.dir, "m.json")
            with open(path, "w") as f:
                json.dump(man, f)
            with self.assertRaises(ConfigError):
                load_manifest(path)
            self.assertTrue(any("must not start with '.'" in e for e in validate.check_document(man)), mid)

    def test_cleanup_never_leaves_downloads_dir_even_if_rules_are_bypassed(self):
        from rcsbench.probe import _safe
        self.assertEqual((_safe(".."), _safe("."), _safe("")), ("_..", "_.", "_"))
        box, man = self.hostile("..")
        self.fetched, self.params["_.."] = [], 0.5      # simulated runner names models by directory
        job = Probe(man, "0" * 64, self.out, system=self.system, executor=FakeInferRunner(self, {}),
                    inventory=self.inv, python=sys.executable, fetch=self.fetch_ok)
        job.run()
        self.assertTrue(os.path.exists(os.path.join(box, "SENTINEL.txt")))
        self.assertEqual(sorted(os.listdir(box)), ["SENTINEL.txt", "downloads"])

    def alias_of(self, real):
        """Another spelling of the same directory: Windows short name, or a symlink on POSIX."""
        if sys.platform == "win32":
            import ctypes
            buf = ctypes.create_unicode_buffer(1000)
            ctypes.windll.kernel32.GetShortPathNameW(real, buf, 1000)
            return buf.value if buf.value and buf.value != real else None
        link = real + "-alias"
        try:
            os.symlink(real, link)
        except OSError:
            return None
        return link

    def test_messages_use_the_configured_spelling_of_the_downloads_dir(self):
        """Regression (CI, Windows runner): the confinement check resolved the path and the
        error message then carried the resolved form, which the privacy pass does not know."""
        real = os.path.join(self.dir, "downloads-with-a-long-directory-name")
        os.makedirs(real)
        alias = self.alias_of(real)
        if alias is None:
            self.skipTest("no alternative spelling available for this directory")
        m = self.remote("q-0.5b", 0.5)

        def boom(url, dst, max_bytes=None):
            raise OSError(f"cannot write {dst}")
        doc = self.probe(self.manifest([m], downloads={"allowed": True, "dir": alias}), fetch=boom).run()
        reason = doc["models"][0]["reason"]
        self.assertIn("<downloads-dir>", reason)
        self.assertNotIn(real, reason)
        self.assertNotIn(alias, reason)

    def test_catalog_with_dot_id_rejected(self):
        from rcsbench import adaptive
        cat, _ = adaptive.load_catalog()
        cat["models"][1]["id"] = ".."
        path = os.path.join(self.dir, "cat.json")
        with open(path, "w") as f:
            json.dump(cat, f)
        with self.assertRaises(ConfigError):
            adaptive.load_catalog(path)


class TestInferResultTrustFinalAudit(Base):
    """Fix B (v1 final audit): probe never turns a failed or inconsistent infer into a success."""

    def three(self):
        return [self.model("q-0.5b", 0.5), self.model("q-3b", 3), self.model("q-7b", 7)]

    def run_with(self, mode):
        doc = self.probe(self.manifest(self.three()), {"q-3b": mode}, out=os.path.join(self.dir, "out-" + mode)).run()
        self.assertValid(doc)
        self.assertEqual(self.statuses(doc)[0][1], "succeeded")        # earlier results preserved
        self.assertEqual(self.statuses(doc)[2][1], "succeeded")        # later models still run
        return doc["models"][1]

    def test_exit_0_and_valid_document_succeeds(self):
        doc = self.probe(self.manifest(self.three())).run()
        self.assertEqual({m["status"] for m in doc["models"]}, {"succeeded"})

    def test_untrustworthy_results_are_failures(self):
        cases = {"exit1_doc": "exited with code 1", "stats_tampered": "inconsistent with the individual",
                 "backend_mismatch": "config.backend is 'cuda'"}
        for mode, why in cases.items():
            m = self.run_with(mode)
            self.assertEqual((m["status"], m["reason_code"]), ("failed", "infer_invalid_result"), mode)
            self.assertIn(why, m["reason"] + " ".join(m["infer"]["validation_errors"]), mode)
            self.assertIsNone(m["measured"], mode)                     # no number presented
            self.assertTrue(m["infer"]["results_file"], mode)          # evidence kept (file + sha)
            self.assertEqual(len(m["infer"]["results_sha256"]), 64, mode)

    def test_missing_or_malformed_document(self):
        self.assertEqual(self.run_with("exit0_nodoc")["reason_code"], "no_result")
        self.assertEqual(self.run_with("garbage")["reason_code"], "no_result")

    def test_json_that_is_not_an_object(self):
        job = self.probe(self.manifest(self.three()))
        m = job.man["models"][0]
        for doc in ([], "text", 3, None):
            errs = job.infer_errors(doc, {"exit_code": 0}, m, None)
            self.assertTrue(errs, doc)

    def test_sigkill_without_evidence_is_not_a_resource_limit(self):
        doc = self.probe(self.manifest(self.three()), {"q-3b": "sigkill"}).run()
        self.assertValid(doc)
        m = doc["models"][1]
        self.assertEqual((m["status"], m["reason_code"]), ("failed", "engine_error"))
        self.assertEqual(doc["summary"]["upper_limit_reached"], 0)
        self.assertFalse(any("Resource-related failure observed" in c for c in doc["summary"]["conclusion"]))

    def test_hard_timeout_never_trusts_a_partial_file(self):
        m = self.run_with("hard_timeout_doc")
        self.assertEqual((m["status"], m["reason_code"]), ("failed", "infer_timeout"))

    def test_legitimate_infer_interruption_stays_an_interruption(self):
        m = self.run_with("infer_interrupted")
        self.assertEqual((m["status"], m["reason_code"]), ("interrupted", "user_interrupt"))

    def test_internal_infer_validation_error_with_gpu_label(self):
        """The audit case: infer wrote a GPU 'success' that its own validator rejects."""
        self.devices, self.gpu_log = ("  CUDA0: NVIDIA GeForce RTX 4060 (8187 MiB, 7096 MiB free)",
                                      "load_tensors: offloaded 25/25 layers to GPU\n"
                                      "load_tensors:        CUDA0 model buffer size =   373.73 MiB\n")
        man = self.manifest(self.three())
        man["schema_version"] = "1.1.0"
        man["inference"]["backend"] = "cuda"
        doc = self.probe(man, {"q-3b": "exit1_doc"}).run()
        self.assertValid(doc)
        m = doc["models"][1]
        self.assertEqual((m["status"], m["reason_code"]), ("failed", "infer_invalid_result"))
        self.assertNotIn("q-3b", [r["id"] for r in doc["models"] if r["status"] == "succeeded"])


class TestUnexpectedErrorCleanupFinalAudit(DownloadHelpers, Base):
    """Fix C (v1 final audit): after an unexpected error, downloads are removed per policy, local
    models are kept, the lock is released, a valid final document is written and the error is
    raised again."""

    def campaign(self, patcher, local=False):
        self.fetched = []
        dl = os.path.join(self.dir, "dl")
        models = [self.model("q-0.5b", 0.5), self.model("q-3b", 3), self.model("q-7b", 7)] if local else \
            [self.remote("q-0.5b", 0.5), self.remote("q-3b", 3), self.remote("q-7b", 7)]
        man = self.manifest(models, downloads={"allowed": True, "dir": dl, "delete_after": True})
        job = self.probe(man, fetch=self.fetch_ok)
        with patcher:
            with self.assertRaises(Exception) as cm:
                job.run()
        doc = json.load(open(os.path.join(self.out, "probe.json")))
        self.assertValid(doc)
        self.assertNotIn(".probe.lock", os.listdir(self.out))               # lock released
        self.assertEqual(doc["outcome"]["completed"], 0)
        left = [f for r, _, fs in os.walk(dl) for f in fs] if os.path.isdir(dl) else []
        return cm.exception, doc, left, models

    def by_status(self, doc):
        return [(m["id"], m["status"], m["reason_code"]) for m in doc["models"]]

    def test_permission_error_while_hashing(self):
        from unittest import mock
        calls = {"n": 0}
        real = __import__("rcsbench.probe", fromlist=["_sha256"])._sha256

        def flaky(p):
            calls["n"] += 1
            if "q-3b" in p:
                raise PermissionError("simulated: permission denied")
            return real(p)
        err, doc, left, _ = self.campaign(mock.patch("rcsbench.probe._sha256", side_effect=flaky))
        self.assertIsInstance(err, PermissionError)
        self.assertEqual(self.by_status(doc), [("q-0.5b", "succeeded", None),
                                               ("q-3b", "failed", "probe_internal_error"),
                                               ("q-7b", "not_tested", "probe_stopped_by_error")])
        self.assertEqual(left, [])                                     # delete_after honoured

    def test_disk_error_while_preparing_download_dir(self):
        from unittest import mock
        import errno
        real = os.makedirs

        def full(p, *a, **k):
            if "q-0.5b" in p:
                raise OSError(errno.ENOSPC, "simulated: no space left on device")
            return real(p, *a, **k)
        err, doc, left, _ = self.campaign(mock.patch("rcsbench.probe.os.makedirs", side_effect=full))
        self.assertEqual(err.errno, errno.ENOSPC)
        self.assertEqual(self.by_status(doc)[0][1:], ("failed", "probe_internal_error"))

    def test_error_during_inference(self):
        from unittest import mock
        err, doc, left, _ = self.campaign(mock.patch.object(Probe, "run_infer", side_effect=RuntimeError("boom")))
        self.assertIsInstance(err, RuntimeError)
        self.assertEqual(self.by_status(doc)[0][1:], ("failed", "probe_internal_error"))
        self.assertEqual(left, [])

    def test_failed_cleanup_is_recorded_not_hidden(self):
        from unittest import mock
        with mock.patch("rcsbench.probe.shutil.rmtree", side_effect=OSError("simulated: busy")):
            err, doc, left, _ = self.campaign(mock.patch.object(Probe, "run_infer", side_effect=RuntimeError("boom")))
        self.assertIsInstance(err, RuntimeError)                         # the original error, not the cleanup one
        self.assertIn("busy", doc["models"][0]["download"]["cleanup_error"])

    def test_local_models_are_never_deleted(self):
        from unittest import mock
        err, doc, left, models = self.campaign(mock.patch.object(Probe, "run_infer", side_effect=RuntimeError("boom")),
                                               local=True)
        for m in models:
            for f in m["files"]:
                self.assertTrue(os.path.isfile(os.path.join(m["local_dir"], f["name"])))

    def test_user_interrupt_still_releases_lock(self):
        doc = self.probe(self.manifest([self.model("q-0.5b", 0.5)]), {"q-0.5b": "interrupt"}).run()
        self.assertValid(doc)
        self.assertNotIn(".probe.lock", os.listdir(self.out))


class TestMalformedManifestFinalAudit(Base):
    """Fix D (v1 final audit): a malformed manifest is a configuration error (exit 2), never a traceback."""

    def test_cli_reports_invalid_manifest(self):
        cases = [{"schema": "rcsbench.probe-manifest", "schema_version": "1.1.0", "engine": {}},
                 {"schema": "rcsbench.probe-manifest", "schema_version": "1.1.0", "engine": {"bench": "/x"},
                  "models": [{"files": []}]},
                 {"schema": "rcsbench.probe-manifest", "schema_version": "1.0.0"},
                 dict(self.manifest([self.model("q-0.5b", 0.5)]), inference="threads=2"),   # wrong type
                 dict(self.manifest([self.model("q-0.5b", 0.5)]), models=[{"id": 3}])]
        for i, man in enumerate(cases):
            path = os.path.join(self.dir, f"bad-{i}.json")
            with open(path, "w") as f:
                json.dump(man, f)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = cli.main(["probe", "--manifest", path, "--dry-run"])
            self.assertEqual(rc, 2, i)
            self.assertIn("invalid manifest", err.getvalue(), i)
            self.assertNotIn("Traceback", err.getvalue(), i)


class TestDownloadSizeCap(unittest.TestCase):
    """J6 audit: the download stops as soon as the server sends more than the expected size."""

    def test_default_fetch_stops_beyond_expected_size(self):
        import pathlib
        from rcsbench.probe import DownloadTooLarge, default_fetch
        d = tempfile.mkdtemp(prefix="rcsbench-fetch-")
        self.addCleanup(shutil.rmtree, d, True)
        src = pathlib.Path(d, "served.bin")
        src.write_bytes(b"x" * (5 << 20))                 # 5 MiB served, 4 KiB expected
        dst = os.path.join(d, "dst.bin")
        with self.assertRaises(DownloadTooLarge):
            default_fetch(src.as_uri(), dst, max_bytes=4096)
        self.assertLess(os.path.getsize(dst), 5 << 20)     # stopped early, nothing beyond one chunk
        default_fetch(src.as_uri(), dst, max_bytes=5 << 20)  # exact size accepted
        self.assertEqual(os.path.getsize(dst), 5 << 20)


if __name__ == "__main__":
    unittest.main()
