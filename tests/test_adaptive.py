"""Adaptive probe profile (`rcsbench probe --profile auto`) and GPU placement in `rcsbench
probe`, with SIMULATED resources, engine and inference. Not evidence of a real run."""

import contextlib
import copy
import io
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rcsbench import adaptive, cli, validate  # noqa: E402
from rcsbench.executor import ExecResult  # noqa: E402
from rcsbench.model import SUCCESS  # noqa: E402
from rcsbench.probe import Probe  # noqa: E402
from rcsbench.runner import ConfigError  # noqa: E402
from test_gpu import CUDA_DEV, ROCM_DEV, gpu_log  # noqa: E402
from test_probe import CG_DIR, MIB  # noqa: E402
from test_probe_postval import MemBase  # noqa: E402

GIB = 2 ** 30


class Devices:
    """Executor answering only `llama-bench --list-devices` (the adaptive plan runs nothing else)."""

    def __init__(self, text=""):
        self.text, self.calls = text, []

    def run(self, argv, limits, timeout, redact=None):
        self.calls.append(argv)
        assert argv[1] == "--list-devices", argv
        return ExecResult(SUCCESS, "Available devices:\n" + (self.text or "  (none)") + "\n", 0, 0.1)


class AdaptiveBase(MemBase):
    def setUp(self):
        super().setUp()
        self.cat, self.sha = adaptive.load_catalog()
        self.dl = os.path.join(self.dir, "dl")

    def build(self, devices="", backend="auto", allow=True, models_dir=None, cat=None, **kw):
        self.exe = Devices(devices)
        return adaptive.build(self.system, self.exe, cat or self.cat, self.sha, self.engine, self.smoke,
                              backend, models_dir, allow, self.dl if allow else None, **kw)

    def decisions(self, rec):
        return {c["id"].split("-")[1]: c["decision"] for c in rec["candidates"]}


class TestCatalog(AdaptiveBase):
    def test_bundled_catalog_is_valid_and_pinned(self):
        self.assertEqual(self.cat["schema_version"], "1.0.0")
        self.assertIn(self.cat["reference_model"], [m["id"] for m in self.cat["models"]])
        for m in self.cat["models"]:
            self.assertIn("/resolve/", m["url_base"])
            for f in m["files"]:
                self.assertEqual(len(f["sha256"]), 64)
        shards = {m["id"]: len(m["files"]) for m in self.cat["models"]}
        self.assertEqual(shards["qwen2.5-7b-instruct-q4_k_m"], 2)
        self.assertEqual(shards["qwen2.5-14b-instruct-q4_k_m"], 3)

    def test_invalid_catalog_rejected(self):
        bad = copy.deepcopy(self.cat)
        bad["reference_model"] = "nope"
        path = os.path.join(self.dir, "cat.json")
        with open(path, "w") as f:
            json.dump(bad, f)
        with self.assertRaises(ConfigError):
            adaptive.load_catalog(path)
        bad = copy.deepcopy(self.cat)
        bad["reserves"]["ram_fraction"] = 0.95
        with open(path, "w") as f:
            json.dump(bad, f)
        with self.assertRaises(ConfigError):
            adaptive.load_catalog(path)


class TestProfiles(AdaptiveBase):
    def test_capacity_grid_cpu(self):
        # MemTotal 32 GiB: RAM reserve = max(2 GiB, 3.2 GiB) and margin 1 GiB
        expected = {4: (None, []), 8: ("s", ["0.5b", "3b"]), 16: ("m", ["0.5b", "7b", "14b"]),
                    40: ("xl", ["0.5b", "3b", "7b", "14b"])}
        for avail_gib, (profile, chosen) in expected.items():
            self.mem(available_kib=avail_gib * 1024 * 1024)
            man, rec = self.build(backend="cpu")
            self.assertEqual(rec["profile"], profile, avail_gib)
            self.assertEqual([i.split("-")[1] for i in rec["selected"]], chosen, avail_gib)
            self.assertEqual(rec["no_admissible_model"], int(not chosen))
            for c in rec["candidates"]:
                self.assertTrue(c["decision"] == "selected" or c["reason"], c)  # every exclusion justified
            if chosen:
                self.assertEqual(rec["selected"][0], self.cat["reference_model"])  # common reference first
                self.assertEqual(validate.check_document(man), [])

    def test_deterministic(self):
        self.mem(available_kib=16 * 1024 * 1024)
        a, b = self.build(backend="cpu"), self.build(backend="cpu")
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_cgroup_ram_limit_and_cpu_quota(self):
        self.mem(leaf_max=str(6 * GIB), current=GIB, available_kib=30 * 1024 * 1024)
        with open(os.path.join(self.root, CG_DIR, "cpu.max"), "w") as f:
            f.write("150000 100000\n")
        man, rec = self.build(backend="cpu")
        self.assertEqual(rec["ram"]["available_bytes"], 5 * GIB)  # cgroup, not host MemAvailable
        self.assertEqual(rec["ram"]["usable_bytes"], 2 * GIB)
        self.assertEqual(rec["selected"], [self.cat["reference_model"]])
        self.assertEqual(rec["cpu"]["threads"], 1)  # floor(1.5 CPU quota)
        self.assertEqual(man["inference"]["threads"], 1)

    def test_threads_from_quota_and_affinity(self):
        self.mem(available_kib=16 * 1024 * 1024)
        _, rec = self.build(backend="cpu")
        self.assertEqual(rec["cpu"]["threads"], 2)  # fixture: parent cgroup cpu.max = 2 CPUs
        self.assertEqual(rec["cpu"]["affinity_cpus"], 6)
        for rel in (CG_DIR + "/cpu.max", os.path.dirname(CG_DIR) + "/cpu.max"):
            with open(os.path.join(self.root, rel), "w") as f:
                f.write("max 100000\n")
        _, rec = self.build(backend="cpu")
        self.assertEqual(rec["cpu"]["threads"], 6)  # no quota: affinity (6) below the catalog cap (8)

    def test_split_gguf_counted(self):
        self.mem(available_kib=40 * 1024 * 1024)
        _, rec = self.build(backend="cpu")
        c = next(c for c in rec["candidates"] if c["id"].startswith("qwen2.5-14b"))
        self.assertEqual(c["need"]["shards"], 3)
        m = next(m for m in self.cat["models"] if m["id"] == c["id"])
        self.assertEqual(c["need"]["files_bytes"], sum(f["size_bytes"] for f in m["files"]))
        self.assertEqual(c["need"]["kv_cache_bytes"], 48 * 160 * 8 * 256 * 2)


class TestBackendAndVram(AdaptiveBase):
    def test_gpu_vram_sufficient(self):
        self.mem(available_kib=8 * 1024 * 1024)
        man, rec = self.build(CUDA_DEV)
        self.assertEqual((rec["backend"]["selected"], rec["usable_basis"]), ("cuda", "usable VRAM"))
        self.assertEqual(rec["vram"]["reserve_bytes"], int(0.10 * 12282 * MIB))
        self.assertEqual(rec["profile"], "m")
        self.assertEqual((man["inference"]["backend"], man["inference"]["device"]), ("cuda", "CUDA0"))
        self.assertEqual(len(rec["selected"]), 3)

    def test_gpu_vram_insufficient(self):
        self.mem(available_kib=8 * 1024 * 1024)
        small = "  CUDA0: NVIDIA GeForce RTX 4070 (12282 MiB, 2000 MiB free)"
        _, rec = self.build(small)
        self.assertEqual(rec["no_admissible_model"], 1)
        self.assertTrue(all("usable VRAM" in c["reason"] for c in rec["candidates"]))

    def test_auto_without_gpu_falls_back_explicitly(self):
        self.mem(available_kib=8 * 1024 * 1024)
        man, rec = self.build("")
        b = rec["backend"]
        self.assertEqual((b["selected"], b["fallback"]), ("cpu", 1))
        self.assertTrue(b["reason"])
        self.assertEqual(man["inference"]["backend"], "cpu")

    def test_explicit_backend_unavailable_is_an_error(self):
        self.mem(available_kib=8 * 1024 * 1024)
        with self.assertRaises(ConfigError):
            self.build(CUDA_DEV, backend="hip")
        _, rec = self.build(ROCM_DEV, backend="hip")
        self.assertEqual(rec["backend"]["device"]["name"], "ROCm0")

    def test_cpu_backend_runs_no_process(self):
        self.mem(available_kib=8 * 1024 * 1024)
        self.build(backend="cpu")
        self.assertEqual(self.exe.calls, [])


class TestDownloadsAndPresence(AdaptiveBase):
    def test_no_download_without_authorization(self):
        self.mem(available_kib=40 * 1024 * 1024)
        man, rec = self.build(backend="cpu", allow=False)
        self.assertEqual(rec["no_admissible_model"], 1)
        self.assertTrue(all("downloads not authorized" in c["reason"] for c in rec["candidates"]))
        self.assertFalse(man["downloads"]["allowed"])

    def test_present_files_are_used_locally(self):
        self.mem(available_kib=40 * 1024 * 1024)
        cat = copy.deepcopy(self.cat)
        ref = next(m for m in cat["models"] if m["id"] == cat["reference_model"])
        d = os.path.join(self.dir, "catalog-models")
        os.makedirs(d)
        with open(os.path.join(d, ref["files"][0]["name"]), "wb") as f:
            f.truncate(ref["files"][0]["size_bytes"])  # sparse file of the catalog size
        man, rec = self.build(backend="cpu", allow=False, models_dir=d, cat=cat)
        self.assertEqual(rec["selected"], [ref["id"]])
        self.assertEqual(man["models"][0]["local_dir"], d)

    def test_path_checks(self):
        self.mem(available_kib=8 * 1024 * 1024)
        with self.assertRaises(ConfigError):
            adaptive.build(self.system, Devices(), self.cat, self.sha, self.engine, None, "cpu", None, True, None)
        with self.assertRaises(ConfigError):
            adaptive.build(self.system, Devices(), self.cat, self.sha, "llama-bench", None, "cpu", None, False)


class TestAdaptiveProbeRun(AdaptiveBase):
    """The generated manifest drives a (simulated) probe; the adaptive record is kept."""

    def small_catalog(self):
        cat = copy.deepcopy(self.cat)
        local = [self.model("q-0.5b", 0.5), self.model("q-3b", 3)]
        cat["models"] = [{"id": m["id"], "parameters_b": m["parameters_b"], "quantization": "Q4_K_M",
                          "license": "test", "url_base": "https://example.invalid/", "timeout_s": 300,
                          "files": m["files"], "dims": {"layers": 24, "kv_heads": 2, "head_dim": 64}}
                         for m in local]
        cat["reference_model"] = "q-0.5b"
        return cat, local

    def test_probe_run_cpu(self):
        self.mem(available_kib=8 * 1024 * 1024)
        cat, local = self.small_catalog()
        # the simulated runner names models by their directory: one directory per model
        man, rec = self.build(backend="cpu", allow=False, models_dir=local[0]["local_dir"], cat=cat)
        self.assertEqual(rec["selected"], ["q-0.5b"])
        self.assertEqual(rec["candidates"][1]["reason"],
                         "files not present in --models-dir and downloads not authorized")
        path = os.path.join(self.dir, "auto.json")
        with open(path, "w") as f:
            json.dump(man, f)
        doc = self._run(man, rec)
        self.assertEqual(doc["adaptive"]["profile"], rec["profile"])
        self.assertEqual(doc["summary"]["effective_backends"], ["cpu"])
        self.assertEqual(self.statuses(doc), [("q-0.5b", "succeeded", None)])

    def test_probe_run_gpu(self):
        self.mem(available_kib=8 * 1024 * 1024)
        cat, local = self.small_catalog()
        self.devices, self.gpu_log = CUDA_DEV, gpu_log("CUDA0")
        man, rec = self.build(CUDA_DEV, allow=False, models_dir=local[0]["local_dir"], cat=cat)
        doc = self._run(man, rec)
        ms = doc["models"][0]["measured"]
        self.assertEqual((ms["effective_backend"], ms["gpu_mode"], ms["offload_verified"]), ("cuda", "gpu", 1))
        self.assertEqual(doc["summary"]["effective_backends"], ["cuda"])
        argv = [a for a in self.runner.calls if "--model" in a][0]
        self.assertEqual(argv[argv.index("--backend") + 1], "cuda")
        self.assertEqual(argv[argv.index("--device") + 1], "CUDA0")

    @unittest.skipUnless(__import__("importlib").util.find_spec("jsonschema"),
                         "jsonschema not installed: reference validation not run")
    def test_jsonschema_adaptive(self):
        import jsonschema
        self.mem(available_kib=8 * 1024 * 1024)
        cat, local = self.small_catalog()
        jsonschema.validate(self.cat, validate.load_schema("model-catalog-1.0.0.schema.json"))
        self.devices, self.gpu_log = CUDA_DEV, gpu_log("CUDA0")
        man, rec = self.build(CUDA_DEV, allow=False, models_dir=local[0]["local_dir"], cat=cat)
        jsonschema.validate(man, validate.load_schema("probe-manifest-1.1.0.schema.json"))
        jsonschema.validate(self._run(man, rec), validate.load_schema("probe-1.2.0.schema.json"))

    def test_admissible_at_dry_run_refused_when_memory_drops(self):
        """Jalon 4: the plan is a prediction; the run re-reads memory before each model."""
        self.mem(available_kib=8 * 1024 * 1024)
        cat, local = self.small_catalog()
        for m in local[1:]:                       # one directory: all catalog files present locally
            for f in m["files"]:
                os.replace(os.path.join(m["local_dir"], f["name"]), os.path.join(local[0]["local_dir"], f["name"]))
        man, rec = self.build(backend="cpu", allow=False, models_dir=local[0]["local_dir"], cat=cat)
        self.assertEqual(rec["selected"], ["q-0.5b", "q-3b"])               # admissible in the plan
        self.mem(available_kib=512 * 1024)                                   # memory drops to 0.5 GiB
        doc = self._run(man, rec)
        self.assertEqual({m["status"] for m in doc["models"]}, {"not_tested"})
        self.assertEqual({m["reason_code"] for m in doc["models"]}, {"prevalidation_memory_host"})
        self.assertEqual([a for a in self.runner.calls if "--model" in a], [])  # nothing executed
        self.assertEqual(doc["adaptive"]["selected"], ["q-0.5b", "q-3b"])     # the plan is kept as recorded

    def test_admissible_at_dry_run_refused_when_vram_drops(self):
        self.mem(available_kib=8 * 1024 * 1024)
        cat, local = self.small_catalog()
        man, rec = self.build(CUDA_DEV, allow=False, models_dir=local[0]["local_dir"], cat=cat)
        self.assertEqual(rec["selected"], ["q-0.5b"])
        self.devices = "  CUDA0: NVIDIA GeForce RTX 4060 (12282 MiB, 1200 MiB free)"   # VRAM taken meanwhile
        doc = self._run(man, rec)
        self.assertEqual(self.statuses(doc), [("q-0.5b", "not_tested", "prevalidation_vram")])
        self.assertEqual([a for a in self.runner.calls if "--model" in a], [])

    def _run(self, man, rec):
        from test_probe import FakeInferRunner
        self.runner = FakeInferRunner(self, {})
        job = Probe(man, "0" * 64, self.out, system=self.system, executor=self.runner, inventory=self.inv,
                    python=sys.executable)
        job.adaptive = rec
        doc = job.run()
        self.assertValid(doc)
        return doc


class TestProbeGpu(MemBase):
    def gman(self, backend="cuda", **lim):
        man = self.manifest(self.three())
        man["schema_version"] = "1.1.0"
        man["inference"]["backend"] = backend
        for m in man["models"]:
            m["dims"] = {"layers": 24, "kv_heads": 2, "head_dim": 64}
        man["limits"].update(lim)
        return man

    def setUp(self):
        super().setUp()
        self.mem(available_kib=8 * 1024 * 1024)

    def test_gpu_probe(self):
        self.devices, self.gpu_log = CUDA_DEV, gpu_log("CUDA0")
        doc = self.probe(self.gman()).run()
        self.assertValid(doc)
        self.assertEqual([m["measured"]["effective_backend"] for m in doc["models"]], ["cuda"] * 3)
        self.assertEqual(doc["summary"]["effective_backends"], ["cuda"])
        pl = doc["models"][0]["prevalidation"]["placement"]
        self.assertEqual((pl["selected"], pl["device"]["name"], pl["vram"]["ok"]), ("cuda", "CUDA0", True))

    def test_backend_unavailable_not_tested(self):
        doc = self.probe(self.gman()).run()
        self.assertValid(doc)
        self.assertEqual({m["reason_code"] for m in doc["models"]}, {"prevalidation_backend_unavailable"})
        self.assertEqual({m["status"] for m in doc["models"]}, {"not_tested"})

    def test_vram_insufficient_not_tested(self):
        self.devices = "  CUDA0: NVIDIA GeForce RTX 4070 (12282 MiB, 1200 MiB free)"
        doc = self.probe(self.gman()).run()
        self.assertValid(doc)
        self.assertEqual({m["reason_code"] for m in doc["models"]}, {"prevalidation_vram"})

    def test_offload_not_verified_is_failed_and_stops(self):
        self.devices, self.gpu_log = CUDA_DEV, gpu_log("CUDA0", off=0, gpu_mib=None)
        doc = self.probe(self.gman(stop_on=["out_of_memory", "gpu_offload_not_verified"])).run()
        self.assertValid(doc)
        self.assertEqual(self.statuses(doc)[0], ("q-0.5b", "failed", "gpu_offload_not_verified"))
        self.assertEqual(doc["models"][0]["measured"]["effective_backend"], "cpu")
        self.assertEqual({m["status"] for m in doc["models"][1:]}, {"not_tested"})

    def test_auto_fallback_measures_cpu(self):
        doc = self.probe(self.gman(backend="auto")).run()
        self.assertValid(doc)
        self.assertEqual(doc["summary"]["effective_backends"], ["cpu"])
        pl = doc["models"][0]["prevalidation"]["placement"]
        self.assertEqual((pl["selected"], pl["fallback"]), ("cpu", 1))

    def test_partial_files_valid_and_legacy_manifest(self):
        self.devices, self.gpu_log = CUDA_DEV, gpu_log("CUDA0")
        seen = []

        def on_infer(mid):
            with open(os.path.join(self.out, "probe.partial.json")) as f:
                seen.append(validate.check_document(json.load(f)))
        self.on_infer = on_infer
        self.probe(self.gman()).run()
        self.assertTrue(seen and all(e == [] for e in seen))
        self.on_infer = None
        legacy = self.manifest(self.three())  # schema 1.0.0 manifest: still accepted, CPU
        doc = self.probe(legacy, out=os.path.join(self.dir, "out2")).run()
        self.assertValid(doc)
        self.assertEqual(doc["summary"]["effective_backends"], ["cpu"])


class TestCli(AdaptiveBase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                rc = cli.main(list(argv))
            except SystemExit as e:
                rc = e.code
        return rc, out.getvalue(), err.getvalue()

    def test_profile_and_manifest_exclusive(self):
        rc, _, _ = self.run_cli("probe", "--profile", "auto", "--manifest", "/x.json", "--dry-run")
        self.assertNotEqual(rc, 0)
        rc, _, err = self.run_cli("probe", "--profile", "auto", "--dry-run")
        self.assertNotEqual(rc, 0)
        self.assertIn("--engine", err)
        rc, _, err = self.run_cli("probe", "--manifest", "/x.json", "--engine", self.engine, "--dry-run")
        self.assertNotEqual(rc, 0)

    def test_dry_run_runs_nothing_and_shows_plan(self):
        rc, out, _ = self.run_cli("probe", "--profile", "auto", "--engine", self.engine, "--backend", "cpu",
                                  "--dry-run")
        self.assertEqual(rc, 0)
        d = json.loads(out)
        self.assertEqual(set(d), {"adaptive", "generated_manifest", "plan"})
        self.assertEqual(d["plan"]["actions"], "none: no inference and no download in dry-run")
        for k in ("cpu", "ram", "vram", "reserves", "profile", "candidates", "selected", "backend"):
            self.assertIn(k, d["adaptive"])
        self.assertFalse(os.path.exists(self.out))
        # privacy: no local path in the printed plan (found on the real RTX 4060 dry-run)
        rc, out, _ = self.run_cli("probe", "--profile", "auto", "--engine", self.engine, "--backend", "cpu",
                                  "--models-dir", self.dir, "--dry-run")
        self.assertEqual(rc, 0)
        self.assertNotIn(self.dir, out)
        self.assertNotIn(os.path.dirname(self.engine), out)


if __name__ == "__main__":
    unittest.main()
