"""Regressions for the defects found by the real campaign rcs-hf-probe-1 (simulated engine).

A. probe.partial.json must be valid whenever it is written (pending models are `pending`).
B. Free-text manifest fields (description, license, quantization, ...) are privacy-scanned.
C. Memory pre-validation uses the cgroup limit and usage (re-read before each model); host
   MemAvailable alone does not exclude a model when a cgroup limit is known.
"""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rcsbench import validate  # noqa: E402
from rcsbench.inference import memory_decision, memory_state  # noqa: E402
from test_inventory import FakeSystem  # noqa: E402
from test_probe import CG_DIR, MIB, Base  # noqa: E402

GIB = 2 ** 30
PARENT = os.path.dirname(CG_DIR)


class MemBase(Base):
    def mem(self, leaf_max="max", parent_max="max", current=None, available_kib=None, meminfo=True):
        def w(rel, text):
            p = os.path.join(self.root, rel)
            if text is None:
                if os.path.exists(p):
                    os.unlink(p)
                return
            with open(p, "w") as f:
                f.write(text)
        w(CG_DIR + "/memory.max", f"{leaf_max}\n")
        w(PARENT + "/memory.max", f"{parent_max}\n")
        w(CG_DIR + "/memory.current", None if current is None else f"{current}\n")
        if meminfo:
            avail = available_kib if available_kib is not None else 8 * 1024 * 1024
            w("proc/meminfo", f"MemTotal: 33554432 kB\nMemAvailable: {avail} kB\n")
        else:
            w("proc/meminfo", None)

    def three(self):
        return [self.model("q-0.5b", 0.5), self.model("q-3b", 3), self.model("q-7b", 7)]


class TestPartialDocuments(MemBase):
    def test_partial_files_are_valid_when_written(self):
        snaps = []

        def look(mid):
            p = os.path.join(self.out, "probe.partial.json")
            with open(p) as f:
                d = json.load(f)
            snaps.append((mid, [m["status"] for m in d["models"]], validate.check_document(d), d))
        self.on_infer = look
        a, b, c = self.three()
        b["files"][0]["sha256"] = "0" * 64                      # excluded (checksum)
        doc = self.probe(self.manifest([a, b, c])).run()
        self.assertEqual(validate.check_document(doc), [])
        # partial before the first model: written at start, all pending, valid
        first_mid, first_status, first_errs, first_doc = snaps[0]
        self.assertEqual(first_status, ["pending", "pending", "pending"])
        self.assertEqual(first_errs, [])
        self.assertEqual(first_doc["outcome"]["pending"], 3)
        # partial after the first success + one exclusion + one pending: valid
        mid, status, errs, d = snaps[1]
        self.assertEqual(status, ["succeeded", "not_tested", "pending"])
        self.assertEqual(errs, [])
        self.assertEqual((d["outcome"]["succeeded"], d["outcome"]["not_tested"], d["outcome"]["pending"]),
                         (1, 1, 1))
        self.assertEqual(d["outcome"]["completed"], 0)
        # final document: no pending model
        self.assertEqual(doc["outcome"]["pending"], 0)
        self.assertNotIn("pending", [m["status"] for m in doc["models"]])

    def test_interruption_keeps_valid_partial_and_final(self):
        doc = self.probe(self.manifest(self.three()), {"q-3b": "interrupt"}).run()
        self.assertEqual(validate.check_document(doc), [])
        self.assertEqual([m["status"] for m in doc["models"]], ["succeeded", "interrupted", "not_tested"])
        self.assertEqual(doc["models"][0]["measured"]["inference_ok"], 1)     # kept
        self.assertFalse(os.path.exists(os.path.join(self.out, "probe.partial.json")))
        self.assertFalse(any(n.endswith(".tmp") for n in os.listdir(self.out)))

    def test_pending_rejected_in_completed_document(self):
        doc = self.probe(self.manifest(self.three())).run()
        bad = json.loads(json.dumps(doc))
        bad["models"][2].update(status="pending", reason_code="pending", reason="x", measured=None)
        bad["outcome"].update(succeeded=2, pending=1)
        self.assertTrue(any("pending" in e for e in validate.check_document(bad)))

    def test_probe_schema_1_0_0_documents_still_validate(self):
        doc = self.probe(self.manifest(self.three())).run()
        old = json.loads(json.dumps(doc))
        del old["adaptive"], old["summary"]["effective_backends"]
        old["schema_version"] = "1.1.0"
        self.assertEqual(validate.check_document(old), [])
        old["schema_version"] = "1.0.0"
        del old["outcome"]["pending"]
        self.assertEqual(validate.check_document(old), [])


class TestFreeTextPrivacy(MemBase):
    def test_manifest_free_text_is_redacted(self):
        models = self.three()
        models[0]["description"] = "copied from /home/alice/models by alice on secret-host"
        models[1]["license"] = "see /home/alice/LICENSE"
        models[2]["quantization"] = "Q4_K_M (alice)"
        man = self.manifest(models)
        man["description"] = "Lab of alice: files in /home/alice/models, host secret-host"
        doc = self.probe(man).run()
        self.assertEqual(validate.check_document(doc), [])
        texts = [json.dumps(doc)]
        for name in ("probe.json", "probe-report.md"):
            with open(os.path.join(self.out, name), encoding="utf-8") as f:
                texts.append(f.read())
        for t in texts:
            for secret in ("/home/alice", "alice", "secret-host", self.dir):
                self.assertNotIn(secret, t)
        self.assertIn("[REDACTED:", doc["manifest"]["description"])
        self.assertIn("[REDACTED:", doc["manifest"]["models"][0]["description"])
        # structural values untouched
        self.assertEqual([m["status"] for m in doc["models"]], ["succeeded"] * 3)
        self.assertEqual(doc["models"][0]["id"], "q-0.5b")
        self.assertEqual(doc["schema"], "rcsbench.probe")

    def test_codes_not_altered_with_user_named_user(self):
        class UserSystem(FakeSystem):
            def usernames(self):
                return {"user"}

            def home(self):
                return "/home/user"
        self.system = UserSystem(self.root)
        doc = self.probe(self.manifest(self.three()), {"q-3b": "interrupt"}).run()
        self.assertEqual(validate.check_document(doc), [])
        self.assertEqual(doc["models"][1]["reason_code"], "user_interrupt")
        self.assertEqual(doc["models"][2]["reason_code"], "user_interrupt")

    def test_download_error_paths_are_placeholders(self):
        dl = os.path.join(self.dir, "dl")
        os.makedirs(dl)
        m = self.model("q-0.5b", 0.5, write=False)
        m.update(local_dir=None, url_base="https://example.invalid/q/resolve/r/")

        def boom(url, dst, max_bytes=None):
            raise OSError(f"cannot write {dst}")
        doc = self.probe(self.manifest([m], downloads={"allowed": True, "dir": dl}), fetch=boom).run()
        self.assertEqual(doc["models"][0]["reason_code"], "download_failed")
        self.assertNotIn(dl, json.dumps(doc))
        self.assertIn("<downloads-dir>", doc["models"][0]["reason"])


class TestMemoryDecisions(MemBase):
    def decide(self, need, **mem):
        self.mem(**mem)
        return memory_decision(memory_state(self.system), need)

    def test_host_low_but_cgroup_room_runs(self):
        d = self.decide(3 * GIB, leaf_max=str(16 * GIB), current=str(1 * GIB), available_kib=2 * 1024 * 1024)
        self.assertTrue(d["ok"])
        self.assertEqual(d["limit_source"], "cgroup")
        self.assertIn("host_mem_available_below_need", d["flags"])

    def test_cgroup_insufficient_excludes(self):
        d = self.decide(3 * GIB, leaf_max=str(4 * GIB), current=str(2 * GIB))
        self.assertFalse(d["ok"])
        self.assertEqual(d["reason_code"], "prevalidation_memory_cgroup")
        d = self.decide(5 * GIB, parent_max=str(4 * GIB), current=str(0))       # ancestor limit
        self.assertEqual((d["ok"], d["reason_code"]), (False, "prevalidation_memory_cgroup"))

    def test_no_cgroup_limit_uses_host(self):
        d = self.decide(3 * GIB, current=str(GIB), available_kib=2 * 1024 * 1024)
        self.assertEqual((d["ok"], d["reason_code"], d["limit_source"]),
                         (False, "prevalidation_memory_host", "host_mem_available"))
        self.assertTrue(self.decide(1 * GIB, current=str(GIB), available_kib=2 * 1024 * 1024)["ok"])

    def test_missing_or_inconsistent_information(self):
        d = self.decide(GIB, current=None, meminfo=False)
        self.assertEqual((d["ok"], d["reason_code"]), (False, "prevalidation_memory_unknown"))
        d = self.decide(GIB, leaf_max=str(4 * GIB), current=str(8 * GIB))       # current > max
        self.assertIn("cgroup_current_inconsistent", d["flags"])
        self.assertTrue(d["ok"])                                                # need < max
        d = self.decide(GIB, leaf_max=str(4 * GIB), current="garbage")
        self.assertIn("cgroup_current_unavailable", d["flags"])

    def test_probe_rechecks_before_each_model(self):
        man = self.manifest(self.three())
        man["limits"]["memory_margin_bytes"] = 3 * GIB
        self.mem(leaf_max=str(16 * GIB), current=str(1 * GIB), available_kib=1024 * 1024)

        def grow(mid):                      # after the first model, the cgroup fills up
            if mid == "q-0.5b":
                with open(os.path.join(self.root, CG_DIR, "memory.current"), "w") as f:
                    f.write(f"{14 * GIB}\n")
        self.on_infer = grow
        doc = self.probe(man).run()
        self.assertEqual(validate.check_document(doc), [])
        self.assertEqual([(m["status"], m["reason_code"]) for m in doc["models"]],
                         [("succeeded", None), ("not_tested", "prevalidation_memory_cgroup"),
                          ("not_tested", "prevalidation_memory_cgroup")])
        pv0, pv1 = doc["models"][0]["prevalidation"], doc["models"][1]["prevalidation"]
        self.assertEqual(pv0["memory"]["cgroup_current_bytes"], GIB)
        self.assertEqual(pv1["memory"]["cgroup_current_bytes"], 14 * GIB)
        self.assertIn("host_mem_available_below_need", pv0["memory"]["flags"])
        self.assertEqual(pv0["memory"]["need_basis"], "estimate: model files + memory margin")

    def test_infer_memory_check_uses_cgroup(self):
        from rcsbench.inference import InferConfig, Inference
        from test_inference import FakeEngine
        self.mem(leaf_max=str(16 * GIB), current=str(GIB), available_kib=1024 * 1024)
        m = self.model("q-0.5b", 0.5)
        path = os.path.join(m["local_dir"], m["files"][0]["name"])
        cfg = InferConfig(model=path, engine=self.engine, memory_margin=3 * GIB)
        doc = Inference(cfg, system=self.system, executor=FakeEngine(path), inventory=self.inv,
                        maxrss=iter([MIB, 2 * MIB] * 5).__next__).run()
        self.assertEqual(validate.check_document(doc), [])
        self.assertEqual(doc["memory_check"]["status"], "success")
        self.assertIn("cgroup", doc["memory_check"]["basis"])
        self.assertIn("host MemAvailable", doc["memory_check"]["note"])


if __name__ == "__main__":
    unittest.main()
