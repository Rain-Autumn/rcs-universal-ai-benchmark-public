"""Tests for rcsbench (stdlib unittest; run: python3 -m unittest discover -s tests -v)."""

import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rcsbench import cli, inventory, privacy, validate  # noqa: E402
from rcsbench.model import FAILED, SUCCESS, TIMEOUT, UNAVAILABLE  # noqa: E402
from rcsbench.system import CmdResult, System  # noqa: E402

LSCPU = json.dumps({"lscpu": [
    {"field": "Model name:", "data": "Test CPU 9000"},
    {"field": "Socket(s):", "data": "2"},
    {"field": "Core(s) per socket:", "data": "4"},
    {"field": "Thread(s) per core:", "data": "2"},
    {"field": "NUMA node(s):", "data": "1"},
    {"field": "CPU max MHz:", "data": "3500.0000"},
    {"field": "Hypervisor vendor:", "data": "KVM"},
    {"field": "Virtualization type:", "data": "full"},
    {"field": "Caches (sum of all):", "data": None, "children": [
        {"field": "L2:", "data": "8 MiB (8 instances)"}]},
]})

FIXTURE = {
    "proc/cpuinfo": "processor\t: 0\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 85\n"
                    "model name\t: Test CPU 9000 on secret-host\nstepping\t: 7\n"
                    "flags\t\t: fpu sse4_2 avx avx2 avx512f hypervisor\n\n"
                    "processor\t: 1\nvendor_id\t: GenuineIntel\n",
    "proc/meminfo": "MemTotal:       16384000 kB\nMemAvailable:    8192000 kB\n"
                    "SwapTotal:             0 kB\nHugepagesize:       2048 kB\n",
    "proc/stat": "cpu  100 0 100 700 0 0 0 100 0 0\ncpu0 1 2 3\n",
    "proc/self/cgroup": "0::/user.slice/user-1000.slice/session-3.scope\n",
    "sys/fs/cgroup/user.slice/user-1000.slice/session-3.scope/cpu.max": "max 100000\n",
    "sys/fs/cgroup/user.slice/user-1000.slice/session-3.scope/memory.max": "max\n",
    "sys/fs/cgroup/user.slice/user-1000.slice/session-3.scope/cpuset.cpus.effective": "0-7\n",
    "sys/fs/cgroup/user.slice/user-1000.slice/cpu.max": "200000 100000\n",
    "sys/fs/cgroup/user.slice/user-1000.slice/memory.max": "4294967296\n",
    "sys/fs/cgroup/user.slice/pids.max": "max\n",
    "sys/devices/system/cpu/online": "0-7\n",
    "sys/class/dmi/id/sys_vendor": "QEMU\n",
    "sys/class/dmi/id/product_name": "Standard PC (Q35 + ICH9, 2009)\n",
    "sys/class/drm/card0/device/vendor": "0x1234\n",
    "sys/block/vda/size": "209715200\n",
    "sys/block/vda/queue/rotational": "0\n",
    "sys/block/vda/removable": "0\n",
    "sys/block/loop0/size": "8\n",
    "etc/os-release": 'ID=debian\nVERSION_ID="13"\nPRETTY_NAME="Debian GNU/Linux 13 (trixie)"\n',
    "etc/machine-id": "0123456789abcdef0123456789abcdef\n",
    "sys/class/net/eth0/address": "52:54:00:12:34:56\n",
    "proc/net/fib_trie": "Main:\n  +-- 0.0.0.0/0\n     |-- 10.1.2.3\n        /32 host LOCAL\n",
    "proc/net/if_inet6": "fe80000000000000505400fffe123456 02 40 20 80 eth0\n",
}


def make_root(files):
    d = tempfile.mkdtemp(prefix="rcsbench-test-")
    for rel, text in files.items():
        p = os.path.join(d, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return d


class FakeSystem(System):
    """Fixture root, fake commands and fixed process facts."""

    def __init__(self, root, commands=None):
        super().__init__(root=root, runner=self._fake_run)
        self.commands = commands or {}

    def _fake_run(self, argv, timeout):
        for prefix, res in self.commands.items():
            if " ".join(argv).startswith(prefix):
                return res
        return CmdResult(UNAVAILABLE, "", None, f"command not found: {argv[0]}")

    def uname(self):
        return {"release": "6.12.0-test", "version": "#1 SMP", "machine": "x86_64"}

    def affinity(self):
        return {0, 1, 2, 3, 4, 5}

    def rlimit_as(self):
        return "unlimited"

    def euid(self):
        return 1000

    def hostnames(self):
        return {"secret-host"}

    def usernames(self):
        return {"alice"}

    def home(self):
        return "/home/alice"


def all_facts(doc):
    for section, facts in doc["environment"].items():
        for name, f in facts.items():
            yield f"{section}.{name}", f


class TestParsers(unittest.TestCase):
    def test_cpulist_roundtrip(self):
        self.assertEqual(inventory.parse_cpulist("0-3,8,10-11\n"), {0, 1, 2, 3, 8, 10, 11})
        self.assertEqual(inventory.format_cpulist({0, 1, 2, 3, 8, 10, 11}), "0-3,8,10-11")

    def test_meminfo_units(self):
        self.assertEqual(inventory.parse_meminfo("MemTotal: 2 kB\nHugePages_Total: 3\n"),
                         {"MemTotal": 2048, "HugePages_Total": 3})

    def test_lscpu_children_flattened(self):
        f = inventory.flatten_lscpu(LSCPU)
        self.assertEqual(f["L2"], "8 MiB (8 instances)")
        self.assertEqual(f["Socket(s)"], "2")


class TestFixtureInventory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cmds = {
            "lscpu -J": CmdResult(SUCCESS, LSCPU, 0, None),
            "systemd-detect-virt": CmdResult(SUCCESS, "kvm\n", 0, None),
            "nvidia-smi": CmdResult(SUCCESS, "NVIDIA L4, 23034, 550.54.15, 8.9\n", 0, None),
        }
        cls.doc = inventory.collect(FakeSystem(make_root(FIXTURE), cmds), campaign_id="c-1")
        cls.env = cls.doc["environment"]

    def test_document_is_valid(self):
        self.assertEqual(validate.check_document(self.doc), [])

    def test_cpu_values(self):
        cpu = self.env["cpu"]
        self.assertEqual(cpu["sockets"]["value"], 2)
        self.assertEqual(cpu["max_mhz"], {**cpu["max_mhz"], "value": 3500.0, "unit": "MHz"})
        self.assertEqual(cpu["isa_flags"]["value"], ["avx", "avx2", "avx512f", "sse4_2"])
        self.assertEqual(cpu["l2_cache"]["value"], "8 MiB (8 instances)")
        self.assertEqual(cpu["logical_cpus_online"]["value"], 8)
        self.assertEqual(cpu["affinity_list"]["value"], "0-5")

    def test_cgroup_minimum_over_ancestors(self):
        cg = self.env["cgroup"]
        self.assertEqual(cg["cpu_max_raw"]["value"], "max 100000")
        self.assertEqual(cg["cpu_quota_cpus"]["value"], 2.0)  # parent limit wins
        self.assertEqual(cg["cpu_quota_cpus"]["kind"], "derived")
        self.assertEqual(cg["memory_max"]["value"], 4294967296)
        self.assertEqual(cg["pids_max"]["value"], "unlimited")
        self.assertEqual(cg["memory_high"]["status"], UNAVAILABLE)
        self.assertNotIn("user-1000", json.dumps(cg))  # cgroup path never exported

    def test_effective_limits(self):
        self.assertEqual(self.env["cpu"]["effective_cpus"]["value"], 2.0)
        self.assertEqual(self.env["memory"]["effective_memory_limit"]["value"], 4294967296)
        self.assertEqual(self.env["memory"]["mem_total"]["value"], 16384000 * 1024)

    def test_virtualization(self):
        v = self.env["virtualization"]
        self.assertEqual(v["systemd_detect_virt"]["value"], "kvm")
        self.assertIs(v["cpu_hypervisor_flag"]["value"], True)
        self.assertEqual(v["steal_ratio_since_boot"]["value"], 0.1)
        self.assertEqual(v["is_virtualized"]["kind"], "heuristic")
        self.assertIs(v["is_virtualized"]["value"], True)

    def test_gpu_and_storage(self):
        g = self.env["gpu"]["nvidia"]["value"][0]
        self.assertEqual(g["memory_total_bytes"], 23034 * 1024 * 1024)
        self.assertEqual(g["compute_capability"], "8.9")
        self.assertEqual(self.env["gpu"]["drm_devices"]["value"][0]["vendor"], "QEMU/Bochs")
        devs = self.env["storage"]["block_devices"]["value"]
        self.assertEqual([d["name"] for d in devs], ["vda"])
        self.assertEqual(devs[0]["size_bytes"], 209715200 * 512)
        self.assertIs(devs[0]["rotational"], False)

    def test_privacy_redaction(self):
        text = json.dumps(self.doc)
        for secret in ("secret-host", "alice", "0123456789abcdef0123456789abcdef",
                       "52:54:00:12:34:56", "10.1.2.3"):
            self.assertNotIn(secret, text)
        self.assertIn("[REDACTED:hostname]", self.env["cpu"]["model_name"]["value"])
        report = self.doc["execution"]["privacy"]
        self.assertEqual(report["redactions"]["hostname"], 1)
        self.assertEqual(report["checks_unavailable"], [])

    def test_ids_and_metadata(self):
        self.assertEqual(self.doc["campaign_id"], "c-1")
        self.assertRegex(self.doc["run_id"], r"^[0-9a-f-]{36}$")
        self.assertIs(self.doc["execution"]["euid_is_root"], False)


class TestUnavailable(unittest.TestCase):
    def test_empty_root_reports_every_fact_with_reason(self):
        s = FakeSystem(make_root({}), {"nvidia-smi": CmdResult(TIMEOUT, "", None, "timed out after 5 s")})
        s.affinity = lambda: None
        doc = inventory.collect(s)
        self.assertEqual(validate.check_document(doc), [])
        statuses = {name: f["status"] for name, f in all_facts(doc)}
        self.assertEqual(statuses["gpu.nvidia"], TIMEOUT)
        self.assertEqual(statuses["cpu.model_name"], UNAVAILABLE)
        self.assertIn("lscpu", doc["environment"]["cpu"]["model_name"]["reason"])
        self.assertEqual(statuses["cpu.affinity_cpus"], "incompatible")
        self.assertEqual(statuses["cgroup.cpu_quota_cpus"], UNAVAILABLE)
        for name, f in all_facts(doc):
            if f["status"] != SUCCESS:
                self.assertIsNone(f["value"], name)
                self.assertTrue(f["reason"], name)
        self.assertTrue(doc["execution"]["privacy"]["checks_unavailable"])

    def test_cgroup_v1_is_incompatible(self):
        s = FakeSystem(make_root({"proc/self/cgroup": "4:memory:/foo\n"}))
        cg = inventory.collect(s)["environment"]["cgroup"]
        self.assertTrue(all(f["status"] == "incompatible" for f in cg.values()))

    def test_unparseable_value_is_failed(self):
        s = FakeSystem(make_root({"proc/self/cgroup": "0::/\n", "sys/fs/cgroup/cpu.max": "garbage\n"}))
        self.assertEqual(inventory.collect(s)["environment"]["cgroup"]["cpu_quota_cpus"]["status"],
                         FAILED)

    def test_no_virtualization(self):
        s = FakeSystem(make_root({"proc/cpuinfo": "processor: 0\nflags: fpu avx\n"}),
                       {"systemd-detect-virt": CmdResult(FAILED, "none\n", 1, "exit code 1")})
        v = inventory.collect(s)["environment"]["virtualization"]
        self.assertEqual(v["systemd_detect_virt"]["value"], "none")
        self.assertIs(v["is_virtualized"]["value"], False)


class TestValidator(unittest.TestCase):
    def setUp(self):
        self.doc = inventory.collect(FakeSystem(make_root(FIXTURE)))

    def test_detects_schema_violations(self):
        d = json.loads(json.dumps(self.doc))
        del d["run_id"]
        d["environment"]["cpu"]["sockets"]["status"] = "maybe"
        d["environment"]["cpu"]["extra"] = d["environment"]["cpu"]["sockets"]
        errs = validate.check_document(d)
        self.assertTrue(any("run_id" in e for e in errs))
        self.assertTrue(any("maybe" in e for e in errs))
        self.assertTrue(any("extra" in e for e in errs))

    def test_detects_semantic_violation(self):
        d = json.loads(json.dumps(self.doc))
        d["environment"]["cpu"]["sockets"].update(status="unavailable", reason=None)
        self.assertTrue(any("requires value null" in e for e in validate.check_document(d)))

    def test_schema_key_lists_consistent(self):
        env = validate.load_schema()["properties"]["environment"]["properties"]
        for section, sch in env.items():
            self.assertEqual(sch["required"], sch["propertyNames"]["enum"], section)
            self.assertEqual(sorted(sch["required"]), sorted(self.doc["environment"][section]))

    def test_json_types_match_jsonschema(self):
        # v0.1.0: divergences found against the reference jsonschema library.
        sch = {"enum": [0, 1]}
        self.assertTrue(validate.check_schema(True, sch))       # true is not 1 in JSON
        self.assertEqual(validate.check_schema(1, sch), [])
        self.assertTrue(validate.check_schema(False, {"const": 0}))
        self.assertEqual(validate.check_schema(5.0, {"type": "integer"}), [])  # 5.0 is integer
        self.assertTrue(validate.check_schema(5.5, {"type": "integer"}))
        self.assertTrue(validate.check_schema(True, {"type": "integer"}))

    @unittest.skipUnless(__import__("importlib").util.find_spec("jsonschema"),
                         "jsonschema not installed: full JSON Schema validation not run")
    def test_full_jsonschema(self):
        import jsonschema
        jsonschema.validate(self.doc, validate.load_schema())


class TestCli(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                rc = cli.main(list(argv))
            except SystemExit as e:
                rc = e.code
        return rc, out.getvalue(), err.getvalue()

    def test_inventory_to_file_then_validate(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "inv.json")
        rc, _, _ = self.run_cli("inventory", "-o", path, "--campaign-id", "test.1")
        self.assertEqual(rc, 0)
        self.assertEqual(os.listdir(d), ["inv.json"])  # no temp file left behind
        rc, out, _ = self.run_cli("validate", path)
        self.assertEqual((rc, out.strip()), (0, "valid: 1"))
        rc, _, err = self.run_cli("inventory", "-o", path)
        self.assertEqual(rc, 1)
        self.assertIn("--force", err)

    def test_invalid_document_exit_code(self):
        path = os.path.join(tempfile.mkdtemp(), "bad.json")
        with open(path, "w") as f:
            json.dump({"schema": "rcsbench.inventory"}, f)
        rc, out, _ = self.run_cli("validate", path)
        self.assertEqual(rc, 3)
        self.assertTrue(out.startswith("valid: 0"))

    def test_usage_errors(self):
        self.assertEqual(self.run_cli()[0], 2)
        self.assertEqual(self.run_cli("inventory", "--campaign-id", "bad id!")[0], 2)

    def test_interrupt_exit_code(self):
        with mock.patch("rcsbench.inventory.collect", side_effect=KeyboardInterrupt):
            self.assertEqual(self.run_cli("inventory")[0], 130)


@unittest.skipUnless(sys.platform.startswith("linux"), "real-host test requires Linux")
class TestRealHost(unittest.TestCase):
    def test_real_inventory_is_valid_and_leaks_no_identifier(self):
        s = System()
        doc = inventory.collect(s)
        self.assertEqual(validate.check_document(doc), [])
        text = json.dumps(doc)
        ids, _ = privacy.gather(s)
        for cat, values in ids.items():
            for v in values:
                self.assertIsNone(re.search(rf"(?<![A-Za-z0-9]){re.escape(v)}(?![A-Za-z0-9])", text),
                                  f"{cat} leaked")
        self.assertIsNone(privacy.MAC_RE.search(text))
        self.assertEqual(doc["environment"]["os"]["platform"]["value"], "linux")


if __name__ == "__main__":
    unittest.main()
