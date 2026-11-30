"""Milestone 2 tests. No benchmark is ever executed: sysbench and fio are replaced
by a fake executor with a fake clock. Only TestProcessExecutor starts real
(trivial) processes, to check limits, timeouts and process-group kill."""

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rcsbench import cli, validate  # noqa: E402
from rcsbench.executor import ExecResult, Limits, ProcessExecutor  # noqa: E402
from rcsbench.inventory import collect  # noqa: E402
from rcsbench.model import FAILED, SUCCESS, TIMEOUT, UNAVAILABLE  # noqa: E402
from rcsbench.runner import (Campaign, ConfigError, Interrupted, plan,  # noqa: E402
                             resolve_threads, validate_scratch_path)
from rcsbench.scenarios import (GIB, HW_V1, MIB, Config, ParseError, parse_fio,  # noqa: E402
                                parse_size, parse_sysbench, rlimit_cpu)
from rcsbench.system import CmdResult  # noqa: E402
from test_inventory import FIXTURE, FakeSystem, make_root  # noqa: E402

LINUX = sys.platform.startswith("linux")
CPU_OUT = """sysbench 1.0.20 (using system LuaJIT 2.1.0-beta3)
CPU speed:
    events per second:  1234.56

General statistics:
    total time:                          10.0002s
    total number of events:              12346

Latency (ms):
         min:                                    0.80
         avg:                                    0.81
         max:                                    1.20
         95th percentile:                        0.83
         sum:                                 9998.12
"""
MEM_OUT = """Total operations: 1600 (  159.98 per second)

102400.00 MiB transferred (10238.72 MiB/sec)
"""


def fio_json(direction, io_bytes, runtime_ms=15000):
    sec = {"io_bytes": io_bytes, "bw_bytes": io_bytes * 1000 // max(runtime_ms, 1), "iops": 2500.0,
           "runtime": runtime_ms,
           "clat_ns": {"percentile": {"50.000000": 120000, "99.000000": 950000}}}
    empty = {"io_bytes": 0, "bw_bytes": 0, "iops": 0.0, "runtime": 0, "clat_ns": {}}
    job = {"jobname": "x", "error": 0, "read": empty, "write": empty, direction: sec}
    return "note: a warning line\n" + json.dumps({"fio version": "fio-3.39", "jobs": [job]})


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def opt(argv, name):
    vals = [a.split("=", 1)[1] for a in argv if a.startswith(f"--{name}=")]
    return vals[0] if vals else None


class FakeExecutor:
    """Simulates sysbench and fio; the layout job creates the (sparse) test file."""

    def __init__(self, clock, hook=None):
        self.clock, self.hook, self.calls = clock, hook, []

    def run(self, argv, limits, timeout, redact=None):
        self.calls.append((argv, limits, timeout))
        if self.hook:
            r = self.hook(argv, len(self.calls))
            if r is not None:
                self.clock.t += r.duration_s
                return r
        if argv[0] == "sysbench":
            dur, out = 10.0, CPU_OUT if argv[1] == "cpu" else MEM_OUT
        else:
            size = int(opt(argv, "size"))
            rw = opt(argv, "rw")
            if opt(argv, "name") == "io.prepare":
                with open(opt(argv, "filename"), "wb") as f:
                    f.truncate(size)
                dur, out = 2.0, fio_json("write", size, 2000)
            elif rw in ("write", "randwrite"):
                dur, out = 3.0, fio_json("write", int(opt(argv, "io_size")), 3000)
            else:
                dur, out = 17.0, fio_json("read", 50 * MIB)
        self.clock.t += dur
        return ExecResult(SUCCESS, out, 0, dur)


TOOLS = {"sysbench --version": CmdResult(SUCCESS, "sysbench 1.0.20\n", 0, None),
         "fio --version": CmdResult(SUCCESS, "fio-3.39\n", 0, None),
         "fio --enghelp=libaio": CmdResult(SUCCESS, "", 0, None)}


class StorageSystem(FakeSystem):
    """Fixture /proc and /sys, real scratch directory, controllable storage checks."""

    def __init__(self, root, commands=None, free=100 * GIB, fs="ext4", odirect=True):
        super().__init__(root, commands if commands is not None else dict(TOOLS))
        self.free, self.odirect = free, odirect
        with open(os.path.join(root, "proc/self/mountinfo"), "w") as f:
            f.write(f"22 1 8:1 / / rw,relatime shared:1 - {fs} /dev/vda1 rw\n")

    def statvfs(self, path):
        return self.free, 200 * GIB

    def o_direct_ok(self, directory):
        return (True, None) if self.odirect else (False, "O_DIRECT open failed: Invalid argument")

    def device_sectors_written(self, path):
        return 1000


def small_cfg(**kw):
    cfg = Config(file_size=64 * MIB, seq_write_io_size=16 * MIB, rand_write_io_size=4 * MIB,
                 write_budget=1 * GIB, **kw)
    return cfg


class Base(unittest.TestCase):
    def setUp(self):
        self.root = make_root(FIXTURE)
        self.scratch = tempfile.mkdtemp(prefix="rcsbench-scratch-")
        self.addCleanup(shutil.rmtree, self.scratch, True)
        self.addCleanup(shutil.rmtree, self.root, True)

    def campaign(self, cfg, hook=None, system=None, storage=True):
        system = system or StorageSystem(self.root)
        if storage:
            cfg.scratch_dir = self.scratch
        self.clock = FakeClock()
        self.ex = FakeExecutor(self.clock, hook)
        inv = collect(system)
        return Campaign(cfg, system=system, executor=self.ex, clock=self.clock,
                        sleep=self.clock.sleep, inventory=inv, campaign_id="t")

    def runs(self, doc, name):
        return next(s for s in doc["scenarios"] if s["name"] == name)["runs"]


class TestParsers(unittest.TestCase):
    def test_sysbench(self):
        cpu = parse_sysbench(HW_V1[0], CPU_OUT)
        self.assertEqual(cpu, {"events_per_s": 1234.56, "latency_avg_ms": 0.81,
                               "latency_p95_ms": 0.83})
        self.assertEqual(parse_sysbench(HW_V1[2], MEM_OUT),
                         {"throughput_mib_s": 10238.72, "ops_per_s": 159.98})
        with self.assertRaises(ParseError):
            parse_sysbench(HW_V1[0], "garbage")

    def test_fio(self):
        m = parse_fio(fio_json("write", 16 * MIB, 3000), "write")
        self.assertEqual(m["io_bytes"], 16 * MIB)
        self.assertEqual((m["clat_p50_us"], m["clat_p99_us"], m["runtime_s"]), (120.0, 950.0, 3.0))
        bad = json.dumps({"jobs": [{"error": 5}]})
        with self.assertRaises(ParseError):
            parse_fio(bad, "read")
        with self.assertRaises(ParseError):
            parse_fio("no json", "read")


REAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "real")


def real(name):
    with open(os.path.join(REAL, name), encoding="utf-8") as f:
        return f.read()


class TestRealOutputs(unittest.TestCase):
    """Anonymized outputs captured from sysbench 1.0.20 and fio 3.39 (Debian 13, WSL2)."""

    def test_sysbench_real(self):
        self.assertEqual(parse_sysbench(HW_V1[0], real("sysbench-1.0.20_cpu.txt")),
                         {"events_per_s": 1473.12, "latency_avg_ms": 0.68, "latency_p95_ms": 0.69})
        m = parse_sysbench(HW_V1[2], real("sysbench-1.0.20_memory_read.txt"))
        self.assertEqual(m, {"throughput_mib_s": 17328.93, "ops_per_s": 270.76})
        self.assertAlmostEqual(m["ops_per_s"] * 64, m["throughput_mib_s"], delta=20)  # 64 MiB/op

    def test_fio_real(self):
        w = parse_fio(real("fio-3.39_randwrite.json"), "write")
        self.assertEqual(w["io_bytes"], 8 * MIB)  # io_size cap respected exactly
        self.assertAlmostEqual(w["iops"] * 4096 / MIB, w["bandwidth_mib_s"], delta=0.5)
        r = parse_fio(real("fio-3.39_randread.json"), "read")
        self.assertEqual((r["runtime_s"], r["clat_p50_us"]), (3.001, 301.056))  # ramp excluded
        self.assertAlmostEqual(r["iops"] * 4096 / MIB, r["bandwidth_mib_s"], delta=0.5)
        self.assertNotIn("/home/", real("fio-3.39_randread.json"))


class TestConfigAndThreads(unittest.TestCase):
    def test_config(self):
        self.assertEqual(parse_size("512M"), 512 * MIB)
        cfg = Config()
        cfg.set("io_runtime_s", "20")
        cfg.set("file_size", "2G")
        self.assertEqual((cfg.io_runtime_s, cfg.file_size), (20, 2 * GIB))
        self.assertEqual(cfg.non_default_measurement_params(), ["io_runtime_s", "file_size"])
        with self.assertRaises(ValueError):
            Config(seq_write_io_size=2 * GIB).validate()  # write region outside the file
        with self.assertRaises(ValueError):
            Config(scenarios=("nope.v1",)).validate()
        with self.assertRaises(ValueError):
            cfg.set("scratch_dir", "/tmp")

    def inv(self, eff, quota):
        def f(v):
            return ({"status": SUCCESS, "value": v} if v is not None
                    else {"status": UNAVAILABLE, "value": None})
        return {"environment": {"cpu": {"effective_cpus": f(eff)},
                                "cgroup": {"cpu_quota_cpus": f(quota)}}}

    def test_threads_never_zero(self):
        self.assertEqual(resolve_threads(self.inv(0.5, 0.5), Config())[0::2], (1, ["quota_limited"]))
        self.assertEqual(resolve_threads(self.inv(None, None), Config())[0::2],
                         (1, ["cpu_budget_unknown"]))
        self.assertEqual(resolve_threads(self.inv(20, "unlimited"), Config())[0], 8)
        self.assertEqual(resolve_threads(self.inv(2.7, 2.7), Config())[0], 2)

    def test_rlimit_cpu_scales_with_threads(self):
        cfg = Config()
        self.assertEqual(rlimit_cpu(HW_V1[0], cfg, 8), 25)       # cpu.st: 1 thread
        self.assertEqual(rlimit_cpu(HW_V1[1], cfg, 8), 8 * 25)   # cpu.mt: T threads


class TestNoStorage(Base):
    def test_cpu_mem_run_storage_not_authorized(self):
        doc = self.campaign(Config(), storage=False).run()
        self.assertEqual(validate.check_document(doc), [])
        byname = {s["name"]: s for s in doc["scenarios"]}
        for n in ("cpu.st.v1", "cpu.mt.v1", "mem.read.v1", "mem.write.v1"):
            self.assertEqual(byname[n]["status"], SUCCESS, n)
            self.assertEqual(byname[n]["stats"][next(iter(byname[n]["stats"]))]["n"], 5)
        io = [s for s in doc["scenarios"] if s["family"] == "io"]
        self.assertEqual(len(io), 5)
        for s in io:
            self.assertEqual((s["status"], s["reason_code"]), (UNAVAILABLE, "not_authorized"))
            self.assertTrue(all(r["executed"] == 0 for r in s["runs"]))
        self.assertTrue(all(c[0][0] == "sysbench" for c in self.ex.calls))
        self.assertEqual(doc["threads"]["T"], 2)
        self.assertEqual(doc["outcome"]["completed"], 1)
        self.assertIn("cache_influenced", byname["mem.read.v1"]["flags"])  # L3 unknown

    def test_sysbench_limits(self):
        self.campaign(Config(scenarios=("cpu.mt.v1",)), storage=False).run()
        argv, limits, timeout = self.ex.calls[0]
        self.assertIn("--threads=2", argv)
        self.assertEqual(limits.affinity, {0, 1})
        self.assertEqual(limits.cpu_seconds, 2 * 25)
        self.assertEqual(timeout, 25)

    def test_missing_tool(self):
        s = StorageSystem(self.root, commands={})
        doc = self.campaign(Config(scenarios=("cpu.st.v1",)), system=s, storage=False).run()
        sc = doc["scenarios"][0]
        self.assertEqual((sc["status"], sc["reason_code"]), (UNAVAILABLE, "tool_missing"))
        self.assertEqual(self.ex.calls, [])

    def test_cpu_mt_incompatible_when_T_is_1(self):
        root = make_root({**FIXTURE, "sys/fs/cgroup/user.slice/user-1000.slice/cpu.max":
                          "50000 100000\n"})
        doc = self.campaign(Config(scenarios=("cpu.st.v1", "cpu.mt.v1")),
                            system=StorageSystem(root), storage=False).run()
        self.assertEqual(doc["threads"]["T"], 1)
        self.assertIn("quota_limited", doc["threads"]["flags"])
        mt = doc["scenarios"][1]
        self.assertEqual((mt["status"], mt["reason_code"]),
                         ("incompatible", "insufficient_resources"))
        self.assertEqual(doc["scenarios"][0]["status"], SUCCESS)

    def test_time_budget_admission(self):
        cfg = Config(scenarios=("cpu.st.v1", "cpu.mt.v1"), time_budget_s=120)
        doc = self.campaign(cfg, storage=False).run()
        self.assertEqual(validate.check_document(doc), [])
        self.assertLessEqual(self.clock.t, 120)
        runs = self.runs(doc, "cpu.st.v1") + self.runs(doc, "cpu.mt.v1")
        skipped = [r for r in runs if r["reason_code"] == "time_budget_exhausted"]
        self.assertTrue(skipped)
        self.assertTrue(all(r["executed"] == 0 and r["status"] == "interrupted" for r in skipped))
        self.assertEqual(doc["outcome"]["time_budget_exhausted"], 1)
        self.assertEqual(doc["outcome"]["completed"], 0)

    def test_consecutive_timeouts_safety_stop(self):
        hook = lambda argv, n: ExecResult(TIMEOUT, duration_s=25, reason_code="timeout",  # noqa
                                          reason="no completion within 25 s")
        doc = self.campaign(Config(scenarios=("cpu.st.v1",)), hook=hook, storage=False).run()
        runs = doc["scenarios"][0]["runs"]
        self.assertEqual([r["status"] for r in runs[:2]], [TIMEOUT, TIMEOUT])
        self.assertTrue(all(r["reason_code"] == "safety_stop" and r["executed"] == 0
                            for r in runs[2:]))
        self.assertEqual(len(self.ex.calls), 2)
        self.assertEqual(validate.check_document(doc), [])

    def test_load_flag_ignores_own_loadavg(self):
        # Milestone 3: loadavg still contains our previous runs; it must not raise 'load'.
        with open(os.path.join(self.root, "proc/loadavg"), "w") as f:
            f.write("9.00 5.00 2.00 1/100 1\n")
        doc = self.campaign(Config(scenarios=("cpu.st.v1",)), storage=False).run()
        runs = doc["scenarios"][0]["runs"]
        self.assertEqual(runs[0]["conditions"]["loadavg1_before"], 9.0)
        self.assertTrue(all("load" not in r["flags"] for r in runs))
        self.assertIsNone(runs[0]["conditions"]["busy_cpus_during_pause"])  # first run: no pause
        camp = self.campaign(Config(), storage=False)
        self.assertEqual(camp._busy_cpus([0] * 8, [50, 0, 0, 50, 0, 0, 0, 0]), 0.5)

    def test_parse_error_is_failed(self):
        hook = lambda argv, n: ExecResult(SUCCESS, "unexpected output", 0, 10)  # noqa
        doc = self.campaign(Config(scenarios=("cpu.st.v1",)), hook=hook, storage=False).run()
        r = doc["scenarios"][0]["runs"][0]
        self.assertEqual((r["status"], r["reason_code"]), (FAILED, "parse_error"))
        self.assertEqual(doc["scenarios"][0]["stats"]["events_per_s"]["n"], 0)

    def test_user_interrupt(self):
        def hook(argv, n):
            if n == 3:
                raise Interrupted("signal 2")
        doc = self.campaign(Config(scenarios=("cpu.st.v1", "cpu.mt.v1")), hook=hook,
                            storage=False).run()
        self.assertEqual(validate.check_document(doc), [])
        runs = self.runs(doc, "cpu.st.v1") + self.runs(doc, "cpu.mt.v1")
        self.assertEqual([r["executed"] for r in runs[:3]], [1, 1, 1])
        self.assertEqual((runs[2]["status"], runs[2]["reason_code"]), ("interrupted", "user_interrupt"))
        self.assertTrue(all(r["executed"] == 0 and r["reason_code"] == "user_interrupt"
                            for r in runs[3:]))
        self.assertEqual(doc["outcome"]["user_interrupted"], 1)


@unittest.skipUnless(LINUX, "storage scenarios need a POSIX scratch path")
class TestStorage(Base):
    def fio_calls(self):
        return [c for c in self.ex.calls if c[0][0] == "fio"]

    def test_full_campaign(self):
        cfg = small_cfg()
        doc = self.campaign(cfg).run()
        self.assertEqual(validate.check_document(doc), [])
        self.assertEqual(doc["outcome"]["scenarios_success"], 9)
        st = doc["storage"]
        self.assertEqual(st["writes_logical_bytes"], 64 * MIB + 6 * 16 * MIB + 6 * 4 * MIB)
        self.assertEqual(st["preparation"]["status"], SUCCESS)
        self.assertEqual(st["scratch"]["fs_type"], "ext4")
        self.assertEqual(st["device_writes_observed_bytes"], 0)
        self.assertEqual(os.listdir(self.scratch), [])  # work dir removed
        text = json.dumps(doc)
        self.assertNotIn(self.scratch, text)  # scratch path never exported
        self.assertIn("<scratch-file>", text)
        w = self.runs(doc, "io.seq.write.v1")
        self.assertIn("short_run", w[1]["flags"])  # 3 s < 5 s
        self.assertEqual(w[1]["write_accounting"], "fio write.io_bytes")

    @unittest.skipUnless(__import__("importlib").util.find_spec("jsonschema"),
                         "jsonschema not installed: reference validation not run")
    def test_results_with_reference_jsonschema(self):
        import jsonschema
        doc = self.campaign(small_cfg()).run()
        jsonschema.Draft202012Validator.check_schema(validate.load_schema("results-1.0.0.schema.json"))
        jsonschema.validate(doc, validate.load_schema("results-1.0.0.schema.json"))
        jsonschema.validate(doc["inventory"], validate.load_schema())

    def test_fio_commands_are_confined(self):
        self.campaign(small_cfg()).run()
        calls = self.fio_calls()
        self.assertEqual(len(calls), 1 + 5 * 6)
        files = set()
        for argv, limits, _ in calls:
            fn = [a for a in argv if a.startswith("--filename=")]
            self.assertEqual(len(fn), 1)
            files.add(fn[0])
            path = fn[0].split("=", 1)[1]
            self.assertTrue(path.startswith(os.path.realpath(self.scratch) + "/rcsbench-"))
            self.assertTrue(path.endswith("/testfile.bin"))
            self.assertFalse(any(a.startswith(("--directory", "--opendir")) for a in argv))
            for o in ("--offset=0", f"--size={64 * MIB}", "--nrfiles=1", "--direct=1",
                      "--allow_mounted_write=0", "--ioengine=libaio"):
                self.assertIn(o, argv)
            self.assertEqual(limits.fsize_bytes, 64 * MIB + 64 * MIB)
            rw, name = opt(argv, "rw"), opt(argv, "name")
            if name == "io.prepare":
                self.assertIn("--allow_file_create=1", argv)
                self.assertEqual(opt(argv, "io_size"), str(64 * MIB))
                self.assertNotIn("--time_based", argv)
            else:
                self.assertIn("--allow_file_create=0", argv)
            if rw in ("read", "randread"):
                self.assertIn("--readonly", argv)
                self.assertIn("--time_based", argv)
            elif name != "io.prepare":
                self.assertNotIn("--time_based", argv)
                self.assertFalse(any(a.startswith("--ramp_time") for a in argv))
                self.assertIn("--loops=1", argv)
                self.assertIsNotNone(opt(argv, "io_size"))
        self.assertEqual(len(files), 1)  # one single test file for all jobs

    def test_write_budget_admission(self):
        cfg = small_cfg()
        cfg.write_budget = 64 * MIB + 6 * 16 * MIB + 2 * 4 * MIB
        doc = self.campaign(cfg).run()
        self.assertEqual(validate.check_document(doc), [])
        rw = self.runs(doc, "io.rand.write.v1")
        self.assertEqual([r["executed"] for r in rw], [1, 1, 0, 0, 0, 0])
        self.assertTrue(all(r["reason_code"] == "write_budget_exhausted" for r in rw[2:]))
        self.assertLessEqual(doc["storage"]["writes_logical_bytes"], cfg.write_budget)
        self.assertEqual(self.runs(doc, "io.seq.read.v1")[0]["status"], SUCCESS)
        self.assertEqual(doc["outcome"]["completed"], 0)  # a run was refused (milestone 3 fix)

    def test_budget_too_small_for_preparation(self):
        cfg = small_cfg()
        cfg.write_budget = 32 * MIB
        doc = self.campaign(cfg).run()
        self.assertEqual(doc["storage"]["preparation"]["reason_code"], "write_budget_exhausted")
        for s in doc["scenarios"]:
            if s["family"] == "io":
                self.assertEqual(s["reason_code"], "write_budget_exhausted")
        self.assertEqual(self.fio_calls(), [])

    def test_failed_write_accounted_conservatively(self):
        def hook(argv, n):
            if argv[0] == "fio" and opt(argv, "rw") == "write" and opt(argv, "name") != "io.prepare":
                return ExecResult(FAILED, "", 1, 1.0, "tool_error", "exit code 1")
        doc = self.campaign(small_cfg(), hook=hook).run()
        w = self.runs(doc, "io.seq.write.v1")
        self.assertTrue(all(r["write_bytes_accounted"] == 16 * MIB for r in w))
        self.assertEqual(w[0]["write_accounting"], "planned io_size (no fio report)")

    def test_tmpfs_low_space_odirect_libaio(self):
        cases = [
            (dict(fs="tmpfs"), "incompatible", "feature_missing"),
            (dict(free=10 * MIB), "incompatible", "insufficient_resources"),
            (dict(odirect=False), "incompatible", "feature_missing"),
            (dict(commands={k: v for k, v in TOOLS.items() if "enghelp" not in k}),
             "incompatible", "feature_missing"),
        ]
        for kw, status, code in cases:
            with self.subTest(kw=list(kw)):
                doc = self.campaign(small_cfg(), system=StorageSystem(self.root, **kw)).run()
                self.assertEqual(validate.check_document(doc), [])
                for s in doc["scenarios"]:
                    if s["family"] == "io":
                        self.assertEqual((s["status"], s["reason_code"]), (status, code))
                self.assertEqual(self.fio_calls(), [])
                self.assertEqual(os.listdir(self.scratch), [])

    def test_altered_test_file_stops_storage(self):
        def hook(argv, n):
            if argv[0] == "fio" and opt(argv, "name") == "io.seq.read.v1":
                os.unlink(opt(argv, "filename"))
                return ExecResult(SUCCESS, fio_json("read", MIB), 0, 17)
        doc = self.campaign(small_cfg(), hook=hook).run()
        later = self.runs(doc, "io.seq.read.v1")[1:] + self.runs(doc, "io.rand.write.v1")
        self.assertTrue(all(r["reason_code"] == "safety_stop" and r["executed"] == 0 for r in later))

    def test_interrupt_cleans_up_scratch(self):
        def hook(argv, n):
            if argv[0] == "fio" and opt(argv, "name") == "io.rand.read.qd1.v1":
                raise Interrupted("signal 15")
        doc = self.campaign(small_cfg(), hook=hook).run()
        self.assertEqual(validate.check_document(doc), [])
        self.assertEqual(os.listdir(self.scratch), [])
        self.assertEqual(doc["outcome"]["user_interrupted"], 1)

    def test_scratch_path_validation(self):
        with self.assertRaises(ConfigError):
            validate_scratch_path("relative/dir")
        with self.assertRaises(ConfigError):
            validate_scratch_path("/dev/shm")
        with self.assertRaises(ConfigError):
            validate_scratch_path(os.path.join(self.scratch, "missing"))
        colon = os.path.join(self.scratch, "a:b")
        os.mkdir(colon)
        with self.assertRaises(ConfigError):
            validate_scratch_path(colon)
        link = os.path.join(self.scratch, "link")
        os.symlink("/dev", link)
        with self.assertRaises(ConfigError):
            validate_scratch_path(link)


class TestPlanAndCli(Base):
    def test_plan_budgets(self):
        p = plan(Config(), collect(StorageSystem(self.root)))
        self.assertEqual(p["planned_logical_write_bytes"], int(4.75 * GIB))
        self.assertEqual(p["upper_bound_s_excluding_overhead"], 2321)  # + ~60 s overhead = 2381
        self.assertEqual(len(p["scenarios"]), 9)

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                rc = cli.main(list(argv))
            except SystemExit as e:
                rc = e.code
        return rc, out.getvalue(), err.getvalue()

    def test_cli_dry_run_and_config_errors(self):
        rc, out, _ = self.run_cli("run", "--dry-run", "--scenarios", "cpu.st.v1")
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["scenarios"][0]["scenario"], "cpu.st.v1")
        self.assertEqual(self.run_cli("run", "--dry-run", "--set", "bogus=1")[0], 2)
        self.assertEqual(self.run_cli("run", "--dry-run", "--scratch-dir", "relative")[0], 2)
        self.assertEqual(self.run_cli("run", "--dry-run", "--scenarios", "x.v9")[0], 2)


class TestAuditRegressions(Base):
    """Defects found by the v0.1.0 quality audit."""
    run_cli = TestPlanAndCli.run_cli

    def test_run_checks_output_dir_before_campaign(self):
        from unittest import mock
        missing = os.path.join(self.scratch, "no", "such", "out.json")
        with mock.patch("rcsbench.runner.Campaign.run", side_effect=AssertionError("started")),                 mock.patch("rcsbench.cli._platform", return_value="linux"):
            rc, _, err = self.run_cli("run", "--scenarios", "cpu.st.v1", "-o", missing)
        self.assertEqual(rc, 2)
        self.assertIn("output directory", err)

    def test_validate_malformed_json_is_invalid_document(self):
        path = os.path.join(self.scratch, "bad.json")
        with open(path, "w") as f:
            f.write("{not json")
        rc, out, _ = self.run_cli("validate", path)
        self.assertEqual((rc, out.strip()), (3, "valid: 0 (1 error(s))"))

    def test_docs_have_no_placeholders_and_real_repository(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        url = "https://github.com/Rain-Autumn/rcs-universal-ai-benchmark-public"
        for name in ("README.md", "CHANGELOG.md", "pyproject.toml"):
            with open(os.path.join(root, name), encoding="utf-8") as f:
                text = f.read()
            for bad in ("<repository", "repository-url", "/path/to", "TODO", "FIXME"):
                self.assertNotIn(bad, text, f"{bad!r} in {name}")
        with open(os.path.join(root, "README.md"), encoding="utf-8") as f:
            self.assertIn(url + ".git", f.read())
        with open(os.path.join(root, "pyproject.toml"), encoding="utf-8") as f:
            self.assertIn(url, f.read())


class UserNamedUser(StorageSystem):
    """Environment whose user name is the common word 'user' (as in the HF container)."""

    def usernames(self):
        return {"user"}

    def home(self):
        return "/home/user"


class TestV012Regressions(Base):
    """v0.1.2: defects found by the first Hugging Face campaign (hf-cpu-mem-1)."""

    def interrupted_doc(self):
        def hook(argv, n):
            if n == 2:
                raise Interrupted("signal 2")
            if n == 1:  # free text with personal data: must still be redacted
                return ExecResult(FAILED, "", 1, 1.0, "tool_error",
                                  "exit code 1: cannot open /home/user/notes, owner user")
        return self.campaign(Config(scenarios=("cpu.st.v1", "cpu.mt.v1")), hook=hook,
                             system=UserNamedUser(self.root), storage=False).run()

    def test_structural_values_survive_user_named_user(self):
        doc = self.interrupted_doc()
        self.assertEqual(validate.check_document(doc), [])
        codes = [r["reason_code"] for s in doc["scenarios"] for r in s["runs"]]
        self.assertIn("user_interrupt", codes)
        self.assertNotIn("REDACTED", json.dumps([codes, doc["outcome"], doc["limitations"]]))
        self.assertIn("user names", doc["execution"]["privacy"]["excluded_by_design"])
        self.assertIn("user names", doc["inventory"]["execution"]["privacy"]["excluded_by_design"])

    def test_personal_data_still_redacted(self):
        doc = self.interrupted_doc()
        reason = doc["scenarios"][0]["runs"][0]["reason"]
        self.assertNotIn("/home/user", reason)
        self.assertIn("[REDACTED:home_directory]", reason)
        self.assertIn("owner [REDACTED:username]", reason)
        self.assertGreater(doc["execution"]["privacy"]["redactions"]["username"], 0)

    @unittest.skipUnless(__import__("importlib").util.find_spec("jsonschema"),
                         "jsonschema not installed: reference validation not run")
    def test_user_named_user_results_pass_jsonschema(self):
        import jsonschema
        doc = self.interrupted_doc()
        jsonschema.validate(doc, validate.load_schema("results-1.0.0.schema.json"))
        jsonschema.validate(doc["inventory"], validate.load_schema())

    def test_preparation_not_interrupted_without_storage_scenario(self):
        doc = self.campaign(Config(scenarios=("cpu.st.v1",)), storage=False).run()
        prep = doc["storage"]["preparation"]
        self.assertEqual((prep["executed"], prep["status"], prep["reason_code"]),
                         (0, UNAVAILABLE, "not_authorized"))
        self.assertIn("no storage scenario selected", prep["reason"])
        self.assertEqual(validate.check_document(doc), [])

    def test_preparation_mirrors_storage_skip_reason(self):
        doc = self.campaign(Config(scenarios=("io.seq.read.v1",)), storage=False).run()
        prep = doc["storage"]["preparation"]
        self.assertEqual((prep["status"], prep["reason_code"]), (UNAVAILABLE, "not_authorized"))
        self.assertIn("--scratch-dir", prep["reason"])

    def test_preparation_user_interrupt_only_when_interrupted(self):
        def hook(argv, n):
            raise Interrupted("signal 2")
        doc = self.campaign(Config(scenarios=("cpu.st.v1", "io.seq.read.v1")), hook=hook,
                            storage=False).run()
        self.assertEqual(doc["storage"]["preparation"]["reason_code"], "user_interrupt")

    @unittest.skipUnless(LINUX, "storage scenarios need a POSIX scratch path")
    def test_tool_error_text_does_not_expose_scratch_paths(self):
        scratch_real = os.path.realpath(self.scratch)

        def hook(argv, n):
            if argv[0] == "fio" and opt(argv, "name") == "io.seq.read.v1":
                f = opt(argv, "filename")
                return ExecResult(FAILED, "", 1, 1.0, "tool_error",
                                  f"exit code 1: fio: {f}: error; dir {os.path.dirname(f)} "
                                  f"in {scratch_real} not usable")
        doc = self.campaign(small_cfg(), hook=hook).run()
        text = json.dumps(doc)
        self.assertNotIn(scratch_real, text)
        reason = self.runs(doc, "io.seq.read.v1")[0]["reason"]
        self.assertIn("<scratch-file>", reason)
        self.assertIn("<scratch-dir>", reason)

    @unittest.skipUnless(LINUX, "storage scenarios need a POSIX scratch path")
    def test_preparation_mirrors_incompatible_scratch(self):
        doc = self.campaign(small_cfg(), system=StorageSystem(self.root, fs="tmpfs")).run()
        prep = doc["storage"]["preparation"]
        self.assertEqual((prep["executed"], prep["status"], prep["reason_code"]),
                         (0, "incompatible", "feature_missing"))


@unittest.skipUnless(LINUX, "process limits are POSIX-only")
class TestProcessExecutor(unittest.TestCase):
    def test_limits_applied_in_child(self):
        code = ("import os,resource;print(resource.getrlimit(resource.RLIMIT_CPU)[0],"
                "resource.getrlimit(resource.RLIMIT_FSIZE)[0],resource.getrlimit(resource.RLIMIT_CORE)[0],"
                "len(os.sched_getaffinity(0)),os.getpgrp()==os.getpid())")
        r = ProcessExecutor().run([sys.executable, "-c", code],
                                  Limits(cpu_seconds=7, fsize_bytes=1 << 20, affinity={0}), 10)
        self.assertEqual(r.status, SUCCESS, r.reason)
        self.assertEqual(r.stdout.split(), ["7", str(1 << 20), "0", "1", "True"])

    def test_timeout_kills_process_group(self):
        marker = tempfile.mktemp()
        r = ProcessExecutor(kill_grace_s=1).run(
            ["sh", "-c", f"(sleep 3; touch {marker}) & sleep 30"], Limits(), 0.5)
        self.assertEqual((r.status, r.reason_code), (TIMEOUT, "timeout"))
        self.assertLess(r.duration_s, 5)
        import time
        time.sleep(3.5)
        self.assertFalse(os.path.exists(marker), "background child survived the group kill")

    def test_rlimit_cpu_stops_runaway(self):
        r = ProcessExecutor().run(["sh", "-c", "while :; do :; done"], Limits(cpu_seconds=1), 20)
        self.assertEqual((r.status, r.reason_code), (FAILED, "safety_stop"))
        self.assertIn("SIGXCPU", r.reason)                        # direct evidence of the CPU limit

    def test_sigkill_cause_is_not_attributed_without_evidence(self):
        """v1.0.0rc1: a CPU limit that was set but not reached is no evidence for a SIGKILL."""
        kill = "import os, signal, time; time.sleep(0.1); os.kill(os.getpid(), signal.SIGKILL)"
        r = ProcessExecutor().run([sys.executable, "-c", kill], Limits(cpu_seconds=60), 20)
        self.assertEqual((r.status, r.returncode, r.reason_code), (FAILED, -9, "tool_error"))
        self.assertIn("cause not determined", r.reason)
        self.assertIn("RLIMIT_CPU hard limit (65 s of CPU)", r.reason)   # a possibility, not a verdict
        self.assertIn("OOM killer", r.reason)
        r = ProcessExecutor().run([sys.executable, "-c", kill], Limits(), 20)
        self.assertEqual(r.reason_code, "tool_error")
        self.assertNotIn("RLIMIT_CPU", r.reason)

    def test_missing_tool(self):
        r = ProcessExecutor().run(["rcsbench-no-such-tool"], Limits(), 1)
        self.assertEqual((r.status, r.reason_code), (UNAVAILABLE, "tool_missing"))


if __name__ == "__main__":
    unittest.main()
