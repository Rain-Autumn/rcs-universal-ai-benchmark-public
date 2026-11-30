"""Hardware benchmark campaign (milestone 2): CPU, memory, storage.

Guarantees implemented here:
- a run starts only if the remaining time budget covers its pause + timeout;
- a fio write run starts only if logical bytes written so far + its io_size
  stay within the write budget; bytes are then accounted from fio's own report;
- storage runs use one regular file inside a directory created by rcsbench in
  the explicitly authorized scratch directory, checked before every run;
- SIGINT/SIGTERM stop the current process group, clean up and keep partial results;
- nothing is adapted silently: every run not executed has a status and reason code.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import stat
import statistics
import threading
import time
import uuid

from . import (RESULTS_SCHEMA_ID, RESULTS_SCHEMA_VERSION, __version__, privacy)
from .executor import Limits, ProcessExecutor
from .inventory import _now, collect
from .model import FAILED, INCOMPATIBLE, INTERRUPTED, SUCCESS, TIMEOUT, UNAVAILABLE
from .scenarios import (HW_PROTOCOL_VERSION, MIB, SCRATCH_FILE_PLACEHOLDER, Config, ParseError,
                        fio_argv, fio_layout_argv, parse_fio, parse_sysbench, planned_write_bytes,
                        rlimit_cpu, run_timeout, selected, sysbench_argv, threads_for)
from .system import System

MEMORY_FS = {"tmpfs", "ramfs", "devtmpfs", "hugetlbfs"}
FORBIDDEN_PREFIXES = ("/dev", "/proc", "/sys")
MARKER = ".rcsbench-scratch"

LIMITATIONS = [
    "Single campaign: repeated runs are consecutive, not a sample of the service over time.",
    "CPU affinity bounds parallelism (number of vCPUs used), not utilisation; no CPU-percentage "
    "cap is applied without a delegated cgroup. nice is a courtesy, not a limit.",
    "sysbench cpu is scalar integer work and does not exercise SIMD units used by inference.",
    "sysbench memory results are synthetic throughput, possibly cache-influenced; not DRAM "
    "bandwidth.",
    "O_DIRECT bypasses the guest page cache only; host-side and remote storage caches are not "
    "controlled and can inflate results.",
    "The write budget bounds logical bytes written by fio; physical writes at the provider "
    "(journal, replication, write amplification) are not bounded or known.",
    "Byte-capped write runs can be very short on fast storage (flag 'short_run').",
    "busy_cpus_during_pause (and the 'load' flag) comes from /proc/stat, which in a container "
    "usually describes the whole host, not the CPUs allotted to the container.",
    "No composite score and no normalisation: compare only same scenario id/version/metric; "
    "identical conditions_hash and no flags = directly reproducible, otherwise indicative.",
]


class Interrupted(Exception):
    pass


class ConfigError(ValueError):
    pass


# ---------------------------------------------------------------- helpers
def describe(values: list[float]) -> dict:
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "median": None, "stdev": None, "cv": None,
                "min": None, "max": None, "values": []}
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if n >= 2 else None
    return {"n": n, "mean": mean, "median": statistics.median(values), "stdev": sd,
            "cv": (sd / mean) if sd is not None and mean else None,
            "min": min(values), "max": max(values), "values": list(values)}


def _size_bytes(text: str | None) -> int | None:
    m = re.match(r"\s*([\d.]+)\s*([KMGT])i?B", text or "")
    if not m:
        return None
    return int(float(m.group(1)) * 1024 ** "KMGT".index(m.group(2)) * 1024)


def _fact_value(inv: dict, section: str, name: str):
    f = inv["environment"].get(section, {}).get(name, {})
    return f.get("value") if f.get("status") == SUCCESS else None


def resolve_threads(inv: dict, cfg: Config) -> tuple[int, str, list[str]]:
    """T = max(1, min(floor(effective_cpus), max_threads)); never 0."""
    flags = []
    eff = _fact_value(inv, "cpu", "effective_cpus")
    if isinstance(eff, (int, float)) and eff > 0:
        T = max(1, min(math.floor(eff), cfg.max_threads))
        basis = f"max(1, min(floor(effective_cpus={eff}), max_threads={cfg.max_threads}))"
    else:
        T, basis = 1, "effective_cpus unavailable: T=1"
        flags.append("cpu_budget_unknown")
    quota = _fact_value(inv, "cgroup", "cpu_quota_cpus")
    if isinstance(quota, (int, float)) and quota < 1:
        flags.append("quota_limited")
    return T, basis, flags


def mount_fstype(mountinfo: str, path: str) -> str | None:
    best, fstype = "", None
    for line in mountinfo.splitlines():
        parts = line.split()
        if " - " not in line or len(parts) < 5:
            continue
        mp = parts[4].replace("\\040", " ")
        if (path == mp or path.startswith(mp.rstrip("/") + "/")) and len(mp) >= len(best):
            best, fstype = mp, line.split(" - ", 1)[1].split()[0]
    return fstype


def validate_scratch_path(raw: str) -> str:
    """Static checks; raise ConfigError (campaign refused) on violation."""
    if not os.path.isabs(raw):
        raise ConfigError("--scratch-dir must be an absolute path")
    real = os.path.realpath(raw)
    if any(real == p or real.startswith(p + "/") for p in FORBIDDEN_PREFIXES):
        raise ConfigError("--scratch-dir must not be under /dev, /proc or /sys")
    if any(c in real for c in ":,\n"):
        raise ConfigError("--scratch-dir must not contain ':' ',' or newlines (fio separators)")
    if not os.path.isdir(real) or os.path.islink(real):
        raise ConfigError("--scratch-dir must be an existing directory")
    if not os.access(real, os.W_OK | os.X_OK):
        raise ConfigError("--scratch-dir is not writable")
    return real


# ---------------------------------------------------------------- campaign
class Campaign:
    def __init__(self, cfg: Config, system: System | None = None, executor=None,
                 clock=time.monotonic, sleep=time.sleep, inventory: dict | None = None,
                 campaign_id: str | None = None):
        cfg.validate()
        self.cfg = cfg
        self.system = system or System()
        self.executor = executor or ProcessExecutor(cfg.kill_grace_s)
        self.clock, self.sleep = clock, sleep
        self.inventory = inventory
        self.campaign_id = campaign_id
        self.run_id = str(uuid.uuid4())
        self.scratch_real = validate_scratch_path(cfg.scratch_dir) if cfg.scratch_dir else None
        self.workdir = self.testfile = None
        self.writes_logical = 0
        self.current = None
        self.current_planned = 0
        self.sectors_before = None
        self.stop_all: tuple[str, str] | None = None  # (reason_code, reason)
        self.user_interrupted = False
        self.first_run_done = False

    # ----- signals
    def _handler(self, signum, _frame):
        raise Interrupted(f"signal {signum}")

    def _install_signals(self):
        self._old = {}
        if threading.current_thread() is threading.main_thread():
            for s in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
                if s is not None:
                    self._old[s] = signal.signal(s, self._handler)

    def _restore_signals(self):
        for s, h in self._old.items():
            signal.signal(s, h)

    # ----- probes
    def _tool_version(self, tool: str) -> dict:
        r = self.system.run([tool, "--version"])
        if r.status != SUCCESS:
            code = "tool_missing" if r.status == UNAVAILABLE else "tool_error"
            return {"available": 0, "version": None, "reason_code": code, "reason": r.reason}
        return {"available": 1, "version": r.stdout.strip().splitlines()[0][:80] if r.stdout.strip()
                else "unknown", "reason_code": None, "reason": None}

    def _scratch_checks(self) -> dict:
        info = {"authorized": 0, "fs_type": None, "available_bytes": None, "size_bytes": None,
                "o_direct": None, "libaio": None, "status": UNAVAILABLE,
                "reason_code": "not_authorized",
                "reason": "no --scratch-dir given: storage scenarios not authorized"}
        if self.scratch_real is None:
            return info
        cfg = self.cfg
        info.update(authorized=1, status=SUCCESS, reason_code=None, reason=None)
        mi, _ = self.system.read("/proc/self/mountinfo")
        info["fs_type"] = mount_fstype(mi or "", self.scratch_real)

        def block(status, code, reason):
            info.update(status=status, reason_code=code, reason=reason)
            return info

        if info["fs_type"] in MEMORY_FS:
            return block(INCOMPATIBLE, "feature_missing",
                         f"scratch directory is on {info['fs_type']} (memory, not storage)")
        avail, size = self.system.statvfs(self.scratch_real)
        info.update(available_bytes=avail, size_bytes=size)
        need = cfg.file_size + cfg.space_margin
        if avail < need or (size and (avail - cfg.file_size) / size < cfg.min_free_fraction):
            return block(INCOMPATIBLE, "insufficient_resources",
                         f"free space {avail} B < file_size + margin ({need} B) or would leave "
                         f"< {cfg.min_free_fraction:.0%} of the filesystem free")
        lib = self.system.run(["fio", "--enghelp=libaio"])
        info["libaio"] = 1 if lib.status == SUCCESS else 0
        if not info["libaio"]:
            return block(INCOMPATIBLE, "feature_missing",
                         f"fio libaio engine unavailable ({lib.reason}); no fallback engine is used")
        return info

    def _make_workdir(self, info: dict) -> None:
        self.workdir = os.path.join(self.scratch_real, f"rcsbench-{self.run_id}")
        os.mkdir(self.workdir, 0o700)
        with open(os.path.join(self.workdir, MARKER), "w") as f:
            f.write("created by rcsbench; safe to delete\n")
        self.testfile = os.path.join(self.workdir, "testfile.bin")
        ok, why = self.system.o_direct_ok(self.workdir)
        info["o_direct"] = 1 if ok else 0
        if not ok:
            info.update(status=INCOMPATIBLE, reason_code="feature_missing",
                        reason=f"{why}; buffered I/O is not substituted")

    def _cleanup(self) -> None:
        if not self.workdir or not os.path.isfile(os.path.join(self.workdir, MARKER)):
            return
        for name in ("testfile.bin", MARKER):
            p = os.path.join(self.workdir, name)
            if os.path.lexists(p):
                os.unlink(p)
        try:
            os.rmdir(self.workdir)
        except OSError:
            pass

    def _scrub(self, text):
        """Replace scratch paths (test file, work dir, authorized dir) in tool messages."""
        if not text:
            return text
        for path, placeholder in ((self.testfile, SCRATCH_FILE_PLACEHOLDER),
                                  (self.workdir, "<scratch-dir>/rcsbench-<run>"),
                                  (self.scratch_real, "<scratch-dir>")):
            if path:
                text = text.replace(path, placeholder)
        return text

    def _testfile_ok(self) -> bool:
        try:
            st = os.lstat(self.testfile)
        except OSError:
            return False
        return stat.S_ISREG(st.st_mode) and st.st_size == self.cfg.file_size

    # ----- monitoring (passive)
    def _cpu_counters(self):
        t, _ = self.system.read("/proc/stat")
        line = next((ln for ln in (t or "").splitlines() if ln.startswith("cpu ")), None)
        return [int(x) for x in line.split()[1:9]] if line else None

    def _busy_cpus(self, c0, c1):
        """Average number of busy CPUs between two /proc/stat samples (all processes)."""
        if not c0 or not c1:
            return None
        t, _ = self.system.read("/proc/stat")
        ncpu = sum(1 for ln in (t or "").splitlines() if re.match(r"cpu\d+ ", ln))
        d = [b - a for a, b in zip(c0, c1)]
        tot = sum(d)
        if tot <= 0 or not ncpu:
            return None
        return round((tot - d[3] - d[4]) / tot * ncpu, 3)  # minus idle and iowait

    def _loadavg(self):
        t, _ = self.system.read("/proc/loadavg")
        try:
            return float(t.split()[0]) if t else None
        except ValueError:
            return None

    def _psi(self, res):
        t, _ = self.system.read(f"/proc/pressure/{res}")
        m = re.search(r"some avg10=([\d.]+)", t or "")
        return float(m.group(1)) if m else None

    # ----- run records
    @staticmethod
    def _new_run(index: int, role: str) -> dict:
        return {"index": index, "role": role, "executed": 0, "status": None, "reason_code": None,
                "reason": None, "started_at": None, "duration_s": None, "returncode": None,
                "metrics": {}, "conditions": {}, "flags": [], "write_bytes_accounted": 0,
                "write_accounting": None}

    @staticmethod
    def _skip(run: dict, status: str, code: str, reason: str) -> None:
        run.update(executed=0, status=status, reason_code=code, reason=reason)

    def _admit(self, run: dict, timeout: float, pause: float, writes: int) -> bool:
        if self.stop_all:
            self._skip(run, INTERRUPTED, *self.stop_all)
            return False
        elapsed = self.clock() - self.t0
        if elapsed + pause + timeout > self.cfg.time_budget_s:
            self.stop_all = ("time_budget_exhausted",
                             f"time budget {self.cfg.time_budget_s} s: {elapsed:.0f} s used, next run "
                             f"needs up to {pause + timeout:.0f} s (pause + timeout)")
            self._skip(run, INTERRUPTED, *self.stop_all)
            return False
        if writes and self.writes_logical + writes > self.cfg.write_budget:
            self._skip(run, INTERRUPTED, "write_budget_exhausted",
                       f"write budget {self.cfg.write_budget} B: {self.writes_logical} B written, "
                       f"run would add up to {writes} B")
            return False
        return True

    def _execute(self, run: dict, argv: list[str], limits: Limits, timeout: float, pause: float,
                 parse, threads: int, planned_writes: int = 0) -> None:
        # Concurrent load is measured over the pause, while rcsbench itself is idle.
        # (loadavg is kept as context only: it still contains our previous runs.)
        busy_pre = None
        if pause and self.first_run_done:
            c0 = self._cpu_counters()
            self.sleep(pause)
            c1 = self._cpu_counters()
            busy_pre = self._busy_cpus(c0, c1)
        self.first_run_done = True
        before, la = self._cpu_counters(), self._loadavg()
        run.update(executed=1, started_at=_now(), status=INTERRUPTED,
                   reason_code="user_interrupt", reason="interrupted while running")
        self.current, self.current_planned = run, planned_writes
        redact = (self.testfile, SCRATCH_FILE_PLACEHOLDER) if self.testfile else None
        res = self.executor.run(argv, limits, timeout, redact=redact)
        self.current = None
        after = self._cpu_counters()
        cond = {"loadavg1_before": la, "busy_cpus_during_pause": busy_pre, "steal_ratio": None, "iowait_ratio": None,
                "psi_cpu_some_avg10_after": self._psi("cpu"),
                "psi_io_some_avg10_after": self._psi("io")}
        if before and after:
            d = [a - b for a, b in zip(after, before)]
            tot = sum(d)
            if tot > 0:
                cond["iowait_ratio"] = round(d[4] / tot, 6)
                cond["steal_ratio"] = round(d[7] / tot, 6) if len(d) >= 8 else None
        run.update(status=res.status, reason_code=res.reason_code, reason=self._scrub(res.reason),
                   returncode=res.returncode, duration_s=round(res.duration_s, 3), conditions=cond)
        if res.status == SUCCESS:
            try:
                run["metrics"] = parse(res.stdout)
            except ParseError as e:
                run.update(status=FAILED, reason_code="parse_error", reason=str(e))
        if planned_writes:  # account logical writes: fio's report, else the cap (conservative)
            io_bytes = run["metrics"].get("io_bytes", {}).get("value")
            if io_bytes is not None:
                run.update(write_bytes_accounted=io_bytes, write_accounting="fio write.io_bytes")
            else:
                run.update(write_bytes_accounted=planned_writes,
                           write_accounting="planned io_size (no fio report)")
            self.writes_logical += run["write_bytes_accounted"]
        if cond["steal_ratio"] is not None and cond["steal_ratio"] > self.cfg.steal_flag_ratio:
            run["flags"].append("steal")
        if busy_pre is not None and busy_pre > self.cfg.load_flag_per_thread * threads:
            run["flags"].append("load")

    # ----- main
    def run(self) -> dict:
        cfg = self.cfg
        self.t0 = self.clock()
        started = _now()
        inv = self.inventory or collect(self.system, campaign_id=self.campaign_id)
        T, basis, campaign_flags = resolve_threads(inv, cfg)
        scen = selected(cfg)
        tools = {t: self._tool_version(t) for t in sorted({s.tool for s in scen})}
        arch = _fact_value(inv, "os", "architecture")
        l3 = _size_bytes(_fact_value(inv, "cpu", "l3_cache"))
        mem_avail = _fact_value(inv, "memory", "mem_available")
        non_default = cfg.non_default_measurement_params()
        scratch = None
        if any(s.family == "io" for s in scen):
            scratch = self._scratch_checks()
        self.sectors_before = sectors_after = None
        prep = self._new_run(0, "preparation")
        records = []
        for sc in scen:
            threads = threads_for(sc, T) if sc.tool == "sysbench" else 1
            argv = (sysbench_argv(sc, cfg, T) if sc.tool == "sysbench"
                    else fio_argv(sc, SCRATCH_FILE_PLACEHOLDER, cfg))
            flags = list(campaign_flags) + (["non_default_parameters"] if non_default else [])
            if sc.family == "mem":
                fp = cfg.mem_block_mib * MIB * threads
                if l3 is None or fp <= 2 * l3:
                    flags.append("cache_influenced")
            if sc.family == "io" and scratch and scratch["fs_type"] is None:
                flags.append("fs_type_unknown")
            conditions = {"architecture": arch, "tool_version": tools[sc.tool]["version"],
                          "threads": threads, "command": argv,
                          "non_default_parameters": non_default}
            if sc.family == "io":
                conditions.update(fs_type=scratch["fs_type"] if scratch else None,
                                  file_size=cfg.file_size)
            chash = hashlib.sha256(json.dumps(conditions, sort_keys=True).encode()).hexdigest()[:16]
            runs = [self._new_run(i, "warmup" if i < cfg.warmup else "measure")
                    for i in range(cfg.warmup + cfg.repetitions)]
            records.append({"id": sc.id, "version": sc.version, "name": sc.name,
                            "family": sc.family, "tool": sc.tool,
                            "tool_version": tools[sc.tool]["version"],
                            "description": sc.description, "command": argv,
                            "timeout_s": run_timeout(sc, cfg),
                            "rlimit_cpu_s": rlimit_cpu(sc, cfg, T),
                            "planned_write_bytes_per_run": planned_write_bytes(sc, cfg),
                            "metric_units": dict(sc.metrics), "status": None,
                            "reason_code": None, "reason": None, "flags": flags,
                            "conditions": conditions, "conditions_hash": chash,
                            "runs": runs, "stats": {}})

        self._install_signals()
        try:
            prepared = None  # None: not tried; True/False: outcome
            prep_skip = None  # why storage scenarios did not run, if they were skipped
            for i, (sc, rec) in enumerate(zip(scen, records)):
                pause_first = cfg.pause_between_scenarios_s
                threads = threads_for(sc, T) if sc.tool == "sysbench" else 1
                # --- preconditions (whole scenario)
                pre = None
                if not tools[sc.tool]["available"]:
                    pre = (UNAVAILABLE, tools[sc.tool]["reason_code"], tools[sc.tool]["reason"])
                elif sc.id == "cpu.mt" and T < 2:
                    pre = (INCOMPATIBLE, "insufficient_resources",
                           f"T={T} < 2: scenario would duplicate cpu.st")
                elif sc.family == "mem":
                    fp = cfg.mem_block_mib * MIB * threads
                    if not isinstance(mem_avail, int) or mem_avail < 2 * fp:
                        pre = (INCOMPATIBLE, "insufficient_resources",
                               f"MemAvailable {mem_avail} B < 2 x footprint {fp} B")
                elif sc.family == "io":
                    if scratch["status"] == SUCCESS and self.workdir is None:
                        self._make_workdir(scratch)
                    if scratch["status"] != SUCCESS:
                        pre = (scratch["status"], scratch["reason_code"], scratch["reason"])
                    elif prepared is None:
                        prepared = self._prepare(prep, pause_first)
                    if pre is None and prepared is False:
                        if prep["status"] == INTERRUPTED and prep["executed"] == 0:
                            pre = (INTERRUPTED, prep["reason_code"], prep["reason"])
                        else:
                            pre = (FAILED, "tool_error", "test file preparation failed: "
                                   f"{prep['reason']}")
                if pre:
                    for run in rec["runs"]:
                        self._skip(run, *pre)
                    if sc.family == "io" and prep_skip is None:
                        prep_skip = pre
                    continue
                self._run_scenario(sc, rec, T, threads, pause_first)
        except Interrupted:
            self.user_interrupted = True
            if self.current is not None and self.current_planned:
                self.current.update(write_bytes_accounted=self.current_planned,
                                    write_accounting="planned io_size (interrupted run)")
                self.writes_logical += self.current_planned
        finally:
            self._restore_signals()
            if self.workdir and self.sectors_before is not None:
                sectors_after = self.system.device_sectors_written(self.workdir)
            self._cleanup()

        if prep["status"] is None and not self.user_interrupted:
            # The test file was never needed or never reached: say why, not "interrupted".
            if not any(s.family == "io" for s in scen):
                self._skip(prep, UNAVAILABLE, "not_authorized",
                           "no storage scenario selected in this campaign: no test file prepared")
            elif prep_skip is not None:
                self._skip(prep, *prep_skip)
        for run in [prep] + [r for rec in records for r in rec["runs"]]:
            if run["status"] is None:  # never reached because of the user interruption
                self._skip(run, INTERRUPTED, "user_interrupt", "campaign interrupted by signal")
        for rec in records:
            self._summarize(rec)
        return self._document(started, inv, T, basis, campaign_flags, tools, scratch, prep,
                              records, self.sectors_before, sectors_after)

    def _prepare(self, prep: dict, pause: float) -> bool:
        cfg = self.cfg
        if not self._admit(prep, cfg.layout_timeout_s, pause, cfg.file_size):
            return False
        self.sectors_before = self.system.device_sectors_written(self.workdir)
        limits = Limits(cpu_seconds=2 * cfg.layout_timeout_s,
                        fsize_bytes=cfg.file_size + 64 * MIB,
                        as_bytes=None, nice=cfg.nice)
        self._execute(prep, fio_layout_argv(self.testfile, cfg), limits, cfg.layout_timeout_s,
                      pause, lambda out: self._fio_metrics(out, "write", None), 1,
                      planned_writes=cfg.file_size)
        if prep["status"] == SUCCESS and not self._testfile_ok():
            prep.update(status=FAILED, reason_code="safety_stop",
                        reason="test file is not a regular file of the expected size")
        return prep["status"] == SUCCESS

    def _fio_metrics(self, out: str, direction: str, sc) -> dict:
        m = parse_fio(out, direction)
        units = dict(sc.metrics) if sc else {"bandwidth_mib_s": "MiB/s", "runtime_s": "s",
                                             "io_bytes": "B"}
        return {k: {"value": v, "unit": units[k]} for k, v in m.items() if k in units}

    def _run_scenario(self, sc, rec: dict, T: int, threads: int, pause_first: float) -> None:
        cfg = self.cfg
        timeout = run_timeout(sc, cfg)
        consecutive_timeouts = 0
        for j, run in enumerate(rec["runs"]):
            pause = pause_first if j == 0 else cfg.pause_between_runs_s
            if consecutive_timeouts >= cfg.max_consecutive_timeouts:
                self._skip(run, INTERRUPTED, "safety_stop",
                           f"{consecutive_timeouts} consecutive timeouts in this scenario")
                continue
            writes = planned_write_bytes(sc, cfg)
            if not self._admit(run, timeout, pause, writes):
                continue
            if sc.tool == "sysbench":
                argv = sysbench_argv(sc, cfg, T)
                limits = Limits(cpu_seconds=rlimit_cpu(sc, cfg, T), affinity=self._mask(T),
                                nice=cfg.nice)
                units = dict(sc.metrics)
                parse = lambda out, sc=sc, u=units: {k: {"value": v, "unit": u[k]}  # noqa: E731
                                                    for k, v in parse_sysbench(sc, out).items()}
            else:
                if not self._testfile_ok():
                    self._skip(run, INTERRUPTED, "safety_stop",
                               "test file missing or altered: storage runs stopped")
                    continue
                argv = fio_argv(sc, self.testfile, cfg)
                limits = Limits(cpu_seconds=rlimit_cpu(sc, cfg, T),
                                fsize_bytes=cfg.file_size + 64 * MIB, as_bytes=None,
                                affinity=self._mask(T), nice=cfg.nice)
                direction = "write" if sc.writes else "read"
                parse = lambda out, d=direction, sc=sc: self._fio_metrics(out, d, sc)  # noqa: E731
            self._execute(run, argv, limits, timeout, pause, parse, threads, writes)
            consecutive_timeouts = consecutive_timeouts + 1 if run["status"] == TIMEOUT else 0
            rt = run["metrics"].get("runtime_s", {}).get("value")
            if sc.writes and rt is not None and rt < cfg.short_run_s:
                run["flags"].append("short_run")

    def _mask(self, T: int) -> set[int] | None:
        aff = self.system.affinity()
        return set(sorted(aff)[:T]) if aff else None

    @staticmethod
    def _summarize(rec: dict) -> None:
        measures = [r for r in rec["runs"] if r["role"] == "measure"]
        ok = [r for r in measures if r["status"] == SUCCESS]
        for name, unit in rec["metric_units"].items():
            vals = [r["metrics"][name]["value"] for r in ok if name in r["metrics"]]
            rec["stats"][name] = {"unit": unit, **describe(vals)}
        bad = next((r for r in measures if r["status"] != SUCCESS), None)
        if bad is None:
            rec.update(status=SUCCESS, reason_code=None, reason=None)
        else:
            rec.update(status=bad["status"], reason_code=bad["reason_code"],
                       reason=f"{len(ok)}/{len(measures)} measured runs succeeded; first failure: "
                              f"{bad['reason']}")

    def _document(self, started, inv, T, basis, campaign_flags, tools, scratch, prep, records,
                  sectors_before, sectors_after) -> dict:
        cfg = self.cfg
        dev = None
        if sectors_before is not None and sectors_after is not None:
            dev = (sectors_after - sectors_before) * 512
        write_refused = any(r["reason_code"] == "write_budget_exhausted"
                            for r in [prep] + [r for rec in records for r in rec["runs"]])
        completed = not self.user_interrupted and self.stop_all is None and not write_refused
        doc = {
            "schema": RESULTS_SCHEMA_ID,
            "schema_version": RESULTS_SCHEMA_VERSION,
            "tool": {"name": "rcsbench", "version": __version__},
            "protocol": {"name": "hw", "profile": cfg.profile, "version": HW_PROTOCOL_VERSION},
            "campaign_id": self.campaign_id,
            "run_id": self.run_id,
            "started_at": started,
            "finished_at": _now(),
            "outcome": {"completed": int(completed),
                        "user_interrupted": int(self.user_interrupted),
                        "time_budget_exhausted": int(bool(self.stop_all)),
                        "scenarios_success": sum(r["status"] == SUCCESS for r in records),
                        "scenarios_total": len(records)},
            "config": cfg.export(),
            "threads": {"T": T, "basis": basis, "flags": campaign_flags},
            "tools": tools,
            "storage": {
                "scratch": scratch,
                "preparation": prep,
                "write_budget_bytes": cfg.write_budget,
                "writes_logical_bytes": self.writes_logical,
                "writes_physical_note": "not bounded: journal, metadata, replication and write "
                                        "amplification at the provider are unknown",
                "device_writes_observed_bytes": dev,
                "device_writes_note": "indicative: block-device counter delta for all processes; "
                                      "may be a virtual device",
            },
            "budgets": {"time_budget_s": cfg.time_budget_s,
                        "time_used_s": round(self.clock() - self.t0, 3)},
            "safety": {
                "applied": ["process group kill on timeout/interrupt (SIGTERM, then SIGKILL)",
                            "RLIMIT_CPU scaled by threads (safety net)", "RLIMIT_CORE=0",
                            "RLIMIT_FSIZE for fio (file size cap)",
                            "CPU affinity mask of T CPUs (bounds parallelism)",
                            "per-run timeouts", "time budget admission", "write budget admission",
                            "fio --readonly for read scenarios", "single regular test file, "
                            "checked before each run"],
                "not_hard_limits": ["CPU affinity does not cap utilisation",
                                    f"nice={cfg.nice} is a courtesy",
                                    "storage bandwidth is not capped (no io cgroup without root)"],
            },
            "scenarios": records,
            "inventory": inv,
            "execution": {},
            "limitations": list(LIMITATIONS),
        }
        doc, report = privacy.redact(doc, self.system)
        doc["execution"]["privacy"] = report
        return doc


def plan(cfg: Config, inv: dict) -> dict:
    """Dry run: what would be executed, with budgets; nothing is run or created."""
    cfg.validate()
    if cfg.scratch_dir:
        validate_scratch_path(cfg.scratch_dir)
    T, basis, flags = resolve_threads(inv, cfg)
    scen = selected(cfg)
    runs = cfg.warmup + cfg.repetitions
    io = any(s.family == "io" for s in scen)
    items, upper, nominal = [], 0.0, 0.0
    writes = cfg.file_size if io else 0
    if io:
        upper += cfg.layout_timeout_s
    for k, sc in enumerate(scen):
        t = run_timeout(sc, cfg)
        dur = t - (cfg.sysbench_timeout_margin_s if sc.tool == "sysbench" else cfg.fio_timeout_margin_s)
        pauses = (cfg.pause_between_scenarios_s if k else 0) + (runs - 1) * cfg.pause_between_runs_s
        upper += runs * t + pauses
        nominal += runs * dur + pauses
        writes += runs * planned_write_bytes(sc, cfg)
        argv = (sysbench_argv(sc, cfg, T) if sc.tool == "sysbench"
                else fio_argv(sc, SCRATCH_FILE_PLACEHOLDER, cfg))
        items.append({"scenario": sc.name, "runs": runs, "timeout_s": t, "command": argv,
                      "planned_write_bytes": runs * planned_write_bytes(sc, cfg)})
    return {"profile": cfg.profile, "threads": {"T": T, "basis": basis, "flags": flags},
            "storage_authorized": int(bool(cfg.scratch_dir)),
            "scenarios": items,
            "estimated_nominal_s": round(nominal),
            "upper_bound_s_excluding_overhead": round(upper),
            "time_budget_s": cfg.time_budget_s,
            "planned_logical_write_bytes": writes, "write_budget_bytes": cfg.write_budget}
