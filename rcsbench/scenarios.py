"""Profile hw-v1: configuration, scenario definitions, command builders, parsers.

Scenario IDs and versions are stable. Any change to a scenario's command or
metric definition must bump its version (and HW_PROTOCOL_VERSION).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, fields

KIB, MIB, GIB = 1024, 1024 ** 2, 1024 ** 3
SCRATCH_FILE_PLACEHOLDER = "<scratch-file>"


def parse_size(text) -> int:
    """'1G' -> bytes (binary multiples K, M, G, T); plain integers are bytes."""
    if isinstance(text, int):
        return text
    m = re.fullmatch(r"\s*(\d+)\s*([KMGT]?)i?B?\s*", str(text), re.IGNORECASE)
    if not m:
        raise ValueError(f"invalid size: {text!r}")
    return int(m.group(1)) * {"": 1, "K": KIB, "M": MIB, "G": GIB, "T": GIB * 1024}[m.group(2).upper()]


# Fields that change what is measured (others only change safety/budgets).
MEASUREMENT_FIELDS = ("repetitions", "warmup", "cpu_duration_s", "mem_duration_s", "cpu_max_prime",
                      "mem_block_mib", "io_runtime_s", "io_ramp_s", "file_size",
                      "seq_write_io_size", "rand_write_io_size")


@dataclass
class Config:
    profile: str = "hw-v1"
    scenarios: tuple = ()               # empty = all scenarios of the profile
    max_threads: int = 8
    repetitions: int = 5                # measured runs per scenario
    warmup: int = 1                     # recorded, excluded from statistics
    cpu_duration_s: int = 10
    mem_duration_s: int = 10
    cpu_max_prime: int = 20000
    mem_block_mib: int = 64             # per thread
    io_runtime_s: int = 15
    io_ramp_s: int = 2                  # read scenarios only
    file_size: int = 1 * GIB
    seq_write_io_size: int = 512 * MIB
    rand_write_io_size: int = 128 * MIB
    write_budget: int = 6 * GIB         # logical bytes written by fio
    time_budget_s: int = 45 * 60
    pause_between_runs_s: float = 3
    pause_between_scenarios_s: float = 10
    sysbench_timeout_margin_s: int = 15
    fio_timeout_margin_s: int = 30
    layout_timeout_s: int = 120
    kill_grace_s: float = 5
    space_margin: int = 1 * GIB
    min_free_fraction: float = 0.10
    max_consecutive_timeouts: int = 2
    steal_flag_ratio: float = 0.05
    load_flag_per_thread: float = 0.5
    short_run_s: float = 5
    nice: int = 0
    scratch_dir: str | None = field(default=None, repr=False)

    def validate(self) -> None:
        def rng(name, lo, hi):
            v = getattr(self, name)
            if not lo <= v <= hi:
                raise ValueError(f"{name}={v} outside [{lo}, {hi}]")
        rng("max_threads", 1, 1024); rng("repetitions", 1, 100); rng("warmup", 0, 10)
        for n in ("cpu_duration_s", "mem_duration_s", "io_runtime_s"):
            rng(n, 1, 600)
        rng("io_ramp_s", 0, 60); rng("mem_block_mib", 1, 4096); rng("cpu_max_prime", 100, 10 ** 7)
        rng("file_size", 64 * MIB, 64 * GIB); rng("time_budget_s", 60, 86400)
        rng("write_budget", 0, 1024 * GIB); rng("nice", 0, 19)
        for n in ("seq_write_io_size", "rand_write_io_size"):
            rng(n, 1 * MIB, self.file_size)  # write region stays inside the test file
        unknown = set(self.scenarios) - {s.name for s in HW_V1}
        if unknown:
            raise ValueError(f"unknown scenario(s): {sorted(unknown)}")
        if self.profile != "hw-v1":
            raise ValueError(f"unknown profile: {self.profile}")

    def set(self, key: str, value: str) -> None:
        """Set a field from a CLI string (sizes accept K/M/G suffixes)."""
        types = {f.name: f.type for f in fields(self)}
        if key not in types or key in ("scenarios", "scratch_dir", "profile"):
            raise ValueError(f"unknown or non-settable parameter: {key}")
        cur = getattr(self, key)
        if key in ("file_size", "seq_write_io_size", "rand_write_io_size", "write_budget",
                   "space_margin"):
            setattr(self, key, parse_size(value))
        elif isinstance(cur, float):
            setattr(self, key, float(value))
        else:
            setattr(self, key, int(value))

    def non_default_measurement_params(self) -> list[str]:
        d = Config()
        return [n for n in MEASUREMENT_FIELDS if getattr(self, n) != getattr(d, n)]

    def export(self) -> dict:
        out = asdict(self)
        out["scenarios"] = list(self.scenarios)
        out["scratch_dir"] = None  # the path is never exported
        out["scratch_dir_provided"] = self.scratch_dir is not None
        return out


@dataclass(frozen=True)
class Scenario:
    id: str
    version: str
    family: str          # cpu | mem | io
    tool: str            # sysbench | fio
    description: str
    params: dict
    metrics: tuple       # (name, unit) pairs

    @property
    def name(self) -> str:
        return f"{self.id}.v{self.version}"

    @property
    def writes(self) -> bool:
        return self.family == "io" and self.params["rw"] in ("write", "randwrite")


_CPU_M = (("events_per_s", "events/s"), ("latency_avg_ms", "ms"), ("latency_p95_ms", "ms"))
_MEM_M = (("throughput_mib_s", "MiB/s"), ("ops_per_s", "ops/s"))
_IO_BW = (("bandwidth_mib_s", "MiB/s"), ("clat_p50_us", "us"), ("clat_p99_us", "us"),
          ("runtime_s", "s"), ("io_bytes", "B"))
_IO_IOPS = (("iops", "IOPS"), ("clat_p50_us", "us"), ("clat_p99_us", "us"),
            ("runtime_s", "s"), ("io_bytes", "B"))

HW_V1 = (
    Scenario("cpu.st", "1", "cpu", "sysbench", "Single-thread CPU throughput (integer primes)",
             {"threads": "1"}, _CPU_M),
    Scenario("cpu.mt", "1", "cpu", "sysbench", "Multi-thread CPU throughput on T threads",
             {"threads": "T"}, _CPU_M),
    Scenario("mem.read", "1", "mem", "sysbench",
             "Synthetic sequential memory read throughput (may be cache-influenced)",
             {"threads": "T", "oper": "read"}, _MEM_M),
    Scenario("mem.write", "1", "mem", "sysbench",
             "Synthetic sequential memory write throughput (may be cache-influenced)",
             {"threads": "T", "oper": "write"}, _MEM_M),
    Scenario("io.seq.read", "1", "io", "fio", "Sequential read 1M QD8, O_DIRECT",
             {"rw": "read", "bs": "1M", "iodepth": 8}, _IO_BW),
    Scenario("io.rand.read.qd1", "1", "io", "fio", "Random read 4k QD1 latency, O_DIRECT",
             {"rw": "randread", "bs": "4k", "iodepth": 1}, _IO_IOPS),
    Scenario("io.rand.read.qd32", "1", "io", "fio", "Random read 4k QD32, O_DIRECT",
             {"rw": "randread", "bs": "4k", "iodepth": 32}, _IO_IOPS),
    Scenario("io.seq.write", "1", "io", "fio", "Sequential write 1M QD8, O_DIRECT, byte-capped",
             {"rw": "write", "bs": "1M", "iodepth": 8, "io_size": "seq_write_io_size",
              "end_fsync": True}, _IO_BW),
    Scenario("io.rand.write", "1", "io", "fio", "Random write 4k QD32, O_DIRECT, byte-capped",
             {"rw": "randwrite", "bs": "4k", "iodepth": 32, "io_size": "rand_write_io_size"},
             _IO_IOPS),
)
HW_PROTOCOL_VERSION = "1"


def selected(cfg: Config) -> list[Scenario]:
    return [s for s in HW_V1 if not cfg.scenarios or s.name in cfg.scenarios]


def threads_for(sc: Scenario, T: int) -> int:
    return 1 if sc.params.get("threads") == "1" else T


# ---------------------------------------------------------------- commands
def sysbench_argv(sc: Scenario, cfg: Config, T: int) -> list[str]:
    t = threads_for(sc, T)
    if sc.family == "cpu":
        return ["sysbench", "cpu", f"--threads={t}", f"--cpu-max-prime={cfg.cpu_max_prime}",
                f"--time={cfg.cpu_duration_s}", "--events=0", "--percentile=95", "run"]
    return ["sysbench", "memory", f"--threads={t}", f"--memory-block-size={cfg.mem_block_mib}M",
            "--memory-total-size=100T", f"--memory-oper={sc.params['oper']}",
            "--memory-access-mode=seq", f"--time={cfg.mem_duration_s}", "--events=0",
            "--percentile=95", "run"]


def _fio_common(name: str, path: str, cfg: Config) -> list[str]:
    # One explicit regular file, fixed region [0, file_size); never a directory or device.
    return ["fio", f"--name={name}", f"--filename={path}", f"--size={cfg.file_size}",
            "--offset=0", "--nrfiles=1", "--numjobs=1", "--thread", "--ioengine=libaio",
            "--direct=1", "--allow_mounted_write=0", "--unlink=0", "--output-format=json"]


def fio_layout_argv(path: str, cfg: Config) -> list[str]:
    return _fio_common("io.prepare", path, cfg) + [
        "--rw=write", "--bs=1M", "--iodepth=8", f"--io_size={cfg.file_size}", "--loops=1",
        "--end_fsync=1", "--fallocate=none", "--allow_file_create=1"]


def fio_argv(sc: Scenario, path: str, cfg: Config) -> list[str]:
    p = sc.params
    argv = _fio_common(sc.name, path, cfg) + [f"--rw={p['rw']}", f"--bs={p['bs']}",
                                              f"--iodepth={p['iodepth']}", "--allow_file_create=0",
                                              f"--runtime={cfg.io_runtime_s}"]
    if sc.writes:
        # No time_based / ramp_time: io_size is a hard cap on bytes written.
        argv += [f"--io_size={getattr(cfg, p['io_size'])}", "--loops=1"]
        if p.get("end_fsync"):
            argv.append("--end_fsync=1")
    else:
        argv += ["--time_based", f"--ramp_time={cfg.io_ramp_s}", "--readonly"]
    return argv


def planned_write_bytes(sc: Scenario, cfg: Config) -> int:
    return getattr(cfg, sc.params["io_size"]) if sc.writes else 0


def run_timeout(sc: Scenario, cfg: Config) -> float:
    if sc.family == "cpu":
        return cfg.cpu_duration_s + cfg.sysbench_timeout_margin_s
    if sc.family == "mem":
        return cfg.mem_duration_s + cfg.sysbench_timeout_margin_s
    ramp = 0 if sc.writes else cfg.io_ramp_s
    return cfg.io_runtime_s + ramp + cfg.fio_timeout_margin_s


def rlimit_cpu(sc: Scenario, cfg: Config, T: int) -> int:
    """RLIMIT_CPU counts CPU time of all threads of the process: scale by threads.
    fio runs with --thread (one process: main thread + one job thread)."""
    if sc.tool == "sysbench":
        dur = cfg.cpu_duration_s if sc.family == "cpu" else cfg.mem_duration_s
        return threads_for(sc, T) * (dur + cfg.sysbench_timeout_margin_s)
    return int(2 * run_timeout(sc, cfg))


# ---------------------------------------------------------------- parsers
class ParseError(ValueError):
    pass


def _f(pattern: str, text: str) -> float:
    m = re.search(pattern, text)
    if not m:
        raise ParseError(f"pattern not found: {pattern}")
    return float(m.group(1))


def parse_sysbench(sc: Scenario, out: str) -> dict:
    if sc.family == "cpu":
        return {"events_per_s": _f(r"events per second:\s*([\d.]+)", out),
                "latency_avg_ms": _f(r"\bavg:\s*([\d.]+)", out),
                "latency_p95_ms": _f(r"95th percentile:\s*([\d.]+)", out)}
    return {"throughput_mib_s": _f(r"MiB transferred \(([\d.]+) MiB/sec\)", out),
            "ops_per_s": _f(r"Total operations:\s*\d+\s*\(\s*([\d.]+) per second\)", out)}


def parse_fio(out: str, direction: str) -> dict:
    start = out.find("{")
    if start < 0:
        raise ParseError("no JSON in fio output")
    try:
        job = json.loads(out[start:])["jobs"][0]
    except (ValueError, KeyError, IndexError) as e:
        raise ParseError(f"invalid fio JSON: {type(e).__name__}") from None
    if job.get("error"):
        raise ParseError(f"fio job error code {job['error']}")
    d = job.get(direction)
    if not isinstance(d, dict):
        raise ParseError(f"no '{direction}' section")
    pct = (d.get("clat_ns") or {}).get("percentile") or {}
    try:
        return {"bandwidth_mib_s": d["bw_bytes"] / MIB, "iops": float(d["iops"]),
                "clat_p50_us": pct["50.000000"] / 1000, "clat_p99_us": pct["99.000000"] / 1000,
                "runtime_s": d["runtime"] / 1000, "io_bytes": int(d["io_bytes"])}
    except (KeyError, TypeError) as e:
        raise ParseError(f"missing fio field: {e}") from None
