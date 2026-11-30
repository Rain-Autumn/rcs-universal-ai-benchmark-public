"""Read-only environment inventory (milestone 1).

Every exported value is a fact (see model.py). Only an explicit allow-list of
fields is read: no host name, address, serial number, user name or machine ID
is ever collected, and the privacy pass in privacy.py redacts any that leak in.
"""

from __future__ import annotations

import json
import platform
import sys
import uuid
from datetime import datetime, timezone

from . import (INVENTORY_PROTOCOL_VERSION, INVENTORY_SCHEMA_ID,
               INVENTORY_SCHEMA_VERSION, __version__, privacy)
from .model import (DERIVED, FAILED, HEURISTIC, INCOMPATIBLE, SUCCESS,
                    UNAVAILABLE, UNLIMITED, fact, first_success, missing)
from .system import System

# CPU feature flags relevant to inference workloads (subset; full list not exported).
ISA_FLAGS = {
    # x86
    "sse4_2", "avx", "avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl",
    "avx512_vnni", "avx512_bf16", "avx512_fp16", "avx_vnni", "amx_tile", "amx_int8", "amx_bf16",
    # arm64
    "asimd", "asimdhp", "asimddp", "fphp", "sve", "sve2", "i8mm", "bf16",
}
PCI_VENDORS = {"0x10de": "NVIDIA", "0x1002": "AMD", "0x8086": "Intel", "0x1af4": "virtio",
               "0x1234": "QEMU/Bochs", "0x15ad": "VMware", "0x1414": "Microsoft"}

STATIC_LIMITATIONS = [
    "Snapshot at collection time: MemAvailable and since-boot counters change between runs.",
    "cgroup v1 hierarchies are not interpreted (reported as incompatible).",
    "cgroup CPU quota is a time-share limit; it does not imply dedicated physical cores.",
    "Virtualization indicators come from the guest kernel/firmware; providers can hide or "
    "genericize them. 'is_virtualized' is a heuristic, not a measurement.",
    "steal_ratio_since_boot is cumulative since boot; 0 can also mean the hypervisor does not "
    "report steal time.",
    "GPU details are reported for NVIDIA via nvidia-smi only; other GPUs appear only as DRM "
    "vendor IDs.",
    "Privacy redaction matches identifiers discoverable without root plus a generic MAC pattern; "
    "see execution.privacy for what was checked.",
]


# ---------------------------------------------------------------- parsers
def parse_kv_block(text: str, sep: str = ":") -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if sep in line:
            k, v = line.split(sep, 1)
            out.setdefault(k.strip(), v.strip())
    return out


def parse_cpuinfo(text: str) -> dict[str, str]:
    """Keys of the first processor block (identical across CPUs on servers),
    plus non-block lines such as ARM's trailing 'Hardware'."""
    blocks = [b for b in text.split("\n\n") if b.strip()]
    return parse_kv_block(blocks[0]) if blocks else {}


def parse_meminfo(text: str) -> dict[str, int]:
    out = {}
    for k, v in parse_kv_block(text).items():
        parts = v.split()
        if parts and parts[0].isdigit():
            mult = 1024 if len(parts) > 1 and parts[1] == "kB" else 1
            out[k] = int(parts[0]) * mult
    return out


def parse_os_release(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def parse_cpulist(text: str) -> set[int]:
    cpus: set[int] = set()
    for part in text.strip().split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            cpus.update(range(int(a), int(b) + 1))
        else:
            cpus.add(int(part))
    return cpus


def format_cpulist(cpus: set[int]) -> str:
    out, run = [], []
    for c in sorted(cpus):
        if run and c == run[-1] + 1:
            run.append(c)
            continue
        if run:
            out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
        run = [c]
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ",".join(out)


def flatten_lscpu(text: str) -> dict[str, str]:
    out: dict[str, str] = {}

    def walk(items):
        for it in items:
            field = str(it.get("field", "")).rstrip(":").strip()
            if field and it.get("data") is not None:
                out.setdefault(field, str(it["data"]))
            walk(it.get("children", []))

    walk(json.loads(text).get("lscpu", []))
    return out


# ---------------------------------------------------------------- helpers
class Source:
    """A parsed key/value source (file or command) with its failure reason."""

    def __init__(self, label: str, data: dict | None, status: str = SUCCESS,
                 reason: str | None = None):
        self.label, self.data, self.status, self.reason = label, data, status, reason

    def get(self, key: str, conv=None, unit: str | None = None) -> dict:
        src = f"{self.label}#{key}"
        if self.data is None:
            return missing(self.status, self.reason or "source unavailable", source=src, unit=unit)
        if key not in self.data or self.data[key] in ("", None):
            return missing(UNAVAILABLE, f"field '{key}' not present", source=src, unit=unit)
        v = self.data[key]
        if conv is not None:
            try:
                v = conv(v)
            except (TypeError, ValueError):
                return missing(FAILED, f"unparseable value for '{key}'", source=src, unit=unit)
        return fact(v, source=src, unit=unit)


def file_source(s: System, path: str, parser) -> Source:
    text, reason = s.read(path)
    if text is None:
        return Source(f"file:{path}", None, UNAVAILABLE, reason)
    try:
        return Source(f"file:{path}", parser(text))
    except (ValueError, KeyError):
        return Source(f"file:{path}", None, FAILED, "unparseable content")


def lscpu_source(s: System) -> Source:
    label = "command:lscpu -J"
    r = s.run(["lscpu", "-J"])
    if r.status != SUCCESS:
        return Source(label, None, r.status, r.reason)
    try:
        return Source(label, flatten_lscpu(r.stdout))
    except (ValueError, AttributeError):
        return Source(label, None, FAILED, "unparseable JSON output")


def _num(v: str) -> float:
    return float(v.replace(",", "."))


# ---------------------------------------------------------------- sections
def os_section(s: System) -> dict:
    rel = file_source(s, "/etc/os-release", parse_os_release)
    if rel.data is None:
        rel = file_source(s, "/usr/lib/os-release", parse_os_release)
    u = s.uname()
    if u is None:
        no_u = lambda k: missing(INCOMPATIBLE, f"uname not available on {sys.platform}",  # noqa: E731
                                 source=f"syscall:uname#{k}")
        kr, kv, arch = no_u("release"), no_u("version"), no_u("machine")
    else:
        kr = fact(u["release"], source="syscall:uname#release")
        kv = fact(u["version"], source="syscall:uname#version")
        arch = fact(u["machine"], source="syscall:uname#machine")
    libc_name, libc_ver = platform.libc_ver()
    libc = (fact(f"{libc_name} {libc_ver}", source="python:platform.libc_ver")
            if libc_name else missing(UNAVAILABLE, "libc not identified",
                                      source="python:platform.libc_ver"))
    return {
        "platform": fact(sys.platform, source="python:sys.platform"),
        "os_id": rel.get("ID"),
        "os_version_id": rel.get("VERSION_ID"),
        "os_pretty_name": rel.get("PRETTY_NAME"),
        "kernel_release": kr,
        "kernel_version": kv,
        "architecture": arch,
        "libc": libc,
        "python_version": fact(platform.python_version(), source="python:platform.python_version"),
        "python_implementation": fact(platform.python_implementation(),
                                      source="python:platform.python_implementation"),
    }


def cgroup_section(s: System) -> dict:
    names = ["version", "cpu_max_raw", "cpu_quota_cpus", "cpuset_cpus_effective",
             "memory_max", "memory_high", "pids_max"]
    units = {"cpu_quota_cpus": "cpu", "memory_max": "B", "memory_high": "B", "pids_max": "count"}
    text, reason = s.read("/proc/self/cgroup")
    if text is None:
        return {n: missing(UNAVAILABLE, f"/proc/self/cgroup: {reason}",
                           source="file:/proc/self/cgroup", unit=units.get(n)) for n in names}
    v2 = [ln[3:] for ln in text.splitlines() if ln.startswith("0::")]
    if not v2:
        return {n: missing(INCOMPATIBLE, "cgroup v1 hierarchy (not interpreted in this version)",
                           source="file:/proc/self/cgroup", unit=units.get(n)) for n in names}
    # Own cgroup and all ancestors. The path itself is never exported (it can
    # contain UIDs, session or container IDs).
    rel = v2[0].strip().strip("/")
    parts = rel.split("/") if rel else []
    levels = ["/sys/fs/cgroup/" + "/".join(parts[:i]) for i in range(len(parts), -1, -1)]
    levels = [lv.rstrip("/") for lv in levels]
    src = lambda f: f"file:/sys/fs/cgroup/<own cgroup and ancestors>/{f}"  # noqa: E731
    out = {"version": fact("2", source="file:/proc/self/cgroup")}

    leaf_cpu, _ = s.read(levels[0] + "/cpu.max")
    out["cpu_max_raw"] = (fact(leaf_cpu.strip(), source="file:/sys/fs/cgroup/<own cgroup>/cpu.max")
                          if leaf_cpu else missing(UNAVAILABLE, "cpu.max not present in own cgroup",
                                                   source="file:/sys/fs/cgroup/<own cgroup>/cpu.max"))

    def min_limit(fname: str, parse, unit: str | None, note: str | None = None):
        vals, found = [], 0
        for lv in levels:
            t, _ = s.read(f"{lv}/{fname}")
            if t is None:
                continue
            found += 1
            try:
                v = parse(t.strip())
            except (ValueError, IndexError, ZeroDivisionError):
                return missing(FAILED, f"unparseable {fname}", source=src(fname), unit=unit)
            if v is not None:
                vals.append(v)
        if not found:
            return missing(UNAVAILABLE, f"{fname} not found (controller not enabled or not "
                           "delegated)", source=src(fname), unit=unit)
        n = f"minimum over {found} cgroup level(s)"
        return fact(min(vals) if vals else UNLIMITED, source=src(fname), unit=unit,
                    kind=DERIVED, note=f"{n}; {note}" if note else n)

    def cpu_max(t):
        q, p = t.split()[:2]
        return None if q == "max" else int(q) / int(p)

    lim = lambda t: None if t == "max" else int(t)  # noqa: E731
    out["cpu_quota_cpus"] = min_limit("cpu.max", cpu_max, "cpu",
                                      "quota/period: CPU time share, not dedicated cores")
    cs, _ = s.read(levels[0] + "/cpuset.cpus.effective")
    out["cpuset_cpus_effective"] = (
        fact(cs.strip(), source="file:/sys/fs/cgroup/<own cgroup>/cpuset.cpus.effective")
        if cs and cs.strip() else
        missing(UNAVAILABLE, "cpuset.cpus.effective not present in own cgroup",
                source="file:/sys/fs/cgroup/<own cgroup>/cpuset.cpus.effective"))
    out["memory_max"] = min_limit("memory.max", lim, "B")
    out["memory_high"] = min_limit("memory.high", lim, "B")
    out["pids_max"] = min_limit("pids.max", lim, "count")
    return out


def cpu_section(s: System, cpuinfo: Source, lscpu: Source, cgroup: dict) -> dict:
    out = {
        "model_name": first_success(cpuinfo.get("model name"), lscpu.get("Model name")),
        "vendor_id": first_success(cpuinfo.get("vendor_id"), lscpu.get("Vendor ID"),
                                   cpuinfo.get("CPU implementer")),
        "family": first_success(cpuinfo.get("cpu family"), lscpu.get("CPU family")),
        "model": first_success(cpuinfo.get("model"), lscpu.get("Model")),
        "stepping": first_success(cpuinfo.get("stepping"), lscpu.get("Stepping")),
        "sockets": lscpu.get("Socket(s)", int, "count"),
        "cores_per_socket": lscpu.get("Core(s) per socket", int, "count"),
        "threads_per_core": lscpu.get("Thread(s) per core", int, "count"),
        "numa_nodes": lscpu.get("NUMA node(s)", int, "count"),
        "max_mhz": lscpu.get("CPU max MHz", _num, "MHz"),
        "l1d_cache": first_success(lscpu.get("L1d cache"), lscpu.get("L1d")),
        "l2_cache": first_success(lscpu.get("L2 cache"), lscpu.get("L2")),
        "l3_cache": first_success(lscpu.get("L3 cache"), lscpu.get("L3")),
    }
    flags = first_success(cpuinfo.get("flags"), cpuinfo.get("Features"))
    if flags["status"] == SUCCESS:
        present = sorted(set(flags["value"].split()) & ISA_FLAGS)
        out["isa_flags"] = fact(present, source=flags["source"],
                                note="subset of flags relevant to inference; full list not exported")
    else:
        out["isa_flags"] = flags

    online_src = "file:/sys/devices/system/cpu/online"
    text, reason = s.read("/sys/devices/system/cpu/online")
    online = None
    if text is None:
        out["logical_cpus_online"] = missing(UNAVAILABLE, reason, source=online_src, unit="count")
    else:
        try:
            online = parse_cpulist(text)
            out["logical_cpus_online"] = fact(len(online), source=online_src, unit="count")
        except ValueError:
            out["logical_cpus_online"] = missing(FAILED, "unparseable cpu list",
                                                 source=online_src, unit="count")

    aff = s.affinity()
    if aff is None:
        na = f"sched_getaffinity not available on {sys.platform}"
        out["affinity_cpus"] = missing(INCOMPATIBLE, na, source="syscall:sched_getaffinity",
                                       unit="count")
        out["affinity_list"] = missing(INCOMPATIBLE, na, source="syscall:sched_getaffinity")
    else:
        out["affinity_cpus"] = fact(len(aff), source="syscall:sched_getaffinity", unit="count")
        out["affinity_list"] = fact(format_cpulist(aff), source="syscall:sched_getaffinity")

    # Effective CPU budget = min(online, affinity, cgroup quota).
    candidates, used = [], []
    if online:
        candidates.append(len(online)); used.append("logical_cpus_online")
    if aff:
        candidates.append(len(aff)); used.append("affinity_cpus")
    q = cgroup["cpu_quota_cpus"]
    if q["status"] == SUCCESS and q["value"] != UNLIMITED:
        candidates.append(q["value"]); used.append("cgroup.cpu_quota_cpus")
    out["effective_cpus"] = (
        fact(min(candidates), source="derived:" + ",".join(used), unit="cpu", kind=DERIVED,
             note="min of available limits; a quota is CPU time share, not dedicated cores")
        if candidates else
        missing(UNAVAILABLE, "no CPU count or limit available", source="derived", unit="cpu",
                kind=DERIVED))
    return out


def memory_section(s: System, cgroup: dict) -> dict:
    mi = file_source(s, "/proc/meminfo", parse_meminfo)
    out = {
        "mem_total": mi.get("MemTotal", unit="B"),
        "mem_available": mi.get("MemAvailable", unit="B"),
        "swap_total": mi.get("SwapTotal", unit="B"),
        "hugepage_size": mi.get("Hugepagesize", unit="B"),
    }
    out["mem_available"]["note"] = "instantaneous value at collection time"
    r = s.rlimit_as()
    out["rlimit_as"] = (missing(INCOMPATIBLE, f"resource module not available on {sys.platform}",
                                source="syscall:getrlimit(RLIMIT_AS)", unit="B")
                        if r is None else
                        fact(r, source="syscall:getrlimit(RLIMIT_AS)", unit="B",
                             note="virtual address-space limit (soft), not resident memory"))
    cands, used = [], []
    if out["mem_total"]["status"] == SUCCESS:
        cands.append(out["mem_total"]["value"]); used.append("mem_total")
    m = cgroup["memory_max"]
    if m["status"] == SUCCESS and m["value"] != UNLIMITED:
        cands.append(m["value"]); used.append("cgroup.memory_max")
    out["effective_memory_limit"] = (
        fact(min(cands), source="derived:" + ",".join(used), unit="B", kind=DERIVED,
             note="min(MemTotal, cgroup memory.max)")
        if cands else
        missing(UNAVAILABLE, "no memory size or limit available", source="derived", unit="B",
                kind=DERIVED))
    return out


def virtualization_section(s: System, cpuinfo: Source, lscpu: Source) -> dict:
    out = {}
    r = s.run(["systemd-detect-virt"])
    src = "command:systemd-detect-virt"
    word = r.stdout.strip()
    # Exit code 1 with output "none" means: no virtualization detected.
    if r.status == SUCCESS or (r.returncode == 1 and word == "none"):
        out["systemd_detect_virt"] = (fact(word, source=src) if word
                                      else missing(FAILED, "empty output", source=src))
    else:
        out["systemd_detect_virt"] = missing(r.status, r.reason or "failed", source=src)

    flags = cpuinfo.get("flags")
    if flags["status"] == SUCCESS:
        out["cpu_hypervisor_flag"] = fact("hypervisor" in flags["value"].split(),
                                          source="file:/proc/cpuinfo#flags")
    elif cpuinfo.data is not None:
        out["cpu_hypervisor_flag"] = missing(INCOMPATIBLE, "x86 'flags' field not present "
                                             "(non-x86 CPU)", source="file:/proc/cpuinfo#flags")
    else:
        out["cpu_hypervisor_flag"] = flags
    out["lscpu_hypervisor_vendor"] = lscpu.get("Hypervisor vendor")
    out["lscpu_virtualization_type"] = lscpu.get("Virtualization type")
    for key in ("sys_vendor", "product_name"):  # world-readable; serials/UUIDs are never read
        path = f"/sys/class/dmi/id/{key}"
        t, reason = s.read(path)
        out[f"dmi_{key}"] = (fact(t.strip(), source=f"file:{path}") if t and t.strip()
                             else missing(UNAVAILABLE, reason or "empty", source=f"file:{path}"))

    t, reason = s.read("/proc/stat")
    src = "file:/proc/stat#cpu"
    line = next((ln for ln in (t or "").splitlines() if ln.startswith("cpu ")), None)
    if line is None:
        out["steal_ratio_since_boot"] = missing(UNAVAILABLE, reason or "aggregate cpu line absent",
                                                source=src, unit="ratio", kind=DERIVED)
    else:
        f = [int(x) for x in line.split()[1:]]
        total = sum(f[:8])  # user..steal; guest time is already included in user
        out["steal_ratio_since_boot"] = (
            fact(round(f[7] / total, 6), source=src, unit="ratio", kind=DERIVED,
                 note="steal/total jiffies since boot; not current contention")
            if len(f) >= 8 and total > 0 else
            missing(UNAVAILABLE, "steal field not reported by kernel", source=src,
                    unit="ratio", kind=DERIVED))

    indicators = []
    v = out["systemd_detect_virt"]
    if v["status"] == SUCCESS and v["value"] != "none":
        indicators.append(f"systemd-detect-virt={v['value']}")
    if out["cpu_hypervisor_flag"]["value"] is True:
        indicators.append("cpu hypervisor flag")
    if out["lscpu_hypervisor_vendor"]["status"] == SUCCESS:
        indicators.append("lscpu hypervisor vendor")
    checked = [k for k in ("systemd_detect_virt", "cpu_hypervisor_flag", "lscpu_hypervisor_vendor")
               if out[k]["status"] == SUCCESS]
    if indicators:
        out["is_virtualized"] = fact(True, source="heuristic:" + ",".join(checked), kind=HEURISTIC,
                                     note="indicators: " + "; ".join(indicators))
    elif checked:
        out["is_virtualized"] = fact(False, source="heuristic:" + ",".join(checked), kind=HEURISTIC,
                                     note="no indicator found; virtualization may be hidden")
    else:
        out["is_virtualized"] = missing(UNAVAILABLE, "no virtualization indicator readable",
                                        source="heuristic", kind=HEURISTIC)
    return out


def gpu_section(s: System) -> dict:
    out = {}
    src = "command:nvidia-smi --query-gpu"
    fields = ["name", "memory.total", "driver_version", "compute_cap"]
    r = s.run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"])
    if r.status == "failed":  # older drivers lack compute_cap
        fields = fields[:3]
        r = s.run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"])
    if r.status != SUCCESS:
        out["nvidia"] = missing(r.status, r.reason or "failed", source=src)
    else:
        gpus = []
        for line in r.stdout.strip().splitlines():
            vals = [v.strip() for v in line.split(",")]
            if len(vals) != len(fields):
                continue
            row = dict(zip(fields, vals))
            try:
                mem = int(float(row["memory.total"]) * 1024 * 1024)
            except ValueError:
                mem = None
            gpus.append({"name": row["name"], "memory_total_bytes": mem,
                         "driver_version": row["driver_version"],
                         "compute_capability": row.get("compute_cap")})
        out["nvidia"] = (fact(gpus, source=src, note="memory.total reported in MiB, converted to bytes")
                         if gpus else missing(FAILED, "no parseable GPU line", source=src))

    cards = [c for c in s.listdir("/sys/class/drm") if c.startswith("card") and "-" not in c]
    devs = []
    for c in cards:
        t, _ = s.read(f"/sys/class/drm/{c}/device/vendor")
        if t:
            vid = t.strip().lower()
            devs.append({"vendor_id": vid, "vendor": PCI_VENDORS.get(vid, "unknown")})
    out["drm_devices"] = (fact(devs, source="file:/sys/class/drm/card*/device/vendor")
                          if devs else missing(UNAVAILABLE, "no DRM card with a PCI vendor ID",
                                               source="file:/sys/class/drm/card*/device/vendor"))
    return out


def storage_section(s: System) -> dict:
    src = "file:/sys/block/*/{size,queue/rotational,removable}"
    devs = []
    for name in s.listdir("/sys/block"):
        if name.startswith(("loop", "ram")):
            continue
        size, _ = s.read(f"/sys/block/{name}/size")
        rot, _ = s.read(f"/sys/block/{name}/queue/rotational")
        rem, _ = s.read(f"/sys/block/{name}/removable")
        try:
            size_b = int(size) * 512 if size else None  # always 512-byte units
        except ValueError:
            size_b = None
        devs.append({"name": name, "size_bytes": size_b,
                     "rotational": None if rot is None else rot.strip() == "1",
                     "removable": None if rem is None else rem.strip() == "1"})
    return {"block_devices": fact(devs, source=src, note="loop and ram devices excluded")
            if devs else missing(UNAVAILABLE, "no block device listed in /sys/block", source=src)}


# ---------------------------------------------------------------- document
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def collect(system: System | None = None, campaign_id: str | None = None) -> dict:
    s = system or System()
    started = _now()
    cpuinfo = file_source(s, "/proc/cpuinfo", parse_cpuinfo)
    lscpu = lscpu_source(s)
    cgroup = cgroup_section(s)
    env = {
        "os": os_section(s),
        "cpu": cpu_section(s, cpuinfo, lscpu, cgroup),
        "memory": memory_section(s, cgroup),
        "cgroup": cgroup,
        "virtualization": virtualization_section(s, cpuinfo, lscpu),
        "gpu": gpu_section(s),
        "storage": storage_section(s),
    }
    limitations = list(STATIC_LIMITATIONS)
    if not sys.platform.startswith("linux") and s.root == "/":
        limitations.append(f"Collected on unsupported platform '{sys.platform}': most Linux "
                           "facts are unavailable.")
    euid = s.euid()
    if euid == 0:
        limitations.append("Run as root: not required; collection stays read-only and uses "
                           "the same allow-list.")
    doc = {
        "schema": INVENTORY_SCHEMA_ID,
        "schema_version": INVENTORY_SCHEMA_VERSION,
        "tool": {"name": "rcsbench", "version": __version__},
        "protocol": {"name": "inventory", "version": INVENTORY_PROTOCOL_VERSION},
        "campaign_id": campaign_id,
        "run_id": str(uuid.uuid4()),  # random (v4): carries no host information
        "started_at": started,
        "finished_at": None,
        "execution": {"euid_is_root": None if euid is None else euid == 0,
                      "command_timeout_s": s.timeout},
        "environment": env,
        "limitations": limitations,
    }
    doc, report = privacy.redact(doc, s)
    doc["execution"]["privacy"] = report
    doc["finished_at"] = _now()
    return doc
