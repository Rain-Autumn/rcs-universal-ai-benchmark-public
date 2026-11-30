"""`rcsbench doctor`: non-destructive environment diagnostic.

Checks what a benchmark needs and says what to do when something is missing. It never
installs, downloads or runs a model: the only processes started are the engine's
`--version`, `--help` and `--list-devices` (and the vendor GPU tools used by the inventory).

Statuses: ok, warn (works with a limitation), fail (a benchmark cannot run), info.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import sys

from . import __version__, accel
from .executor import Limits, ProcessExecutor
from .model import SUCCESS

#: llama.cpp builds actually used for real validation runs (see README, validation/).
VALIDATED_ENGINES = {"1715275": "llama.cpp v1.1.0 (CPU: Hugging Face CPU Basic; CUDA: RTX 4060 Laptop, WSL2)"}
REQUIRED_BENCH_FLAGS = ("-m", "-p", "-n", "-t", "-r", "-ngl", "-dev", "-o", "-v", "--list-devices", "--no-warmup")
VERSION_RE = re.compile(r"version:\s*(?P<version>\S+)\s*\(build\s*(?P<build>\d+),\s*commit\s*(?P<commit>[0-9a-f]+)\)")
INSTALL_HINT = ("run `rcsbench setup` (finds engines, proposes the stable llama.cpp release and installs it only "
                "with your consent), or build llama.cpp yourself (docs/QUICKSTART.md) and pass --engine PATH")


def _check(cid, status, detail, hint=None):
    return {"id": cid, "status": status, "detail": detail, "hint": hint}


def parse_engine_version(text: str) -> dict | None:
    m = VERSION_RE.search(text or "")
    return m.groupdict() if m else None


def missing_flags(help_text: str) -> list[str]:
    return [f for f in REQUIRED_BENCH_FLAGS if not re.search(rf"(^|[\s,]){re.escape(f)}([\s,]|$)", help_text, re.M)]


def run(system, executor=None, engine: str | None = None, smoke: str | None = None,
        models_dir: str | None = None) -> dict:
    from .adaptive import cpu_threads, load_catalog, ram_envelope
    linux = sys.platform.startswith("linux")
    checks = []
    py = sys.version_info
    checks.append(_check("python", "ok" if py >= (3, 11) else "fail", f"Python {platform.python_version()}",
                         None if py >= (3, 11) else "Python 3.11 or newer is required"))
    ver, _ = system.read("/proc/version")
    wsl = "microsoft" in (ver or "").lower()
    if linux:
        checks.append(_check("platform", "ok", f"Linux {platform.release()} {platform.machine()}"
                             + (" (WSL2)" if wsl else "")))
    else:
        checks.append(_check("platform", "warn", f"{sys.platform} {platform.machine()}",
                             "benchmarks (run, infer, probe) need Linux or WSL2; here only inventory, validate "
                             "and --dry-run work"))
    try:
        cat, _ = load_catalog()
        checks.append(_check("package", "ok", f"rcsbench {__version__}; catalog {cat['catalog_id']} "
                             f"v{cat['catalog_version']} ({len(cat['models'])} models)"))
    except Exception as e:  # noqa: BLE001 - reported, not raised
        cat = None
        checks.append(_check("package", "fail", f"rcsbench {__version__}: bundled data unreadable ({e})",
                             "reinstall the package"))
    try:
        import jsonschema  # noqa: F401
        checks.append(_check("jsonschema", "info", "jsonschema installed (optional reference validator)"))
    except ImportError:
        checks.append(_check("jsonschema", "info", "jsonschema not installed (optional; the built-in validator is used)"))

    cpu = cpu_threads(system, 64)
    checks.append(_check("cpu", "ok", f"usable threads {cpu['threads']} (cgroup quota {cpu['cgroup_quota_cpus']}, "
                                      f"affinity {cpu['affinity_cpus']})"))
    if cat:
        ram = ram_envelope(system, cat["reserves"])
        gib = 2 ** 30
        if ram["status"] != SUCCESS:
            checks.append(_check("memory", "warn" if not linux else "fail", f"memory not readable: {ram['reason']}",
                                 "the adaptive profile excludes every model without memory information"))
        else:
            checks.append(_check("memory", "ok" if ram["usable_bytes"] > 0 else "warn",
                                 f"available {ram['available_bytes'] / gib:.1f} GiB ({ram['basis'].split(' - ')[0]}), "
                                 f"usable after reserves {ram['usable_bytes'] / gib:.1f} GiB",
                                 None if ram["usable_bytes"] > 0 else "no model fits the safety envelope"))
    where = models_dir or os.getcwd()
    try:
        free = shutil.disk_usage(where).free
        checks.append(_check("disk", "ok" if free > 2 * 2 ** 30 else "warn",
                             f"free disk {free / 2 ** 30:.1f} GiB at {'--models-dir' if models_dir else 'current directory'}",
                             None if free > 2 * 2 ** 30 else "less than 2 GiB free: downloads will be refused"))
    except OSError as e:
        checks.append(_check("disk", "warn", f"free disk unknown ({e.strerror})"))

    det = accel.detect_gpus(system) if linux else {"gpus": [], "device_nodes": {}, "notes": []}
    for g in det["gpus"]:
        vram = "unknown" if g["vram_total_bytes"] is None else f"{g['vram_total_bytes'] / 2 ** 30:.1f} GiB"
        checks.append(_check("gpu", "info", f"{g['vendor']} {g['name']}, VRAM {vram}, driver {g['driver']} "
                                            f"({g['source']})"))
    if not linux:
        checks.append(_check("gpu", "info", f"GPU detection not run on {sys.platform} (Linux/WSL2 only)"))
    elif not det["gpus"]:
        checks.append(_check("gpu", "info", "no GPU reported by nvidia-smi or amdgpu sysfs"))
    nodes = [p for p, ok in det["device_nodes"].items() if ok]
    checks.append(_check("gpu_access", "info", "device nodes: " + (", ".join(nodes) or "none")))

    engine = engine or shutil.which("llama-bench")
    devices = []
    if not engine:
        checks.append(_check("engine", "fail", "llama-bench not found (no --engine, not in PATH)", INSTALL_HINT))
    elif not (os.path.isfile(engine) and os.access(engine, os.X_OK)):
        checks.append(_check("engine", "fail", f"{os.path.basename(engine)}: not found or not executable", INSTALL_HINT))
    elif not linux:
        checks.append(_check("engine", "warn", f"{os.path.basename(engine)} found; not executed on {sys.platform}",
                             "run rcsbench doctor under Linux or WSL2"))
    else:
        ex = executor or ProcessExecutor()
        r = ex.run([engine, "--version"], Limits(cpu_seconds=30), 30)
        text = (r.stdout or "") + (r.extra or {}).get("stderr", "")
        v = parse_engine_version(text) if r.status == SUCCESS else None
        if v is None:
            checks.append(_check("engine", "fail", f"{os.path.basename(engine)} --version failed or unrecognised "
                                                   f"({r.reason or 'no version line'})", INSTALL_HINT))
        else:
            known = VALIDATED_ENGINES.get(v["commit"][:7])
            checks.append(_check("engine", "ok" if known else "warn",
                                 f"llama.cpp {v['version']} build {v['build']} commit {v['commit']}",
                                 None if known else "this build was not used for rcsbench's real validation runs; "
                                                    "results are recorded with its commit (validated: commit 1715275)"))
            h = ex.run([engine, "--help"], Limits(cpu_seconds=30), 30)
            miss = missing_flags((h.stdout or "") + (h.extra or {}).get("stderr", ""))
            checks.append(_check("engine_flags", "ok" if not miss else "fail",
                                 "required llama-bench options present" if not miss else f"missing options: {' '.join(miss)}",
                                 None if not miss else "use llama.cpp v1.1.0 or a compatible newer build"))
            d = ex.run([engine, "--list-devices"], Limits(cpu_seconds=60), 60)
            devices = accel.parse_list_devices(d.stdout) if d.status == SUCCESS else []
            backends = sorted({x["backend"] for x in devices})
            checks.append(_check("backends", "ok", "CPU" + "".join(
                f", {b.upper()} ({', '.join(x['name'] for x in devices if x['backend'] == b)})" for b in backends)))
            vendors = {g["vendor"] for g in det["gpus"]}
            if vendors and not devices:
                checks.append(_check("gpu_backend", "warn", f"{'/'.join(sorted(vendors))} GPU present but the engine "
                                                            "exposes no GPU device: benchmarks will run on CPU",
                                     "build llama.cpp with -DGGML_CUDA=ON (NVIDIA) or -DGGML_HIP=ON / "
                                     "-DGGML_VULKAN=ON (AMD); see docs/QUICKSTART.md"))
    if engine:
        checks.append(_engine_origin(engine))
    smoke = smoke or (os.path.join(os.path.dirname(engine), "llama-simple") if engine else None)
    if smoke and os.path.isfile(smoke) and os.access(smoke, os.X_OK):
        checks.append(_check("smoke_engine", "ok", "llama-simple found (end-to-end text check available)"))
    else:
        checks.append(_check("smoke_engine", "info", "llama-simple not found (optional end-to-end text check)"))
    fails = [c for c in checks if c["status"] == "fail"]
    return {"schema": "rcsbench.doctor", "tool_version": __version__, "ready": int(not fails),
            "ready_for": ("CPU" + "".join(f" + {b.upper()}" for b in sorted({x['backend'] for x in devices})))
            if not fails else None,
            "checks": checks, "actions": "none: nothing installed, downloaded or benchmarked"}


def _engine_origin(engine: str) -> dict:
    """Managed by `rcsbench setup` (with its build record) or external."""
    from .engine_setup import is_managed, managed_root, read_manifest
    root = managed_root()
    if not is_managed(engine, root):
        return _check("engine_origin", "info", "external engine (not managed by rcsbench setup)")
    man = read_manifest(os.path.dirname(os.path.dirname(os.path.abspath(engine)))) or {}
    detail = (f"managed by rcsbench setup: llama.cpp {man.get('tag', '?')} ({man.get('backend', '?')}), "
              f"commit {str(man.get('commit', '?'))[:7]}, built {man.get('built_at', '?')}")
    if man.get("status") == "validated_revision":
        return _check("engine_origin", "ok", detail + " - the revision validated by RCS")
    return _check("engine_origin", "warn", detail + " - installed and checked, not yet validated by RCS",
                  "results stay valid and record the engine commit; compare with the validated revision "
                  "(rcsbench setup --version v1.1.0) before drawing conclusions across versions")


def render(rep: dict) -> str:
    mark = {"ok": "ok  ", "warn": "WARN", "fail": "FAIL", "info": "info"}
    lines = [f"rcsbench doctor (rcsbench {rep['tool_version']})"]
    for c in rep["checks"]:
        lines.append(f"  [{mark[c['status']]}] {c['id']:<13} {c['detail']}")
        if c["hint"]:
            lines.append(f"         {'':<13} -> {c['hint']}")
    lines.append(f"ready: {rep['ready']}" + (f" ({rep['ready_for']})" if rep["ready_for"] else
                                             " (fix the FAIL lines above)"))
    return "\n".join(lines) + "\n"
