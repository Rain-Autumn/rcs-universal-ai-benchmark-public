"""Adaptive probe profile (`rcsbench probe --profile auto`).

Builds a probe manifest from a versioned model catalog and the resources actually available:
CPU quota, RAM (cgroup-aware), GPU backend and free VRAM. Conservative by design: reserves are
subtracted first, every model is admitted only if its estimated need fits, the profile grid caps
the number of models and the time budget, and nothing larger is tried to provoke an
out-of-memory. The probe re-checks every model just before running it.

Thresholds in the catalog are heuristics, recorded with the plan; they are not capacity limits.
"""
from __future__ import annotations

import hashlib
import json
import math
import os

from . import accel
from .executor import Limits
from .inference import memory_state
from .model import SUCCESS
from .runner import ConfigError

CATALOG_SCHEMA_ID = "rcsbench.model-catalog"
CATALOG_SCHEMA_FILE = "model-catalog-1.0.0.schema.json"
DEFAULT_CATALOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "catalog", "default-catalog.json")


def load_catalog(path: str | None = None) -> tuple[dict, str]:
    from .validate import check_schema, load_schema
    path = path or DEFAULT_CATALOG
    with open(path, "rb") as f:
        raw = f.read()
    try:
        cat = json.loads(raw)
    except ValueError as e:
        raise ConfigError(f"catalog is not valid JSON: {e}") from None
    if not isinstance(cat, dict) or cat.get("schema") != CATALOG_SCHEMA_ID:
        raise ConfigError(f"catalog: 'schema' must be {CATALOG_SCHEMA_ID}")
    errs = check_schema(cat, load_schema(CATALOG_SCHEMA_FILE))
    ids = [m["id"] for m in cat.get("models", [])]
    if not errs and (not cat["profiles"] or not cat["models"]):
        errs.append("$.profiles and $.models must not be empty")
    if not errs and max(cat["reserves"]["ram_fraction"], cat["reserves"]["vram_fraction"]) > 0.9:
        errs.append("$.reserves: fractions must be <= 0.9")
    if not errs and cat["reference_model"] not in ids:
        errs.append("$.reference_model is not in $.models")
    if not errs and len(set(ids)) != len(ids):
        errs.append("$.models: duplicated id")
    if not errs and any(i.startswith(".") for i in ids):
        errs.append("$.models: an id must not start with '.' (it names a directory)")
    if errs:
        raise ConfigError("invalid catalog: " + "; ".join(errs[:5]))
    return cat, hashlib.sha256(raw).hexdigest()


def cpu_threads(system, cap: int) -> dict:
    """Threads from min(cgroup CPU quota, affinity, catalog cap); never above the quota."""
    from .inventory import cgroup_section
    q = cgroup_section(system)["cpu_quota_cpus"]
    quota = q["value"] if q["status"] == SUCCESS and isinstance(q["value"], (int, float)) else None
    aff = system.affinity()
    affinity = len(aff) if aff else None
    bounds = [cap]
    if quota:
        bounds.append(max(1, math.floor(quota)))
    if affinity or os.cpu_count():
        bounds.append(affinity or os.cpu_count())
    threads = max(1, min(bounds))
    return {"threads": threads, "cgroup_quota_cpus": quota, "affinity_cpus": affinity,
            "cap": cap, "basis": "min(floor(cgroup cpu quota), affinity, catalog max_threads)"}


def _host_total(system):
    from .inventory import parse_meminfo
    mi, _ = system.read("/proc/meminfo")
    try:
        return parse_meminfo(mi).get("MemTotal") if mi else None
    except ValueError:
        return None


def ram_envelope(system, res: dict) -> dict:
    st = memory_state(system)
    if st["cgroup_max_bytes"] is not None:
        total = st["cgroup_max_bytes"]
        avail = st["cgroup_available_bytes"] if st["cgroup_available_bytes"] is not None else total
        basis = "cgroup memory.max - memory.current"
    else:
        total, avail, basis = _host_total(system), st["host_mem_available_bytes"], "host MemAvailable"
    if avail is None:
        return {"status": "unavailable", "reason": "no cgroup limit and no /proc/meminfo", "usable_bytes": 0,
                "total_bytes": total, "available_bytes": None, "reserve_bytes": None, "basis": None}
    reserve = max(res["ram_bytes"], int(res["ram_fraction"] * (total or avail)))
    return {"status": "success", "reason": None, "total_bytes": total, "available_bytes": avail,
            "reserve_bytes": reserve, "usable_bytes": max(0, avail - reserve - res["memory_margin_bytes"]),
            "basis": f"{basis} - max(ram_bytes, ram_fraction x total) - memory_margin"}


def vram_envelope(device: dict | None, res: dict) -> dict | None:
    if not device:
        return None
    total, free = device.get("total_bytes"), device.get("free_bytes")
    if total is None or free is None:
        return {"status": "unavailable", "reason": "engine did not report VRAM for the device",
                "usable_bytes": 0, "total_bytes": total, "free_bytes": free, "reserve_bytes": None}
    reserve = max(res["vram_bytes"], int(res["vram_fraction"] * total))
    return {"status": "success", "reason": None, "total_bytes": total, "free_bytes": free,
            "reserve_bytes": reserve, "usable_bytes": max(0, free - reserve),
            "basis": "engine-reported free VRAM - max(vram_bytes, vram_fraction x total)"}


def model_need(m: dict, ctx: int, res: dict) -> dict:
    d = m["dims"]
    files = sum(f["size_bytes"] for f in m["files"])
    kv = accel.kv_cache_bytes({"layers": d["layers"], "kv_heads": d["kv_heads"],
                               "head_dim_k": d["head_dim"], "head_dim_v": d["head_dim"]}, ctx)
    return {"files_bytes": files, "shards": len(m["files"]), "kv_cache_bytes": kv,
            "backend_overhead_bytes": res["backend_overhead_bytes"],
            "total_bytes": files + kv + res["backend_overhead_bytes"],
            "basis": "sum of GGUF files (all shards) + KV cache f16 for n_prompt+n_gen + backend overhead"}


def _present(m: dict, models_dir: str | None) -> bool:
    return bool(models_dir) and all(
        os.path.isfile(os.path.join(models_dir, f["name"]))
        and os.path.getsize(os.path.join(models_dir, f["name"])) == f["size_bytes"] for f in m["files"])


def build(system, executor, catalog: dict, catalog_sha: str, engine: str, smoke: str | None = None,
          backend: str = "auto", models_dir: str | None = None, allow_downloads: bool = False,
          download_dir: str | None = None) -> tuple[dict, dict]:
    """Return (manifest, adaptive record). Runs no inference and downloads nothing: the only
    process started is `<engine> --list-devices` when a GPU backend is requested."""
    if allow_downloads and not download_dir:
        raise ConfigError("--download-dir is required with --allow-downloads")
    for k, v in (("--engine", engine), ("--smoke-engine", smoke), ("--models-dir", models_dir),
                 ("--download-dir", download_dir)):
        if v is not None and not os.path.isabs(v):
            raise ConfigError(f"{k} must be an absolute path")
    proto, res = catalog["protocol"], catalog["reserves"]
    cpu = cpu_threads(system, proto["max_threads"])
    ram = ram_envelope(system, res)
    devices, dev_status = [], None
    if backend != "cpu":
        r = executor.run([engine, "--list-devices"], Limits(cpu_seconds=60), 60)
        dev_status = r.status
        devices = accel.parse_list_devices(r.stdout) if r.status == SUCCESS else []
    sel = accel.select_backend(backend, devices, None) if backend != "cpu" else \
        {"selected": "cpu", "device": None, "fallback": 0, "reason": None}
    if sel["selected"] is None:
        raise ConfigError(f"backend {backend} unavailable: {sel['reason']}")
    gpu = sel["selected"] != "cpu"
    vram = vram_envelope(sel["device"], res) if gpu else None
    usable = vram["usable_bytes"] if gpu else ram["usable_bytes"]
    profile = max((p for p in catalog["profiles"] if usable >= p["min_usable_bytes"]),
                  key=lambda p: p["min_usable_bytes"], default=None) if usable > 0 else None
    ctx = proto["n_prompt"] + proto["n_gen"]
    cands = []
    for m in sorted(catalog["models"], key=lambda m: (sum(f["size_bytes"] for f in m["files"]), m["id"])):
        need = model_need(m, ctx, res)
        c = {"id": m["id"], "parameters_b": m["parameters_b"], "quantization": m["quantization"],
             "license": m["license"], "reference": int(m["id"] == catalog["reference_model"]), "need": need,
             "files_present": int(_present(m, models_dir)), "decision": "candidate", "reason": None}
        # A GPU placement keeps the weights in VRAM; host RAM still holds the process and
        # buffers, so the RAM check uses the overhead only (conservative: margin kept).
        ram_need = res["backend_overhead_bytes"] if gpu else need["total_bytes"]
        if gpu and need["total_bytes"] > usable:
            c.update(decision="excluded", reason=f"need {need['total_bytes']} B > usable VRAM {usable} B "
                                                 "(no partial offload in the auto profile)")
        elif ram_need > ram["usable_bytes"]:
            c.update(decision="excluded", reason=f"need {ram_need} B > usable RAM {ram['usable_bytes']} B")
        elif not c["files_present"] and not allow_downloads:
            c.update(decision="excluded", reason="files not present in --models-dir and downloads not authorized")
        cands.append(c)
    adm = [c for c in cands if c["decision"] == "candidate"]
    chosen = []
    if profile and adm:
        ref = [c for c in adm if c["reference"]]
        rest = sorted((c for c in adm if not c["reference"]), key=lambda c: -c["need"]["total_bytes"])
        chosen = (ref + rest)[:profile["max_models"]]
    for c in adm:
        if c in chosen:
            c["decision"] = "selected"
        else:
            c.update(decision="excluded", reason=f"profile {profile['name'] if profile else None} caps the "
                                                 f"number of models at {profile['max_models'] if profile else 0}")
    ids = {c["id"] for c in chosen}
    lim = {"global_budget_s": profile["global_budget_s"] if profile else 0, "max_threads": cpu["threads"],
           "memory_margin_bytes": res["memory_margin_bytes"], "disk_margin_bytes": res["disk_margin_bytes"],
           "stop_on": ["out_of_memory", "gpu_offload_not_verified"],
           "vram_reserve_bytes": res["vram_bytes"], "vram_reserve_fraction": res["vram_fraction"],
           "backend_overhead_bytes": res["backend_overhead_bytes"]}
    models = []
    for m in catalog["models"]:
        if m["id"] not in ids:
            continue
        present = _present(m, models_dir)
        models.append({"id": m["id"], "parameters_b": m["parameters_b"], "quantization": m["quantization"],
                       "license": m["license"], "local_dir": models_dir if present else None,
                       "url_base": m["url_base"], "timeout_s": m["timeout_s"], "files": m["files"],
                       "dims": m["dims"]})
    models.sort(key=lambda m: sum(f["size_bytes"] for f in m["files"]))
    man = {"schema": "rcsbench.probe-manifest", "schema_version": "1.1.0",
           "description": f"Generated by rcsbench probe --profile auto from catalog "
                          f"{catalog['catalog_id']} v{catalog['catalog_version']}",
           "probe_id": f"auto-{profile['name'] if profile else 'none'}-{sel['selected']}",
           "engine": {"bench": engine, "smoke": smoke},
           "inference": {"threads": cpu["threads"], "n_prompt": proto["n_prompt"], "n_gen": proto["n_gen"],
                         "repetitions": proto["repetitions"], "timeout_s": 600, "backend": sel["selected"],
                         "gpu_layers": None, "device": sel["device"]["name"] if gpu else None},
           "limits": lim, "thresholds": {"min_pp_tokens_per_s": None, "min_tg_tokens_per_s": None},
           "downloads": {"allowed": bool(allow_downloads), "dir": download_dir, "delete_after": True},
           "models": models}
    record = {"profile": profile["name"] if profile else None, "profile_rule": catalog["profiles_note"],
              "profiles": catalog["profiles"], "catalog": {"id": catalog["catalog_id"],
              "version": catalog["catalog_version"], "sha256": catalog_sha},
              "reference_model": catalog["reference_model"], "reference_protocol": proto,
              "backend": {"requested": backend, "selected": sel["selected"], "fallback": sel["fallback"],
                          "reason": sel["reason"], "device": sel["device"], "engine_devices": devices,
                          "engine_devices_status": dev_status},
              "cpu": cpu, "ram": ram, "vram": vram, "reserves": res, "usable_bytes": usable,
              "usable_basis": "usable VRAM" if gpu else "usable RAM",
              "candidates": cands, "selected": [m["id"] for m in models],
              "no_admissible_model": int(not models),
              "downloads_allowed": int(bool(allow_downloads)),
              "heuristics": "profile thresholds, reserves and overhead are conservative heuristics, not measured "
                            "limits; each model is re-checked before it runs; no model is tried beyond its "
                            "estimate to provoke an out-of-memory"}
    return man, record
