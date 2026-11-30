"""Automated LLM limit search (`rcsbench probe`).

Runs `rcsbench infer` once per model of a manifest, in the manifest order, each in its own
subprocess (isolated peak-RSS accounting and crashes). For every model: pre-validation
(files, threads, memory estimate, disk, time budget) -> optional download (only if the
manifest allows it) with SHA-256 check -> real inference -> classification. Results are
written after every model; the summary is computed only from observations.

Statuses per model:
- succeeded: the model was loaded and both pp and tg completed (outcome.inference_ok=1);
- failed: an inference was attempted and did not complete (observed failure);
- not_tested: never attempted (pre-validation, policy stop, download, refused by infer's
  own pre-checks) - an exclusion, not an observed failure;
- interrupted: stopped by the user while running.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import sys
import threading
import time
import urllib.request
import uuid

from . import (PROBE_MANIFEST_SCHEMA_ID, PROBE_SCHEMA_ID,
               PROBE_SCHEMA_VERSION, __version__, privacy)
from .executor import Limits, ProcessExecutor
from . import accel
from .inference import memory_decision, memory_state
from .inventory import _now, collect
from .model import SUCCESS
from .runner import ConfigError, Interrupted
from .system import System

SMOKE_TIMEOUT_S = 120          # rcsbench infer's smoke timeout (fixed)
INFER_OVERHEAD_S = 120         # hashing, startup, writing: hard guard beyond the timeouts
SAMPLING_INTERVAL_S = 0.5
DEFAULT_RATE = 50e6            # bytes/s assumed for download time estimates only
RESOURCE_FAILURES = {"out_of_memory", "timeout", "infer_timeout", "safety_stop"}
EXIT_INFER_INTERRUPTED = 130   # rcsbench infer: interrupted, partial document written
NOT_TESTED_FROM_INFER = {"backend_unavailable", "insufficient_vram",
                         "model_missing", "insufficient_resources", "time_budget_exhausted",
                         "engine_missing", "engine_incompatible", "model_invalid"}
LIMITATIONS = [
    "Each result concerns only the exact GGUF files tested; untested sizes or quantizations "
    "are not inferred, and the largest model tested is not the server's maximum.",
    "not_tested entries are exclusions decided before any inference (estimates, policy, "
    "missing files); they are not observed failures.",
    "Memory estimates used for pre-validation (file size + margin) are predictions; observed "
    "memory is the engine peak RSS and the sampled cgroup memory.current (whole cgroup, "
    "includes page cache and other processes, sampled every 0.5 s).",
    "Stopping after a failure (limits.stop_on) is a safety policy, not a capacity conclusion.",
    "Performance thresholds come from the manifest; they are user choices, not hardware limits.",
]


def load_manifest(path: str) -> tuple[dict, str]:
    from .validate import check_schema, load_schema
    with open(path, "rb") as f:
        raw = f.read()
    try:
        man = json.loads(raw)
    except ValueError as e:
        raise ConfigError(f"manifest is not valid JSON: {e}") from None
    if not isinstance(man, dict) or man.get("schema") != PROBE_MANIFEST_SCHEMA_ID:
        raise ConfigError(f"manifest: 'schema' must be {PROBE_MANIFEST_SCHEMA_ID}")
    from .validate import PROBE_MANIFEST_SCHEMA_FILES
    name = PROBE_MANIFEST_SCHEMA_FILES.get(man.get("schema_version"))
    if name is None:
        raise ConfigError(f"manifest: unsupported schema_version {man.get('schema_version')!r}")
    errs = check_schema(man, load_schema(name))
    errs = errs or manifest_rules(man)  # rules read fields the schema guarantees
    if errs:
        raise ConfigError("invalid manifest: " + "; ".join(errs[:5]))
    return man, hashlib.sha256(raw).hexdigest()


def manifest_rules(man: dict) -> list[str]:
    errs, ids = [], set()
    for i, m in enumerate(man.get("models", [])):
        if m["id"] in ids:
            errs.append(f"$.models[{i}].id duplicated: {m['id']}")
        if unsafe_id(m["id"]):
            errs.append(f"$.models[{i}].id must not start with '.' (it names a directory): {m['id']!r}")
        ids.add(m["id"])
        if not m["files"]:
            errs.append(f"$.models[{i}].files is empty")
        if m.get("local_dir") and not os.path.isabs(m["local_dir"]):
            errs.append(f"$.models[{i}].local_dir must be absolute")
        if not m.get("local_dir") and not m.get("url_base"):
            errs.append(f"$.models[{i}]: local_dir or url_base is required")
    for key, val in (("engine.bench", man["engine"]["bench"]), ("engine.smoke", man["engine"].get("smoke")),
                     ("downloads.dir", man["downloads"].get("dir"))):
        if val is not None and not os.path.isabs(val):
            errs.append(f"$.{key} must be an absolute path")
    inf = man["inference"]
    if inf.get("backend", "cpu") != "cpu" and inf.get("gpu_layers") == 0:
        errs.append("$.inference.gpu_layers 0 offloads nothing: not a GPU run (use backend cpu)")
    if man["inference"]["threads"] > man["limits"]["max_threads"]:
        errs.append("$.inference.threads exceeds $.limits.max_threads")
    d = man["downloads"]
    if d["allowed"] and not d.get("dir"):
        errs.append("$.downloads.dir is required when downloads are allowed")
    return errs


def infer_command(python: str) -> list[str]:
    """Command that runs `rcsbench infer` from this very rcsbench copy, independently of the
    child environment (the executor passes a minimal environment, without PYTHONPATH)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    boot = ("import sys; sys.path.insert(0, sys.argv.pop(1)); "
            "from rcsbench.cli import main; sys.exit(main(sys.argv[1:]))")
    return [python, "-c", boot, root, "infer"]


def _safe(s: str) -> str:
    """A single, harmless path component: never '.', '..' or a hidden name."""
    out = re.sub(r"[^A-Za-z0-9._-]", "_", s)[:40]
    return "_" + out if not out or out.startswith(".") else out


def unsafe_id(mid: str) -> bool:
    """Model ids become directory names: refuse '.', '..' and names starting with a dot."""
    return mid.startswith(".")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


class DownloadTooLarge(OSError):
    pass


def default_fetch(url: str, dst: str, max_bytes: int | None = None) -> None:
    """Stream `url` to `dst`; stop as soon as more than `max_bytes` arrive (the expected size
    from the manifest), so a wrong or hostile server cannot fill the disk before the SHA-256
    check rejects the file."""
    done = 0
    with urllib.request.urlopen(url, timeout=60) as r, open(dst, "wb") as f:
        while chunk := r.read(1 << 22):
            done += len(chunk)
            if max_bytes is not None and done > max_bytes:
                raise DownloadTooLarge(f"server sent more than the expected {max_bytes} bytes")
            f.write(chunk)


class Probe:
    def __init__(self, manifest: dict, manifest_sha256: str, output_dir: str,
                 system: System | None = None, executor=None, fetch=default_fetch,
                 clock=time.monotonic, inventory: dict | None = None, python=sys.executable):
        self.man, self.man_sha = manifest, manifest_sha256
        self.out = os.path.abspath(output_dir)
        self.system = system or System()
        self.executor = executor or ProcessExecutor()
        self.fetch, self.clock, self.inventory, self.python = fetch, clock, inventory, python
        self.run_id = str(uuid.uuid4())
        self.adaptive = None  # set by the adaptive profile (rcsbench probe --profile auto)
        self.user_interrupted = False
        self.budget_exhausted = False
        self.current = None
        self.error = None  # unexpected exception during run(): recorded, then raised again

    # ----- environment
    def _cgroup_path(self, name):
        t, _ = self.system.read("/proc/self/cgroup")
        v2 = [ln[3:].strip().strip("/") for ln in (t or "").splitlines() if ln.startswith("0::")]
        if not v2:
            return None
        return f"/sys/fs/cgroup/{v2[0]}/{name}" if v2[0] else f"/sys/fs/cgroup/{name}"

    def _read_int(self, name):
        p = self._cgroup_path(name)
        t, _ = self.system.read(p) if p else (None, None)
        try:
            return int(t.strip()) if t and t.strip() != "max" else None
        except ValueError:
            return None

    def _scrub(self, text):
        """Replace configured local paths in messages by placeholders."""
        if not text:
            return text
        pairs = [(self.man["downloads"].get("dir"), "<downloads-dir>"), (self.out, "<output-dir>")]
        pairs += [(m.get("local_dir"), "<local-dir>") for m in self.man["models"]]
        for path, ph in sorted((x for x in pairs if x[0] and len(x[0]) > 1), key=lambda x: -len(x[0])):
            text = text.replace(path, ph)
        return text

    # ----- per-model steps
    def _download_dir(self, m) -> str:
        """Per-model download directory, always strictly inside downloads.dir (checked, so that
        neither a download nor the cleanup can reach outside it)."""
        root = self.man["downloads"].get("dir") or ""
        sub = os.path.join(root, _safe(m["id"]))
        # resolved forms only for the check: the configured form is what the privacy pass
        # replaces in messages (Windows short names, symlinks)
        if os.path.dirname(os.path.realpath(sub)) != os.path.realpath(root):
            raise ConfigError(f"model {m['id']!r}: download directory outside downloads.dir")
        return sub

    def _paths(self, m):
        base = m.get("local_dir") or self._download_dir(m)
        return [os.path.join(base, f["name"]) for f in m["files"]]

    def placement(self, m) -> dict:
        """Backend/device for this model, re-read before each model (free VRAM changes)."""
        inf, lim = self.man["inference"], self.man["limits"]
        backend = inf.get("backend", "cpu")
        pl = {"requested": backend, "selected": "cpu" if backend == "cpu" else None, "device": None,
              "fallback": 0, "reason": None, "engine_devices": [], "gpu_weight_fraction": 0.0,
              "kv_cache_estimate_bytes": None, "vram": None}
        if backend == "cpu":
            return pl
        r = self.executor.run([self.man["engine"]["bench"], "--list-devices"], Limits(cpu_seconds=60), 60)
        pl["engine_devices"] = accel.parse_list_devices(r.stdout) if r.status == SUCCESS else []
        sel = accel.select_backend(backend, pl["engine_devices"], inf.get("device"))
        pl.update(selected=sel["selected"], device=sel["device"], fallback=sel["fallback"], reason=sel["reason"])
        if sel["selected"] in (None, "cpu"):
            return pl
        total = sum(f["size_bytes"] for f in m["files"])
        dims = m.get("dims")
        dims = None if not dims else {"layers": dims["layers"], "kv_heads": dims["kv_heads"],
                                      "head_dim_k": dims["head_dim"], "head_dim_v": dims["head_dim"]}
        gl = inf.get("gpu_layers")
        frac = 1.0 if gl is None or gl >= accel.ALL_LAYERS or not dims else min(1.0, gl / (dims["layers"] + 1))
        kv = accel.kv_cache_bytes(dims, inf["n_prompt"] + inf["n_gen"])
        need = int(total * frac) + (kv or 0) + lim.get("backend_overhead_bytes", 512 * 1024 * 1024)
        pl.update(gpu_weight_fraction=frac, kv_cache_estimate_bytes=kv,
                  vram=accel.vram_decision(sel["device"], need, lim.get("vram_reserve_bytes", 1024 ** 3),
                                           lim.get("vram_reserve_fraction", 0.05)))
        return pl

    def prevalidate(self, m, inv, elapsed, timeout) -> dict:
        lim, d = self.man["limits"], self.man["downloads"]
        total = sum(f["size_bytes"] for f in m["files"])
        pl = self.placement(m)
        local = bool(m.get("local_dir"))
        present = local and all(os.path.isfile(p) and os.path.getsize(p) == f["size_bytes"]
                                for p, f in zip(self._paths(m), m["files"]))
        need_download = not present
        rate = lim.get("download_rate_bytes_per_s_assumed", DEFAULT_RATE)
        est_time = (total / rate if need_download else 0) + timeout + \
            (SMOKE_TIMEOUT_S if self.man["engine"].get("smoke") else 0) + 30
        md = memory_decision(memory_state(self.system),
                             int(total * (1.0 - pl["gpu_weight_fraction"])) + lim["memory_margin_bytes"])
        free = None
        if need_download and d["allowed"] and d.get("dir"):
            probe_dir = d["dir"] if os.path.isdir(d["dir"]) else os.path.dirname(d["dir"])
            free = shutil.disk_usage(probe_dir).free if os.path.isdir(probe_dir) else None
        pv = {"total_size_bytes": total, "files_present": int(present), "download_needed": int(need_download),
              "estimated_time_s": round(est_time), "elapsed_s": round(elapsed),
              "memory": md, "placement": pl,
              "estimate_basis": "memory need = file size + memory margin (prediction, not a measurement); "
                                "limit re-read before each model",
              "disk_free_bytes": free, "disk_needed_bytes": total + lim["disk_margin_bytes"] if need_download else 0,
              "decision": "run", "reason_code": None, "reason": None}

        def no(code, why):
            pv.update(decision="not_tested", reason_code=code, reason=why)
            return pv
        if self.man["inference"]["threads"] > lim["max_threads"]:
            return no("prevalidation_threads", "threads exceed limits.max_threads")
        if need_download and local:
            return no("files_missing", "local file(s) missing or of unexpected size")
        if need_download and not d["allowed"]:
            return no("download_not_allowed", "files not present and downloads are not allowed by the manifest")
        if elapsed + est_time > lim["global_budget_s"]:
            return no("prevalidation_time", "estimated time exceeds the remaining global budget")
        if pl["selected"] is None:
            return no("prevalidation_backend_unavailable", pl["reason"])
        if pl["vram"] and not pl["vram"]["ok"]:
            return no("prevalidation_vram", pl["vram"]["reason"])
        if not md["ok"]:
            return no(md["reason_code"], md["reason"])
        if need_download and (free is None or free < total + lim["disk_margin_bytes"]):
            return no("prevalidation_disk", "not enough free disk for the files + margin")
        return pv

    def download(self, m) -> dict:
        info = {"performed": 0, "duration_s": None, "status": None, "reason": None}
        paths = self._paths(m)
        os.makedirs(os.path.dirname(paths[0]), exist_ok=True)
        t0 = self.clock()
        info["performed"] = 1
        try:
            for p, f in zip(paths, m["files"]):
                self.fetch(m["url_base"] + f["name"], p, max_bytes=f["size_bytes"])
        except Exception as e:  # recorded, never retried
            info.update(status="failed", reason=self._scrub(f"{type(e).__name__}: {e}")[:200])
            return info
        info.update(status="ok", duration_s=round(self.clock() - t0, 1))
        return info

    def verify(self, m) -> list[dict]:
        out = []
        for p, f in zip(self._paths(m), m["files"]):
            ok = os.path.isfile(p) and os.path.getsize(p) == f["size_bytes"] and _sha256(p) == f["sha256"]
            out.append({"name": f["name"], "size_bytes": f["size_bytes"], "sha256": f["sha256"],
                        "verified": int(ok)})
        return out

    def run_infer(self, m, order, timeout, placement=None) -> dict:
        inf, eng = self.man["inference"], self.man["engine"]
        path = os.path.join(self.out, f"infer-{order:02d}-{_safe(m['id'])}.json")
        argv = [*infer_command(self.python), "--model", self._paths(m)[0],
                "--model-sha256", m["files"][0]["sha256"], "--engine", eng["bench"],
                "--threads", str(inf["threads"]), "--n-prompt", str(inf["n_prompt"]),
                "--n-gen", str(inf["n_gen"]), "--repetitions", str(inf["repetitions"]),
                "--timeout", str(timeout),
                "--time-budget", str(timeout + SMOKE_TIMEOUT_S + 60),
                "--memory-margin", str(self.man["limits"]["memory_margin_bytes"]),
                "--campaign-id", f"{_safe(self.man['probe_id'])}-{order:02d}", "-o", path, "--force"]
        pl = placement or {"selected": "cpu"}
        argv += ["--backend", pl["selected"]]
        if pl["selected"] != "cpu":
            argv += ["--device", pl["device"]["name"],
                     "--vram-reserve", str(self.man["limits"].get("vram_reserve_bytes", 1024 ** 3))]
            if inf.get("gpu_layers") is not None:
                argv += ["--gpu-layers", str(inf["gpu_layers"])]
        if eng.get("smoke"):
            argv[argv.index("--threads"):argv.index("--threads")] = ["--smoke-engine", eng["smoke"]]
        hard = timeout + SMOKE_TIMEOUT_S + 60 + INFER_OVERHEAD_S
        peak, stop = [None], threading.Event()

        def sample():
            while not stop.is_set():
                v = self._read_int("memory.current")
                if v is not None and (peak[0] is None or v > peak[0]):
                    peak[0] = v
                stop.wait(SAMPLING_INTERVAL_S)
        th = threading.Thread(target=sample, daemon=True)
        th.start()
        try:
            res = self.executor.run(argv, Limits(), hard)
        finally:
            stop.set()
            th.join(2)
        info = {"executed": 1, "exit_code": res.returncode, "status": res.status,
                "wall_s": round(res.duration_s, 1), "timeout_s": timeout, "hard_timeout_s": hard,
                "results_file": None, "results_sha256": None,
                "cgroup_memory_max_sampled_bytes": peak[0],
                "cgroup_memory_peak_after_bytes": self._read_int("memory.peak")}
        if os.path.isfile(path):
            info.update(results_file=os.path.basename(path), results_sha256=_sha256(path))
        return info

    @staticmethod
    def _stat(test):
        if not test:
            return None
        s = test["stats"]
        return {"n": s["n"], "mean": s["mean"], "median": s["median"], "stdev": s["stdev"],
                "cv": s["cv"], "min": s["min"], "max": s["max"], "samples": test["samples_ts"],
                "unit": "tokens/s"}

    def infer_errors(self, doc, info, m, placement) -> list[str]:
        """Why an infer document cannot be trusted (empty list: it can). A readable JSON file is
        not enough: exit code, schema, business invariants and the run actually requested."""
        from .validate import check_document
        errs = []
        if info["exit_code"] not in (0, EXIT_INFER_INTERRUPTED):
            errs.append(f"rcsbench infer exited with code {info['exit_code']}")
        errs += check_document(doc)
        if not isinstance(doc, dict) or (errs and not isinstance(doc.get("config"), dict)):
            return errs or ["the infer result is not a JSON object"]
        cfg, inf, sel = doc["config"], self.man["inference"], (placement or {}).get("selected") or "cpu"
        want = {"model": os.path.basename(self._paths(m)[0]), "threads": inf["threads"],
                "n_prompt": inf["n_prompt"], "n_gen": inf["n_gen"], "repetitions": inf["repetitions"],
                "backend": sel}
        errs += [f"config.{k} is {cfg.get(k)!r}, the probe asked for {v!r}" for k, v in want.items()
                 if cfg.get(k) != v]
        sha = (doc.get("model") or {}).get("sha256")
        if sha is not None and sha != m["files"][0]["sha256"]:
            errs.append("model.sha256 differs from the manifest")
        dev = ((placement or {}).get("device") or {}).get("name")
        got = ((doc.get("accelerator") or {}).get("device") or {}).get("name")
        if sel != "cpu" and got is not None and got != dev:
            errs.append(f"accelerator.device is {got}, the probe asked for {dev}")
        o = doc.get("outcome") or {}
        if info["exit_code"] == EXIT_INFER_INTERRUPTED and o.get("reason_code") != "user_interrupt":
            errs.append("infer exited as interrupted but its outcome is not an interruption")
        return errs

    def classify(self, rec, info, m=None, placement=None):
        doc = None
        if info["results_file"]:
            try:
                with open(os.path.join(self.out, info["results_file"]), encoding="utf-8") as f:
                    doc = json.load(f)
            except (OSError, ValueError):
                doc = None
        if info["status"] == "timeout":  # killed by the probe's hard timeout: never trust a partial file
            rec.update(status="failed", reason_code="infer_timeout",
                       reason=f"rcsbench infer did not finish within {info.get('hard_timeout_s')} s (stopped)")
            return
        if doc is None:
            rec.update(status="failed", reason_code="no_result",
                       reason=f"rcsbench infer produced no readable result (exit {info['exit_code']})")
            return
        errs = self.infer_errors(doc, info, m, placement) if m is not None else []
        if errs:
            info["validation_errors"] = [self._scrub(e)[:300] for e in errs[:10]]
            rec.update(status="failed", reason_code="infer_invalid_result",
                       reason=self._scrub("the infer result is not trustworthy: " + "; ".join(errs[:3]))[:400])
            return
        o, b, mem = doc["outcome"], doc["bench"], doc["memory"]
        tests = {t["test"]: t for t in doc["tests"]}
        rec["measured"] = {
            "model_loaded": o["model_loaded"], "inference_ok": o["inference_ok"],
            "pp": self._stat(tests.get("pp")), "tg": self._stat(tests.get("tg")),
            "peak_rss_bytes": mem["peak_rss_bytes"],
            "cgroup_memory_max_sampled_bytes": info["cgroup_memory_max_sampled_bytes"],
            "cgroup_sampling_interval_s": SAMPLING_INTERVAL_S,
            "cgroup_memory_peak_after_bytes": info["cgroup_memory_peak_after_bytes"],
            "oom_kill_events_delta": mem["oom_kill_events_delta"], "bench_duration_s": b["duration_s"],
            "engine_model_n_params": b.get("model_n_params"), "engine_build_commit": b["build_commit"],
            "smoke_status": doc["smoke"]["status"]}
        acc, vram = doc.get("accelerator") or {}, doc.get("vram") or {}
        rec["measured"].update(
            effective_backend=acc.get("effective", "cpu" if doc["schema_version"] != "1.2.0" else None),
            gpu_mode=acc.get("mode"), offload_verified=acc.get("offload_verified"),
            layers_offloaded=acc.get("layers_offloaded"), layers_total=acc.get("layers_total"),
            device=(acc.get("device") or {}).get("name"),
            engine_gpu_buffers_bytes=acc.get("engine_gpu_buffers_bytes"),
            vram_peak_bytes=vram.get("peak_bytes"), vram_delta_bytes=vram.get("delta_bytes"),
            vram_status=vram.get("status"), vram_reason=vram.get("reason"))
        if o["status"] == SUCCESS:
            rec.update(status="succeeded", reason_code=None, reason=None)
        elif o["reason_code"] == "user_interrupt":
            rec.update(status="interrupted", reason_code="user_interrupt", reason=self._scrub(o["reason"]))
        elif b["executed"] == 0 and o["reason_code"] in NOT_TESTED_FROM_INFER:
            rec.update(status="not_tested", reason_code=f"infer_{o['reason_code']}",
                       reason=self._scrub(o["reason"]))
        else:
            rec.update(status="failed", reason_code=o["reason_code"], reason=self._scrub(o["reason"]))

    def thresholds(self, rec):
        th = self.man.get("thresholds") or {}
        if rec["status"] != "succeeded" or not any(th.get(k) is not None for k in ("min_pp_tokens_per_s", "min_tg_tokens_per_s")):
            return None
        ms = rec["measured"]
        ok = all(th.get(k) is None or (ms[t] and ms[t]["mean"] >= th[k])
                 for k, t in (("min_pp_tokens_per_s", "pp"), ("min_tg_tokens_per_s", "tg")))
        return int(ok)

    @staticmethod
    def _on_signal(signum, _frame):
        raise Interrupted(f"signal {signum}")

    # ----- main
    def plan(self) -> dict:
        inv = self.inventory or collect(self.system)
        man, items = self.man, []
        for i, m in enumerate(man["models"], 1):
            timeout = m.get("timeout_s") or man["inference"]["timeout_s"]
            pv = self.prevalidate(m, inv, 0, timeout)
            items.append({"order": i, "id": m["id"], "parameters_b": m["parameters_b"],
                          "quantization": m["quantization"], "files": [f["name"] for f in m["files"]],
                          "total_size_bytes": pv["total_size_bytes"], "timeout_s": timeout,
                          "download_planned": int(pv["download_needed"] and man["downloads"]["allowed"]
                                                  and pv["decision"] == "run"),
                          "predicted_decision": pv["decision"], "predicted_reason": pv["reason"],
                          "note": "prediction for an empty budget; later decisions also depend on "
                                  "earlier results and elapsed time"})
        return {"schema": "rcsbench.probe.plan", "tool_version": __version__,
                "probe_id": man["probe_id"], "manifest_sha256": self.man_sha,
                "inference": man["inference"], "limits": man["limits"],
                "thresholds": man.get("thresholds"), "downloads_allowed": man["downloads"]["allowed"],
                "models": items, "actions": "none: no inference and no download in dry-run"}

    def run(self) -> dict:
        man = self.man
        os.makedirs(self.out, exist_ok=True)
        if os.path.exists(os.path.join(self.out, "probe.json")):
            raise ConfigError("output directory already contains probe.json: use a new directory")
        lock = os.path.join(self.out, ".probe.lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise ConfigError("output directory is locked by another probe (.probe.lock)") from None
        os.close(fd)
        t0, started = self.clock(), _now()
        self.inv = self.inventory or collect(self.system, campaign_id=_safe(man["probe_id"]))
        self.records = [{"id": m["id"], "order": i, "parameters_b": m["parameters_b"],
                         "quantization": m["quantization"], "status": None, "reason_code": None,
                         "reason": None, "prevalidation": {}, "files": [],
                         "download": {"performed": 0}, "infer": {"executed": 0}, "measured": None,
                         "meets_thresholds": None} for i, m in enumerate(man["models"], 1)]
        old = {}
        if threading.current_thread() is threading.main_thread():
            for s in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
                if s is not None:
                    old[s] = signal.signal(s, self._on_signal)
        stop_reason, active = None, None
        self._save(t0, started)  # partial document before the first model: all pending
        try:
            for m, rec in zip(man["models"], self.records):
                active = rec
                timeout = m.get("timeout_s") or man["inference"]["timeout_s"]
                if stop_reason:
                    rec.update(status="not_tested", reason_code="stopped_by_policy",
                               reason=f"limits.stop_on after {stop_reason}")
                    self._save(t0, started)
                    continue
                pv = self.prevalidate(m, self.inv, self.clock() - t0, timeout)
                rec["prevalidation"] = pv
                if pv["decision"] != "run":
                    rec.update(status="not_tested", reason_code=pv["reason_code"], reason=pv["reason"])
                    if pv["reason_code"] == "prevalidation_time":
                        self.budget_exhausted = True
                    self._save(t0, started)
                    continue
                rec["status"] = "interrupted"  # until the step completes
                rec.update(reason_code="user_interrupt", reason="interrupted during preparation")
                if pv["download_needed"]:
                    rec["download"] = self.download(m)
                    if rec["download"]["status"] != "ok":
                        rec.update(status="not_tested", reason_code="download_failed",
                                   reason=rec["download"]["reason"])
                        self._cleanup(m)
                        self._save(t0, started)
                        continue
                rec["files"] = self.verify(m)
                if not all(f["verified"] for f in rec["files"]):
                    rec.update(status="not_tested", reason_code="checksum_mismatch",
                               reason="file size or SHA-256 differs from the manifest")
                    self._cleanup(m)
                    self._save(t0, started)
                    continue
                self.current = (rec, os.path.join(self.out, f"infer-{rec['order']:02d}-{_safe(m['id'])}.json"))
                rec["infer"] = self.run_infer(m, rec["order"], timeout, pv.get("placement"))
                self.current = None
                self.classify(rec, rec["infer"], m, pv.get("placement"))
                rec["meets_thresholds"] = self.thresholds(rec)
                if rec["status"] == "failed" and rec["reason_code"] in man["limits"]["stop_on"]:
                    stop_reason = f"{m['id']} {rec['reason_code']}"
                self._cleanup(m)
                self._save(t0, started)
        except Interrupted:
            self.user_interrupted = True
            if self.current:  # interrupted during the inference: keep infer's partial result
                rec, path = self.current
                rec.update(status="interrupted", reason_code="user_interrupt",
                           reason="interrupted during inference")
                rec["infer"] = {"executed": 1, "results_file": None, "results_sha256": None}
                if os.path.isfile(path):
                    rec["infer"].update(results_file=os.path.basename(path), results_sha256=_sha256(path))
        except Exception as e:  # unexpected: recorded, cleaned up, final document, then raised again
            self.error = e
            if active is not None and active["status"] in (None, "interrupted"):
                active.update(status="failed", reason_code="probe_internal_error",
                              reason=self._scrub(f"{type(e).__name__}: {e}")[:300])
        finally:
            for s, h in old.items():
                signal.signal(s, h)
        for rec in self.records:
            if rec["status"] is None and self.error is not None:
                rec.update(status="not_tested", reason_code="probe_stopped_by_error",
                           reason="the probe stopped on an internal error before this model")
            elif rec["status"] is None:
                rec.update(status="not_tested", reason_code="user_interrupt",
                           reason="probe interrupted before this model")
        for m, rec in zip(man["models"], self.records):
            try:
                self._cleanup(m)
            except Exception as e:  # recorded, never hides the run's own error
                rec["download"]["cleanup_error"] = self._scrub(f"{type(e).__name__}: {e}")[:200]
        doc = None
        try:
            doc = self._save(t0, started, final=True)
            with open(os.path.join(self.out, "probe-report.md"), "w", encoding="utf-8", newline="\n") as f:
                f.write(report(doc))
        except Exception:
            if self.error is None:
                raise
            # the partial document written after the last completed step stays valid
        finally:
            try:
                os.unlink(lock)
            except OSError:
                pass
        if self.error is not None:
            raise self.error
        return doc

    def _cleanup(self, m):
        d = self.man["downloads"]
        if m.get("local_dir") or not d.get("delete_after", True) or not d.get("dir"):
            return
        shutil.rmtree(self._download_dir(m), ignore_errors=True)

    def _save(self, t0, started, final=False) -> dict:
        recs = self.records
        count = lambda s: sum((r["status"] or "pending") == s for r in recs)  # noqa: E731
        doc = {
            "schema": PROBE_SCHEMA_ID, "schema_version": PROBE_SCHEMA_VERSION,
            "tool": {"name": "rcsbench", "version": __version__},
            "probe_id": self.man["probe_id"], "run_id": self.run_id,
            "started_at": started, "finished_at": _now(), "manifest_sha256": self.man_sha,
            "manifest": manifest_export(self.man),
            "outcome": {"completed": int(final and not self.user_interrupted and self.error is None),
                        "user_interrupted": int(self.user_interrupted),
                        "budget_exhausted": int(self.budget_exhausted), "models_total": len(recs),
                        "succeeded": count("succeeded"), "failed": count("failed"),
                        "not_tested": count("not_tested"), "interrupted": count("interrupted"),
                        "pending": count("pending")},
            "models": [dict(r, status=r["status"] or "pending",
                            reason_code=r["reason_code"] if r["status"] else "pending",
                            reason=r["reason"] if r["status"] else "not reached yet") for r in recs],
            "summary": summarize(recs), "adaptive": self.adaptive, "inventory": self.inv, "execution": {},
            "limitations": list(LIMITATIONS),
        }
        doc, rep = privacy.redact(doc, self.system)
        doc["execution"] = {"privacy": rep, "elapsed_s": round(self.clock() - t0, 1)}
        path = os.path.join(self.out, "probe.json" if final else "probe.partial.json")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(doc, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
        if final and os.path.exists(os.path.join(self.out, "probe.partial.json")):
            os.unlink(os.path.join(self.out, "probe.partial.json"))
        return doc


def manifest_export(man: dict) -> dict:
    """Manifest copy with local paths reduced to their last component (manifest_sha256
    identifies the exact original file)."""
    out = json.loads(json.dumps(man))
    for k in ("bench", "smoke"):
        if out["engine"].get(k):
            out["engine"][k] = os.path.basename(out["engine"][k])
    if out["downloads"].get("dir"):
        out["downloads"]["dir"] = "<downloads-dir>"
    for m in out["models"]:
        if m.get("local_dir"):
            m["local_dir"] = "<local-dir>"
    return out


def _size(rec) -> float:
    ms = rec.get("measured") or {}
    return float(ms.get("engine_model_n_params") or rec["parameters_b"] * 1e9)


def summarize(recs: list[dict]) -> dict:
    loaded = [r for r in recs if (r.get("measured") or {}).get("model_loaded") == 1]
    done = [r for r in recs if r["status"] == "succeeded"]
    failed = [r for r in recs if r["status"] == "failed"]
    nt = [r for r in recs if r["status"] == "not_tested"]
    inter = [r for r in recs if r["status"] == "interrupted"]
    first_fail = failed[0] if failed else None
    before = [r for r in done if first_fail and r["order"] < first_fail["order"]]
    meet = [r for r in done if r.get("meets_thresholds") == 1]
    big = lambda rs: max(rs, key=_size)["id"] if rs else None  # noqa: E731
    resource = [r for r in failed if r["reason_code"] in RESOURCE_FAILURES]
    non_mono = int(any(_size(s) > _size(f) for s in done for f in failed))
    concl = []
    if not done and not failed:
        concl.append("No inference was attempted to completion or failure: no capability is demonstrated.")
    if done:
        concl.append(f"Largest model that completed inference: {big(done)} (measured).")
    if loaded:
        concl.append(f"Largest model loaded: {big(loaded)} (measured).")
    if failed:
        concl.append("Observed failures: " + "; ".join(f"{r['id']} ({r['reason_code']})" for r in failed) + ".")
        concl.append(f"First observed failure in manifest order: {first_fail['id']}.")
    if resource:
        concl.append("Resource-related failure observed (memory or time): " +
                     ", ".join(r["id"] for r in resource) + ".")
    elif done:
        concl.append("No resource-related failure (memory or time) among the tested models: "
                     "the upper limit was not reached among the tested models.")
    if nt:
        concl.append("Not tested (exclusions, not failures): " +
                     "; ".join(f"{r['id']} ({r['reason_code']})" for r in nt) + ".")
    if non_mono:
        concl.append("Non-monotonic observation: a larger model succeeded where a smaller one failed.")
    concl.append("Sizes between and beyond the tested models are unexplored; no absolute limit is claimed.")
    return {"largest_loaded": big(loaded), "largest_completed": big(done),
            "first_failure": first_fail["id"] if first_fail else None,
            "last_success_before_first_failure": before[-1]["id"] if before else None,
            "failed": [{"id": r["id"], "reason_code": r["reason_code"]} for r in failed],
            "not_tested": [{"id": r["id"], "reason_code": r["reason_code"]} for r in nt],
            "interrupted": [r["id"] for r in inter],
            "upper_limit_reached": int(bool(resource)), "non_monotonic": non_mono,
            "largest_meeting_thresholds": big(meet),
            "size_basis": "engine-reported parameter count when measured, else manifest parameters_b",
            "effective_backends": sorted({(r.get("measured") or {}).get("effective_backend")
                                          for r in done} - {None}),
            "conclusion": concl}


def report(doc: dict) -> str:
    def f(v, nd=2):
        return "n/a" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))
    lines = [f"# rcsbench probe report: {doc['probe_id']}", "",
             f"Generated from `probe.json` (the reference data). run_id {doc['run_id']}, "
             f"{doc['started_at']} → {doc['finished_at']}, rcsbench {doc['tool']['version']}.", "",
             "| # | Model | Params (B) | Status | Reason | Loaded | pp tok/s (mean, CV) | tg tok/s (mean, CV) | Peak RSS (B) | cgroup max sampled (B) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in doc["models"]:
        ms = r.get("measured") or {}
        pp, tg = ms.get("pp") or {}, ms.get("tg") or {}
        cv = lambda s: "n/a" if s.get("cv") is None else f"{100 * s['cv']:.1f} %"  # noqa: E731
        lines.append(f"| {r['order']} | {r['id']} | {r['parameters_b']} | {r['status']} | {r['reason_code'] or ''} | "
                     f"{f(ms.get('model_loaded'))} | {f(pp.get('mean'))} ({cv(pp)}) | {f(tg.get('mean'))} ({cv(tg)}) | "
                     f"{f(ms.get('peak_rss_bytes'))} | {f(ms.get('cgroup_memory_max_sampled_bytes'))} |")
    lines += ["", "## Conclusion (from observations only)", ""] + [f"- {c}" for c in doc["summary"]["conclusion"]]
    lines += ["", "## Limitations", ""] + [f"- {x}" for x in doc["limitations"]]
    return "\n".join(lines) + "\n"
