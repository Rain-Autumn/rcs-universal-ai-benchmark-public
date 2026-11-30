"""Real LLM inference measurement with llama.cpp `llama-bench` (and an optional
end-to-end smoke test with `llama-simple`).

Nothing is estimated: a model is reported as run successfully only if this exact GGUF
file was loaded and both the prompt-processing (pp) and token-generation (tg) tests of
llama-bench completed. No model or dependency is ever downloaded by this module.

llama-bench arguments used (verified in llama.cpp v1.1.0, tools/llama-bench):
-m, -p, -n, -t, -r, -ngl, -o json, --no-warmup, --version. llama-bench measures pp and
tg throughput; it does not measure time-to-first-token or full conversation latency.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import threading
import time
import uuid
from dataclasses import asdict, dataclass

from . import accel
from . import (INFERENCE_PROTOCOL_VERSION, INFERENCE_SCHEMA_ID, INFERENCE_SCHEMA_VERSION,
               __version__, privacy)
from .executor import Limits, ProcessExecutor
from .inventory import _now, collect
from .model import FAILED, INCOMPATIBLE, INTERRUPTED, SUCCESS, TIMEOUT, UNAVAILABLE
from .runner import ConfigError, Interrupted, _fact_value, describe
from .scenarios import GIB
from .system import System

GGUF_MAGIC = b"GGUF"
SPLIT_RE = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<n>\d{5})\.gguf$")
SMOKE_PROMPT = "The capital of France is"
LOAD_FAILURE_MARKERS = ("failed to load model", "error loading model", "unable to load model")
ENGINE_PARAM_KEYS = ("n_batch", "n_ubatch", "n_threads", "cpu_mask", "cpu_strict", "poll",
                     "type_k", "type_v", "n_gpu_layers", "flash_attn", "load_mode", "repack",
                     "backends", "devices")
LIMITATIONS = [
    "llama-bench measures prompt processing (pp) and token generation (tg) throughput only; "
    "it does not measure time to first token or the latency of a full conversation.",
    "A model is reported as run only for the exact GGUF file tested; no compatibility with "
    "other models, sizes or quantizations is inferred.",
    "Peak memory is the maximum resident set size of the engine process (getrusage "
    "RUSAGE_CHILDREN); memory-mapped model pages count only when resident; page cache and "
    "other processes are not included.",
    "Results depend on the llama.cpp build (revision, compile flags, CPU features, backends) "
    "recorded in the document.",
    "In containers, CPU and memory figures from /proc describe the host; the cgroup limits "
    "recorded in the inventory are what the engine could actually use.",
]


@dataclass
class InferConfig:
    model: str
    engine: str
    smoke_engine: str | None = None
    threads: int = 2
    n_prompt: int = 128
    n_gen: int = 32
    repetitions: int = 3
    warmup: bool = True           # llama-bench warm-up run (not measured), on by default
    timeout_s: int = 600
    smoke_n_gen: int = 16
    smoke_timeout_s: int = 120
    time_budget_s: int = 900
    memory_margin: int = 1 * GIB
    model_sha256: str | None = None
    kill_grace_s: float = 5
    nice: int = 0
    backend: str = "cpu"             # cpu | cuda | hip | vulkan | auto
    gpu_layers: int | None = None    # None: all layers on a GPU backend, 0 on CPU
    device: str | None = None        # engine device name (e.g. CUDA0); default: most free VRAM
    vram_reserve: int = 1 * GIB      # VRAM kept free: max(vram_reserve, fraction x total)
    vram_reserve_fraction: float = 0.05
    backend_overhead: int = 512 * 1024 * 1024  # heuristic for compute buffers on the device

    def validate(self) -> None:
        def rng(name, lo, hi):
            v = getattr(self, name)
            if not lo <= v <= hi:
                raise ConfigError(f"{name}={v} outside [{lo}, {hi}]")
        rng("threads", 1, 1024); rng("n_prompt", 1, 16384); rng("n_gen", 1, 8192)
        rng("repetitions", 1, 100); rng("timeout_s", 10, 7200); rng("smoke_n_gen", 1, 512)
        rng("smoke_timeout_s", 10, 1800); rng("time_budget_s", 60, 86400); rng("nice", 0, 19)
        rng("memory_margin", 0, 1024 * GIB)
        needed = self.timeout_s + (self.smoke_timeout_s if self.smoke_engine else 0)
        if needed > self.time_budget_s:
            raise ConfigError(f"timeouts ({needed} s) exceed the time budget "
                              f"({self.time_budget_s} s)")
        if self.model_sha256 and not re.fullmatch(r"[0-9a-f]{64}", self.model_sha256):
            raise ConfigError("--model-sha256 must be 64 lowercase hex characters")
        for name in ("model", "engine", "smoke_engine"):
            p = getattr(self, name)
            if p is not None and not os.path.isabs(p):
                raise ConfigError(f"--{name.replace('_', '-')} must be an absolute path")
        if self.backend not in accel.BACKENDS + ("auto",):
            raise ConfigError(f"--backend must be one of {', '.join(accel.BACKENDS + ('auto',))}")
        if self.gpu_layers is not None and not 0 <= self.gpu_layers <= accel.ALL_LAYERS:
            raise ConfigError(f"--gpu-layers must be in [0, {accel.ALL_LAYERS}]")
        if self.backend == "cpu" and self.gpu_layers:
            raise ConfigError("--gpu-layers > 0 requires a GPU backend")
        if self.backend != "cpu" and self.gpu_layers == 0:
            raise ConfigError("--gpu-layers 0 offloads nothing: it is not a GPU run; use --backend cpu")
        if self.device and not re.fullmatch(r"[A-Za-z]+\d+", self.device):
            raise ConfigError("--device must be an engine device name such as CUDA0")
        rng("vram_reserve", 0, 1024 * GIB); rng("backend_overhead", 0, 1024 * GIB)
        if not 0 <= self.vram_reserve_fraction < 1:
            raise ConfigError("vram_reserve_fraction must be in [0, 1)")

    def ngl(self, selected: str) -> int:
        if selected == "cpu":
            return 0
        return accel.ALL_LAYERS if self.gpu_layers is None else self.gpu_layers


def bench_argv(cfg: InferConfig, sel: dict | None = None) -> list[str]:
    """CPU (default, unchanged since 0.2): -ngl 0. GPU: -ngl N, -dev <device>, -v (loader logs
    are the evidence of offload). CPU with an engine that exposes GPU devices: -dev none."""
    selected = (sel or {}).get("selected") or "cpu"
    argv = [cfg.engine, "-m", cfg.model, "-p", str(cfg.n_prompt), "-n", str(cfg.n_gen),
            "-t", str(cfg.threads), "-r", str(cfg.repetitions), "-ngl", str(cfg.ngl(selected)),
            "-o", "json"]
    if selected != "cpu":
        argv += ["-dev", sel["device"]["name"], "-v"]
    elif (sel or {}).get("engine_has_gpu"):
        argv += ["-dev", "none"]
    if not cfg.warmup:
        argv.append("--no-warmup")
    return argv


def backend_limitation(acc: dict) -> str:
    """The limitation that matches the backend actually used (never 'CPU-only' for a GPU run)."""
    eff = acc.get("effective")
    if eff in ("cuda", "hip", "vulkan"):
        return (f"GPU run on {eff} (mode {acc.get('mode')}, {acc.get('layers_offloaded')}/"
                f"{acc.get('layers_total')} layers offloaded, from the engine logs); VRAM figures are "
                "device-wide (all processes); throughput depends on the GPU's power and thermal state.")
    if eff == "cpu" and acc.get("selected") in ("cuda", "hip", "vulkan"):
        return ("A GPU backend was requested but GPU offload was not verified: the numbers, if any, "
                "are not GPU measurements.")
    if eff == "cpu":
        return "CPU-only measurement: no GPU was used."
    return "The benchmark did not run on any backend."


def smoke_argv(cfg: InferConfig, sel: dict | None = None) -> list[str]:
    selected = (sel or {}).get("selected") or "cpu"
    return [cfg.smoke_engine, "-m", cfg.model, "-n", str(cfg.smoke_n_gen), "-ngl",
            str(cfg.ngl(selected)), SMOKE_PROMPT]


class ParseError(ValueError):
    pass


def memory_state(system) -> dict:
    """Live memory facts: cgroup v2 memory.max (minimum over the process's cgroup and its
    ancestors), memory.current of the process's cgroup, and host MemAvailable. Read at call
    time (not from an earlier inventory)."""
    from .inventory import cgroup_section, parse_meminfo
    st = {"cgroup_max_bytes": None, "cgroup_current_bytes": None, "cgroup_available_bytes": None,
          "host_mem_available_bytes": None, "flags": []}
    mm = cgroup_section(system)["memory_max"]
    if mm["status"] == SUCCESS and isinstance(mm["value"], int):
        st["cgroup_max_bytes"] = mm["value"]
    text, _ = system.read("/proc/self/cgroup")
    v2 = [ln[3:].strip().strip("/") for ln in (text or "").splitlines() if ln.startswith("0::")]
    if v2:
        cur, _ = system.read(f"/sys/fs/cgroup/{v2[0]}/memory.current" if v2[0]
                             else "/sys/fs/cgroup/memory.current")
        try:
            st["cgroup_current_bytes"] = int(cur.strip()) if cur else None
        except ValueError:
            st["cgroup_current_bytes"] = None
    mi, _ = system.read("/proc/meminfo")
    if mi:
        try:
            st["host_mem_available_bytes"] = parse_meminfo(mi).get("MemAvailable")
        except ValueError:
            pass
    mx, cur = st["cgroup_max_bytes"], st["cgroup_current_bytes"]
    if mx is not None:
        if cur is None:
            st["flags"].append("cgroup_current_unavailable")
        elif cur > mx:
            st["flags"].append("cgroup_current_inconsistent")
        else:
            st["cgroup_available_bytes"] = mx - cur
    return st


def memory_decision(state: dict, need: int) -> dict:
    """Pre-validation decision for an estimated memory need (model files + margin).

    - With a cgroup memory limit (the limit actually enforced on this process): the model is
      excluded only if the need exceeds memory.max - memory.current (or memory.max when the
      current usage is unknown or inconsistent). A host MemAvailable below the need is
      recorded as a flag, not used as a limit.
    - Without a cgroup limit: host MemAvailable is the relevant estimate and is used.
    - Without either: the memory cannot be assessed and the model is excluded.
    """
    d = {"ok": True, "reason_code": None, "reason": None, "limit_source": None,
         "usable_bytes": None, "usable_basis": None, "need_bytes": need,
         "need_basis": "estimate: model files + memory margin", **state,
         "flags": list(state["flags"])}
    mx, av, host = state["cgroup_max_bytes"], state["cgroup_available_bytes"], state["host_mem_available_bytes"]
    if mx is not None:
        d["limit_source"] = "cgroup"
        if av is not None:
            d.update(usable_bytes=av, usable_basis="cgroup memory.max - memory.current")
        else:
            d.update(usable_bytes=mx, usable_basis="cgroup memory.max (current usage unknown or inconsistent)")
        if need > d["usable_bytes"]:
            d.update(ok=False, reason_code="prevalidation_memory_cgroup",
                     reason=f"estimated need {need} B > {d['usable_basis']} = {d['usable_bytes']} B")
        if host is not None and host < need:
            d["flags"].append("host_mem_available_below_need")
    elif host is not None:
        d.update(limit_source="host_mem_available", usable_bytes=host,
                 usable_basis="host MemAvailable (no cgroup memory limit)")
        if need > host:
            d.update(ok=False, reason_code="prevalidation_memory_host",
                     reason=f"estimated need {need} B > host MemAvailable {host} B (no cgroup limit)")
    else:
        d.update(ok=False, reason_code="prevalidation_memory_unknown",
                 reason="no cgroup memory limit and no MemAvailable: memory cannot be assessed")
    return d


def parse_bench_json(out: str) -> list[dict]:
    start = out.find("[")
    if start < 0:
        raise ParseError("no JSON array in llama-bench output")
    try:
        data = json.loads(out[start:])
    except ValueError as e:
        raise ParseError(f"invalid llama-bench JSON: {e.msg}") from None
    if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
        raise ParseError("llama-bench JSON is not a list of objects")
    return data


def classify(entry: dict) -> str | None:
    p, g = entry.get("n_prompt"), entry.get("n_gen")
    if isinstance(p, int) and isinstance(g, int):
        if p > 0 and g == 0:
            return "pp"
        if g > 0 and p == 0:
            return "tg"
    return None


class Inference:
    def __init__(self, cfg: InferConfig, system: System | None = None, executor=None,
                 clock=time.monotonic, inventory: dict | None = None,
                 campaign_id: str | None = None, maxrss=None):
        cfg.validate()
        self.cfg = cfg
        self.system = system or System()
        self.executor = executor or ProcessExecutor(cfg.kill_grace_s)
        self.clock = clock
        self.inventory = inventory
        self.campaign_id = campaign_id
        self.run_id = str(uuid.uuid4())
        self.maxrss = maxrss or self._children_maxrss
        self.user_interrupted = False

    # ----- helpers
    @staticmethod
    def _children_maxrss():
        try:
            import resource
        except ImportError:
            return None
        return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024  # kB on Linux

    def _cgroup_file(self, name: str):
        text, _ = self.system.read("/proc/self/cgroup")
        v2 = [ln[3:] for ln in (text or "").splitlines() if ln.startswith("0::")]
        if not v2:
            return None
        rel = v2[0].strip().strip("/")
        t, _ = self.system.read(f"/sys/fs/cgroup/{rel}/{name}" if rel else f"/sys/fs/cgroup/{name}")
        return t

    def _oom_kills(self):
        t = self._cgroup_file("memory.events")
        m = re.search(r"^oom_kill (\d+)", t or "", re.M)
        return int(m.group(1)) if m else None

    def _scrub(self, text):
        if not text:
            return text
        pairs = [(self.cfg.model, "<model-file>"), (self.cfg.engine, "<engine>"),
                 (self.cfg.smoke_engine, "<smoke-engine>"),
                 (os.path.dirname(self.cfg.model), "<model-dir>"),
                 (os.path.dirname(self.cfg.engine), "<engine-dir>")]
        for p, ph in sorted((x for x in pairs if x[0] and len(x[0]) > 1), key=lambda x: -len(x[0])):
            text = text.replace(p, ph)
        return text

    def _mask(self):
        aff = self.system.affinity()
        return set(sorted(aff)[:self.cfg.threads]) if aff else None

    def _handler(self, signum, _frame):
        raise Interrupted(f"signal {signum}")

    # ----- checks
    def _model_info(self) -> dict:
        return {"file_name": os.path.basename(self.cfg.model), "size_bytes": None, "sha256": None,
                "expected_sha256": self.cfg.model_sha256, "gguf_magic": None, "shards": [],
                "status": SUCCESS, "reason_code": None, "reason": None}

    def check_model(self) -> dict:
        """Check the model file, or every shard of a split GGUF (`name-00001-of-0000N.gguf`,
        given as the first shard, as llama.cpp expects). size_bytes is the total of all
        files; sha256 and --model-sha256 refer to the file given with --model."""
        p = self.cfg.model
        info = self._model_info()
        m = SPLIT_RE.match(os.path.basename(p))
        files = [p]
        if m:
            if int(m.group("idx")) != 1:
                info.update(status=INCOMPATIBLE, reason_code="model_invalid",
                            reason="split GGUF: --model must be the first shard (-00001-of-...)")
                return info
            n = int(m.group("n"))
            files = [os.path.join(os.path.dirname(p), f"{m.group('prefix')}-{i:05d}-of-{m.group('n')}.gguf")
                     for i in range(1, n + 1)]
        for i, f in enumerate(files):
            if not os.path.isfile(f):
                which = "model file" if len(files) == 1 else f"shard {i + 1} of {len(files)}"
                info.update(status=UNAVAILABLE, reason_code="model_missing",
                            reason=f"{which} not found or not a regular file")
                return info
        for f in files:
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                magic = fh.read(4)
                h.update(magic)
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            info["shards"].append({"file_name": os.path.basename(f), "size_bytes": os.path.getsize(f),
                                   "sha256": h.hexdigest(), "gguf_magic": int(magic == GGUF_MAGIC)})
        info["size_bytes"] = sum(x["size_bytes"] for x in info["shards"])
        info["sha256"] = info["shards"][0]["sha256"]
        info["gguf_magic"] = int(all(x["gguf_magic"] for x in info["shards"]))
        if not info["gguf_magic"]:
            info.update(status=INCOMPATIBLE, reason_code="model_invalid",
                        reason="not a GGUF file (magic bytes differ)")
        elif self.cfg.model_sha256 and info["sha256"] != self.cfg.model_sha256:
            info.update(status=FAILED, reason_code="model_invalid",
                        reason="SHA-256 differs from --model-sha256")
        return info

    def check_engine(self, path: str | None, execute: bool) -> dict:
        info = {"path": None if path is None else os.path.basename(path), "available": 0,
                "status": SUCCESS, "reason_code": None, "reason": None}
        if path is None:
            info.update(status=UNAVAILABLE, reason_code="engine_missing", reason="not configured")
            return info
        if not (os.path.isfile(path) and os.access(path, os.X_OK)):
            info.update(status=UNAVAILABLE, reason_code="engine_missing",
                        reason="engine not found or not executable")
            return info
        info["available"] = 1
        if execute:
            r = self.executor.run([path, "--version"], Limits(cpu_seconds=30), 30)
            if r.status != SUCCESS:
                info.update(available=0, status=INCOMPATIBLE, reason_code="engine_incompatible",
                            reason=self._scrub(f"'--version' failed: {r.reason}"))
        return info

    def memory_check(self, inv: dict, model_size: int | None, host_fraction: float = 1.0) -> dict:
        """Live check (see memory_decision): the cgroup limit is the bound when it exists;
        host MemAvailable is only a flag then. `host_fraction` is the share of the weights
        kept in host memory (1 on CPU, 0 with full GPU offload). `inv` kept for compatibility."""
        need = int((model_size or 0) * host_fraction) + self.cfg.memory_margin
        d = memory_decision(memory_state(self.system), need)
        out = {"usable_bytes": d["usable_bytes"], "required_bytes": need,
               "basis": f"{d['limit_source'] or 'none'}: {d['usable_basis'] or 'no memory information'}"
                        " >= model size + margin (estimate)",
               "status": SUCCESS, "reason_code": None, "reason": None,
               "note": (f"host MemAvailable {d['host_mem_available_bytes']} B (not a limit when a cgroup "
                        f"limit applies); cgroup memory.max {d['cgroup_max_bytes']} B, memory.current "
                        f"{d['cgroup_current_bytes']} B; flags: {', '.join(d['flags']) or 'none'}")}
        if not d["ok"]:
            out.update(status=INCOMPATIBLE, reason_code="insufficient_resources", reason=d["reason"])
        return out

    # ----- main
    def plan(self) -> dict:
        model = self.check_model()
        inv = self.inventory or collect(self.system)
        mem = self.memory_check(inv, model["size_bytes"])
        cfg = self.cfg
        acc = self._select(model)
        return {"schema": "rcsbench.inference.plan", "tool_version": __version__,
                "config": self._config_export(), "model": model,
                "engine": self.check_engine(cfg.engine, execute=False),
                "smoke_engine": self.check_engine(cfg.smoke_engine, execute=False)
                if cfg.smoke_engine else None,
                "memory_check": mem,
                "accelerator": acc,
                "commands": {"bench": [self._scrub(a) for a in bench_argv(cfg, acc)],
                             "smoke": [self._scrub(a) for a in smoke_argv(cfg, acc)]
                             if cfg.smoke_engine else None},
                "upper_bound_s": cfg.timeout_s + (cfg.smoke_timeout_s if cfg.smoke_engine else 0),
                "downloads": "none (rcsbench never downloads models or engines)"}

    def _select(self, model: dict) -> dict:
        """Backend selection and VRAM pre-validation (queries only: --list-devices, vendor tools)."""
        cfg = self.cfg
        acc = {"requested": cfg.backend, "selected": None, "device": None, "fallback": 0, "reason": None,
               "engine_devices": [], "engine_devices_status": None, "detected_gpus": [], "device_nodes": {},
               "gpu_layers_requested": None, "vram_check": None, "kv_cache_estimate_bytes": None,
               "model_dims": None, "engine_has_gpu": 0}
        if os.path.isfile(cfg.engine) and os.access(cfg.engine, os.X_OK):
            r = self.executor.run([cfg.engine, "--list-devices"], Limits(cpu_seconds=60), 60)
            acc["engine_devices_status"] = r.status
            if r.status == SUCCESS:
                acc["engine_devices"] = accel.parse_list_devices(r.stdout)
        det = accel.detect_gpus(self.system)
        acc["detected_gpus"], acc["device_nodes"] = det["gpus"], det["device_nodes"]
        acc["engine_has_gpu"] = int(bool(acc["engine_devices"]))
        sel = accel.select_backend(cfg.backend, acc["engine_devices"], cfg.device)
        acc.update(selected=sel["selected"], device=sel["device"], fallback=sel["fallback"], reason=sel["reason"])
        if sel["selected"] and sel["selected"] != "cpu":
            acc["gpu_layers_requested"] = cfg.ngl(sel["selected"])
            meta = accel.read_gguf_meta(cfg.model) if os.path.isfile(cfg.model) else {}
            dims = accel.dims_from_meta(meta)
            kv = accel.kv_cache_bytes(dims, cfg.n_prompt + cfg.n_gen)
            acc.update(model_dims=dims, kv_cache_estimate_bytes=kv)
            frac = 1.0
            if acc["gpu_layers_requested"] < accel.ALL_LAYERS and dims:
                frac = min(1.0, acc["gpu_layers_requested"] / (dims["layers"] + 1))
            need = int((model["size_bytes"] or 0) * frac) + (kv or 0) + cfg.backend_overhead
            acc["vram_check"] = accel.vram_decision(sel["device"], need, cfg.vram_reserve, cfg.vram_reserve_fraction)
            acc["gpu_weight_fraction"] = frac
        return acc

    def _config_export(self) -> dict:
        out = asdict(self.cfg)
        out["model"] = os.path.basename(self.cfg.model)
        out["engine"] = os.path.basename(self.cfg.engine)
        out["smoke_engine"] = os.path.basename(self.cfg.smoke_engine) if self.cfg.smoke_engine else None
        return out

    def run(self) -> dict:
        cfg = self.cfg
        t0 = self.clock()
        started = _now()
        inv = self.inventory or collect(self.system, campaign_id=self.campaign_id)
        eff = _fact_value(inv, "cpu", "effective_cpus")
        flags = []
        if isinstance(eff, (int, float)) and cfg.threads > eff:
            flags.append("threads_exceed_cpu_budget")
        model = engine = mem = None
        bench = {"executed": 0, "status": None, "reason_code": None, "reason": None,
                 "returncode": None, "duration_s": None, "command": [self._scrub(a) for a in bench_argv(cfg)],
                 "build_commit": None, "build_number": None, "engine_params": {}, "engine_output": None}
        tests, memory = [], {"peak_rss_bytes": None, "method": "getrusage(RUSAGE_CHILDREN).ru_maxrss "
                             "after the engine process exited", "oom_kill_events_delta": None}
        smoke = {"executed": 0, "status": None, "reason_code": None, "reason": None,
                 "command": [self._scrub(a) for a in smoke_argv(cfg)] if cfg.smoke_engine else None,
                 "duration_s": None, "output_excerpt": None,
                 "note": "llama-simple uses its default thread count; end-to-end check, not measured"}
        model_loaded, inference_ok = None, 0
        acc = {"requested": cfg.backend, "selected": None, "device": None, "fallback": 0, "reason": None,
               "engine_devices": [], "engine_devices_status": None, "detected_gpus": [], "device_nodes": {},
               "gpu_layers_requested": 0 if cfg.backend == "cpu" else None, "vram_check": None,
               "kv_cache_estimate_bytes": None, "model_dims": None, "engine_has_gpu": 0}
        offload, vram_info = None, {"status": UNAVAILABLE, "reason": "not a GPU run", "method": None,
                                    "sampling_interval_s": None, "baseline_bytes": None, "peak_bytes": None,
                                    "delta_bytes": None, "device_mapping": None}

        old = {}
        if threading.current_thread() is threading.main_thread():
            for s in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
                if s is not None:
                    old[s] = signal.signal(s, self._handler)
        try:
            model = self.check_model()
            engine = self.check_engine(cfg.engine, execute=model["status"] == SUCCESS)
            if model["status"] == SUCCESS and engine["status"] == SUCCESS:
                acc = self._select(model)   # CPU too: -dev none if the engine exposes GPU devices
            else:
                acc = {**acc, "selected": "cpu" if cfg.backend == "cpu" else None}
            host_fraction = 1.0 - acc.get("gpu_weight_fraction", 0.0) if acc["selected"] not in (None, "cpu") else 1.0
            mem = self.memory_check(inv, model["size_bytes"], host_fraction)
            gate = []
            if cfg.backend != "cpu" and acc["selected"] is None and model["status"] == SUCCESS \
                    and engine["status"] == SUCCESS:
                gate.append({"status": UNAVAILABLE, "reason_code": "backend_unavailable", "reason": acc["reason"]})
            if acc.get("vram_check") and not acc["vram_check"]["ok"]:
                gate.append({"status": INCOMPATIBLE, "reason_code": "insufficient_vram",
                             "reason": acc["vram_check"]["reason"]})
            pre = next(((x["status"], x["reason_code"], x["reason"])
                        for x in (model, engine, mem, *gate) if x["status"] != SUCCESS), None)
            if pre:
                bench.update(status=pre[0], reason_code=pre[1], reason=pre[2])
                if model["status"] != SUCCESS:
                    model_loaded = 0
            elif self.clock() - t0 + cfg.timeout_s > cfg.time_budget_s:
                bench.update(status=INTERRUPTED, reason_code="time_budget_exhausted",
                             reason="remaining time budget is shorter than the bench timeout")
            else:
                oom0, rss0 = self._oom_kills(), self.maxrss()
                bench.update(executed=1, status=INTERRUPTED, reason_code="user_interrupt",
                             reason="interrupted while running", command=[self._scrub(a) for a in bench_argv(cfg, acc)])
                gpu, how = accel.map_gpu(acc["device"], acc["detected_gpus"]) if acc["selected"] not in (None, "cpu") else (None, None)
                sampler = accel.VramSampler(self.system, gpu).start()
                try:
                    res = self.executor.run(bench_argv(cfg, acc), Limits(
                        cpu_seconds=cfg.threads * cfg.timeout_s + 30, affinity=self._mask(),
                        nice=cfg.nice), cfg.timeout_s)
                finally:
                    sampler.stop()
                if acc["selected"] not in (None, "cpu"):
                    if gpu is None:
                        vram_info.update(reason=f"no VRAM telemetry for this device: {how}", device_mapping=how)
                    elif sampler.peak is None:
                        vram_info.update(reason="vendor tool/sysfs returned no value", device_mapping=how)
                    else:
                        vram_info.update(status=SUCCESS, reason=None, device_mapping=how,
                                         method=f"device-wide used VRAM ({gpu['source']}), all processes, sampled",
                                         sampling_interval_s=sampler.interval, baseline_bytes=sampler.baseline,
                                         peak_bytes=sampler.peak,
                                         delta_bytes=None if sampler.baseline is None else sampler.peak - sampler.baseline)
                    offload = accel.parse_offload((res.extra or {}).get("stderr", ""))
                oom1, rss1 = self._oom_kills(), self.maxrss()
                if oom0 is not None and oom1 is not None:
                    memory["oom_kill_events_delta"] = oom1 - oom0
                if rss1 is not None and (rss0 is None or rss1 > rss0):
                    memory["peak_rss_bytes"] = rss1
                elif rss1 is not None:
                    memory["note"] = ("engine peak not above earlier child processes: "
                                      "value not attributable")
                bench.update(status=res.status, reason_code=res.reason_code,
                             reason=self._scrub(res.reason), returncode=res.returncode,
                             duration_s=round(res.duration_s, 3))
                if res.status == SUCCESS:
                    tests, model_loaded, inference_ok = self._parse(res.stdout, bench)
                    if offload is not None and accel.offload_mode(offload) not in ("gpu", "hybrid") and inference_ok:
                        inference_ok = 0  # measured, but not on the requested GPU: never labelled GPU
                        bench.update(status=FAILED, reason_code="gpu_offload_not_verified",
                                     reason="the engine logs show no model layer in GPU memory (device model "
                                            "buffer and offloaded-layer count required); results are kept but "
                                            "are not GPU measurements")
                else:
                    low = (res.reason or "").lower()
                    if memory.get("oom_kill_events_delta"):
                        bench.update(reason_code="out_of_memory",
                                     reason=self._scrub(f"OOM kill in cgroup; {res.reason}"))
                    elif res.status != TIMEOUT and res.reason_code == "tool_error":
                        bench["reason_code"] = "engine_error"
                    model_loaded = 0 if any(m in low for m in LOAD_FAILURE_MARKERS) else None
            self._acc = acc
            if cfg.smoke_engine and inference_ok:
                self._smoke(smoke, t0)
            elif cfg.smoke_engine:
                smoke.update(status=UNAVAILABLE, reason_code="not_run",
                             reason="smoke test runs only after a successful llama-bench run")
        except Interrupted:
            self.user_interrupted = True
            if bench["status"] is None:
                bench.update(status=INTERRUPTED, reason_code="user_interrupt",
                             reason="campaign interrupted by signal")
            if smoke["executed"] and smoke["status"] is None:
                smoke.update(status=INTERRUPTED, reason_code="user_interrupt",
                             reason="interrupted while running")
        finally:
            for s, h in old.items():
                signal.signal(s, h)
        stopped = {"status": INTERRUPTED, "reason_code": "user_interrupt",
                   "reason": "interrupted before this check completed"}
        if model is None:
            model = {**self._model_info(), **stopped}
        if engine is None:
            engine = {"path": os.path.basename(cfg.engine), "available": 0, **stopped}
        if mem is None:
            mem = {"usable_bytes": None, "required_bytes": cfg.memory_margin,
                   "basis": "not evaluated", **stopped}
        if cfg.smoke_engine is None:
            smoke.update(status=UNAVAILABLE, reason_code="not_run",
                         reason="no --smoke-engine given")
        elif smoke["status"] is None:
            smoke.update(status=INTERRUPTED, reason_code="user_interrupt",
                         reason="campaign interrupted by signal")

        doc = {
            "schema": INFERENCE_SCHEMA_ID, "schema_version": INFERENCE_SCHEMA_VERSION,
            "tool": {"name": "rcsbench", "version": __version__},
            "protocol": {"name": "llm-inference", "engine": "llama.cpp/llama-bench",
                         "version": INFERENCE_PROTOCOL_VERSION},
            "campaign_id": self.campaign_id, "run_id": self.run_id,
            "started_at": started, "finished_at": _now(),
            "outcome": {"model_loaded": model_loaded, "inference_ok": inference_ok,
                        "model_run_verified": int(bool(inference_ok)),
                        "status": bench["status"], "reason_code": bench["reason_code"],
                        "reason": bench["reason"], "user_interrupted": int(self.user_interrupted),
                        "flags": flags},
            "config": self._config_export(),
            "model": model, "engine": engine, "memory_check": mem,
            "bench": bench, "tests": tests, "memory": memory, "smoke": smoke,
            "budgets": {"time_budget_s": cfg.time_budget_s,
                        "time_used_s": round(self.clock() - t0, 3)},
            "accelerator": self._accelerator_record(acc, offload),
            "vram": vram_info,
            "inventory": inv, "execution": {},
            "limitations": list(LIMITATIONS) + [backend_limitation(self._accelerator_record(acc, offload))],
        }
        doc, report = privacy.redact(doc, self.system)
        doc["execution"]["privacy"] = report
        return doc

    def _accelerator_record(self, acc: dict, offload: dict | None) -> dict:
        mode = None if offload is None else accel.offload_mode(offload)
        selected = acc["selected"]
        if selected == "cpu":
            effective, verified = "cpu", None
        elif selected is None or offload is None:
            effective, verified = None, None
        else:
            effective, verified = (selected if mode in ("gpu", "hybrid") else "cpu"), int(mode in ("gpu", "hybrid"))
        rec = {k: acc.get(k) for k in ("requested", "selected", "device", "fallback", "reason", "engine_devices",
                                       "engine_devices_status", "detected_gpus", "device_nodes",
                                       "gpu_layers_requested", "vram_check", "kv_cache_estimate_bytes", "model_dims")}
        rec.update(effective=effective, mode="cpu" if effective == "cpu" else mode, offload_verified=verified,
                   layers_offloaded=(offload or {}).get("layers_offloaded"),
                   layers_total=(offload or {}).get("layers_total"),
                   engine_gpu_buffers_bytes=(offload or {}).get("gpu_buffer_bytes"),
                   evidence=[self._scrub(e) for e in (offload or {}).get("evidence", [])])
        return rec

    def _parse(self, out: str, bench: dict):
        try:
            entries = parse_bench_json(out)
        except ParseError as e:
            bench.update(status=FAILED, reason_code="parse_error", reason=str(e))
            return [], None, 0
        tests, kinds = [], set()
        for e in entries:
            kind = classify(e)
            ts, ns = e.get("samples_ts"), e.get("samples_ns")
            if kind is None or not isinstance(ts, list) or not ts or not all(
                    isinstance(v, (int, float)) for v in ts):
                continue
            kinds.add(kind)
            st = describe([float(v) for v in ts])
            tests.append({"test": kind, "n_prompt": e.get("n_prompt"), "n_gen": e.get("n_gen"),
                          "n_threads": e.get("n_threads"), "samples_ts": [float(v) for v in ts],
                          "samples_ns": [int(v) for v in ns] if isinstance(ns, list) else [],
                          "stats": {"unit": "tokens/s", **st},
                          "engine_avg_ts": e.get("avg_ts"), "engine_stddev_ts": e.get("stddev_ts"),
                          "expected_samples": self.cfg.repetitions,
                          "complete": int(len(ts) == self.cfg.repetitions)})
        first = entries[0] if entries else {}
        bench.update(build_commit=first.get("build_commit"), build_number=first.get("build_number"),
                     engine_params={k: first.get(k) for k in ENGINE_PARAM_KEYS if k in first},
                     model_type=first.get("model_type"), model_size=first.get("model_size"),
                     model_n_params=first.get("model_n_params"), cpu_info=first.get("cpu_info"))
        raw = []
        for e in entries:
            e = dict(e)
            if "model_filename" in e:
                e["model_filename"] = self._scrub(str(e["model_filename"]))
            raw.append(e)
        bench["engine_output"] = raw
        if {"pp", "tg"} - kinds:
            bench.update(status=FAILED, reason_code="parse_error",
                         reason=f"missing test(s) in llama-bench output: {sorted({'pp', 'tg'} - kinds)}")
            return tests, 1, 0
        return tests, 1, 1

    def _smoke(self, smoke: dict, t0: float) -> None:
        cfg = self.cfg
        chk = self.check_engine(cfg.smoke_engine, execute=False)
        if chk["status"] != SUCCESS:
            smoke.update(status=chk["status"], reason_code=chk["reason_code"], reason=chk["reason"])
            return
        if self.clock() - t0 + cfg.smoke_timeout_s > cfg.time_budget_s:
            smoke.update(status=INTERRUPTED, reason_code="time_budget_exhausted",
                         reason="remaining time budget is shorter than the smoke timeout")
            return
        argv = smoke_argv(cfg, getattr(self, "_acc", None))
        smoke.update(executed=1, command=[self._scrub(a) for a in argv])  # the command actually run
        r = self.executor.run(argv, Limits(cpu_seconds=8 * cfg.smoke_timeout_s,
                                           affinity=self._mask(), nice=cfg.nice),
                              cfg.smoke_timeout_s)
        text = (r.stdout or "").strip()
        smoke.update(duration_s=round(r.duration_s, 3), output_excerpt=self._scrub(text[:500]) or None)
        if r.status == SUCCESS and text:
            smoke.update(status=SUCCESS)
        elif r.status == SUCCESS:
            smoke.update(status=FAILED, reason_code="engine_error", reason="no text produced")
        else:
            code = "timeout" if r.status == TIMEOUT else "engine_error"
            smoke.update(status=r.status, reason_code=code, reason=self._scrub(r.reason))

