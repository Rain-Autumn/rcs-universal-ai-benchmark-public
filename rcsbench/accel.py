"""GPU backends for llama.cpp (CUDA, HIP/ROCm, Vulkan): detection, backend selection,
proof of offload and VRAM observation.

Facts verified in llama.cpp v1.1.0:
- engine device names: `CUDA<n>` (CUDA), `ROCm<n>` (HIP build), `Vulkan<n>` (Vulkan);
- `llama-bench --list-devices` prints `  <name>: <description> (<total> MiB, <free> MiB free)`
  or `  (none)`;
- the JSON fields `backends` and `gpu_info` list compiled/available backends and GPUs: they
  are NOT evidence that a run used a GPU;
- with `-v`, the loader logs `offloaded X/Y layers to GPU` and, per buffer,
  `<buffer> model buffer size = N MiB` / `<buffer> KV buffer size = N MiB`: a non-CPU
  buffer is the evidence of offload used here.
"""

from __future__ import annotations

import re
import struct
import threading

BACKENDS = ("cpu", "cuda", "hip", "vulkan")
DEVICE_PREFIX = {"cuda": "CUDA", "hip": "ROCm", "vulkan": "Vulkan"}
AUTO_ORDER = ("cuda", "hip", "vulkan")
ALL_LAYERS = 999  # llama-bench -ngl value meaning "all layers" (capped by the model)
MIB = 1024 * 1024
GGUF_MAX_KV = 65536          # bounds for the metadata reader: a damaged or non-GGUF file
GGUF_MAX_STR = 16 * MIB      # must not make it allocate or loop without limit
DEVICE_RE = re.compile(r"^\s+(?P<name>[A-Za-z]+\d+):\s+(?P<desc>.*?)\s+\((?P<total>\d+) MiB, (?P<free>\d+) MiB free\)\s*$")
OFFLOAD_RE = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
BUFFER_RE = re.compile(r":\s+(?P<name>\S+)\s+(?P<kind>model|KV) buffer size =\s+(?P<mib>[\d.]+) MiB")


# ---------------------------------------------------------------- GGUF metadata
def read_gguf_meta(path: str) -> dict:
    """Minimal GGUF v2/v3 metadata reader: architecture and attention dimensions needed for
    a KV-cache estimate. Returns {} if the file cannot be parsed."""
    want_suffix = ("block_count", "attention.head_count", "attention.head_count_kv",
                   "embedding_length", "attention.key_length", "attention.value_length")
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    out = {}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return {}
            version, = struct.unpack("<I", f.read(4))
            if version < 2:
                return {}
            _, n_kv = struct.unpack("<QQ", f.read(16))
            if n_kv > GGUF_MAX_KV:
                return {}

            def rstr():
                n, = struct.unpack("<Q", f.read(8))
                if n > GGUF_MAX_STR:
                    raise ValueError("implausible GGUF string length")
                return f.read(n).decode("utf-8", "replace")

            def skip(t):
                if t == 8:
                    n, = struct.unpack("<Q", f.read(8)); f.seek(n, 1)
                elif t == 9:
                    et, n = struct.unpack("<IQ", f.read(12))
                    if et == 8:
                        for _ in range(n):
                            m, = struct.unpack("<Q", f.read(8)); f.seek(m, 1)
                    else:
                        f.seek(sizes[et] * n, 1)
                else:
                    f.seek(sizes[t], 1)
            for _ in range(n_kv):
                key = rstr()
                t, = struct.unpack("<I", f.read(4))
                if key == "general.architecture" and t == 8:
                    out["architecture"] = rstr()
                elif key.endswith(want_suffix) and t in fmt:
                    out[key.split(".", 1)[1]], = struct.unpack(fmt[t], f.read(sizes[t]))
                else:
                    skip(t)
    except (OSError, struct.error, KeyError, ValueError, OverflowError, MemoryError):
        return {}
    return out


def dims_from_meta(meta: dict) -> dict | None:
    try:
        heads, emb = meta["attention.head_count"], meta["embedding_length"]
        kd = meta.get("attention.key_length") or emb // heads
        vd = meta.get("attention.value_length") or kd
        return {"layers": int(meta["block_count"]), "kv_heads": int(meta.get("attention.head_count_kv", heads)),
                "head_dim_k": int(kd), "head_dim_v": int(vd)}
    except (KeyError, TypeError, ZeroDivisionError):
        return None


def kv_cache_bytes(dims: dict | None, ctx: int, bytes_per_value: int = 2) -> int | None:
    """f16 KV cache estimate: layers x ctx x kv_heads x (head_dim_k + head_dim_v) x 2 bytes."""
    if not dims:
        return None
    return dims["layers"] * ctx * dims["kv_heads"] * (dims["head_dim_k"] + dims["head_dim_v"]) * bytes_per_value


# ---------------------------------------------------------------- detection
def parse_list_devices(text: str) -> list[dict]:
    devs = []
    for line in (text or "").splitlines():
        m = DEVICE_RE.match(line)
        if not m:
            continue
        name = m.group("name")
        backend = next((b for b, p in DEVICE_PREFIX.items() if re.fullmatch(p + r"\d+", name)), "other")
        devs.append({"name": name, "backend": backend, "description": m.group("desc"),
                     "total_bytes": int(m.group("total")) * MIB, "free_bytes": int(m.group("free")) * MIB})
    return devs


def detect_gpus(system) -> dict:
    """GPUs visible to this process, from vendor tools/sysfs (independent of the engine)."""
    gpus, notes = [], []
    r = system.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free,driver_version",
                    "--format=csv,noheader,nounits"])
    if r.status == "success":
        for line in r.stdout.strip().splitlines():
            v = [x.strip() for x in line.split(",")]
            if len(v) == 6:
                try:
                    gpus.append({"vendor": "NVIDIA", "index": int(v[0]), "name": v[1],
                                 "vram_total_bytes": int(float(v[2])) * MIB, "vram_used_bytes": int(float(v[3])) * MIB,
                                 "vram_free_bytes": int(float(v[4])) * MIB, "driver": v[5], "source": "nvidia-smi"})
                except ValueError:
                    notes.append("unparseable nvidia-smi line")
    else:
        notes.append(f"nvidia-smi: {r.reason}")
    for card in system.listdir("/sys/class/drm"):
        if not re.fullmatch(r"card\d+", card):
            continue
        vendor, _ = system.read(f"/sys/class/drm/{card}/device/vendor")
        if (vendor or "").strip().lower() != "0x1002":
            continue
        tot, _ = system.read(f"/sys/class/drm/{card}/device/mem_info_vram_total")
        used, _ = system.read(f"/sys/class/drm/{card}/device/mem_info_vram_used")
        drv, _ = system.read("/sys/module/amdgpu/version")
        try:
            t, u = int(tot), int(used)
        except (TypeError, ValueError):
            t = u = None
        gpus.append({"vendor": "AMD", "index": int(card[4:]), "name": f"AMD GPU ({card})",
                     "vram_total_bytes": t, "vram_used_bytes": u,
                     "vram_free_bytes": None if t is None else t - u,
                     "driver": (drv or "").strip() or None, "source": f"sysfs {card} (amdgpu)"})
    access = {p: int(system.exists(p)) for p in ("/dev/nvidiactl", "/dev/dxg", "/dev/kfd", "/dev/dri")}
    return {"gpus": gpus, "device_nodes": access, "notes": notes}


def select_backend(requested: str, engine_devices: list[dict], forced_device: str | None = None) -> dict:
    """Deterministic selection. Explicit GPU backends never fall back; `auto` falls back to
    CPU only explicitly (fallback=1 with the reason)."""
    sel = {"requested": requested, "selected": None, "device": None, "fallback": 0, "reason": None}
    if requested == "cpu":
        sel["selected"] = "cpu"
        return sel
    order = AUTO_ORDER if requested == "auto" else (requested,)
    for b in order:
        cands = [d for d in engine_devices if d["backend"] == b and (not forced_device or d["name"] == forced_device)]
        if cands:
            dev = sorted(cands, key=lambda d: (-d["free_bytes"], d["name"]))[0]
            sel.update(selected=b, device=dev)
            return sel
    if requested == "auto":
        sel.update(selected="cpu", fallback=1,
                   reason="no GPU device usable by the engine (llama-bench --list-devices); CPU used")
    else:
        sel["reason"] = f"the engine exposes no {requested} device" + (f" named {forced_device}" if forced_device else "")
    return sel


def is_device_buffer(name: str) -> bool:
    """A buffer in device memory. `CPU*` buffers and `<backend>_Host` buffers (CUDA_Host,
    ROCm_Host, Vulkan_Host...: pinned host RAM that llama.cpp prefers for tensors kept on the
    CPU) are host memory, never evidence of GPU use."""
    n = name.upper()
    return not n.startswith("CPU") and not n.endswith("_HOST")


def parse_offload(stderr: str) -> dict:
    """Evidence of where the model and KV cache were allocated (llama.cpp -v logs).

    Model buffers are printed once per model load, possibly in several pieces (summed); KV
    buffers once per context, i.e. repeated for each llama-bench test (largest kept). Only
    device buffers count in gpu_buffer_bytes and in the evidence."""
    out = {"layers_offloaded": None, "layers_total": None, "model_buffers": {}, "kv_buffers": {},
           "gpu_model_bytes": 0, "gpu_buffer_bytes": 0, "evidence": []}
    for line in (stderr or "").splitlines():
        m = OFFLOAD_RE.search(line)
        if m:
            out["layers_offloaded"], out["layers_total"] = int(m.group(1)), int(m.group(2))
            out["evidence"].append(line.strip()[:200])
        b = BUFFER_RE.search(line)
        if b:
            name, nbytes = b.group("name"), int(float(b.group("mib")) * MIB)
            if b.group("kind") == "model":
                out["model_buffers"][name] = out["model_buffers"].get(name, 0) + nbytes
            else:
                out["kv_buffers"][name] = max(out["kv_buffers"].get(name, 0), nbytes)
            if is_device_buffer(name) and line.strip()[:200] not in out["evidence"]:
                out["evidence"].append(line.strip()[:200])
    out["gpu_model_bytes"] = sum(v for k, v in out["model_buffers"].items() if is_device_buffer(k))
    out["gpu_buffer_bytes"] = out["gpu_model_bytes"] + sum(
        v for k, v in out["kv_buffers"].items() if is_device_buffer(k))
    out["evidence"] = out["evidence"][:12]
    return out


def offload_mode(off: dict) -> str | None:
    """cpu, gpu (all layers) or hybrid (some layers), from model buffers in device memory and
    the engine's own layer count; None when the evidence is incomplete (never verified)."""
    if off.get("gpu_model_bytes", off["gpu_buffer_bytes"]) <= 0:
        return "cpu"
    if off["layers_offloaded"] is None or not off["layers_total"]:
        return None
    if off["layers_offloaded"] == 0:
        return "cpu"
    return "hybrid" if off["layers_offloaded"] < off["layers_total"] else "gpu"


# ---------------------------------------------------------------- VRAM observation
def map_gpu(device: dict | None, gpus: list[dict]) -> tuple[dict | None, str]:
    """Match the engine device with a vendor-tool GPU (for VRAM sampling)."""
    if not device:
        return None, "no device"
    vendor = {"cuda": "NVIDIA", "hip": "AMD"}.get(device["backend"])
    cands = [g for g in gpus if vendor is None or g["vendor"] == vendor]
    if len(cands) == 1:
        return cands[0], "single GPU of this vendor"
    named = [g for g in cands if g["name"] and g["name"] in device["description"]]
    if len(named) == 1:
        return named[0], "matched by name"
    return None, "ambiguous or no vendor GPU for this engine device"


def read_vram_used(system, gpu: dict) -> int | None:
    if gpu["vendor"] == "NVIDIA":
        r = system.run(["nvidia-smi", f"--id={gpu['index']}", "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits"])
        try:
            return int(float(r.stdout.strip().splitlines()[0])) * MIB if r.status == "success" else None
        except (ValueError, IndexError):
            return None
    t, _ = system.read(f"/sys/class/drm/card{gpu['index']}/device/mem_info_vram_used")
    try:
        return int(t)
    except (TypeError, ValueError):
        return None


class VramSampler:
    """Samples device-wide VRAM used (all processes) while the engine runs."""

    def __init__(self, system, gpu: dict | None, interval_s: float = 0.5):
        self.system, self.gpu, self.interval = system, gpu, interval_s
        self.baseline = self.peak = None
        self._stop = threading.Event()
        self._th = None

    def start(self):
        if not self.gpu:
            return self
        self.baseline = read_vram_used(self.system, self.gpu)
        self.peak = self.baseline

        def loop():
            while not self._stop.is_set():
                v = read_vram_used(self.system, self.gpu)
                if v is not None and (self.peak is None or v > self.peak):
                    self.peak = v
                self._stop.wait(self.interval)
        self._th = threading.Thread(target=loop, daemon=True)
        self._th.start()
        return self

    def stop(self):
        self._stop.set()
        if self._th:
            self._th.join(3)
        return self


def vram_decision(device: dict, need: int, reserve_bytes: int, reserve_fraction: float) -> dict:
    """Pre-validation on the selected device: need (estimate) <= free - reserve."""
    reserve = max(reserve_bytes, int(reserve_fraction * device["total_bytes"]))
    usable = device["free_bytes"] - reserve
    d = {"ok": need <= usable, "device": device["name"], "free_bytes": device["free_bytes"],
         "total_bytes": device["total_bytes"], "reserve_bytes": reserve, "usable_bytes": usable,
         "need_bytes": need, "free_source": "engine (llama-bench --list-devices)",
         "need_basis": "estimate: offloaded weights + KV cache + backend overhead", "reason": None}
    if not d["ok"]:
        d["reason"] = f"estimated VRAM need {need} B > free {device['free_bytes']} B - reserve {reserve} B"
    return d

