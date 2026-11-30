"""GPU backends of `rcsbench infer` with SIMULATED engine output (llama-bench --list-devices
and -v log lines in the llama.cpp v1.1.0 format), simulated nvidia-smi and amdgpu sysfs.
These tests never touch a GPU: they are not evidence of a real GPU inference."""

import json
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rcsbench import accel, validate  # noqa: E402
from rcsbench.executor import ExecResult  # noqa: E402
from rcsbench.system import CmdResult  # noqa: E402
from rcsbench.model import FAILED, INCOMPATIBLE, SUCCESS, UNAVAILABLE  # noqa: E402
from test_inference import Base  # noqa: E402
from test_inventory import FakeSystem  # noqa: E402

MIB = 2 ** 20
CUDA_DEV = "  CUDA0: NVIDIA GeForce RTX 4070 (12282 MiB, 11000 MiB free)"
ROCM_DEV = "  ROCm0: AMD Radeon RX 7900 XTX (24560 MiB, 24000 MiB free)"
VULKAN_DEV = "  Vulkan0: AMD Radeon RX 7900 XTX (RADV NAVI31) (24560 MiB, 23000 MiB free)"


def gpu_log(dev, off=25, total=25, gpu_mib=373.71):
    lines = [f"load_tensors: offloaded {off}/{total} layers to GPU",
             "load_tensors:   CPU_Mapped model buffer size =   137.94 MiB"]
    if gpu_mib:
        lines += [f"load_tensors:        {dev} model buffer size =   {gpu_mib} MiB",
                  f"llama_kv_cache:      {dev} KV buffer size =     6.00 MiB"]
    return "\n".join(lines) + "\n"


def gguf_bytes(layers=24, kv_heads=2, heads=14, emb=896):
    """Minimal GGUF v3 header with the KV keys read by accel.read_gguf_meta."""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    kvs = [(s("general.architecture"), 8, s("qwen2")),
           (s("qwen2.block_count"), 4, struct.pack("<I", layers)),
           (s("qwen2.attention.head_count"), 4, struct.pack("<I", heads)),
           (s("qwen2.attention.head_count_kv"), 4, struct.pack("<I", kv_heads)),
           (s("qwen2.embedding_length"), 4, struct.pack("<I", emb))]
    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs))
    for k, t, v in kvs:
        out += k + struct.pack("<I", t) + v
    return out + b"\0" * 64


class GpuBase(Base):
    devices = ""
    log = ""
    commands = None

    def setUp(self):
        super().setUp()
        self.model = self._file("models/qwen2.5-0.5b-instruct-q4_k_m.gguf", gguf_bytes())
        self.system = FakeSystem(self.root, self.commands or {})

    def nvidia(self, free_mib=11000, used_mib=1282):
        self.system.commands = {
            "nvidia-smi --query-gpu=index": CmdResult(
                SUCCESS, f"0, NVIDIA GeForce RTX 4070, 12282, {used_mib}, {free_mib}, 560.94\n", 0, None),
            "nvidia-smi --id=0": CmdResult(SUCCESS, f"{used_mib + 500}\n", 0, None)}

    def amd(self, card="card1"):
        for rel, val in (("vendor", "0x1002"), ("mem_info_vram_total", str(24560 * MIB)),
                         ("mem_info_vram_used", str(560 * MIB))):
            self._root_file(f"sys/class/drm/{card}/device/{rel}", val + "\n")
        self._root_file("sys/module/amdgpu/version", "6.10.5\n")

    def _root_file(self, rel, text):
        p = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text)

    def gpu_job(self, devices, log="", **cfg):
        def hook(a):
            if a[1] == "--list-devices":
                return ExecResult(SUCCESS, "Available devices:\n" + (devices or "  (none)") + "\n", 0, 0.1)
            return None
        job = self.job(self.cfg(**cfg), hook=hook)
        orig = self.eng.run

        def run(argv, limits, timeout, redact=None):
            r = orig(argv, limits, timeout, redact)
            if os.path.basename(argv[0]) == "llama-bench" and argv[1] not in ("--version", "--list-devices"):
                r = ExecResult(r.status, r.stdout, r.returncode, r.duration_s, r.reason_code, r.reason,
                               extra={"stderr": log})
            return r
        self.eng.run = run
        return job

    def argv(self):
        return self.bench_calls()[0][0]


class TestCpu(GpuBase):
    def test_cpu_only_engine(self):
        doc = self.gpu_job("", backend="cpu").run()
        self.assertValid(doc)
        a = doc["accelerator"]
        self.assertEqual((a["requested"], a["selected"], a["effective"], a["mode"]), ("cpu", "cpu", "cpu", "cpu"))
        self.assertEqual(self.argv()[self.argv().index("-ngl") + 1], "0")
        self.assertNotIn("-dev", self.argv())
        self.assertEqual(doc["vram"]["status"], UNAVAILABLE)
        self.assertEqual(doc["schema_version"], "1.2.0")

    def test_cpu_on_gpu_capable_engine_forces_no_device(self):
        doc = self.gpu_job(CUDA_DEV, backend="cpu").run()
        self.assertValid(doc)
        self.assertEqual(self.argv()[self.argv().index("-dev") + 1], "none")
        self.assertEqual(doc["accelerator"]["effective"], "cpu")


class TestCuda(GpuBase):
    def test_cuda_available_offload_proven(self):
        self.nvidia()
        doc = self.gpu_job(CUDA_DEV, gpu_log("CUDA0"), backend="cuda").run()
        self.assertValid(doc)
        a, o = doc["accelerator"], doc["outcome"]
        self.assertEqual((o["status"], o["inference_ok"]), (SUCCESS, 1))
        self.assertEqual((a["selected"], a["effective"], a["mode"], a["offload_verified"]), ("cuda", "cuda", "gpu", 1))
        self.assertEqual((a["layers_offloaded"], a["layers_total"]), (25, 25))
        self.assertGreater(a["engine_gpu_buffers_bytes"], 370 * MIB)
        self.assertEqual(a["device"]["name"], "CUDA0")
        self.assertEqual(a["detected_gpus"][0]["vendor"], "NVIDIA")
        self.assertEqual(a["model_dims"]["layers"], 24)
        self.assertGreater(a["kv_cache_estimate_bytes"], 0)
        argv = self.argv()
        self.assertEqual((argv[argv.index("-dev") + 1], argv[argv.index("-ngl") + 1]), ("CUDA0", "999"))
        self.assertIn("-v", argv)
        v = doc["vram"]
        self.assertEqual(v["status"], SUCCESS)
        self.assertEqual(v["baseline_bytes"], 1782 * MIB)
        self.assertIn("nvidia-smi", v["method"])

    def test_cuda_unavailable_never_falls_back(self):
        self.nvidia()  # GPU present, but the engine has no CUDA device (CPU build)
        doc = self.gpu_job("", backend="cuda").run()
        self.assertValid(doc)
        o, a = doc["outcome"], doc["accelerator"]
        self.assertEqual((o["status"], o["reason_code"], o["inference_ok"]), (UNAVAILABLE, "backend_unavailable", 0))
        self.assertIsNone(a["selected"])
        self.assertEqual(self.bench_calls(), [])

    def test_gpu_without_compatible_backend_auto_explicit_cpu_fallback(self):
        self.nvidia()
        doc = self.gpu_job("", backend="auto").run()
        self.assertValid(doc)
        a = doc["accelerator"]
        self.assertEqual((a["requested"], a["selected"], a["effective"], a["fallback"]), ("auto", "cpu", "cpu", 1))
        self.assertIn("no GPU device usable", a["reason"])
        self.assertEqual(doc["outcome"]["status"], SUCCESS)
        self.assertEqual(len(a["detected_gpus"]), 1)  # the GPU is reported, not hidden

    def test_insufficient_vram_runs_nothing(self):
        self.nvidia()
        small = "  CUDA0: NVIDIA GeForce RTX 4070 (12282 MiB, 900 MiB free)"
        doc = self.gpu_job(small, backend="cuda").run()
        self.assertValid(doc)
        o = doc["outcome"]
        self.assertEqual((o["status"], o["reason_code"]), (INCOMPATIBLE, "insufficient_vram"))
        self.assertFalse(doc["accelerator"]["vram_check"]["ok"])
        self.assertEqual(self.bench_calls(), [])

    def test_sufficient_vram_check_recorded(self):
        self.nvidia()
        doc = self.gpu_job(CUDA_DEV, gpu_log("CUDA0"), backend="cuda").run()
        vc = doc["accelerator"]["vram_check"]
        self.assertTrue(vc["ok"])
        self.assertEqual(vc["reserve_bytes"], max(1024 * MIB, int(0.05 * 12282 * MIB)))

    def test_partial_offload_is_hybrid(self):
        self.nvidia()
        doc = self.gpu_job(CUDA_DEV, gpu_log("CUDA0", off=10), backend="cuda", gpu_layers=10).run()
        self.assertValid(doc)
        a = doc["accelerator"]
        self.assertEqual((a["mode"], a["effective"], a["layers_offloaded"]), ("hybrid", "cuda", 10))
        self.assertEqual(self.argv()[self.argv().index("-ngl") + 1], "10")

    def test_offload_not_proven_is_a_failure(self):
        self.nvidia()
        doc = self.gpu_job(CUDA_DEV, gpu_log("CUDA0", off=0, gpu_mib=None), backend="cuda").run()
        self.assertValid(doc)
        o, a = doc["outcome"], doc["accelerator"]
        self.assertEqual((o["status"], o["reason_code"], o["inference_ok"]), (FAILED, "gpu_offload_not_verified", 0))
        self.assertEqual((a["effective"], a["offload_verified"]), ("cpu", 0))

    def test_forced_device_and_most_free_choice(self):
        two = CUDA_DEV + "\n  CUDA1: NVIDIA GeForce RTX 4070 (12282 MiB, 11500 MiB free)"
        self.assertEqual(accel.select_backend("cuda", accel.parse_list_devices(two))["device"]["name"], "CUDA1")
        self.assertEqual(accel.select_backend("cuda", accel.parse_list_devices(two), "CUDA0")["device"]["name"],
                         "CUDA0")
        doc = self.gpu_job(two, gpu_log("CUDA1"), backend="cuda").run()
        self.assertEqual(doc["accelerator"]["device"]["name"], "CUDA1")
        # two NVIDIA cards with the same name: VRAM telemetry is not attributed to a guess
        self.assertEqual(doc["vram"]["status"], UNAVAILABLE)


class TestHipVulkan(GpuBase):
    def test_hip_available_with_amd_sysfs(self):
        self.amd()
        doc = self.gpu_job(ROCM_DEV, gpu_log("ROCm0"), backend="hip").run()
        self.assertValid(doc)
        a, v = doc["accelerator"], doc["vram"]
        self.assertEqual((a["selected"], a["effective"], a["offload_verified"]), ("hip", "hip", 1))
        self.assertEqual(self.argv()[self.argv().index("-dev") + 1], "ROCm0")
        self.assertEqual(a["detected_gpus"][0]["vendor"], "AMD")
        self.assertEqual(a["detected_gpus"][0]["driver"], "6.10.5")
        self.assertEqual((v["status"], v["baseline_bytes"]), (SUCCESS, 560 * MIB))
        self.assertIn("sysfs", v["method"])

    def test_hip_unavailable(self):
        self.amd()
        doc = self.gpu_job(VULKAN_DEV, backend="hip").run()
        self.assertValid(doc)
        self.assertEqual(doc["outcome"]["reason_code"], "backend_unavailable")
        self.assertEqual(self.bench_calls(), [])

    def test_vulkan_available_vram_telemetry_reason(self):
        doc = self.gpu_job(VULKAN_DEV, gpu_log("Vulkan0"), backend="vulkan").run()
        self.assertValid(doc)
        a, v = doc["accelerator"], doc["vram"]
        self.assertEqual((a["effective"], a["mode"]), ("vulkan", "gpu"))
        self.assertEqual(v["status"], UNAVAILABLE)  # no vendor tool visible: stated, not invented
        self.assertIn("no VRAM telemetry", v["reason"])

    def test_vulkan_unavailable(self):
        doc = self.gpu_job(CUDA_DEV, backend="vulkan").run()
        self.assertEqual(doc["outcome"]["reason_code"], "backend_unavailable")

    def test_auto_prefers_cuda_then_hip_then_vulkan(self):
        devs = accel.parse_list_devices("\n".join([VULKAN_DEV, ROCM_DEV]))
        self.assertEqual(accel.select_backend("auto", devs)["selected"], "hip")
        devs = accel.parse_list_devices(VULKAN_DEV)
        self.assertEqual(accel.select_backend("auto", devs)["selected"], "vulkan")


class TestParsersAndValidator(GpuBase):
    def test_list_devices_parser(self):
        devs = accel.parse_list_devices("Available devices:\n" + VULKAN_DEV + "\n")
        self.assertEqual(devs[0]["name"], "Vulkan0")
        self.assertEqual(devs[0]["backend"], "vulkan")
        self.assertEqual(devs[0]["free_bytes"], 23000 * MIB)
        self.assertEqual(accel.parse_list_devices("Available devices:\n  (none)\n"), [])

    def test_gguf_dims_and_kv(self):
        dims = accel.dims_from_meta(accel.read_gguf_meta(self.model))
        self.assertEqual(dims, {"layers": 24, "kv_heads": 2, "head_dim_k": 64, "head_dim_v": 64})
        self.assertEqual(accel.kv_cache_bytes(dims, 160), 2 * 24 * 160 * 2 * 64 * 2)

    def test_validator_rejects_gpu_label_without_proof(self):
        self.nvidia()
        doc = self.gpu_job(CUDA_DEV, gpu_log("CUDA0"), backend="cuda").run()
        doc["accelerator"]["offload_verified"] = 0
        self.assertTrue(any("offload_verified" in e for e in validate.check_document(doc)))
        doc["accelerator"].update(offload_verified=1, effective="cpu")
        self.assertTrue(any("selected backend as effective" in e for e in validate.check_document(doc)))

    @unittest.skipUnless(__import__("importlib").util.find_spec("jsonschema"),
                         "jsonschema not installed: reference validation not run")
    def test_jsonschema_gpu_documents(self):
        import jsonschema
        schema = validate.load_schema("inference-1.2.0.schema.json")
        self.nvidia()
        docs = [self.gpu_job(CUDA_DEV, gpu_log("CUDA0"), backend="cuda").run(),
                self.gpu_job("", backend="cuda").run(),
                self.gpu_job(CUDA_DEV, gpu_log("CUDA0", off=0, gpu_mib=None), backend="cuda").run(),
                self.gpu_job("", backend="auto").run()]
        for d in docs:
            jsonschema.validate(d, schema)

    def test_cli_backend_options(self):
        from rcsbench import cli
        a = cli.build_parser().parse_args(["infer", "--model", "/m", "--engine", "/e", "--backend", "hip",
                                           "--gpu-layers", "12", "--device", "ROCm0"])
        self.assertEqual((a.backend, a.gpu_layers, a.device), ("hip", "12", "ROCm0"))
        with self.assertRaises(SystemExit):
            cli.build_parser().parse_args(["infer", "--model", "/m", "--engine", "/e", "--backend", "metal"])


REAL_HEAD = """load_tensors: offloading output layer to GPU
load_tensors: offloading 23 repeating layers to GPU
load_tensors: offloaded 25/25 layers to GPU
load_tensors:   CPU_Mapped model buffer size =    89.26 MiB
load_tensors:        CUDA0 model buffer size =   373.73 MiB
llama_kv_cache:      CUDA0 KV buffer size =     3.00 MiB
"""  # line layout observed with llama.cpp 1715275 + CUDA on an RTX 4060 (2026-11-29)


def verbose_log(noise_bytes=340_000):
    """Evidence near the start, then hundreds of KiB of -v output, as in the real log."""
    noise = "".join(f"create_tensor: loading tensor blk.{i % 24}.ffn_up.weight\n" for i in range(noise_bytes // 45))
    return "llama_model_loader: loaded meta data\n" + REAL_HEAD + noise + "llama_perf_context_print: total time\n"


class TestRegressionRealGpuRun(GpuBase):
    """Defects found by the first real CUDA run (RTX 4060, 2026-11-29)."""

    def test_keep_log_keeps_head_evidence(self):
        from rcsbench.executor import STDERR_HEAD_KEEP, STDERR_TAIL_KEEP, keep_log
        log = verbose_log()
        self.assertGreater(len(log), STDERR_TAIL_KEEP)          # the old tail-only cut lost it
        self.assertEqual(accel.parse_offload(log[-STDERR_TAIL_KEEP:])["gpu_buffer_bytes"], 0)
        off = accel.parse_offload(keep_log(log))
        self.assertEqual((off["layers_offloaded"], off["layers_total"]), (25, 25))
        self.assertGreater(off["gpu_buffer_bytes"], 370 * MIB)
        huge = "x" * (STDERR_HEAD_KEEP + STDERR_TAIL_KEEP + 10)
        kept = keep_log(huge)
        self.assertIn("[rcsbench: 10 characters omitted]", kept)
        self.assertLess(len(kept), len(huge) + 64)

    @unittest.skipUnless(sys.platform.startswith("linux"), "process limits are Linux-only")
    def test_process_executor_returns_head_of_long_stderr(self):
        from rcsbench.executor import Limits, ProcessExecutor
        code = ("import sys; sys.stderr.write(open(sys.argv[1]).read()); print('[]')")
        path = os.path.join(self.dir, "log.txt")
        with open(path, "w") as f:
            f.write(verbose_log())
        r = ProcessExecutor().run([sys.executable, "-c", code, path], Limits(), 30)
        self.assertEqual(r.status, SUCCESS, r.reason)
        self.assertEqual(accel.offload_mode(accel.parse_offload(r.extra["stderr"])), "gpu")

    def test_long_verbose_log_is_verified(self):
        from rcsbench.executor import keep_log
        self.nvidia()
        doc = self.gpu_job(CUDA_DEV, keep_log(verbose_log()), backend="cuda").run()
        self.assertValid(doc)
        a = doc["accelerator"]
        self.assertEqual((doc["outcome"]["status"], a["effective"], a["offload_verified"]), (SUCCESS, "cuda", 1))

    def test_plan_and_smoke_show_gpu_commands(self):
        self.nvidia()
        job = self.gpu_job(CUDA_DEV, gpu_log("CUDA0"), backend="cuda")
        plan = job.plan()
        bench, smoke = plan["commands"]["bench"], plan["commands"]["smoke"]
        self.assertEqual((bench[bench.index("-ngl") + 1], bench[bench.index("-dev") + 1]), ("999", "CUDA0"))
        self.assertEqual(smoke[smoke.index("-ngl") + 1], "999")
        doc = self.gpu_job(CUDA_DEV, gpu_log("CUDA0"), backend="cuda").run()
        cmd = doc["smoke"]["command"]
        self.assertEqual((doc["smoke"]["executed"], cmd[cmd.index("-ngl") + 1]), (1, "999"))


# Real -v lines captured on 2026-11-29 (llama.cpp 1715275 + CUDA 13.1, RTX 4060 Laptop, Qwen2.5-0.5B
# Q4_K_M, default mmap loading); KV lines are printed once per context (twice with pp + tg).
REAL_NGL0 = """load_tensors: offloading 0 repeating layers to GPU
load_tensors: offloaded 0/25 layers to GPU
load_tensors:   CPU_Mapped model buffer size =   462.96 MiB
llama_kv_cache:        CPU KV buffer size =     3.00 MiB
sched_reserve:      CUDA0 compute buffer size =   156.93 MiB
sched_reserve:  CUDA_Host compute buffer size =     4.78 MiB
llama_kv_cache:        CPU KV buffer size =     3.00 MiB
"""
REAL_NGL10 = """load_tensors: offloading 9 repeating layers to GPU
load_tensors: offloading output layer to GPU
load_tensors: offloaded 10/25 layers to GPU
load_tensors:   CPU_Mapped model buffer size =   158.58 MiB
load_tensors:   CPU_Mapped model buffer size =    70.43 MiB
load_tensors:   CPU_Mapped model buffer size =     9.27 MiB
load_tensors:        CUDA0 model buffer size =   224.70 MiB
llama_context:  CUDA_Host  output buffer size =     0.58 MiB
llama_kv_cache:        CPU KV buffer size =     1.88 MiB
llama_kv_cache:      CUDA0 KV buffer size =     1.12 MiB
sched_reserve:      CUDA0 compute buffer size =    18.98 MiB
llama_kv_cache:        CPU KV buffer size =     1.88 MiB
llama_kv_cache:      CUDA0 KV buffer size =     1.12 MiB
"""
REAL_NGL999 = """load_tensors: offloading 23 repeating layers to GPU
load_tensors: offloading output layer to GPU
load_tensors: offloaded 25/25 layers to GPU
load_tensors:   CPU_Mapped model buffer size =    89.26 MiB
load_tensors:        CUDA0 model buffer size =   373.73 MiB
llama_context:  CUDA_Host  output buffer size =     0.58 MiB
llama_kv_cache:      CUDA0 KV buffer size =     3.00 MiB
sched_reserve:  CUDA_Host compute buffer size =     0.45 MiB
llama_kv_cache:      CUDA0 KV buffer size =     3.00 MiB
"""
# Weights kept on the CPU in pinned host memory (what llama.cpp does without mmap): host RAM.
HOST_PINNED = """load_tensors: offloaded 0/25 layers to GPU
load_tensors:   CPU_Mapped model buffer size =    89.26 MiB
load_tensors: {dev}_Host model buffer size =   373.73 MiB
llama_kv_cache: {dev}_Host KV buffer size =     3.00 MiB
"""


class TestOffloadClassificationFinalAudit(GpuBase):
    """Fix A (v1 final audit): GPU offload is proven only by model buffers in device memory and
    the engine's offloaded-layer count; host-pinned buffers never count."""

    def classify(self, log):
        off = accel.parse_offload(log)
        return accel.offload_mode(off), off

    def test_real_logs_cpu_partial_full(self):
        mode, off = self.classify(REAL_NGL0)
        self.assertEqual((mode, off["gpu_buffer_bytes"]), ("cpu", 0))        # CUDA0 compute buffer ignored
        mode, off = self.classify(REAL_NGL10)
        self.assertEqual((mode, off["layers_offloaded"], off["layers_total"]), ("hybrid", 10, 25))
        self.assertEqual(off["gpu_model_bytes"], int(224.70 * MIB))
        self.assertEqual(off["gpu_buffer_bytes"], int(224.70 * MIB) + int(1.12 * MIB))   # KV counted once
        mode, off = self.classify(REAL_NGL999)
        self.assertEqual((mode, off["gpu_buffer_bytes"]), ("gpu", int(373.73 * MIB) + int(3.00 * MIB)))
        self.assertFalse(any("_Host" in e or "CPU" in e.split(":")[1][:12] for e in off["evidence"]
                             if "buffer" in e))

    def test_host_pinned_buffers_are_not_gpu(self):
        for dev in ("CUDA", "ROCm", "Vulkan"):
            mode, off = self.classify(HOST_PINNED.format(dev=dev))
            self.assertEqual((mode, off["gpu_buffer_bytes"]), ("cpu", 0), dev)
            self.assertTrue(accel.is_device_buffer(dev + "0"))
            self.assertFalse(accel.is_device_buffer(dev + "_Host"))

    def test_device_model_buffer_without_layer_count_is_not_verified(self):
        log = "load_tensors:        CUDA0 model buffer size =   373.73 MiB\n"   # truncated: no offloaded line
        self.assertIsNone(self.classify(log)[0])
        self.nvidia()
        doc = self.gpu_job(CUDA_DEV, log, backend="cuda").run()
        self.assertValid(doc)
        a = doc["accelerator"]
        self.assertEqual((doc["outcome"]["reason_code"], a["effective"], a["offload_verified"]),
                         ("gpu_offload_not_verified", "cpu", 0))

    def test_zero_layers_on_cuda_is_a_failure_never_gpu(self):
        self.nvidia()
        for log in (REAL_NGL0, HOST_PINNED.format(dev="CUDA")):
            doc = self.gpu_job(CUDA_DEV, log, backend="cuda").run()      # -ngl 999 asked, 0/25 offloaded
            self.assertValid(doc)
            a, o = doc["accelerator"], doc["outcome"]
            self.assertEqual((o["status"], o["reason_code"], o["inference_ok"]), (FAILED, "gpu_offload_not_verified", 0))
            self.assertEqual((a["effective"], a["mode"], a["offload_verified"]), ("cpu", "cpu", 0))
            self.assertEqual(a["engine_gpu_buffers_bytes"], 0)

    def test_real_partial_and_full_runs(self):
        self.nvidia()
        doc = self.gpu_job(CUDA_DEV, REAL_NGL10, backend="cuda", gpu_layers=10).run()
        self.assertValid(doc)
        a = doc["accelerator"]
        self.assertEqual((doc["outcome"]["status"], a["effective"], a["mode"], a["offload_verified"]),
                         (SUCCESS, "cuda", "hybrid", 1))
        doc = self.gpu_job(CUDA_DEV, REAL_NGL999, backend="cuda").run()
        self.assertValid(doc)
        self.assertEqual((doc["accelerator"]["mode"], doc["accelerator"]["layers_offloaded"]), ("gpu", 25))

    def test_validator_refuses_gpu_claims_without_layers(self):
        self.nvidia()
        doc = self.gpu_job(CUDA_DEV, REAL_NGL999, backend="cuda").run()
        self.assertValid(doc)
        bad = json.loads(json.dumps(doc))
        bad["accelerator"].update(layers_offloaded=0)
        self.assertTrue(any("requires offloaded layers" in e for e in validate.check_document(bad)))
        bad = json.loads(json.dumps(doc))
        bad["accelerator"].update(engine_gpu_buffers_bytes=0)
        self.assertTrue(any("GPU memory in the evidence" in e for e in validate.check_document(bad)))
        bad = json.loads(json.dumps(doc))
        bad["accelerator"].update(layers_offloaded=10)                  # 10/25 but labelled gpu
        self.assertTrue(any("mode inconsistent" in e for e in validate.check_document(bad)))

    def test_rocm_host_with_hip_backend(self):
        self.amd()
        doc = self.gpu_job(ROCM_DEV, HOST_PINNED.format(dev="ROCm"), backend="hip").run()
        self.assertValid(doc)
        self.assertEqual((doc["outcome"]["reason_code"], doc["accelerator"]["effective"]),
                         ("gpu_offload_not_verified", "cpu"))

    def test_gpu_layers_zero_refused_on_gpu_backends(self):
        from rcsbench.runner import ConfigError
        for backend in ("cuda", "hip", "vulkan", "auto"):
            with self.assertRaises(ConfigError):
                self.cfg(backend=backend, gpu_layers=0).validate()
        self.cfg(backend="cpu", gpu_layers=0).validate()                # CPU: 0 layers is the CPU run
        from rcsbench import cli
        import contextlib
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = cli.main(["infer", "--model", self.model, "--engine", self.engine, "--backend", "cuda",
                           "--gpu-layers", "0", "--dry-run"])
        self.assertEqual(rc, 2)
        self.assertIn("not a GPU run", err.getvalue())

    def test_split_model_on_gpu(self):
        shards = []
        for i in (1, 2):
            shards.append(self._file(f"models/q-0000{i}-of-00002.gguf", gguf_bytes()))
        self.model = shards[0]
        self.nvidia()
        doc = self.gpu_job(CUDA_DEV, REAL_NGL999, backend="cuda").run()
        self.assertValid(doc)
        self.assertEqual(len(doc["model"]["shards"]), 2)
        self.assertEqual((doc["accelerator"]["effective"], doc["accelerator"]["offload_verified"]), ("cuda", 1))


class TestBackendLimitationsFinalAudit(GpuBase):
    """Fix E (v1 final audit): limitations match the backend actually used."""

    def test_limitations_follow_effective_backend(self):
        self.nvidia()
        gpu = self.gpu_job(CUDA_DEV, REAL_NGL999, backend="cuda").run()
        cpu = self.gpu_job("", backend="cpu").run()
        unverified = self.gpu_job(CUDA_DEV, REAL_NGL0, backend="cuda").run()
        text = lambda d: " ".join(d["limitations"])  # noqa: E731
        self.assertNotIn("CPU-only", text(gpu))
        self.assertIn("GPU run on cuda (mode gpu, 25/25 layers", text(gpu))
        self.assertIn("CPU-only measurement: no GPU was used.", text(cpu))
        self.assertIn("not GPU measurements", text(unverified))
        for d in (gpu, cpu, unverified):
            self.assertValid(d)


if __name__ == "__main__":
    unittest.main()
