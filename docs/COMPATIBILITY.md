# Compatibility matrix

State on 2026-11-30 (rcsbench 1.0.0). A platform is listed as **validated on hardware**
only for the exact environments where real runs were made; nothing is extended to "all
machines" of a vendor. Software tests (simulated engine) never count as hardware validation.

## 1. Validated on hardware

| Function | Environment actually used | Evidence |
|---|---|---|
| `inventory`, `run` (hw-v1: CPU, memory; storage with `--scratch-dir`) | WSL2 Debian 13, Intel Core i7-13620H, sysbench 1.0.20, fio 3.39 | milestone 3 local validation; anonymized real outputs in `tests/fixtures/real/` |
| `inventory`, `run` (hw-v1: CPU, memory) in a CPU-quota container | Hugging Face Spaces CPU Basic: 2-vCPU cgroup quota, 16 GB cgroup memory limit, Intel Xeon Platinum 8375C, kernel 6.12 (Amazon Linux 2023) | campaigns rcs-hf-cpu-mem-1/-2 (RCS internal archive; raw data not published) |
| `infer` on CPU | same Hugging Face CPU Basic container, llama.cpp 1715275 (CPU build), Qwen2.5 Instruct Q4_K_M 0.5B, 3B, 7B (2 shards), 14B (3 shards) | campaigns rcs-hf-llm-1, rcs-hf-llm-limits-1 (RCS internal archive; raw data not published) |
| `infer` on CPU | WSL2 Debian 13, i7-13620H, llama.cpp 1715275 (CPU and CUDA builds with `-dev none`), Qwen2.5 0.5B and 3B | [`validation/2026-11-29-nvidia-rtx4060-laptop`](../validation/2026-11-29-nvidia-rtx4060-laptop/README.md), Quick Start run |
| `probe` (manifest) on CPU | Hugging Face CPU Basic, Qwen2.5 0.5B, 3B, 7B | campaign rcs-hf-probe-1 (RCS internal archive; raw data not published) |
| `infer` and `probe` on **NVIDIA CUDA** | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), Windows driver 592.82, WSL2 Debian 13, CUDA 13.1 (NVIDIA redistributable archives), llama.cpp 1715275 with `GGML_CUDA=ON`, sm_89, Qwen2.5 0.5B and 3B, full offload | [`validation/2026-11-29-nvidia-rtx4060-laptop`](../validation/2026-11-29-nvidia-rtx4060-laptop/README.md), [`validation/2026-11-29-j4-end-to-end-rtx4060`](../validation/2026-11-29-j4-end-to-end-rtx4060/README.md) |
| Partial offload (`infer --gpu-layers N`, mode `hybrid`) | RTX 4060 configuration above, Qwen2.5 0.5B, 10/25 layers (one run); `--gpu-layers 0` with a GPU backend is refused | [`validation/2026-11-29-final-audit-fixes-rtx4060`](../validation/2026-11-29-final-audit-fixes-rtx4060/README.md) |
| `probe --profile auto` (adaptive) | CUDA on the RTX 4060 above (2/2 models); CPU fallback on WSL2 with an authorized download (Quick Start) | same, and [Quick Start](QUICKSTART.md) *What was verified* |
| `setup` (engine preparation) | WSL2 Debian 13: CPU and CUDA builds of llama.cpp v1.1.0 in the managed directory, consent checks, reinstall, existing engines intact | [`validation/2026-11-30-setup-real-install`](../validation/2026-11-30-setup-real-install/README.md) |
| `doctor` | WSL2 Debian 13 with CPU and CUDA engines, without engine; Windows 11 (platform limits reported) | manual runs during development (not published) |
| Installation (wheel in a fresh venv) | Debian 13 (Python 3.13), Windows 11 (Python 3.14); CI: Ubuntu (Python 3.11, 3.14), Windows (Python 3.14) | GitHub Actions workflow runs |
| `validate` (built-in and `jsonschema` 4.26) | all real documents above, historical formats included | CI and validation reports |

## 2. Implemented and tested in software only

| Function | Status |
|---|---|
| AMD GPU, HIP/ROCm (`--backend hip`, device names `ROCm<n>`, amdgpu sysfs VRAM) | **implemented, not validated on hardware** (no AMD card available). No AMD performance figure exists or is inferred. |
| Vulkan backend (`--backend vulkan`), on AMD or NVIDIA | **implemented, not validated on hardware** |
| Several GPUs (device choice by free VRAM, `--device`) | implemented and simulated; only single-GPU machines were used |
| `probe` downloads with `--allow-downloads` on GPU | the download path was run for real on CPU (Quick Start); on GPU only with local files |
| Native Linux (non-WSL) NVIDIA | expected to behave like WSL2 (same engine and driver interfaces) but **not run** |
| cgroup memory limits on the WSL2/GPU machine | WSL2 has no cgroup memory limit; cgroup decisions were exercised on Hugging Face (CPU) and in tests |

## 3. Not supported

| Situation | Behaviour |
|---|---|
| Running benchmarks (`run`, `infer`, `probe`) on Windows or macOS | refused with exit 2 and a pointer to Linux/WSL2; `inventory`, `validate`, `doctor`, `--dry-run` work |
| cgroup v1 limits | not interpreted (reported as unavailable) |
| Engines other than llama.cpp (`llama-bench`, `llama-simple`) | not supported |
| Model formats other than GGUF | not supported |
| Apple Metal, Intel GPUs, SYCL, other accelerators | not supported (no backend in rcsbench) |
| Concurrent models, multi-node, serving-latency (TTFT) measurements | not supported by design |
| Automatic installation of drivers, toolkits or engines | not provided (documented manual procedures only) |

## 4. Unknown (not evaluated)

- Linux distributions other than Debian 13, Ubuntu (CI only, no GPU) and Amazon Linux 2023
  (Hugging Face).
- ARM64 (aarch64) hosts.
- llama.cpp builds other than commit 1715275 (`doctor` warns; results record the commit).
- NVIDIA GPUs other than the RTX 4060 Laptop, other drivers and CUDA versions.
- Python versions outside 3.11–3.14.
- Large models on GPU (above 3B on the RTX 4060) and VRAM-constrained cases in real runs.
