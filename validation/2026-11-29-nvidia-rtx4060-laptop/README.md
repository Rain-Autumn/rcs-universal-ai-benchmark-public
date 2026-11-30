# Real NVIDIA validation — RTX 4060 Laptop GPU, 2026-11-29

Validation of rcsbench 0.3.0.dev1 GPU inference and adaptive probe on the RCS director's
local machine (authorized). Nothing in this directory was edited after being produced by the
tools, except the excerpt file (lines selected with `grep`, local paths replaced) and the
hash lists. `SHA256SUMS` covers every file here; `LOCAL-ONLY-SHA256SUMS` lists raw files kept
on the test machine only (they contain local paths). For the public v1.0.0 release only the wording of
this README was adapted (internal branch names removed) and its line in `SHA256SUMS` updated;
every other file and hash is unchanged.

## Environment

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, compute capability 8.9 |
| Driver | 592.82 (Windows), CUDA driver API 13.1, used from WSL2 through `/dev/dxg` and `/usr/lib/wsl/lib/libcuda.so` |
| OS | Windows 11 host; WSL2 Debian 13 (kernel 6.6.114.1-microsoft-standard-WSL2), 16 logical CPUs, 7.6 GiB RAM in WSL, no cgroup memory limit |
| Python | 3.13.5 |
| Engine | llama.cpp tag v1.1.0, commit `171527522610996f5f0acf12334e185156ca8f44` (`llama-bench` reports 1.1.0-dev build 1 commit 1715275), Release, `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=89`, `LLAMA_CURL=OFF` (`environment/cmake-cache-excerpt.txt`) |
| CUDA toolkit | NVIDIA redistributable archives 13.1.2 (nvcc 13.1.115, cudart 13.1.80, cuBLAS 13.2.2.2, CCCL, NVVM, NVML headers), SHA-256 verified against NVIDIA's `redistrib_13.1.2.json` (`environment/cuda-redist-13.1.2-archives.txt`), extracted in user space; gcc 14.2.0, cmake 4.4.5 and ninja 1.13.2 from PyPI in a user venv. No system package installed, no root. |
| rcsbench | internal development versions: commit 153b63f for run 01, then the fixes below |

CUDA 12.9 was tried first and rejected: its `math_functions.h` is incompatible with Debian 13's
glibc 2.41 (`sinpif`/`cospif` declarations). CUDA 13.1 is the highest version the driver
supports.

## Models

| Model | File | Size | SHA-256 |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct Q4_K_M (rev 9217f5db) | qwen2.5-0.5b-instruct-q4_k_m.gguf | 491 400 032 B | 74a4da8c…d7a9db (verified) |
| Qwen2.5-3B-Instruct Q4_K_M (rev 7dabda4d, Qwen Research License: evaluation) | qwen2.5-3b-instruct-q4_k_m.gguf | 2 104 932 768 B | 626b4a66…5c62d (verified) |

Parameters: pp128 / tg32, 3 repetitions, llama-bench warm-up, 4 threads (infer runs), 8 threads
(adaptive campaign: catalog cap), timeout 600 s.

## Runs

| Run | What | Result |
|---|---|---|
| 01-infer-cuda-0.5b | `infer --backend cuda`, rcsbench `main` | GPU actually used (pp 11 221, tg 331 tok/s, VRAM +509 MiB) but classified `failed / gpu_offload_not_verified`: **defect 1** |
| 02-raw-llama-bench-0.5b | llama-bench run directly with `-v` | stderr 339 KB; evidence at line 861/863 (`offloaded 25/25 layers to GPU`, `CUDA0 model buffer size = 373.73 MiB`) — excerpt only |
| 03-infer-cuda-0.5b-fixed | same as 01, fixed code | `success`, effective `cuda`, mode `gpu`, `offload_verified=1`, 25/25 layers, GPU buffers 379.7 MiB, VRAM +509 MiB (peak 2027 MiB device-wide), smoke `-ngl 999`: "…Paris…" |
| 04-infer-cpu-0.5b | `--backend cpu` (`-ngl 0 -dev none`) | `success`, effective `cpu` |
| 05-infer-cuda-3b | 3B on CUDA | `success`, 37/37 layers, GPU buffers 1852.8 MiB, VRAM +1976 MiB (peak 3493 MiB), smoke OK |
| 06-adaptive-dry-run | `probe --profile auto --dry-run` (fixed code) | auto → CUDA0, profile `s`, selects 0.5B + 3B; 7B excluded (files absent, downloads not authorized), 14B excluded (need 8.9 GiB > usable VRAM 5.93 GiB) |
| 07-adaptive-campaign | `probe --profile auto --output-dir` | 2/2 `succeeded`, both `effective_backend=cuda`, offload verified, `summary.effective_backends=["cuda"]`, 12 s of a 1800 s budget |
| 08-adaptive-campaign-partials | same campaign, `probe.partial.json` copied every 0.3 s | 32 snapshots (all pending → succeeded+pending), 32/32 valid; final `probe.json` valid |

### Performance (tokens/s, 3 repetitions; same engine build, same model file)

| Model | Backend | pp mean (min–max) | tg mean (min–max) |
|---|---|---|---|
| 0.5B | CPU, 4 threads | 296.2 (280.6–312.2) | 85.4 (83.0–87.3) |
| 0.5B | CUDA, all layers | 12 079.2 (7 855.3–14 214.6) | 352.1 (338.0–359.2) |
| 3B | CUDA, all layers | 4 278.7 (3 751.8–4 693.0) | 106.5 (106.2–106.8) |

The first pp repetition on GPU is slower (7 855 vs ~14 200): variability is recorded, not
smoothed. A laptop GPU's clocks depend on power/thermal state; GPU temperature stayed ≤ 46 °C
(nvidia-smi every 2 s, `gpumon.csv`).

### Memory: estimate vs measured

| Model | rcsbench VRAM need estimate (weights + KV + 512 MiB) | Measured device VRAM delta | Engine GPU buffers (model + KV + compute) |
|---|---|---|---|
| 0.5B | 982 MiB | 509 MiB | 373.7 + 3 + 76 MiB |
| 3B | 2 525 MiB | 1 976 MiB | 1 834.8 + 9 + compute |

The VRAM estimate stayed above the measurement in both cases (factor 1.9 and 1.28): no
underestimate. Host RAM in GPU mode: the engine peak RSS was 824 MiB (0.5B) and 2 363 MiB (3B),
mostly model file pages mapped while uploading weights (file-backed, reclaimable); the
pre-check reserves only the memory margin (1 GiB) in full-offload mode. This is recorded as a
remaining limitation, not changed here.

## Defects found and fixed during this validation

1. Offload proof lost on long engine logs: the executor returned only the last 64 KiB of
   stderr; llama.cpp `-v` writes the evidence near the start of a 339 KB log. Fix: whole log,
   or first 4 MiB + last 64 KiB. Without the fix a real GPU run is reported as a failure
   (never as GPU: the safety rule held).
2. `infer --dry-run` showed the CPU command (`-ngl 0`) for a GPU plan.
3. The recorded smoke command kept `-ngl 0` while `-ngl 999` was run.
4. `probe --profile auto --dry-run` printed local absolute paths (engine, models dir).

## Validation of the documents

`rcsbench validate`: every infer/probe document and partial snapshot `valid: 1`.
`jsonschema` 4.26.0 (Draft 2020-12): 42/42 documents (with their embedded inventories) valid
against the bundled schemas.

## Not covered

AMD (HIP/ROCm, Vulkan): no hardware; no AMD figure exists or is inferred from these results.
Vulkan on NVIDIA, multi-GPU, partial offload (`--gpu-layers N`) on real hardware, native
Linux (non-WSL) NVIDIA, and models above 3B were not run.
