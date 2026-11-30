# Final audit fixes — real checks on the RTX 4060 Laptop, 2026-11-29

Checks of an internal development version (commit 5a9e73e of the private development repository, rcsbench 0.3.0.dev1) on the machine and
engine of [`2026-11-29-nvidia-rtx4060-laptop`](../2026-11-29-nvidia-rtx4060-laptop/README.md)
(WSL2 Debian 13, llama.cpp 1715275 + CUDA 13.1), Qwen2.5-0.5B-Instruct Q4_K_M already present
(no download). Files are unmodified tool outputs, except the `engine-log-excerpt-*` and
`*-refused.txt` files (lines selected with `grep`, local paths replaced by `<path>`); the full
engine logs stay on the test machine (`LOCAL-ONLY-SHA256SUMS`).

## Engine logs that motivated the fix (llama-bench -v, default mmap loading)

| `-ngl` | model buffers | KV buffers | layer count | rcsbench classification after the fix |
|---|---|---|---|---|
| 0 | `CPU_Mapped` 462.96 MiB | `CPU` | `offloaded 0/25` | `cpu` (`CUDA0 compute` and `CUDA_Host compute` buffers ignored) |
| 10 | `CUDA0` 224.70 MiB + `CPU_Mapped` | `CUDA0` 1.12 MiB + `CPU` | `offloaded 10/25` | `hybrid` |
| 999 | `CUDA0` 373.73 MiB + `CPU_Mapped` 89.26 MiB | `CUDA0` 3.00 MiB | `offloaded 25/25` | `gpu` |

With default mmap loading this llama.cpp build puts CPU-resident weights in `CPU_Mapped`
buffers; llama.cpp's own source prefers the device's pinned host buffer (`CUDA_Host`) for them
otherwise (`make_cpu_buft_list`), which the previous parser counted as GPU memory. KV lines are
printed once per context (twice per run), which the previous parser summed.

## Runs

| Run | Command (summary) | Result |
|---|---|---|
| `A-full.json` | `infer --backend cuda` | `success`, effective `cuda`, mode `gpu`, `offload_verified=1`, 25/25 layers, GPU buffers 376.73 MiB (model 373.73 + KV 3.00), pp 10 516 / tg 338 tok/s, VRAM +558 MiB |
| `B-partial.json` | `infer --backend cuda --gpu-layers 10` | `success`, effective `cuda`, mode `hybrid`, `offload_verified=1`, 10/25 layers, GPU buffers 225.82 MiB (model 224.70 + KV 1.12), pp 2 224 / tg 140 tok/s, VRAM +430 MiB; limitation "GPU run on cuda (mode hybrid, 10/25 layers offloaded…)" |
| `C-gpu-layers-0-refused.txt` | `infer --backend cuda --gpu-layers 0` | refused before execution, exit 2, no result file |
| `D-manifest-gpu-layers-0-refused.txt` | `probe --manifest` with `backend: cuda, gpu_layers: 0` | refused, exit 2, "invalid manifest" |

`rcsbench validate` → `valid: 1` for A and B. GPU temperature ≤ 47 °C (`gpumon.csv`).
This is the first real-hardware run of a partial offload (`--gpu-layers N`).
