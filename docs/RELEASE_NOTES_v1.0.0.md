# RCS Universal AI Benchmark v1.0.0

First public and stable release of RCS Universal AI Benchmark (`rcsbench`), developed by
Raiju Cloud System (RCS), an independent research initiative in computer science and artificial
intelligence. Licence: Apache-2.0.

rcsbench measures how fast a machine runs local language models with llama.cpp, on CPU or NVIDIA
GPU, and records verifiable results: individual measurements, the machine's inventory, the
engine commit, the model's SHA-256, and the evidence of GPU use. It measures execution
performance, not the quality of a model.

## Highlights

- **Adaptive benchmark** (`rcsbench probe --profile auto`): chooses models from a pinned catalog
  for the machine's usable memory after safety reserves, re-checks every model before it runs,
  one model at a time, with a global time budget.
- **Explicit consent for downloads**: nothing is downloaded without `--allow-downloads`; pinned
  HTTPS URLs, size cap, SHA-256 verification.
- **Assisted llama.cpp setup** (`rcsbench setup`): latest stable official release, built in a user
  directory only after an explicit yes; existing engines never modified.
- **CPU and NVIDIA CUDA inference** (`rcsbench infer`): prompt processing and token generation
  throughput; a GPU result requires engine-log evidence of model layers in GPU memory.
- **Diagnostic** (`rcsbench doctor`) and **validation** (`rcsbench validate`: schemas plus
  recomputed statistics, executed parameters and offload consistency).

## Validated on real hardware

- CPU: Hugging Face Spaces CPU Basic container (2 vCPU, 16 GB; Qwen2.5 Q4_K_M 0.5B to 14B) and
  WSL2 Debian 13 (Intel Core i7-13620H).
- NVIDIA CUDA: RTX 4060 Laptop GPU (8 GB), WSL2 Debian 13, driver 592.82, CUDA 13.1, llama.cpp
  v1.1.0: full and partial offload, adaptive campaigns, `rcsbench setup` CPU and CUDA builds.

Experimental (implemented, not validated on hardware): AMD HIP/ROCm, Vulkan, other GPU
configurations, native-Linux NVIDIA. Results from these machines are not representative of all
servers. Details: [docs/COMPATIBILITY.md](COMPATIBILITY.md).

## Installation

Linux x86-64 (native or WSL2), Python 3.11+:

```sh
python3 -m venv ~/rcsbench-venv
~/rcsbench-venv/bin/pip install rcs_universal_benchmark-1.0.0-py3-none-any.whl
~/rcsbench-venv/bin/rcsbench --version
```

Then follow [docs/QUICKSTART.md](QUICKSTART.md). The attached `SHA256SUMS` lists the hashes of the
wheel and the source archive. rcsbench is not published on PyPI.

## Known limitations

- No time-to-first-token or conversational latency measurement.
- Memory estimates are predictions with margins; VRAM is observed device-wide.
- AMD backends have no hardware validation; no AMD performance figure exists.
- A SIGKILL without other evidence is reported with an undetermined cause.
- llama.cpp releases newer than v1.1.0 are checked but not yet validated by RCS.

## Changes

See [CHANGELOG.md](../CHANGELOG.md). Earlier releases (v0.1.0 to v0.1.2, hardware benchmark only)
were published in the private development repository and are not republished here.
