# Quick Start

From a fresh machine to a validated benchmark report. Every command below was run as written
on Debian 13 (WSL2) on 2026-11-29; see *What was verified* at the end. Paths such as
`~/rcsbench-work` are examples you can keep or change; nothing else needs to be filled in.

## 1. Prerequisites

- Linux x86-64 (native or WSL2). Benchmarks need Linux process controls; on Windows or macOS
  only `inventory`, `validate`, `doctor` and `--dry-run` work.
- Python 3.11 or newer with `venv` (Debian/Ubuntu: package `python3-venv`).
- `git` and a C/C++ compiler (`gcc`/`g++`, `make`) to build the inference engine.
- Disk: about 1 GB for the engine build plus the models you choose (0.5 GB to 9 GB each).
- No root access is needed for anything below once these tools are installed.

## 2. Install rcsbench

```sh
git clone https://github.com/Rain-Autumn/rcs-universal-ai-benchmark-public.git
python3 -m venv ~/rcsbench-venv
~/rcsbench-venv/bin/pip install ./rcs-universal-ai-benchmark-public
~/rcsbench-venv/bin/rcsbench --version
```

The examples below call `rcsbench` directly: add the venv to your `PATH` for the session.

```sh
export PATH="$HOME/rcsbench-venv/bin:$PATH"
```

`pip install` downloads the `setuptools` build backend from PyPI unless it is available
locally; rcsbench itself has no runtime dependency. `pip install jsonschema` is optional (it
lets `rcsbench validate` be cross-checked with the reference validator).

## 3. Engine (llama.cpp)

### Option A: let rcsbench prepare it (`rcsbench setup`)

```sh
rcsbench setup --plan-only
rcsbench setup
```

`setup` lists the engines it finds (paths given with `--engine`, `llama-bench` in `PATH`, and the
engines it manages under `~/.local/share/rcsbench/engines`), checks them like `doctor`, looks up
the latest **stable** release of the official repository github.com/ggml-org/llama.cpp (tags
`vX.Y.Z`; the frequent `bNNNNN` builds are prereleases and are never offered), chooses a backend
(CUDA only if an NVIDIA GPU and a CUDA toolkit are found, otherwise CPU; `--backend` to choose),
and shows the plan: files downloaded, destination, build steps, missing prerequisites. It asks
`[y/N]`; the default is No. Without a terminal it does nothing unless you add `--yes`, which no
other command ever implies.

After a yes it clones the release tag over HTTPS, checks that the clone is the commit the release
points to, builds `llama-bench` and `llama-simple` with CMake in a temporary directory, checks the
new engine (version, required options, devices; a CUDA device for a CUDA build) and only then
activates it in its own directory, e.g. `~/.local/share/rcsbench/engines/v1.1.0-cpu/bin/llama-bench`.
A failure or an interruption leaves everything as it was; existing engines are never modified
and several versions can coexist. `rcsbench setup --version v1.1.0` installs the revision RCS
validated; a newer release is checked but reported as not yet validated by RCS. `setup` needs
`git`, `cmake` and a C/C++ compiler (plus a CUDA toolkit for CUDA); it never installs them,
never uses `sudo` and tells you what is missing. It does not build HIP or Vulkan engines
(experimental). It runs under Linux/WSL2; on Windows it only shows the plan.

`infer` and `probe` never download or install an engine: pass the engine path explicitly
(`--engine`), so that the engine of an experiment never changes silently.

### Option B: build it yourself

rcsbench measures models with llama.cpp's `llama-bench` (and optionally `llama-simple` for an
end-to-end text check). It never downloads or installs the engine. Build the tag rcsbench was
validated with (v1.1.0, commit `1715275`):

#### CPU build (all Linux machines)

```sh
mkdir -p ~/rcsbench-work && cd ~/rcsbench-work
python3 -m venv tools && tools/bin/pip install cmake ninja
git clone --depth 1 --branch v1.1.0 https://github.com/ggml-org/llama.cpp
cd llama.cpp
../tools/bin/cmake -B build -G Ninja -DCMAKE_MAKE_PROGRAM="$HOME/rcsbench-work/tools/bin/ninja" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
../tools/bin/cmake --build build -j 8 --target llama-bench llama-simple
```

`cmake` and `ninja` come from PyPI into a local venv (no root). If your system already has
`cmake` (3.14+) you can use it instead. The engine is then
`~/rcsbench-work/llama.cpp/build/bin/llama-bench`.

#### NVIDIA GPU (CUDA)

Needs an NVIDIA driver (on WSL2: the Windows driver, which exposes `/dev/dxg`) and a CUDA
toolkit whose version the driver supports (`nvidia-smi` shows the maximum CUDA version).
Install the toolkit the way your system administrator prefers (NVIDIA packages), then add
`-DGGML_CUDA=ON` (and optionally `-DCMAKE_CUDA_ARCHITECTURES=<your GPU's compute capability>`,
e.g. `89` for an RTX 40xx) to the configure command above, in a separate build directory:

```sh
../tools/bin/cmake -B build-cuda -G Ninja -DCMAKE_MAKE_PROGRAM="$HOME/rcsbench-work/tools/bin/ninja" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_CUDA=ON
../tools/bin/cmake --build build-cuda -j 8 --target llama-bench llama-simple
```

The validated configuration (RTX 4060 Laptop, WSL2 Debian 13, driver 592.82, CUDA 13.1 from
NVIDIA's redistributable archives in user space) and the pitfalls met (CUDA 12.9 is
incompatible with Debian 13's glibc 2.41) are described in
[`validation/2026-11-29-nvidia-rtx4060-laptop`](../validation/2026-11-29-nvidia-rtx4060-laptop/README.md).

#### AMD GPU (HIP/ROCm or Vulkan) — not validated on hardware

rcsbench supports llama.cpp builds with `-DGGML_HIP=ON` (ROCm, needs `/dev/kfd`) or
`-DGGML_VULKAN=ON`, but no AMD card was available to validate them: treat AMD results as
experimental and check the offload evidence in each result (`accelerator.offload_verified`).

## 4. Check the environment

```sh
rcsbench doctor --engine ~/rcsbench-work/llama.cpp/build/bin/llama-bench
```

It reports Python, platform, CPU threads (cgroup quota and affinity), usable memory after
the safety reserves, free disk, GPUs and device nodes, the engine version and commit, the
required `llama-bench` options and the backends the engine can use. It only runs the engine's
`--version`, `--help` and `--list-devices`. `ready: 1` means a benchmark can run; every `FAIL`
line comes with what to do. A `WARN` on the engine means its build was not one used for
rcsbench's validation (results stay valid and record the engine commit).

## 5. Your first benchmark (adaptive profile)

Preview the plan first: resources, backend, profile, candidate models with their estimated
memory need, the models selected and every exclusion with its reason. Nothing is run or
downloaded.

```sh
rcsbench probe --profile auto --engine ~/rcsbench-work/llama.cpp/build/bin/llama-bench --models-dir ~/rcsbench-work/models --dry-run
```

Models come from the bundled catalog (Qwen2.5 Instruct Q4_K_M, 0.5B to 14B, pinned revisions
and SHA-256). Models not already in `--models-dir` are excluded unless you authorize the
download explicitly:

```sh
mkdir -p ~/rcsbench-work/models
rcsbench probe --profile auto --engine ~/rcsbench-work/llama.cpp/build/bin/llama-bench --models-dir ~/rcsbench-work/models --allow-downloads --download-dir ~/rcsbench-work/models --dry-run
```

Read the plan, then run it by replacing `--dry-run` with a new output directory:

```sh
rcsbench probe --profile auto --engine ~/rcsbench-work/llama.cpp/build/bin/llama-bench --models-dir ~/rcsbench-work/models --allow-downloads --download-dir ~/rcsbench-work/models --output-dir ~/rcsbench-work/run-1
```

Downloads come only from the pinned Hugging Face URLs of the catalog and are checked against
their SHA-256; downloaded files are deleted after the run (keep them by placing them in
`--models-dir` yourself). Models run one at a time; each is re-checked (memory, VRAM, time,
disk) just before it starts, and the run stops after an out-of-memory. `--backend auto`
(default) uses a GPU when the engine exposes one and falls back to CPU explicitly otherwise;
use `--backend cpu` or `--backend cuda` to choose.

The 3B model of the catalog is under the Qwen Research License (research and evaluation use).

## 6. Check and read the results

```sh
rcsbench validate ~/rcsbench-work/run-1/probe.json
less ~/rcsbench-work/run-1/probe-report.md
```

`probe.json` is the primary result (with one `infer-NN-<model>.json` per model, each also
valid for `rcsbench validate`); `probe-report.md` is a readable summary generated from it.
`validate` checks the structure and the consistency of the numbers (statistics recomputed
from the individual measurements, parameters actually executed, GPU offload evidence).

## 7. Manual mode (your own models)

Write a manifest (`rcsbench.probe-manifest`, see
[`examples/`](../examples/probe-manifest.qwen2.5-q4_k_m.json)) listing your GGUF files with their
size and SHA-256, then:

```sh
rcsbench validate my-manifest.json
rcsbench probe --manifest my-manifest.json --dry-run
rcsbench probe --manifest my-manifest.json --output-dir ~/rcsbench-work/run-2
```

A single model can also be measured directly:
`rcsbench infer --model /path/model.gguf --engine /path/llama-bench --backend auto -o result.json`.

## 8. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `not supported on win32` (or darwin) | Benchmarks need Linux: use a Linux machine or WSL2. |
| doctor: `llama-bench not found` | Build the engine (section 3) and pass `--engine`. |
| doctor: `missing options: -dev --list-devices` | Engine too old: build llama.cpp v1.1.0. |
| doctor: GPU present but engine exposes no GPU device | CPU-only build: rebuild with `-DGGML_CUDA=ON` (NVIDIA). |
| plan: `no admissible model` | Not enough usable memory after reserves, or files absent and downloads not authorized: the plan lists each exclusion. |
| model `not_tested / prevalidation_memory_*` | The memory available just before the model was too low (re-checked at run time, even if the dry-run accepted it). |
| `failed / gpu_offload_not_verified` | The engine logs show no model buffer on the GPU: the numbers are kept but never reported as GPU measurements. |
| `output directory ... already contains a probe` | Use a new `--output-dir` for every run. |

## What was verified

On Debian 13 (WSL2, 16 CPUs, 7.6 GiB RAM, RTX 4060 Laptop) on 2026-11-29: the CPU engine build
commands of section 3, installation from a wheel in a fresh venv, `doctor`, the adaptive plan,
an adaptive run with local models and with an authorized download, `validate` and the report.
The CUDA configure flag was verified with the user-space CUDA 13.1 toolkit described in the
validation report (not with a system-wide CUDA installation). AMD builds were not verified.
`rcsbench setup` (section 3, option A) was run for real on 2026-11-30 (WSL2, RTX 4060): CPU and CUDA
installs of llama.cpp v1.1.0, see `validation/2026-11-30-setup-real-install`.
