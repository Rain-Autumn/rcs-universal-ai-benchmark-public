# RCS Universal AI Benchmark v1.0.0

Open-source benchmarking of local LLM inference on real hardware, with adaptive CPU/GPU
testing and reproducible, verifiable results.

Developed by **Raiju Cloud System (RCS)**, an independent research initiative in computer
science and artificial intelligence. Licence: [Apache-2.0](LICENSE).

> rcsbench measures how fast a machine runs language models. It does not measure how good a
> model is, and one result is not a performance guarantee for other machines.

## What it does

rcsbench (`rcsbench` command) runs real inference with [llama.cpp](https://github.com/ggml-org/llama.cpp)
and records what was actually measured, on which hardware, with which engine and model file.

| Command | Purpose |
|---|---|
| `rcsbench inventory` | read-only description of the machine (CPU, memory, cgroup limits, GPUs, OS), privacy-filtered |
| `rcsbench doctor` | checks that the machine and the engine are ready and says what to fix |
| `rcsbench setup` | finds llama.cpp engines, proposes the latest stable official release and builds it in your user directory, only with your explicit consent |
| `rcsbench infer` | measures one GGUF model: prompt processing (pp) and token generation (tg) throughput, every repetition kept, on CPU or NVIDIA CUDA, with proof of GPU offload |
| `rcsbench probe` | measures several models one at a time, from your manifest or from an adaptive plan chosen for the machine's resources (`--profile auto`) |
| `rcsbench validate` | checks a result file: structure, recomputed statistics, executed parameters, offload evidence |
| `rcsbench run` | hardware campaign `hw-v1`: CPU and memory (sysbench), storage (fio, only in a directory you provide) |

How a benchmark works: the machine's resources are read (CPU quota, memory with cgroup limits,
GPUs and free VRAM); a plan is made with explicit safety reserves; each model is checked again
just before it runs (memory, VRAM, time, disk) and runs alone; llama.cpp's `llama-bench` measures
pp and tg; GPU use is accepted only if the engine logs show model layers in GPU memory; the
result is written as JSON together with the inventory, the engine commit and the model's SHA-256.

## Requirements

- Linux x86-64, native or WSL2, for benchmarks. On Windows and macOS only `inventory`,
  `validate`, `doctor` and `--dry-run` work.
- Python 3.11 or newer. rcsbench uses only the standard library (`jsonschema` optional).
- A llama.cpp build: `rcsbench setup` can build one (needs `git`, CMake 3.14+ and a C/C++
  compiler; a CUDA toolkit for NVIDIA GPUs), or you build it yourself.
- For NVIDIA GPUs: an NVIDIA driver (on WSL2, the Windows driver).

## Installation

```sh
git clone https://github.com/Rain-Autumn/rcs-universal-ai-benchmark-public.git
python3 -m venv ~/rcsbench-venv
~/rcsbench-venv/bin/pip install ./rcs-universal-ai-benchmark-public
export PATH="$HOME/rcsbench-venv/bin:$PATH"
rcsbench --version
```

A wheel and a source archive with their SHA-256 are attached to the
[v1.0.0 release](https://github.com/Rain-Autumn/rcs-universal-ai-benchmark-public/releases/tag/v1.0.0)
(`pip install rcs_universal_benchmark-1.0.0-py3-none-any.whl`). rcsbench is not published on PyPI.

## Preparing llama.cpp with `rcsbench setup`

```sh
rcsbench setup --plan-only     # what would be done; nothing is downloaded
rcsbench setup                 # asks [y/N] before doing anything
```

`setup` looks for engines in the paths you give (`--engine`), in `PATH` and in the directory it
manages (`~/.local/share/rcsbench/engines`), checks them, and looks up the latest **stable**
release of github.com/ggml-org/llama.cpp (`vX.Y.Z` tags; prerelease builds are never offered).
It chooses CUDA only if an NVIDIA GPU and a CUDA toolkit are present, otherwise CPU, and shows
the plan: download, destination, build steps, missing prerequisites. After an explicit yes it
clones the release tag over HTTPS, checks the commit, builds `llama-bench` and `llama-simple` in a
temporary directory, checks the new engine and activates it in its own directory. The default
answer is No; without a terminal nothing happens unless you add `--yes`. Existing engines are
never modified; no `sudo`, no system packages, no driver or toolkit installation. HIP and Vulkan
engines are not built by `setup` (experimental). Then check it:

```sh
rcsbench doctor --engine ~/.local/share/rcsbench/engines/v1.1.0-cpu/bin/llama-bench
```

`infer` and `probe` always use the engine you pass with `--engine`; they never download or
install an engine.

## Running a benchmark

Adaptive mode chooses models from a bundled catalog (Qwen2.5 Instruct GGUF Q4_K_M, 0.5B to 14B,
pinned revisions and SHA-256) according to the usable memory after reserves:

```sh
ENGINE=~/.local/share/rcsbench/engines/v1.1.0-cpu/bin/llama-bench
rcsbench probe --profile auto --engine $ENGINE --models-dir ~/models --dry-run
rcsbench probe --profile auto --engine $ENGINE --models-dir ~/models --allow-downloads --download-dir ~/models --output-dir ~/rcsbench-run-1
rcsbench validate ~/rcsbench-run-1/probe.json
```

- **Downloads need your consent:** models not in `--models-dir` are excluded unless you pass
  `--allow-downloads --download-dir`. Files come only from the pinned HTTPS URLs of the catalog
  (or your manifest), downloads stop beyond the expected size, and every file's SHA-256 is
  checked before use.
- **CPU and GPU:** `--backend auto` (default in adaptive mode) uses a GPU when the engine exposes
  one and falls back to CPU explicitly otherwise; `--backend cpu|cuda` to choose. A GPU result
  is accepted only with evidence of model layers in GPU memory; a run without that evidence fails
  and is never labelled GPU.
- **Safety:** reserves for RAM and VRAM, every model re-checked just before it runs, one model at
  a time, a global time budget, a stop after an out-of-memory; no model is run beyond its
  estimate to find a limit.
- **Your own models:** write a manifest (see [`examples/`](examples/)) and run
  `rcsbench probe --manifest my-manifest.json`; one model: `rcsbench infer --model ... --engine ...`.

Step-by-step guide: [docs/QUICKSTART.md](docs/QUICKSTART.md).

## What is measured

| Measurement | Meaning |
|---|---|
| pp (prompt processing) | throughput of processing the prompt tokens, tokens/s |
| tg (token generation) | throughput of generating tokens one by one, tokens/s |
| repetitions | every repetition is kept; mean, median, standard deviation and CV are recomputed by `validate` |
| memory | engine peak RSS, sampled cgroup memory, device-wide VRAM (all documented with their limits) |

Not measured: time to first token, conversational latency, concurrent users, output quality,
energy. Reference protocol, comparability conditions and memory figures:
[docs/PROTOCOL.md](docs/PROTOCOL.md).

## Results and validation

Every result is a JSON document with a versioned schema, the individual measurements, the
inventory of the machine (privacy-filtered: no host name, user name or local path), the llama.cpp
commit and backend, the model's SHA-256 and the reasons for every exclusion or failure.
`rcsbench validate` checks the structure and the consistency of the numbers; a readable
`probe-report.md` is generated from `probe.json`, which stays the reference data.

## Methodology and limits of the conclusions

- Results depend on the engine build, the backend, the quantization and the run conditions
  (shared hosting, laptop power and thermal limits); compare only results with the same model
  file, parameters, backend and engine build ([docs/PROTOCOL.md](docs/PROTOCOL.md)).
- Memory estimates used for planning are predictions with margins, never reported as
  measurements.
- No result is extrapolated to untested models, sizes or machines; a probe never claims an
  absolute hardware limit.

## Hardware compatibility

| Status | Environments |
|---|---|
| **Validated on real hardware** | CPU inference on a Hugging Face Spaces CPU Basic container (2 vCPU, 16 GB) and on WSL2 Debian 13 (Intel Core i7-13620H); NVIDIA CUDA on an RTX 4060 Laptop GPU (8 GB) under WSL2 Debian 13 (driver 592.82, CUDA 13.1, llama.cpp v1.1.0), full and partial GPU offload; adaptive benchmark on CPU and CUDA; `rcsbench setup` CPU and CUDA builds of llama.cpp v1.1.0 |
| **Experimental (implemented, not validated on hardware)** | AMD HIP/ROCm, Vulkan, multi-GPU selection, other NVIDIA GPUs, native-Linux NVIDIA |
| **Not supported** | benchmarks on Windows/macOS, engines other than llama.cpp, model formats other than GGUF, cgroup v1 limits |

Details and evidence: [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md) and [`validation/`](validation/).
Results from these machines are not representative of all servers.

## Known limitations

- AMD backends have no hardware validation; no AMD performance figure exists.
- A process killed by SIGKILL without other evidence is reported with an undetermined cause.
- The engine runs with a minimal environment: an engine that needs `LD_LIBRARY_PATH` must be built
  with an rpath (`rcsbench doctor` shows the failure); a CUDA engine built by `setup` needs the
  CUDA toolkit it was built with to stay in place.
- llama.cpp releases newer than v1.1.0 are checked by `setup` and `doctor` but their measurements
  are not yet validated by RCS.

## Documentation

- [docs/QUICKSTART.md](docs/QUICKSTART.md): from a fresh machine to a validated report
- [docs/PROTOCOL.md](docs/PROTOCOL.md): what a result measures and when results are comparable
- [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md): validated, experimental and unsupported environments
- [docs/REFERENCE.md](docs/REFERENCE.md): command options, result formats, procedures, privacy rules
- [CHANGELOG.md](CHANGELOG.md) and the [v1.0.0 release notes](docs/RELEASE_NOTES_v1.0.0.md)

## Reporting a problem

Open an issue on [GitHub](https://github.com/Rain-Autumn/rcs-universal-ai-benchmark-public/issues)
with the rcsbench version, the output of `rcsbench doctor --json`, and the result file if any
(`rcsbench validate` output helps). Result files are privacy-filtered, but review them before
sharing. Please do not post secrets or private paths.

## Licence

rcsbench is released under the [Apache License 2.0](LICENSE). It does not include llama.cpp (MIT,
built by you) or any model: the catalog only references models, each under its own licence
(Qwen2.5 0.5B, 7B and 14B: Apache-2.0; Qwen2.5 3B: Qwen Research License, research and evaluation
use). See [docs/REFERENCE.md](docs/REFERENCE.md#third-party-software-and-models).
