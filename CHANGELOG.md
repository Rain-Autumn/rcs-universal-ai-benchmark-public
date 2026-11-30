# Changelog

This public repository starts at v1.0.0. Development before it took place in a private RCS
repository, whose commits and pull requests are not part of this repository; the summary below
describes that evolution factually.

## v1.0.0 — 2026-11-30 (first public release, stable)

### Features
- `rcsbench inventory`: read-only, privacy-filtered description of the machine (CPU, memory,
  cgroup v2 limits, GPUs, OS).
- `rcsbench run`: hardware campaign `hw-v1` (sysbench CPU and memory, fio storage in a directory
  you provide), with time and write budgets.
- `rcsbench infer`: one GGUF model measured with llama.cpp `llama-bench`: prompt processing and
  token generation throughput, every repetition kept; CPU and NVIDIA CUDA (AMD HIP and Vulkan
  implemented, experimental); GPU results require evidence of model layers in GPU memory; split
  GGUF models; cgroup-aware memory pre-check; VRAM pre-check and observation.
- `rcsbench probe`: several models one at a time, from a manifest or from an adaptive plan
  (`--profile auto`) chosen from the machine's resources and a pinned model catalog, with
  re-checks before each model, explicit download consent, size-capped downloads, SHA-256 checks,
  partial results always valid and controlled stops.
- `rcsbench setup`: finds llama.cpp engines, proposes the latest stable official release and
  builds it in a user directory only with explicit consent (default No), transactionally.
- `rcsbench doctor`: environment diagnostic with the fix for each problem.
- `rcsbench validate`: schema validation plus business invariants (statistics recomputed from the
  measurements, executed parameters, backend and offload consistency).
- Result formats: inventory 1.0.0, results 1.0.0, inference 1.2.0, probe 1.2.0, probe-manifest
  1.1.0, model-catalog 1.0.0; earlier versions of these formats remain valid.
- Documentation: Quick Start, protocol, compatibility matrix, technical reference; continuous
  integration on Linux and Windows.

### Validation on real hardware
- CPU: Hugging Face Spaces CPU Basic container (Qwen2.5 Q4_K_M 0.5B to 14B), WSL2 Debian 13.
- NVIDIA CUDA: RTX 4060 Laptop GPU under WSL2 Debian 13 (llama.cpp v1.1.0, CUDA 13.1): full and
  partial offload, adaptive campaigns, `rcsbench setup` CPU and CUDA builds. Evidence in
  [`validation/`](validation/).
- AMD HIP/ROCm and Vulkan: not validated on hardware.

### Fixes in the last release preparation
- `rcsbench setup`: a release tag followed by a newline was accepted as stable; tags must now
  match `vX.Y.Z` exactly.

## History before v1.0.0 (private repository)

- **v0.1.0 to v0.1.2 (2026-11-28):** inventory and hardware benchmark campaign `hw-v1`, published
  as releases of the private repository; not republished here.
- **Development toward v1.0 (2026-11-28 to 2026-11-30):** LLM inference, automated limit search
  and adaptive profiles, GPU backends, diagnostic, engine setup, continuous integration, release
  candidates 1.0.0rc1 and 1.0.0rc2 (prepared, never published). Defects found by real campaigns
  and independent audits were fixed before this release, among them: GPU offload evidence lost
  in long engine logs; host-pinned buffers counted as GPU memory; probe accepting invalid infer
  results; a model id `..` able to delete the parent of the download directory; uncapped
  downloads; SIGKILL attributed to the CPU limit without evidence; memory checks ignoring cgroup
  limits; statistics not recomputed by the validator.
