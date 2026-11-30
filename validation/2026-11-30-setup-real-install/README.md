# Real validation of `rcsbench setup` — WSL2, RTX 4060 Laptop, 2026-11-30

Authorized by the RCS direction for this trial only: download of the official llama.cpp v1.1.0
sources and CPU + CUDA builds in the user directory managed by rcsbench. rcsbench under test:
wheel built from internal development versions (commit e4b5da8 for the first installs; 2837358 for the reinstall),
installed in fresh virtual environments. Home paths are shown as `~` in these copies; the files
are otherwise unmodified tool outputs.

## Provenance and prerequisites

- Release: `v1.1.0` of `ggml-org/llama.cpp` (official repository, not a fork), stable (not a
  prerelease or draft), published 2026-11-26; annotated tag object `bdda0362…` → commit
  `171527522610996f5f0acf12334e185156ca8f44` (prefix `1715275`: the revision RCS validated).
  `rcsbench setup` resolved the same commit from the GitHub API and checked that the clone was
  exactly this commit before building.
- Tools used, already present (nothing installed): git 2.47.3, gcc/g++ 14.2.0 (system),
  CMake 4.4.5 and ninja from an existing user venv (added to `PATH`), CUDA 13.1 toolkit from the
  existing user-space directory (`--cuda-root`). No sudo, no system package, no driver change.
- Resources: 936 GB free disk, 7.1 GiB RAM available, RTX 4060 Laptop 8 GB (6.6 GB free),
  driver 592.82.

## Consent (no installation)

| Check | File | Result |
|---|---|---|
| non-interactive without `--yes` | `consent-1-noninteractive.txt` | exit 2, "add --yes", nothing started |
| interactive (pseudo-terminal), answer `n` | `consent-2-refusal.txt` | "Declined: nothing was changed." |
| interactive, no answer (end of input) | `consent-3-no-answer.txt` | "Declined" |
| `doctor`, `infer --dry-run`, `probe --profile auto --dry-run` | `consent-4-doctor.txt` | nothing installed; `doctor` only suggests `rcsbench setup` |

The managed directory `~/.local/share/rcsbench/engines` did not exist before and still did not
exist after these four checks.

## Installations (with `--yes`, authorized)

| Install | Command | Result |
|---|---|---|
| A — CPU | `rcsbench setup --backend cpu --jobs 8 --yes` | new install in `~/.local/share/rcsbench/engines/v1.1.0-cpu` in 97 s: shallow clone of tag v1.1.0, commit checked, CMake (static, relocatable) build, checks (version commit 1715275, all required options, `--list-devices`), activation; manifest status `validated_revision` (`install-A-cpu.txt`) |
| B — CUDA | `rcsbench setup --backend cuda --cuda-root <CUDA 13.1> --jobs 6 --yes` | new install in `~/.local/share/rcsbench/engines/v1.1.0-cuda` in 834 s; the managed CPU engine was found and kept; the new engine exposes `CUDA0` (checked before activation) (`install-B-cuda.txt`) |
| A2 — CPU reinstall | `rcsbench setup --backend cpu --yes`, then `--reinstall` | without `--reinstall`: "nothing to do"; with it: rebuilt in 102 s and swapped atomically, no leftover; the CUDA engine untouched (same SHA-256) (`install-A2-cpu-reinstall.txt`) |

No staging directory or lock remained after any install. Binary hashes: `managed-engines.sha256`.
The CPU engine is self-contained (llama/ggml linked statically); the CUDA engine links the CUDA
runtime and cuBLAS of the toolkit it was built with (the toolkit directory must stay in place)
and the driver's `libcuda`.

Manifests: `engine-v1.1.0-cpu.json` (from the reinstall: CMake options only) and
`engine-v1.1.0-cuda.json` (built before the fix of commit 2837358: its `cmake` field still starts
with the deleted staging build directory, which is why that fix was made).

## Diagnostics and short inferences (functional check, not a performance comparison)

| Engine | `doctor` | `rcsbench infer` (Qwen2.5-0.5B Q4_K_M already present, pp128/tg32 × 3) |
|---|---|---|
| managed CPU | `ready: 1 (CPU)`; origin "managed by rcsbench setup … the revision validated by RCS"; warning: NVIDIA GPU present but CPU engine (`doctor-cpu.txt`) | `success`, effective `cpu`, `-ngl 0`, engine commit 1715275, smoke test OK, limitation "CPU-only measurement" — `infer-cpu.json` `valid: 1` |
| managed CUDA | `ready: 1 (CPU + CUDA)`, device CUDA0 (`doctor-cuda.txt`) | `success`, effective `cuda`, mode `gpu`, offload verified 25/25 layers, `CUDA0 model buffer size = 373.73 MiB`, KV 3.00 MiB, smoke test OK — `infer-cuda.json` `valid: 1` |

## Pre-existing engines

`~/rcs-gpu/llama.cpp/build-cuda/bin` (9 files) and `~/rcs-gpu/qs-cpu/llama.cpp/build/bin`
(8 files) were hashed before the trial and after it: identical (`historical-*.before/after.sha256`),
and both still report commit 1715275.
