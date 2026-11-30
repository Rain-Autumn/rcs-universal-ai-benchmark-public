# J6 final checks — 2026-11-29

Real runs with an internal development version (commit 7590782) (rcsbench 0.3.0.dev1,
installed from its wheel in a fresh venv), after the audit changed the download code (size cap,
download directory confinement). Same machine and engines as
[`2026-11-29-nvidia-rtx4060-laptop`](../2026-11-29-nvidia-rtx4060-laptop/README.md). Unmodified tool
outputs; `SHA256SUMS` covers them.

| Run | Result |
|---|---|
| `cpu-download/` — `probe --profile auto` with the CPU-only engine, 3B present locally, `--allow-downloads` | explicit CPU fallback, profile `s`; 0.5B downloaded from the pinned catalog URL (size cap active), SHA-256 verified, deleted after the run; 2/2 `succeeded`; 64 s |
| `cuda/` — `probe --profile auto` with the CUDA engine, local models | 2/2 `succeeded`, `effective_backend=cuda`, mode `gpu`; 16 s; GPU ≤ 50 °C (`cuda-gpumon.csv`) |

All result documents: `rcsbench validate` → `valid: 1`.
