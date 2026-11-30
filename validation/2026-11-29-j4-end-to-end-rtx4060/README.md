# J4 end-to-end check — RTX 4060 Laptop, 2026-11-29

Short, non-saturating check of the complete product with an internal development version (commit 1263bb1)
(rcsbench 0.3.0.dev1), same machine and engine as
[`2026-11-29-nvidia-rtx4060-laptop`](../2026-11-29-nvidia-rtx4060-laptop/README.md)
(WSL2 Debian 13, llama.cpp 1715275 with CUDA 13.1). Models already present locally: nothing
was downloaded. Files are unmodified tool outputs; `SHA256SUMS` covers them.

| Step | File | Result |
|---|---|---|
| Diagnostic | `01-doctor.txt` | `ready: 1 (CPU + CUDA)` |
| Adaptive plan (`--dry-run`) | `02-plan.json` | auto → CUDA0, usable VRAM 5.93 GiB, profile `s`, 0.5B + 3B selected; 7B (files absent, downloads not authorized) and 14B (need 8.9 GiB > usable VRAM) excluded |
| Adaptive campaign | `03-campaign/` | 2/2 `succeeded`, `effective_backend=cuda`, offload verified (25/25, 37/37 layers); VRAM +506 / +1932 MiB vs estimates 982 / 2525 MiB; peak RSS 824 / 2363 MiB; pp 11 937 / 3 971 tok/s, tg 352 / 106 tok/s; 11.4 s of a 1800 s budget; GPU ≤ 53 °C (`03-gpumon.csv`) |
| Refusal before inference | `04-vram-refusal/` | manual manifest (CUDA, `limits.vram_reserve_bytes` = 7.5 GiB, more than the free VRAM; not stored because it contains local paths): both models `not_tested / prevalidation_vram` (usable −584 MiB), no inference started; the report states that no capability is demonstrated |

All result documents: `rcsbench validate` → `valid: 1`.

Covered by tests, not by this real run: a model admissible at `--dry-run` refused at run time
because memory or VRAM dropped in between (`tests/test_adaptive.py`,
`test_admissible_at_dry_run_refused_when_*`). The run-time checks are the same code path as the
refusal shown above (`prevalidation_vram`).
