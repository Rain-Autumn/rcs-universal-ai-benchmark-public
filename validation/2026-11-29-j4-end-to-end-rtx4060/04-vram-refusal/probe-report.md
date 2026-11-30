# rcsbench probe report: j4-vram-refusal

Generated from `probe.json` (the reference data). run_id f6f5ab2b-f617-4bdd-9ba4-d82f3fc5e145, 2026-11-29T20:26:45Z → 2026-11-29T20:26:46Z, rcsbench 0.3.0.dev1.

| # | Model | Params (B) | Status | Reason | Loaded | pp tok/s (mean, CV) | tg tok/s (mean, CV) | Peak RSS (B) | cgroup max sampled (B) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | qwen2.5-0.5b-instruct-q4_k_m | 0.5 | not_tested | prevalidation_vram | n/a | n/a (n/a) | n/a (n/a) | n/a | n/a |
| 2 | qwen2.5-3b-instruct-q4_k_m | 3 | not_tested | prevalidation_vram | n/a | n/a (n/a) | n/a (n/a) | n/a | n/a |

## Conclusion (from observations only)

- No inference was attempted to completion or failure: no capability is demonstrated.
- Not tested (exclusions, not failures): qwen2.5-0.5b-instruct-q4_k_m (prevalidation_vram); qwen2.5-3b-instruct-q4_k_m (prevalidation_vram).
- Sizes between and beyond the tested models are unexplored; no absolute limit is claimed.

## Limitations

- Each result concerns only the exact GGUF files tested; untested sizes or quantizations are not inferred, and the largest model tested is not the server's maximum.
- not_tested entries are exclusions decided before any inference (estimates, policy, missing files); they are not observed failures.
- Memory estimates used for pre-validation (file size + margin) are predictions; observed memory is the engine peak RSS and the sampled cgroup memory.current (whole cgroup, includes page cache and other processes, sampled every 0.5 s).
- Stopping after a failure (limits.stop_on) is a safety policy, not a capacity conclusion.
- Performance thresholds come from the manifest; they are user choices, not hardware limits.
