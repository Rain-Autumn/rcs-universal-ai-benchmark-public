# rcsbench probe report: auto-s-cuda

Generated from `probe.json` (the reference data). run_id 7e893d20-c515-44df-866b-7fece28bc439, 2026-11-29T20:56:58Z → 2026-11-29T20:57:14Z, rcsbench 0.3.0.dev1.

| # | Model | Params (B) | Status | Reason | Loaded | pp tok/s (mean, CV) | tg tok/s (mean, CV) | Peak RSS (B) | cgroup max sampled (B) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | qwen2.5-0.5b-instruct-q4_k_m | 0.5 | succeeded |  | 1 | 11225.75 (31.3 %) | 334.67 (4.2 %) | 864083968 | 5367992320 |
| 2 | qwen2.5-3b-instruct-q4_k_m | 3 | succeeded |  | 1 | 4092.55 (9.2 %) | 98.82 (2.6 %) | 2477985792 | 5458202624 |

## Conclusion (from observations only)

- Largest model that completed inference: qwen2.5-3b-instruct-q4_k_m (measured).
- Largest model loaded: qwen2.5-3b-instruct-q4_k_m (measured).
- No resource-related failure (memory or time) among the tested models: the upper limit was not reached among the tested models.
- Sizes between and beyond the tested models are unexplored; no absolute limit is claimed.

## Limitations

- Each result concerns only the exact GGUF files tested; untested sizes or quantizations are not inferred, and the largest model tested is not the server's maximum.
- not_tested entries are exclusions decided before any inference (estimates, policy, missing files); they are not observed failures.
- Memory estimates used for pre-validation (file size + margin) are predictions; observed memory is the engine peak RSS and the sampled cgroup memory.current (whole cgroup, includes page cache and other processes, sampled every 0.5 s).
- Stopping after a failure (limits.stop_on) is a safety policy, not a capacity conclusion.
- Performance thresholds come from the manifest; they are user choices, not hardware limits.
