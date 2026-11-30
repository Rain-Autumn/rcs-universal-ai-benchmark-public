# rcsbench probe report: auto-s-cuda

Generated from `probe.json` (the reference data). run_id 2e2b582d-ab3d-418f-a997-1df69dbc31cc, 2026-11-29T20:26:33Z → 2026-11-29T20:26:45Z, rcsbench 0.3.0.dev1.

| # | Model | Params (B) | Status | Reason | Loaded | pp tok/s (mean, CV) | tg tok/s (mean, CV) | Peak RSS (B) | cgroup max sampled (B) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | qwen2.5-0.5b-instruct-q4_k_m | 0.5 | succeeded |  | 1 | 11936.71 (31.9 %) | 352.22 (5.7 %) | 864059392 | 1100353536 |
| 2 | qwen2.5-3b-instruct-q4_k_m | 3 | succeeded |  | 1 | 3970.66 (17.1 %) | 105.64 (0.1 %) | 2477944832 | 3239944192 |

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
