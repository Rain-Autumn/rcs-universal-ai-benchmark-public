# rcsbench probe report: auto-s-cuda

Generated from `probe.json` (the reference data). run_id e69b9b73-5219-46f4-b6bf-040fb3ac9bf1, 2026-11-28T23:41:39Z → 2026-11-28T23:41:51Z, rcsbench 0.3.0.dev1.

| # | Model | Params (B) | Status | Reason | Loaded | pp tok/s (mean, CV) | tg tok/s (mean, CV) | Peak RSS (B) | cgroup max sampled (B) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | qwen2.5-0.5b-instruct-q4_k_m | 0.5 | succeeded |  | 1 | 12008.48 (24.2 %) | 323.77 (4.2 %) | 863989760 | 1218326528 |
| 2 | qwen2.5-3b-instruct-q4_k_m | 3 | succeeded |  | 1 | 4082.19 (16.7 %) | 106.61 (0.2 %) | 2477944832 | 3331956736 |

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
