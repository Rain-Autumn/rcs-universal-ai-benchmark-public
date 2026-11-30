# LLM inference protocol (rcsbench `llm-inference`, protocol version 1)

This page defines what an rcsbench inference result measures, the reference parameters, and
when two results may be compared. Every value below is recorded in each result document, so a
result can always be checked against this page.

## What is measured

`llama-bench` (llama.cpp) runs two separate phases on one GGUF model:

| Phase | Result key | Meaning | Unit |
|---|---|---|---|
| Prompt processing | `tests[test=pp]` | throughput of processing `n_prompt` tokens of input in batches | tokens/s |
| Token generation | `tests[test=tg]` | throughput of generating `n_gen` tokens one by one (decode) | tokens/s |

Each phase is repeated `repetitions` times after one warm-up run of llama-bench (unless
`--no-warmup`). Every repetition is kept (`samples_ts`, `samples_ns`); `stats` (n, mean,
median, sample standard deviation, coefficient of variation, min, max) are computed from them
and `rcsbench validate` recomputes and checks them.

Not measured: time to first token (TTFT), end-to-end conversation latency, concurrent users,
long contexts, output quality. pp and tg are throughputs of one process with one sequence;
a conversational latency cannot be derived from them without assumptions. The optional
`llama-simple` check only shows that text is generated end to end.

## Reference protocol

| Parameter | Reference value | Recorded in |
|---|---|---|
| Prompt tokens (pp) | 128 | `config.n_prompt`, `tests[].n_prompt` |
| Generated tokens (tg) | 32 | `config.n_gen`, `tests[].n_gen` |
| Repetitions | 3 per phase, after the engine's warm-up | `config.repetitions`, `config.warmup` |
| Context | built by llama-bench for each test from n_prompt + n_gen, rounded up by the engine (256 tokens observed with 128/32) | engine log (`n_ctx`) |
| Batch / micro-batch | llama-bench defaults 2048 / 512 (clamped to the prompt size by the engine) | `bench.engine_params.n_batch`, `n_ubatch` |
| KV cache type | f16 | `bench.engine_params.type_k`, `type_v` |
| Flash attention | engine default (auto) | `bench.engine_params.flash_attn` |
| Threads | `--threads` (manual) or min(cgroup CPU quota, affinity, 8) (adaptive profile); the process is pinned to that many CPUs | `config.threads`, `tests[].n_threads` |
| Backend | `cpu`, or a GPU backend with all layers offloaded unless `--gpu-layers N` | `accelerator.requested/selected/effective/mode`, `bench.engine_params.n_gpu_layers` |
| Quantization | Q4_K_M in the bundled catalog | `bench.model_type`, `probe.models[].quantization` |
| Model identity | exact file(s) | `model.sha256`, `model.shards`; pinned revision URL in probe manifests |
| Engine identity | llama.cpp build | `bench.build_commit`, `bench.build_number`, `bench.cpu_info`, `bench.engine_params.backends` |
| Time limits | per-model timeout (`infer` default 600 s; catalog: 300 s for 0.5B, 600 s for 3B), time budget, probe global budget | `config.timeout_s`, `budgets`, probe `limits` |

The adaptive profile always uses the reference token counts and repetitions
(`adaptive.reference_protocol`); only the threads, the backend and the set of models adapt to
the machine, and the plan records each of them.

## Comparing results

Two results are comparable only if all of these are equal:

1. model file (same SHA-256, hence same quantization);
2. `n_prompt`, `n_gen`, `repetitions`, warm-up;
3. effective backend and offload mode (`cpu`, `gpu` or `hybrid` with the same layer count);
4. threads (for CPU-bound phases);
5. engine build (`build_commit`) and its backends; a different compiler or build flags can
   change CPU results.

When one of these differs, the comparison describes the configurations, not the hardware.
Examples: GPU tg vs CPU tg on the same file is a backend comparison; pp at 8 threads vs 4
threads mixes CPU count and hardware. rcsbench never merges or ranks results from different
documents; it compares models only within one probe, where the protocol is identical.

## Variability

- `stats.cv` (sample standard deviation / mean) is reported for each phase; repetition 1 can
  differ from the others (clock ramp-up, caches): it is kept, not discarded.
- Shared hosting (vCPU, noisy neighbours, CPU quotas) and laptop GPUs (power and thermal
  limits) add variability between runs; compare medians of several runs taken under the same
  conditions, and record the conditions.
- One result says nothing about other sizes, quantizations or engine builds.

## Memory figures

| Figure | What it is | Limits |
|---|---|---|
| `memory.peak_rss_bytes` | engine process peak RSS (`getrusage` after exit) | includes reclaimable mmap pages of the model file; on CPU also the repacked copy of the weights (see README, *What the peak RSS contains*) |
| probe `cgroup_memory_max_sampled_bytes` | cgroup `memory.current` sampled every 0.5 s | whole cgroup: page cache and other processes included |
| `vram.*` | device-wide used VRAM sampled every 0.5 s (nvidia-smi or amdgpu sysfs) | all processes on the device; `unavailable` with the reason when the device cannot be matched |
| `memory_check`, `prevalidation.*`, `accelerator.vram_check` | estimates used to decide before running | predictions, never reported as measurements |

## Statuses and conclusions

A result is `success` only when the exact model file was loaded and both phases completed.
GPU results require evidence from the engine logs that model buffers were allocated on the
GPU (`accelerator.offload_verified = 1`); otherwise the run fails with
`gpu_offload_not_verified` and its numbers are never labelled GPU. Exclusions decided before a
run (`not_tested`) are not failures, and no probe conclusion claims a hardware limit that was
not observed.
