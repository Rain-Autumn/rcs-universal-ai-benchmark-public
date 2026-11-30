# rcsbench technical reference (v1.0.0)

Command-line options, result formats, measurement procedures and safety rules in detail. Start with the [README](../README.md) and the [Quick Start](QUICKSTART.md).

## Commands

| Command | Effect |
|---|---|
| `rcsbench inventory [-o FILE] [--force] [--campaign-id ID] [--compact]` | Writes the inventory JSON to stdout or atomically to FILE (refuses to overwrite without `--force`). |
| `rcsbench run [--scratch-dir DIR] [--scenarios LIST] [--max-threads N] [--repetitions N] [--warmup N] [--time-budget S] [--write-budget SIZE] [--file-size SIZE] [--set KEY=VALUE]... [-o FILE] [--force] [--campaign-id ID] [--dry-run]` | Runs the `hw-v1` campaign and writes `rcsbench.results` JSON. `--dry-run` prints the plan (commands, budgets) and executes nothing. Without `--scratch-dir`, storage scenarios are reported `unavailable / not_authorized`. |
| `rcsbench infer --model GGUF --engine LLAMA_BENCH [--smoke-engine LLAMA_SIMPLE] [--threads N] [--n-prompt N] [--n-gen N] [--repetitions N] [--no-warmup] [--timeout S] [--time-budget S] [--memory-margin SIZE] [--model-sha256 HEX] [-o FILE] [--force] [--campaign-id ID] [--dry-run]` | Measures one local GGUF model with llama.cpp `llama-bench` and writes `rcsbench.inference` JSON. GPU: `[--backend cpu\|cuda\|hip\|vulkan\|auto] [--gpu-layers all\|N] [--device NAME] [--vram-reserve SIZE]`. See *LLM inference*. |
| `rcsbench probe (--manifest FILE \| --profile auto --engine LLAMA_BENCH [--smoke-engine F] [--backend B] [--catalog F] [--models-dir D] [--allow-downloads --download-dir D]) (--output-dir NEW_DIR \| --dry-run)` | Automated LLM limit search: runs `rcsbench infer` for each model of a manifest (or of an adaptive plan built from a catalog), in order, and writes `rcsbench.probe` JSON plus a Markdown report. See *Automated LLM limit search*. |
| `rcsbench doctor [--engine LLAMA_BENCH] [--smoke-engine F] [--models-dir D] [--json]` | Non-destructive environment check: Python, platform, CPU/memory after reserves, disk, GPUs, engine version/commit, required options, usable backends; says what to fix. Exit 0 when a benchmark can run, 1 otherwise. Runs only the engine's `--version`, `--help`, `--list-devices`. |
| `rcsbench setup [--engine PATH]... [--backend auto|cpu|cuda] [--version TAG] [--plan-only] [--list] [--yes] [--reinstall] [--jobs N] [--cuda-root DIR]` | Finds engines (explicit paths, PATH, the managed directory `~/.local/share/rcsbench/engines`), checks them like `doctor`, looks up the latest stable release of github.com/ggml-org/llama.cpp (`vX.Y.Z`, never the `bNNNNN` prereleases), shows a plan and, after an explicit yes (default No; `--yes` required when not interactive), builds it from the official tag in its own directory. Existing engines are never modified. See docs/QUICKSTART.md. |
| `rcsbench validate FILE` | Checks an inventory, results, inference, probe or probe-manifest file against its schema and rules. |
| `rcsbench --version` | Prints the version. |

Exit codes: `0` success · `1` runtime error · `2` usage/configuration error ·
`3` invalid document (including a file that is not JSON) · `130` interrupted (SIGINT or
SIGTERM; `run` still writes its partial results). Unavailable facts do **not** make
`inventory` fail. `run` returns `0` once its results document is written, even if some
runs were not executed (budgets, missing tools, incompatibility): check
`outcome.completed` and each run's `status` / `reason_code`. With `-o`, the output
directory is checked before the campaign starts.

## Output format (`rcsbench.inventory`, schema 1.0.0)

Schema: [`rcsbench/schema/inventory-1.0.0.schema.json`](../rcsbench/schema/inventory-1.0.0.schema.json).

Top level: `schema`, `schema_version`, `tool` (name, version), `protocol`
(`inventory`, version — bumped whenever what is collected or how it is computed
changes), `campaign_id` (optional, user-supplied), `run_id` (random UUIDv4),
`started_at` / `finished_at` (UTC), `execution` (privileges, command timeout,
privacy report), `environment`, `limitations`.

`environment` has the sections `os`, `cpu`, `memory`, `cgroup`, `virtualization`,
`gpu`, `storage`. **Every value is a fact:**

```json
{"value": 2.0, "unit": "cpu", "status": "success", "kind": "derived",
 "source": "file:/sys/fs/cgroup/<own cgroup and ancestors>/cpu.max", "reason": null,
 "note": "minimum over 3 cgroup level(s); quota/period: CPU time share, not dedicated cores"}
```

| Field | Meaning |
|---|---|
| `value` | The value; `null` unless `status` is `success`. Limits that are not set use `"unlimited"`. |
| `unit` | `B` (bytes), `MHz`, `count`, `cpu` (CPU equivalents), `ratio` (0–1), or `null` (text, booleans, lists). Lists of objects name their unit in the key (`memory_total_bytes`, `size_bytes`). |
| `status` | `success`, `failed` (source errored / unparseable), `incompatible` (not applicable here, e.g. cgroup v1, non-Linux), `unavailable` (source absent or unreadable without root), `timeout`, `interrupted`. |
| `kind` | `observed` (read as-is), `derived` (computed from observed values), `heuristic` (interpretation of indicators — not a measurement). |
| `source` | Collection method: `file:<path>#<field>`, `command:<cmd>#<field>`, `syscall:<name>`, `python:<api>`, `derived:<facts used>`. |
| `reason` | Why the value is missing (required when `status` ≠ `success`). |
| `note` | Optional caveat on interpretation. |

Derived values: `cpu.effective_cpus` = min(online CPUs, affinity, cgroup CPU quota);
`memory.effective_memory_limit` = min(MemTotal, cgroup `memory.max`); cgroup limits
are the minimum over the process's own cgroup and all its ancestors.
`virtualization.is_virtualized` is a heuristic from `systemd-detect-virt`, the CPU
`hypervisor` flag and lscpu's hypervisor vendor.

## Hardware benchmark: profile `hw-v1` (protocol version 1)

T = max(1, min(floor(`cpu.effective_cpus`), `max_threads`=8)); never 0.

| Scenario | Command (main parameters) | Metrics |
|---|---|---|
| `cpu.st.v1` | `sysbench cpu --threads=1 --cpu-max-prime=20000 --time=10` | events/s, latency avg/p95 (ms) |
| `cpu.mt.v1` | same, `--threads=T` (incompatible if T < 2) | idem |
| `mem.read.v1` / `mem.write.v1` | `sysbench memory --threads=T --memory-block-size=64M --memory-access-mode=seq --time=10` | synthetic throughput MiB/s, ops/s (not DRAM bandwidth; flag `cache_influenced` if 64 MiB×T ≤ 2×L3 or L3 unknown) |
| `io.seq.read.v1` | fio `rw=read bs=1M iodepth=8 time_based runtime=15 ramp_time=2 --readonly` | MiB/s, clat p50/p99 (µs) |
| `io.rand.read.qd1.v1` / `.qd32.v1` | fio `rw=randread bs=4k iodepth=1 / 32`, same timing, `--readonly` | IOPS, clat p50/p99 (µs) |
| `io.seq.write.v1` | fio `rw=write bs=1M iodepth=8 io_size=512M runtime=15 loops=1 end_fsync=1` (no time_based/ramp) | MiB/s, clat p50/p99 |
| `io.rand.write.v1` | fio `rw=randwrite bs=4k iodepth=32 io_size=128M runtime=15 loops=1` | IOPS, clat p50/p99 |

All fio jobs: `--ioengine=libaio --direct=1 --filename=<one test file> --size=<file_size>
--offset=0 --nrfiles=1 --thread --allow_mounted_write=0`; only the preparation job
(`rw=write`, `io_size=file_size`, `end_fsync=1`) may create the file.

Defaults: 1 warm-up + 5 measured runs per scenario; pauses 3 s (runs) / 10 s
(scenarios); timeouts = duration + 15 s (sysbench), + 30 s (fio), 120 s (preparation);
time budget 45 min; test file 1 GiB; write budget 6 GiB of **logical** fio writes
(planned: 1 GiB + 6×512 MiB + 6×128 MiB = 4.75 GiB). Nominal ≈ 16–18 min, upper
bound ≈ 40 min. Every parameter is configurable (`--set KEY=VALUE`, field names in
`rcsbench/scenarios.py` `Config`) and exported in `config`; changing a measurement
parameter adds the flag `non_default_parameters`.

Safety (no root needed):
- **Admission**: a run starts only if remaining time ≥ pause + its timeout, and (for writes)
  logical bytes already written + its `io_size` ≤ write budget. Bytes are then accounted
  from fio's `write.io_bytes` (or the full cap if fio gives no report). Physical writes at
  the provider are **not** bounded; a block-device counter delta is recorded as indicative.
- **Process limits**: own process group, SIGTERM then SIGKILL on timeout/interrupt;
  RLIMIT_CPU = threads × (duration + margin) as a safety net; RLIMIT_FSIZE = file size +
  64 MiB for fio; RLIMIT_CORE = 0; CPU affinity to T CPUs (bounds parallelism, **not**
  utilisation); `nice` (default 0) is a courtesy only. Storage bandwidth is not capped.
- **Storage confinement**: `--scratch-dir` must be an existing absolute directory, not a
  symlink, not under `/dev`, `/proc`, `/sys`, without `:` `,`. rcsbench creates
  `rcsbench-<run_id>/` (with a marker file) and one `testfile.bin`, checks before every
  run that it is a regular file of the expected size, and deletes only what it created.
  tmpfs/ramfs, insufficient space (file + 1 GiB, ≥ 10 % left free), no O_DIRECT or no
  libaio ⇒ storage scenarios `incompatible` (no fallback to buffered I/O or another engine).
- **Statuses**: runs not executed carry `executed: 0`, a status and a `reason_code`
  (`not_authorized`, `tool_missing`, `feature_missing`, `insufficient_resources`,
  `time_budget_exhausted`, `write_budget_exhausted`, `user_interrupt`, `safety_stop`, …).

Results (`rcsbench.results` 1.0.0, schema in `rcsbench/schema/`): per scenario the
command, conditions and `conditions_hash`, flags, every run (raw metrics with units,
passive conditions: load, steal, iowait, PSI) and statistics over successful measured
runs (n, mean, median, sample standard deviation `stdev` (n−1), cv = stdev/mean, min,
max, values; no outlier removal), plus the full
inventory. No composite score, no normalisation. Comparisons: same scenario id, version,
metric and unit required; same `conditions_hash` and no flags ⇒ directly reproducible,
otherwise indicative (differences listed).

## LLM inference (`rcsbench infer`, schema `rcsbench.inference` 1.2.0)

Runs a real model; nothing is estimated from CPU/RAM benchmarks. rcsbench never downloads
models or engines: provide an existing GGUF file and a llama.cpp build (verified with
llama.cpp `v1.1.0`, commit `1715275`).

1. Checks: model present, GGUF magic, SHA-256 (compared with `--model-sha256` if given).
   For a split GGUF (`name-00001-of-0000N.gguf`), give the first shard: every shard must
   be present and is hashed; `model.size_bytes` is the total, `model.shards` lists each
   file, `model.sha256` / `--model-sha256` refer to the first shard;
   engine executable and `--version` works; memory: with a cgroup limit, `memory.max −
   memory.current` ≥ model size kept in host memory + margin (default 1 GiB), host
   MemAvailable then only recorded as a flag; without a cgroup limit, MemAvailable is the
   bound (same rule as `probe`, see *Memory pre-validation*); time budget ≥ timeouts.
2. CPU (default): `llama-bench -m MODEL -p N_PROMPT -n N_GEN -t THREADS -r REPETITIONS -ngl 0 -o json`
   (GPU backends: see *GPU backends* below)
   (llama-bench's own warm-up run unless `--no-warmup`), under the same process limits as
   `run` (process group, timeout, RLIMIT_CPU, CPU affinity to `--threads` CPUs).
3. Optional `llama-simple -m MODEL -n 16 -ngl 0 "<fixed prompt>"` (same `-ngl` as the bench) after a successful
   bench, as an end-to-end text generation check (not a measurement).

Recorded: model file name, size, SHA-256, type/quantization and parameter count reported
by the engine; llama.cpp build commit/number and effective parameters; raw `samples_ts`
per repetition for `pp` (prompt processing) and `tg` (generation) with statistics in
tokens/s; peak RSS of the engine process (`getrusage(RUSAGE_CHILDREN)`) and cgroup OOM
kills; full engine JSON with paths replaced by `<model-file>` etc.; the inventory.
`outcome.model_loaded`, `outcome.inference_ok` and `outcome.model_run_verified` are 1 only
when this exact file was loaded and both pp and tg completed. Failures carry a reason
code: `model_missing`, `model_invalid`, `engine_missing`, `engine_incompatible`,
`insufficient_resources`, `out_of_memory`, `timeout`, `engine_error`, `parse_error`,
`time_budget_exhausted`, `user_interrupt`.

Exit code: `0` once the results document is written, whether or not the inference
succeeded — check `outcome`; `2` for invalid arguments; `130` if interrupted (a partial
document is still written, including during the pre-checks).

Memory: `memory.peak_rss_bytes` is the peak resident set size of the llama-bench process
only (mapped model pages count when resident); it is not the memory of the whole container
or cgroup (page cache, other processes), which `infer` does not measure.

What the peak RSS contains (measured with llama.cpp 1715275, Qwen2.5 Q4_K_M, peak of
`/proc/<pid>/status` sampled every 50 ms; evidence in
[`validation/2026-11-29-host-memory-breakdown-rtx4060`](../validation/2026-11-29-host-memory-breakdown-rtx4060/summary.txt)):

| Model | Placement | Peak RSS | anonymous (RssAnon) | file-backed (RssFile, model mmap) |
|---|---|---|---|---|
| 0.5B | CPU | 770 MiB | 215 MiB | 559 MiB |
| 0.5B | CUDA, all layers | 824 MiB | 276 MiB | 560 MiB |
| 3B | CPU | 3565 MiB | 1472 MiB | 2098 MiB |
| 3B | CUDA, all layers | 2363 MiB | 269 MiB | 2099 MiB |

- The model file is memory-mapped: its pages count in RSS and in the cgroup's
  `memory.current` (page cache) but are clean and reclaimable.
- On CPU, llama.cpp repacks the weights for the CPU kernels (`repack: true`): an anonymous
  copy is added, so the peak RSS can exceed the file size + margin estimate (3B: 3.74 GB vs
  3.18 GB) while the non-reclaimable part stays below it (1.54 GB). The estimate is a
  bound for the non-reclaimable memory with a margin, not a prediction of peak RSS.
- With full GPU offload the weights live in VRAM: the host keeps ~270 MiB of anonymous memory
  plus reclaimable file pages, so the pre-check reserves only `memory_margin` (default 1 GiB)
  on the host for fully offloaded weights; partially offloaded weights are counted on the
  host in proportion to the layers kept on the CPU.
- VRAM: the estimate (offloaded weights + KV cache + 512 MiB) was above the measured
  device-wide increase on the RTX 4060 (0.5B: 982 vs 509 MiB; 3B: 2525 vs 1976 MiB).

Limits: llama-bench does not measure time to first token or conversation latency; one
result says nothing about other models, sizes or quantizations; results depend on the
llama.cpp build flags (CPU features) recorded in the document. Documents with schema
`rcsbench.inference` 1.0.0 (no `model.shards`) and 1.1.0 (no `accelerator`/`vram`) remain
valid with `rcsbench validate`.

### GPU backends (`--backend`, schema 1.2.0)

`--backend cpu` (default, unchanged behaviour), `cuda` (NVIDIA), `hip` (AMD ROCm),
`vulkan` (NVIDIA or AMD), or `auto`. The backends the engine can actually use come from
`llama-bench --list-devices` (device names `CUDA<n>`, `ROCm<n>`, `Vulkan<n>`, with total and
free VRAM); vendor tools give an independent inventory (`nvidia-smi`; AMD: sysfs
`/sys/class/drm/card*/device` with vendor `0x1002`, `mem_info_vram_*`, amdgpu version) and
the device nodes present (`/dev/nvidiactl`, `/dev/dxg`, `/dev/kfd`, `/dev/dri`).

- Selection is deterministic: the device of the requested backend with the most free VRAM
  (then name), or `--device NAME`. `auto` tries CUDA, then HIP, then Vulkan; with no usable
  device it falls back to CPU **explicitly** (`accelerator.fallback = 1` with the reason).
  An explicit GPU backend never falls back: `backend_unavailable`, nothing runs.
- VRAM pre-check: offloaded weights + KV cache estimate (f16, from the GGUF metadata, for
  n_prompt + n_gen) + backend overhead (512 MiB) ≤ free VRAM − reserve (`--vram-reserve`,
  default 1 GiB, at least 5 % of the device); otherwise `insufficient_vram`, nothing runs.
  Host RAM is then checked for the part of the weights that stays on the CPU.
- Command: `llama-bench … -ngl N -dev DEVICE -v` (`N` = 999, i.e. all layers, unless
  `--gpu-layers N` asks for a partial offload). CPU runs use `-ngl 0`, plus `-dev none` when
  the engine exposes GPU devices.
- **Offload proof**: the backends listed in llama-bench's JSON are not proof of use. The
  `-v` log lines `offloaded X/Y layers to GPU` and `<device> model/KV buffer size` are
  parsed; `accelerator.effective` is the GPU backend and `offload_verified = 1` only if a
  model buffer was allocated on a GPU device. Otherwise the run is `failed /
  gpu_offload_not_verified` and `inference_ok = 0`: measured numbers are kept but are never
  labelled GPU. `accelerator.mode` is `cpu`, `gpu` (all layers) or `hybrid` (partial).
- VRAM observed: device-wide used VRAM (all processes) sampled every 0.5 s during the bench
  with `nvidia-smi` or amdgpu sysfs (`vram.baseline_bytes`, `peak_bytes`, `delta_bytes`,
  `method`). When the engine device cannot be matched to exactly one vendor GPU (e.g.
  Vulkan without a vendor tool, or two identical cards), `vram.status = unavailable` with
  the reason: no figure is invented.

Validated environments and the status of each backend: [docs/COMPATIBILITY.md](COMPATIBILITY.md)
(CUDA validated on an RTX 4060 Laptop GPU under WSL2; HIP and Vulkan implemented, not
validated on hardware).

rcsbench never installs drivers, toolkits or engines.

## Automated LLM limit search (`rcsbench probe`, schema `rcsbench.probe` 1.2.0)

Question answered: which of the listed models has this machine actually loaded and run,
with what performance and what observed limits. It measures; it does not extrapolate.

The manifest (`rcsbench.probe-manifest` 1.0.0, example:
[`examples/probe-manifest.qwen2.5-q4_k_m.json`](../examples/probe-manifest.qwen2.5-q4_k_m.json))
lists the engine paths, common inference parameters (threads, pp/tg tokens, repetitions,
timeout), limits (global budget, max threads, memory and disk margins, `stop_on`), optional
performance thresholds, the download policy (`downloads.allowed`, **false** in the
example) and the models **in the order they run**, each with its files (name, size,
SHA-256), `local_dir` or `url_base` (pinned revision URL), optional per-model timeout.

```sh
rcsbench validate examples/probe-manifest.qwen2.5-q4_k_m.json      # check a manifest
rcsbench probe --manifest my-manifest.json --dry-run               # plan only
rcsbench probe --manifest my-manifest.json --output-dir /data/probe-2026-12-01
```

`--dry-run` prints the order, sizes, parameters, limits, planned downloads and predicted
exclusions; it runs no inference and downloads nothing. A real run, per model:
pre-validation (threads, files present, download allowed, estimated time vs remaining
global budget, memory — see below —, free disk) → download
only if the manifest allows it → SHA-256 of every file → `python -m rcsbench infer` in its
own subprocess (isolated peak RSS) while the cgroup `memory.current` is sampled every
0.5 s → classification → files deleted if downloaded (`delete_after`). `probe.partial.json`
is written atomically before the first model and after every model; in it, models not
reached yet have status `pending` (counted in `outcome.pending`), and the file is valid
for `rcsbench validate` and JSON Schema whenever it is written. `pending` never appears in
the final `probe.json` (models not reached because of an interruption become
`not_tested / user_interrupt`). The final `probe.json`, the per-model
`infer-NN-<id>.json` documents and `probe-report.md` stay in the output directory, which
must be new (a previous `probe.json` or a `.probe.lock` makes the command refuse to run).

Memory pre-validation (re-read before each model, from live values — not from the
inventory taken at start):

| Source | Meaning | Use |
|---|---|---|
| cgroup `memory.max` (minimum over the cgroup and its ancestors) | limit enforced on the process | the bound when set |
| cgroup `memory.current` | usage charged to the cgroup now (includes page cache) | `memory.max − memory.current` = available in the cgroup |
| host `MemAvailable` (`/proc/meminfo`) | host-wide estimate; in a container it describes the host, not the container | the bound only when no cgroup limit is set; otherwise a flag `host_mem_available_below_need` |
| model files + `limits.memory_margin_bytes` | estimated need (prediction) | compared with the bound |

Exclusion codes: `prevalidation_memory_cgroup` (need > cgroup available, or > `memory.max`
when the current usage is unknown/inconsistent — a verifiable limit against an estimated
need), `prevalidation_memory_host` (no cgroup limit: need > host MemAvailable — an
uncertain estimate on both sides), `prevalidation_memory_unknown` (no usable memory
information: excluded, not guessed). Each decision is recorded under
`models[].prevalidation.memory` with all values, flags and the basis. `rcsbench infer`
applies the same rule. Observed memory (engine peak RSS, sampled cgroup `memory.current`,
cgroup `memory.peak` after each model — a lifetime peak, hence monotone) is reported
separately; page cache counted in `memory.current` makes the cgroup available memory a
conservative figure.

Statuses: `succeeded` (loaded, pp and tg completed), `failed` (an inference was attempted
and did not complete: `out_of_memory`, `timeout`, `infer_timeout`, `engine_error`,
`parse_error`, `no_result`, …), `pending` (partial documents only), `not_tested` (never attempted: `prevalidation_*`,
`files_missing`, `download_not_allowed`, `download_failed`, `checksum_mismatch`,
`stopped_by_policy`, `infer_<code>` when infer's own pre-checks refused), `interrupted`.
After a failure whose code is in `limits.stop_on` (default in the example:
`out_of_memory`), the next models are `not_tested / stopped_by_policy`: a safety policy,
not a capacity conclusion.

Summary (computed from observations only): largest model loaded, largest model that
completed, first failure in manifest order and last success before it, failures and
exclusions with their codes, `upper_limit_reached` (1 only if a memory or time failure was
observed), `non_monotonic`, largest model meeting the user's thresholds, and conclusion
sentences. If everything succeeds, the conclusion says the upper limit was not reached.
Sizes are compared using the engine-reported parameter count when measured. Memory: engine
peak RSS (from infer) and sampled cgroup memory (whole cgroup: page cache and other
processes included) are reported separately from the pre-validation estimate.

Linux only (process limits). The CPU path was validated by the real campaign
rcs-hf-probe-1; CUDA placement and the adaptive profile by a real campaign on an RTX 4060
Laptop GPU (WSL2, 2026-11-29); HIP and Vulkan only with a simulated engine.

### GPU placement in a probe (manifest 1.1.0)

Manifest 1.1.0 adds `inference.backend` (`cpu|cuda|hip|vulkan|auto`), `inference.gpu_layers`,
`inference.device`, `limits.vram_reserve_bytes`, `limits.vram_reserve_fraction`,
`limits.backend_overhead_bytes` and, per model, `dims` (`layers`, `kv_heads`, `head_dim`)
for the KV estimate. Before each model the engine devices are re-read, the backend is
selected as in `infer` and the VRAM need is checked: `not_tested /
prevalidation_backend_unavailable` or `prevalidation_vram`. The selected backend and device
are passed to `rcsbench infer`. `models[].measured` reports `effective_backend`, `gpu_mode`,
`offload_verified`, layers offloaded, GPU buffers, device and observed VRAM; the summary
lists `effective_backends`. `gpu_offload_not_verified` is a failure (it can be put in
`stop_on`). Manifests 1.0.0 remain valid (CPU).

### Adaptive profile (`rcsbench probe --profile auto`)

```sh
rcsbench probe --profile auto --engine /opt/llama/llama-bench --models-dir /data/gguf --dry-run
rcsbench probe --profile auto --engine /opt/llama/llama-bench --models-dir /data/gguf --output-dir /data/probe-auto
```

Options: `--backend` (default `auto`), `--smoke-engine`, `--catalog FILE` (default: the
bundled `rcsbench/catalog/default-catalog.json`, schema `rcsbench.model-catalog` 1.0.0,
four Qwen2.5 Instruct Q4_K_M models with pinned revisions and SHA-256, shards included),
`--models-dir` (where catalog files may already be), `--allow-downloads --download-dir DIR`
(downloads are **off** unless both are given). `--manifest` and `--profile` are mutually
exclusive; the manual mode is unchanged.

Algorithm (deterministic; the only process started while planning is
`llama-bench --list-devices`):

1. Resources: threads = min(floor(cgroup CPU quota), affinity, catalog `max_threads`); RAM
   available = cgroup `memory.max − memory.current` if a cgroup limit exists, else host
   MemAvailable; backend and device selected as in `infer` (explicit CPU fallback for `auto`).
2. Safety envelope: usable RAM = available − max(2 GiB, 10 % of total) − 1 GiB margin; usable
   VRAM = free − max(1 GiB, 10 % of total). The placement uses usable VRAM on a GPU backend
   (full offload only: no partial offload is planned automatically), usable RAM on CPU.
3. Profile (heuristic grid, recorded in the plan): `xs` (> 0) 1 model / 900 s, `s` (≥ 3 GiB)
   2 / 1800 s, `m` (≥ 6 GiB) 3 / 2700 s, `l` (≥ 12 GiB) 4 / 3600 s, `xl` (≥ 24 GiB) 4 / 5400 s.
   No usable memory: no profile, no model.
4. Need per model = all GGUF files (all shards) + KV cache f16 for n_prompt + n_gen + 512 MiB
   backend overhead; admissible if ≤ usable memory and if the files are present in
   `--models-dir` or downloads are authorized. Every exclusion has its reason.
5. Selection: the reference model (Qwen2.5-0.5B, common protocol pp128 / tg32 / 3
   repetitions) first, then the largest admissible models up to the profile's cap; run in
   increasing size. Nothing beyond the estimate is tried to provoke an out-of-memory.
6. The generated manifest then runs like a manual one: per-model re-checks (memory, VRAM,
   time, disk), one model at a time, global budget, `stop_on`
   (`out_of_memory`, `gpu_offload_not_verified`), partial results, interruption, cleanup.

`--dry-run` prints `adaptive` (resources, backend/device, reserves, profile, candidates with
needs and decisions, selection), the `generated_manifest` and the per-model `plan`; it runs
no inference and downloads nothing. `probe.json` keeps the `adaptive` record (schema
`rcsbench.probe` 1.2.0; `null` in manual mode). The thresholds are conservative heuristics,
not measured capacity limits.

Example plans (simulated, MemTotal 32 GiB, no cgroup limit, downloads authorized):

| Placement | Usable | Profile | Selected |
|---|---|---|---|
| CPU, MemAvailable 4 GiB | 0 | none | none (no admissible model) |
| CPU, MemAvailable 8 GiB | 3.8 GiB | s | 0.5B, 3B |
| CPU, MemAvailable 16 GiB | 11.8 GiB | m | 0.5B, 7B, 14B |
| CPU, MemAvailable 40 GiB | 35.8 GiB | xl | 0.5B, 3B, 7B, 14B |
| CUDA0 12 GiB, 11 000 MiB free | 9.5 GiB | m | 0.5B, 7B, 14B |
| CUDA0 12 GiB, 2 000 MiB free | 0.75 GiB | xs | none (VRAM) |

## Privacy and safety

- Inventory collection is read-only and uses an allow-list of fields. Never read or
  exported: host name, IP/MAC addresses, user names, home/working directories,
  machine-id, DMI serials/UUIDs, GPU UUIDs/PCI addresses, cgroup paths, environment
  variables, inventory command stderr. The output file path is not recorded.
- Free-text fields copied from user input (e.g. the probe manifest's `description`,
  `license`, `quantization`, models' `description`) and all messages are scanned like any
  other text; values generated by rcsbench (codes, statuses, units, identifiers such as
  model `id` and file names, which the manifest schema restricts to `[A-Za-z0-9._-]`) are
  not, so that they stay valid. Configured local paths (download, local and output
  directories, model and engine paths) are replaced by placeholders in messages. The pass
  only removes identifiers it can discover on the machine (host name, user names, home
  directory, machine-id, MAC/IP addresses); it cannot recognise arbitrary sensitive text
  written into a free-text field.
- Before export, a second pass discovers the local identifiers readable without root
  (host name, user names, home directory, machine-id, MAC and IP addresses) and
  replaces any occurrence by `[REDACTED:<category>]` (longest identifiers first);
  `execution.privacy` reports counts per category and the checks that could not run —
  never the values. Values generated by rcsbench itself (schema identifiers, statuses,
  reason codes, units, flags, run/campaign IDs, tool texts) are not scanned, so a common
  user name such as `user` cannot corrupt codes like `user_interrupt`.
- Inventory commands run with `LC_ALL=C`, no stdin, a timeout (5 s) and discarded
  stderr; `inventory` writes no file except the requested output (via a temporary
  file in the same directory, removed on failure).
- `rcsbench run` additionally creates the storage test file described above (only with
  `--scratch-dir`, deleted at the end). For a failed benchmark command, up to 300
  characters of its stderr are kept in the run's `reason`, with the test-file path
  replaced by `<scratch-file>` and the privacy pass applied to the whole document.

## Tests

```sh
python3 -m unittest discover -s tests -v
```

Continuous integration (`.github/workflows/ci.yml`, GitHub Actions) runs on every pull request
to `main` and every push to `main`: ruff error rules, the test suite with `jsonschema` on
Ubuntu (Python 3.11 and 3.14) and Windows (Python 3.14), schema meta-validation
(`ci/check_schemas.py`), wheel/sdist build and content check (`ci/check_dist.py`) and a smoke
test of the installed package (`ci/smoke_installed.py`). Hosted runners have no GPU: GPU
validation is a manual procedure on real hardware, recorded under `validation/`.

What the automated tests are (standard library only; 192 tests):

| Kind | What it covers | What it is not |
|---|---|---|
| unit / fixture tests | parsers (real sysbench/fio/llama.cpp output formats), inventory sections, cgroup limits, statistics, redaction, validator rules, CLI exit codes | — |
| simulated-engine tests | `run`, `infer`, `probe`, adaptive plans, GPU backends (CUDA, HIP, Vulkan), downloads, interruptions, timeouts, partial files: the benchmark tools are replaced by fakes that print real-format output | **not** evidence that a real engine or GPU works |
| process tests (Linux) | the process executor: resource limits, timeout group kill, long engine logs | — |
| host test (Linux) | inventory on the real machine: no discovered identifier in the export | — |
| `jsonschema` cross-checks | every document type against the bundled schemas (skipped when `jsonschema` is absent) | — |

Real-hardware validation is manual and recorded under [`validation/`](../validation/) (see
[docs/COMPATIBILITY.md](COMPATIBILITY.md)).

## Validation status

Real runs, by environment, are listed in [docs/COMPATIBILITY.md](COMPATIBILITY.md), with
links to the evidence in [`validation/`](../validation/). In short: CPU inference validated on a
Hugging Face CPU Basic container (2 vCPU, 16 GB; Qwen2.5 Q4_K_M 0.5B to 14B) and on WSL2;
NVIDIA CUDA validated on an RTX 4060 Laptop GPU under WSL2 (0.5B and 3B, adaptive campaign);
AMD (HIP, Vulkan) implemented but not validated on hardware. The hardware campaign `hw-v1`
was validated with real sysbench/fio on WSL2 and on Hugging Face (CPU and memory).

## Third-party software and models

- rcsbench has no runtime dependency outside the Python standard library. `jsonschema`
  (MIT) is optional, for cross-validation. CI uses `build` (MIT) and `ruff` (MIT).
- llama.cpp (MIT licence, <https://github.com/ggml-org/llama.cpp>) is an external program you
  build yourself; rcsbench does not include or distribute it.
- sysbench (GPL-2.0) and fio (GPL-2.0) are external programs installed by the administrator.
- The bundled catalog only references models; it does not include them. Qwen2.5 Instruct GGUF
  (Alibaba Cloud): 0.5B, 7B and 14B under Apache-2.0; 3B under the Qwen Research License
  (research and evaluation use). The licence of each model is recorded in the catalog.

## Known limitations

See `limitations` in every export. In short: snapshot only; cgroup v1 not
interpreted; CPU quota ≠ dedicated cores; virtualization indicators can be hidden
by the provider; steal ratio is since boot; GPU inventory in `rcsbench inventory`: NVIDIA only (`infer`/`probe` also detect AMD via sysfs); redaction of
a host or user name that is a common word (e.g. `debian`, `user`) also redacts that word
in collected free text (fail-safe). In containers, `/proc/stat` usually describes the
whole host: `busy_cpus_during_pause` and the `load` flag then reflect host activity, not
the CPUs allotted to the container (observed on Hugging Face: 16 host CPUs, 2-CPU quota).
