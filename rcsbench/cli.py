"""Command-line interface.

Exit codes: 0 success, 1 runtime error, 2 usage error, 3 invalid document,
130 interrupted (SIGINT/SIGTERM). Facts that are unavailable do not make
`inventory` fail, and `run` returns 0 when its results document was written even
if some runs were not executed (see outcome.completed).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile

from . import __version__
from .engine_setup import SetupError
from .runner import ConfigError

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_INVALID, EXIT_INTERRUPTED = 0, 1, 2, 3, 130
CAMPAIGN_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _campaign(value: str) -> str:
    if not CAMPAIGN_RE.match(value):
        raise argparse.ArgumentTypeError("1-64 characters among A-Z a-z 0-9 . _ -")
    return value


def _write(path: str, text: str, force: bool) -> None:
    if os.path.exists(path) and not force:
        raise FileExistsError(f"{path} exists (use --force to overwrite)")
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".rcsbench-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)  # atomic: no partial file on interruption
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rcsbench", description="RCS Universal Benchmark")
    p.add_argument("--version", action="version", version=f"rcsbench {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    inv = sub.add_parser("inventory", help="read-only environment inventory (JSON)")
    inv.add_argument("-o", "--output", help="write to this file instead of stdout")
    inv.add_argument("--force", action="store_true", help="overwrite an existing output file")
    inv.add_argument("--campaign-id", type=_campaign, help="campaign identifier to record")
    inv.add_argument("--compact", action="store_true", help="single-line JSON")
    run = sub.add_parser("run", help="hardware benchmark campaign (profile hw-v1)")
    run.add_argument("--scratch-dir", help="authorized directory for the storage test file "
                     "(storage scenarios are not run without it)")
    run.add_argument("--scenarios", help="comma-separated subset, e.g. cpu.st.v1,mem.read.v1")
    run.add_argument("--max-threads", type=int)
    run.add_argument("--repetitions", type=int)
    run.add_argument("--warmup", type=int)
    run.add_argument("--time-budget", type=int, metavar="SECONDS")
    run.add_argument("--write-budget", metavar="SIZE", help="logical fio write budget, e.g. 6G")
    run.add_argument("--file-size", metavar="SIZE", help="storage test file size, e.g. 1G")
    run.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                     help="any other protocol parameter (see README)")
    run.add_argument("--dry-run", action="store_true", help="print the plan; execute nothing")
    run.add_argument("-o", "--output")
    run.add_argument("--force", action="store_true")
    run.add_argument("--campaign-id", type=_campaign)
    run.add_argument("--compact", action="store_true")
    inf = sub.add_parser("infer", help="real LLM inference measurement (llama.cpp llama-bench)")
    inf.add_argument("--model", required=True, help="absolute path of a local GGUF model file")
    inf.add_argument("--engine", required=True, help="absolute path of the llama-bench executable")
    inf.add_argument("--smoke-engine", help="absolute path of llama-simple (optional end-to-end "
                     "text generation check, run after a successful llama-bench run)")
    inf.add_argument("--threads", type=int, default=2)
    inf.add_argument("--n-prompt", type=int, default=128, help="prompt tokens for the pp test")
    inf.add_argument("--n-gen", type=int, default=32, help="generated tokens for the tg test")
    inf.add_argument("--repetitions", type=int, default=3, help="measured repetitions per test")
    inf.add_argument("--no-warmup", action="store_true", help="skip llama-bench's warm-up run")
    inf.add_argument("--timeout", type=int, default=600, metavar="SECONDS")
    inf.add_argument("--time-budget", type=int, default=900, metavar="SECONDS")
    inf.add_argument("--memory-margin", default="1G", metavar="SIZE",
                     help="free memory required beyond the model size (default 1G)")
    inf.add_argument("--model-sha256", help="expected SHA-256 of the model file")
    inf.add_argument("--backend", default="cpu", choices=["cpu", "cuda", "hip", "vulkan", "auto"],
                     help="cpu (default), cuda, hip, vulkan, or auto (best GPU backend the engine "
                          "exposes, else an explicit CPU fallback)")
    inf.add_argument("--gpu-layers", default=None,
                     help="layers offloaded on a GPU backend: 'all' (default) or a number (hybrid)")
    inf.add_argument("--device", help="engine device name (e.g. CUDA0); default: most free VRAM")
    inf.add_argument("--vram-reserve", default="1G", metavar="SIZE",
                     help="VRAM kept free (default 1G, at least 5%% of the device)")
    inf.add_argument("--dry-run", action="store_true", help="check inputs, print the plan; run nothing")
    inf.add_argument("-o", "--output")
    inf.add_argument("--force", action="store_true")
    inf.add_argument("--campaign-id", type=_campaign)
    inf.add_argument("--compact", action="store_true")
    prb = sub.add_parser("probe", help="automated LLM limit search over a manifest of GGUF models, "
                         "or an adaptive plan from a model catalog (--profile auto)")
    src = prb.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", help="probe manifest (rcsbench.probe-manifest JSON): manual mode")
    src.add_argument("--profile", choices=["auto"],
                     help="auto: choose backend, profile and models from the resources and a catalog")
    prb.add_argument("--engine", help="--profile auto: absolute path of llama-bench")
    prb.add_argument("--smoke-engine", help="--profile auto: absolute path of llama-simple (optional)")
    prb.add_argument("--backend", default=None, choices=["cpu", "cuda", "hip", "vulkan", "auto"],
                     help="--profile auto: backend (default auto: best GPU backend, else explicit CPU fallback)")
    prb.add_argument("--catalog", help="--profile auto: model catalog (default: bundled catalog)")
    prb.add_argument("--models-dir", help="--profile auto: absolute directory holding catalog GGUF files")
    prb.add_argument("--allow-downloads", action="store_true",
                     help="--profile auto: authorize downloading the selected catalog files (off by default)")
    prb.add_argument("--download-dir", help="--profile auto: absolute directory for downloads")
    prb.add_argument("--output-dir", help="new directory for probe.json, per-model infer results "
                     "and probe-report.md (required unless --dry-run; must not hold a previous probe)")
    prb.add_argument("--dry-run", action="store_true",
                     help="print models, order, resources and predicted exclusions; no inference, no download")
    stp = sub.add_parser("setup", help="find llama.cpp engines, propose the latest stable official release "
                         "and install it in a user directory only with your explicit consent")
    stp.add_argument("--engine", action="append", default=[], metavar="PATH",
                     help="existing llama-bench to check (repeatable); PATH and the managed directory are always checked")
    stp.add_argument("--backend", default="auto", choices=["auto", "cpu", "cuda", "hip", "vulkan"],
                     help="engine to prepare (default auto: CUDA if an NVIDIA GPU and a CUDA toolkit are found, else CPU; "
                          "hip/vulkan are experimental and not built by setup)")
    stp.add_argument("--version", dest="release_tag", metavar="TAG",
                     help="a stable release tag instead of the latest (e.g. v1.1.0, the revision validated by RCS)")
    stp.add_argument("--yes", action="store_true",
                     help="authorize the installation without asking (required when not interactive); never "
                          "implied by any other command")
    stp.add_argument("--plan-only", action="store_true", help="show the plan and exit; nothing is downloaded")
    stp.add_argument("--list", action="store_true", help="list the engines found and exit")
    stp.add_argument("--reinstall", action="store_true", help="rebuild a release already installed by setup")
    stp.add_argument("--jobs", type=int, default=max(1, min(8, os.cpu_count() or 1)), help="parallel build jobs")
    stp.add_argument("--cuda-root", metavar="DIR", help="CUDA toolkit directory (contains bin/nvcc)")
    doc = sub.add_parser("doctor", help="check the environment (Python, resources, llama.cpp engine, "
                         "backends, GPUs); non-destructive")
    doc.add_argument("--engine", help="llama-bench to check (default: llama-bench in PATH)")
    doc.add_argument("--smoke-engine", help="llama-simple to check (default: next to the engine)")
    doc.add_argument("--models-dir", help="directory whose free disk space is reported")
    doc.add_argument("--json", action="store_true", help="machine-readable report")
    val = sub.add_parser("validate", help="check an rcsbench JSON file against its schema")
    val.add_argument("file")
    return p


LINUX_ONLY = ("run", "infer", "probe")


def _platform() -> str:
    return sys.platform


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command in LINUX_ONLY and not args.dry_run and not _platform().startswith("linux"):
            raise ConfigError(
                f"'rcsbench {args.command}' runs benchmarks under Linux process controls (process "
                f"groups, resource limits, CPU affinity) and is not supported on {_platform()}; "
                "use Linux or WSL2 ('--dry-run' only prints the plan)")
        if args.command == "inventory":
            from .inventory import collect
            from .validate import check_document
            doc = collect(campaign_id=args.campaign_id)
            errs = check_document(doc)
            if errs:  # internal bug: never export a non-conforming document
                print("rcsbench: internal error, document does not conform to its schema:",
                      *errs[:10], sep="\n  ", file=sys.stderr)
                return EXIT_ERROR
            text = json.dumps(doc, indent=None if args.compact else 2, ensure_ascii=False) + "\n"
            if args.output:
                _write(args.output, text, args.force)
            else:
                sys.stdout.write(text)
            return EXIT_OK
        if args.command == "run":
            return _run(args)
        if args.command == "infer":
            return _infer(args)
        if args.command == "probe":
            return _probe(args)
        if args.command == "setup":
            return _setup(args)
        if args.command == "doctor":
            from . import doctor
            from .system import System
            rep = doctor.run(System(), engine=args.engine, smoke=args.smoke_engine, models_dir=args.models_dir)
            sys.stdout.write(json.dumps(rep, indent=2) + "\n" if args.json else doctor.render(rep))
            return EXIT_OK if rep["ready"] else EXIT_ERROR
        if args.command == "validate":
            from .validate import check_document
            with open(args.file, encoding="utf-8") as f:
                try:
                    doc = json.load(f)
                except json.JSONDecodeError as e:
                    print(f"$: not valid JSON ({e})", file=sys.stderr)
                    print("valid: 0 (1 error(s))")
                    return EXIT_INVALID
            errs = check_document(doc)
            for e in errs:
                print(e, file=sys.stderr)
            print("valid: 1" if not errs else f"valid: 0 ({len(errs)} error(s))")
            return EXIT_OK if not errs else EXIT_INVALID
    except ConfigError as e:
        print(f"rcsbench: configuration error: {e}", file=sys.stderr)
        return EXIT_USAGE
    except SetupError as e:
        print(f"rcsbench setup: {e}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        print("rcsbench: interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
    except (OSError, ValueError) as e:
        print(f"rcsbench: error: {e}", file=sys.stderr)
        return EXIT_ERROR
    return EXIT_USAGE


def _build_config(args):
    from .scenarios import Config, parse_size
    cfg = Config()
    try:
        for kv in args.set:
            if "=" not in kv:
                raise ValueError(f"--set expects KEY=VALUE, got {kv!r}")
            cfg.set(*kv.split("=", 1))
        for attr, val in (("max_threads", args.max_threads), ("repetitions", args.repetitions),
                          ("warmup", args.warmup), ("time_budget_s", args.time_budget)):
            if val is not None:
                setattr(cfg, attr, val)
        if args.write_budget:
            cfg.write_budget = parse_size(args.write_budget)
        if args.file_size:
            cfg.file_size = parse_size(args.file_size)
        if args.scenarios:
            cfg.scenarios = tuple(x.strip() for x in args.scenarios.split(",") if x.strip())
        cfg.scratch_dir = args.scratch_dir
        cfg.validate()
    except ValueError as e:
        raise ConfigError(str(e)) from None
    return cfg


def _run(args) -> int:
    from .inventory import collect
    from .runner import Campaign, plan
    from .validate import check_document
    cfg = _build_config(args)
    if args.dry_run:
        out = plan(cfg, collect())
        sys.stdout.write(json.dumps(out, indent=2) + "\n")
        return EXIT_OK
    if args.output and os.path.exists(args.output) and not args.force:
        raise FileExistsError(f"{args.output} exists (use --force to overwrite)")
    if args.output:  # fail before the campaign, not after it (results would be lost)
        out_dir = os.path.dirname(os.path.abspath(args.output))
        if not os.path.isdir(out_dir) or not os.access(out_dir, os.W_OK):
            raise ConfigError(f"output directory does not exist or is not writable: {out_dir}")
    camp = Campaign(cfg, campaign_id=args.campaign_id)
    doc = camp.run()
    errs = check_document(doc)
    if errs:
        print("rcsbench: internal error, results do not conform to their schema:",
              *errs[:10], sep="\n  ", file=sys.stderr)
    text = json.dumps(doc, indent=None if args.compact else 2, ensure_ascii=False) + "\n"
    if args.output:
        _write(args.output, text, True)
    else:
        sys.stdout.write(text)
    if errs:
        return EXIT_ERROR
    return EXIT_INTERRUPTED if doc["outcome"]["user_interrupted"] else EXIT_OK


def _infer(args) -> int:
    from .inference import Inference, InferConfig
    from .scenarios import parse_size
    from .validate import check_document
    try:
        gl = args.gpu_layers
        gpu_layers = None if gl in (None, "all") else int(gl)
        cfg = InferConfig(model=args.model, engine=args.engine, smoke_engine=args.smoke_engine,
                          threads=args.threads, n_prompt=args.n_prompt, n_gen=args.n_gen,
                          repetitions=args.repetitions, warmup=not args.no_warmup,
                          timeout_s=args.timeout, time_budget_s=args.time_budget,
                          memory_margin=parse_size(args.memory_margin),
                          model_sha256=args.model_sha256, backend=args.backend,
                          gpu_layers=gpu_layers, device=args.device,
                          vram_reserve=parse_size(args.vram_reserve))
        cfg.validate()
    except ValueError as e:
        raise ConfigError(str(e)) from None
    if args.output and os.path.exists(args.output) and not args.force:
        raise FileExistsError(f"{args.output} exists (use --force to overwrite)")
    if args.output:
        out_dir = os.path.dirname(os.path.abspath(args.output))
        if not os.path.isdir(out_dir) or not os.access(out_dir, os.W_OK):
            raise ConfigError(f"output directory does not exist or is not writable: {out_dir}")
    job = Inference(cfg, campaign_id=args.campaign_id)
    if args.dry_run:
        sys.stdout.write(json.dumps(job.plan(), indent=2) + "\n")
        return EXIT_OK
    doc = job.run()
    errs = check_document(doc)
    if errs:
        print("rcsbench: internal error, results do not conform to their schema:",
              *errs[:10], sep="\n  ", file=sys.stderr)
    text = json.dumps(doc, indent=None if args.compact else 2, ensure_ascii=False) + "\n"
    if args.output:
        _write(args.output, text, True)
    else:
        sys.stdout.write(text)
    if errs:
        return EXIT_ERROR
    return EXIT_INTERRUPTED if doc["outcome"]["user_interrupted"] else EXIT_OK


def _setup(args) -> int:
    from . import engine_setup as es
    from .accel import detect_gpus
    from .executor import ProcessExecutor
    from .system import System
    linux = _platform().startswith("linux")
    root = es.managed_root()
    executor = ProcessExecutor() if linux else None
    for p in args.engine:
        if not os.path.isabs(p):
            raise ConfigError(f"--engine must be an absolute path: {p}")
    engines = es.discover(args.engine, executor, root, linux)
    if args.list:
        for e in engines:
            tag = " [validated by RCS]" if e["validated_by_rcs"] else ""
            print(f"{e['origin']:<8} {e['status']:<15} {e['path']}  {e.get('detail') or ''}{tag}")
        if not engines:
            print("no llama.cpp engine found (pass --engine PATH, or see `rcsbench setup --plan-only`)")
        return EXIT_OK
    try:
        release, err = es.stable_release(tag=args.release_tag), None
    except es.SetupError as e:
        release, err = None, str(e)
    gpus = detect_gpus(System())["gpus"] if linux else []
    backend = es.choose_backend(args.backend, gpus, linux, cuda_root=args.cuda_root)
    prereq = es.prerequisites(backend["backend"], cuda_root=args.cuda_root) if backend["backend"] and linux else None
    plan = es.make_plan(engines, release, err, backend, prereq, root, linux, reinstall=args.reinstall)
    sys.stdout.write(es.render_plan(plan))
    if plan["action"] == "none":
        print("Nothing to do; nothing was changed.")
        return EXIT_OK if plan["current"] or plan["destination"] else EXIT_ERROR
    if plan["action"] == "blocked":
        print("Nothing was changed.")
        return EXIT_ERROR
    if args.plan_only:
        print("Plan only: nothing was downloaded or changed.")
        return EXIT_OK
    if not args.yes:
        if not sys.stdin.isatty():
            print("Not interactive: add --yes to authorize this installation. Nothing was changed.", file=sys.stderr)
            return EXIT_USAGE
        if not es.confirm("Do you authorize this installation?"):
            print("Declined: nothing was changed.")
            return EXIT_OK
    manifest = es.install(plan, executor, jobs=max(1, args.jobs), cuda_root=args.cuda_root)
    exe = os.path.join(plan["destination"], "bin", "llama-bench")
    print(f"Installed and checked: {exe} (llama.cpp {manifest['tag']}, commit {manifest['commit'][:7]}, "
          f"{manifest['backend']}).")
    if not manifest["validated_by_rcs"]:
        print(f"This release is not the revision validated by RCS ({es.VALIDATED_RELEASE['tag']}): its results are "
              "recorded with its commit but not yet validated by RCS.")
    print(f"Use it explicitly: rcsbench doctor --engine {exe}  (and --engine {exe} for infer/probe).")
    return EXIT_OK


def _probe(args) -> int:
    from .probe import Probe, load_manifest
    from .validate import check_document
    adaptive_rec = None
    if args.profile:
        import hashlib
        from . import adaptive
        from .executor import ProcessExecutor
        from .probe import manifest_rules
        from .system import System
        if not args.engine:
            raise ConfigError("--engine is required with --profile auto")
        cat, cat_sha = adaptive.load_catalog(args.catalog)
        man, adaptive_rec = adaptive.build(System(), ProcessExecutor(), cat, cat_sha, args.engine,
                                           args.smoke_engine, args.backend or "auto", args.models_dir,
                                           args.allow_downloads, args.download_dir)
        errs = manifest_rules(man)
        if errs:
            raise ConfigError("generated manifest invalid: " + "; ".join(errs[:5]))
        sha = hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()
    else:
        for opt in ("engine", "smoke_engine", "backend", "catalog", "models_dir", "download_dir"):
            if getattr(args, opt):
                raise ConfigError(f"--{opt.replace('_', '-')} is only valid with --profile auto")
        if args.allow_downloads:
            raise ConfigError("--allow-downloads is only valid with --profile auto (manual mode: manifest)")
        man, sha = load_manifest(args.manifest)
    if args.dry_run:
        job = Probe(man, sha, args.output_dir or ".")
        plan = job.plan()
        if adaptive_rec is not None:
            from .probe import manifest_export  # local paths reduced, as in probe.json
            plan = {"adaptive": adaptive_rec, "generated_manifest": manifest_export(man), "plan": plan}
        sys.stdout.write(json.dumps(plan, indent=2) + "\n")
        return EXIT_OK
    if not args.output_dir:
        raise ConfigError("--output-dir is required (a new directory for this probe)")
    if adaptive_rec is not None and adaptive_rec["no_admissible_model"]:
        raise ConfigError("no admissible model for these resources (see --dry-run for the exclusions)")
    job = Probe(man, sha, args.output_dir)
    job.adaptive = adaptive_rec
    doc = job.run()
    errs = check_document(doc)
    if errs:
        print("rcsbench: internal error, probe results do not conform to their schema:",
              *errs[:10], sep="\n  ", file=sys.stderr)
        return EXIT_ERROR
    print(f"probe.json and probe-report.md written to {os.path.abspath(args.output_dir)}",
          file=sys.stderr)
    return EXIT_INTERRUPTED if doc["outcome"]["user_interrupted"] else EXIT_OK
