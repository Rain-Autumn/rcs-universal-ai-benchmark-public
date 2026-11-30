"""`rcsbench setup`: assisted, consent-based preparation of the llama.cpp engine.

What it does, in order: find existing engines (explicit paths, PATH, the RCS-managed
directory; never a disk-wide search), check them like `doctor`, look up the latest *stable*
release of the official repository (github.com/ggml-org/llama.cpp: `vX.Y.Z` tags; the `bNNNNN`
builds are prereleases and are never offered), compare, choose a backend the machine can use,
show a plan, and act only after an explicit yes (interactive default: No; non-interactive:
`--yes` required). The build is transactional: shallow clone of the tag over HTTPS with the
commit checked against the one the release resolves to, CMake build in an isolated staging
directory, verification, then atomic activation in its own versioned directory. Existing
engines are never modified; a failure leaves everything as it was.

A newer llama.cpp is not a validated one: the managed engine records whether it is the
revision used for RCS's real validations, and `doctor` reports it.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request

from . import accel
from .doctor import VALIDATED_ENGINES, missing_flags, parse_engine_version
from .executor import Limits, ProcessExecutor
from .model import SUCCESS

OFFICIAL_REPO = "ggml-org/llama.cpp"
API_BASE = f"https://api.github.com/repos/{OFFICIAL_REPO}"
CLONE_URL = f"https://github.com/{OFFICIAL_REPO}.git"
#: Revision used for RCS's real validation runs (validation/2026-11-29-*).
VALIDATED_RELEASE = {"tag": "v1.1.0", "commit": "171527522610996f5f0acf12334e185156ca8f44"}
STABLE_TAG_RE = re.compile(r"v\d+\.\d+\.\d+")       # used with fullmatch (no trailing newline)
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
MAX_SOURCE_BYTES = 2 * 1024 ** 3          # shallow clone of one tag: far below this
MANIFEST = "engine.json"
SETUP_BACKENDS = ("cpu", "cuda")          # HIP/Vulkan: experimental, documented manual builds
TIMEOUTS = {"clone": 900, "configure": 900, "build": 7200, "check": 60}


class SetupError(Exception):
    """A setup step that cannot be completed; the message says what to do."""


# ---------------------------------------------------------------- locations
def managed_root(env=None) -> str:
    env = os.environ if env is None else env
    base = env.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "rcsbench", "engines")


def is_managed(path: str, root: str) -> bool:
    try:
        return os.path.commonpath([os.path.realpath(path), os.path.realpath(root)]) == os.path.realpath(root)
    except ValueError:
        return False


def read_manifest(engine_dir: str) -> dict | None:
    try:
        with open(os.path.join(engine_dir, MANIFEST), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- official stable release
def fetch_json(url: str, timeout: float = 20) -> object:
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                               "User-Agent": "rcsbench-setup"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read(1 << 20).decode("utf-8"))


def _get(fetch, url):
    try:
        return fetch(url)
    except urllib.error.HTTPError as e:
        raise SetupError(f"GitHub API answered {e.code} for {url}"
                         + (" (rate limit: retry later)" if e.code in (403, 429) else "")) from None
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        raise SetupError(f"GitHub API unreachable ({getattr(e, 'reason', e)}): the latest stable release "
                         "cannot be determined; nothing was changed") from None
    except ValueError:
        raise SetupError(f"malformed answer from {url}: the release cannot be trusted") from None


def stable_release(fetch=None, tag: str | None = None) -> dict:
    """The latest stable release (or the release `tag`) of the official repository, with the
    commit its tag points to. Raises SetupError instead of guessing."""
    fetch = fetch or fetch_json  # resolved at call time (tests replace fetch_json)
    rel = _get(fetch, f"{API_BASE}/releases/tags/{tag}" if tag else f"{API_BASE}/releases/latest")
    if not isinstance(rel, dict) or not isinstance(rel.get("tag_name"), str):
        raise SetupError("malformed release information from GitHub: no tag name")
    name = rel["tag_name"]
    if rel.get("draft") or rel.get("prerelease") or not STABLE_TAG_RE.fullmatch(name):
        raise SetupError(f"{name!r} is not a stable release of {OFFICIAL_REPO} (stable releases are vX.Y.Z, "
                         "not drafts or prereleases); nothing is offered")
    commit = _get(fetch, f"{API_BASE}/commits/{name}")
    sha = commit.get("sha") if isinstance(commit, dict) else None
    if not isinstance(sha, str) or not SHA_RE.match(sha):
        raise SetupError(f"the commit of tag {name} could not be verified (malformed answer)")
    return {"tag": name, "commit": sha, "published_at": rel.get("published_at"),
            "source": CLONE_URL, "release_url": rel.get("html_url"),
            "validated_by_rcs": int(sha == VALIDATED_RELEASE["commit"])}


# ---------------------------------------------------------------- existing engines
def check_engine(path: str, executor, linux: bool) -> dict:
    """Same checks as `doctor`: executable, version/commit, required options, devices."""
    info = {"path": path, "exists": int(os.path.isfile(path)), "executable": 0, "version": None,
            "commit": None, "missing_flags": None, "backends": [], "devices": [], "status": "absent",
            "detail": None, "validated_by_rcs": 0}
    if not info["exists"]:
        info["detail"] = "not found"
        return info
    info["executable"] = int(os.access(path, os.X_OK))
    if not info["executable"]:
        info.update(status="incompatible", detail="not executable")
        return info
    if not linux:
        info.update(status="unchecked", detail=f"not executed on {sys.platform} (Linux/WSL2 only)")
        return info
    r = executor.run([path, "--version"], Limits(cpu_seconds=30), TIMEOUTS["check"])
    v = parse_engine_version((r.stdout or "") + (r.extra or {}).get("stderr", "")) if r.status == SUCCESS else None
    if v is None:
        info.update(status="version_unknown", detail="--version failed or printed no recognisable version")
        return info
    info.update(version=v["version"], commit=v["commit"],
                validated_by_rcs=int(v["commit"][:7] in VALIDATED_ENGINES))
    h = executor.run([path, "--help"], Limits(cpu_seconds=30), TIMEOUTS["check"])
    info["missing_flags"] = missing_flags((h.stdout or "") + (h.extra or {}).get("stderr", ""))
    if info["missing_flags"]:
        info.update(status="incompatible", detail="missing llama-bench options: " + " ".join(info["missing_flags"]))
        return info
    d = executor.run([path, "--list-devices"], Limits(cpu_seconds=60), TIMEOUTS["check"])
    if d.status != SUCCESS or "Available devices" not in (d.stdout or ""):
        info.update(status="incompatible", detail="--list-devices failed or printed an unknown format")
        return info
    info["devices"] = accel.parse_list_devices(d.stdout)
    info["backends"] = ["cpu"] + sorted({x["backend"] for x in info["devices"]})
    info.update(status="compatible", detail=f"llama.cpp {v['version']} commit {v['commit']}")
    return info


def discover(paths, executor, root: str, linux: bool, which=None) -> list[dict]:
    """Engines from explicit paths, PATH and the managed directory, each checked once."""
    which = which or shutil.which
    found, seen = [], set()
    candidates = [(p, "explicit") for p in paths or []]
    if which("llama-bench"):
        candidates.append((which("llama-bench"), "path"))
    if os.path.isdir(root):
        for name in sorted(os.listdir(root)):
            exe = os.path.join(root, name, "bin", "llama-bench")
            if not name.startswith(".") and ".previous-" not in name and os.path.isfile(exe):
                candidates.append((exe, "managed"))
    for path, origin in candidates:
        key = os.path.realpath(path)
        if key in seen:
            continue
        seen.add(key)
        info = check_engine(path, executor, linux)
        info["origin"] = "managed" if is_managed(path, root) else origin
        if info["origin"] == "managed":
            info["manifest"] = read_manifest(os.path.dirname(os.path.dirname(path)))
        found.append(info)
    return found


# ---------------------------------------------------------------- prerequisites and backend
def _cuda_compiler(which, cuda_root: str | None, env) -> str | None:
    for base in (cuda_root, env.get("CUDA_HOME"), env.get("CUDA_PATH")):
        if base and os.path.isfile(os.path.join(base, "bin", "nvcc")):
            return os.path.join(base, "bin", "nvcc")
    return which("nvcc")


def prerequisites(backend: str, which=None, cuda_root: str | None = None, env=None) -> dict:
    env = os.environ if env is None else env
    which = which or shutil.which
    tools = {"git": which("git"), "cmake": which("cmake"), "c compiler": which("cc") or which("gcc"),
             "c++ compiler": which("c++") or which("g++")}
    if backend == "cuda":
        tools["nvcc (CUDA toolkit)"] = _cuda_compiler(which, cuda_root, env)
    missing = [k for k, v in tools.items() if not v]
    hints = []
    if any(k in missing for k in ("git", "c compiler", "c++ compiler")):
        hints.append("install git and a C/C++ compiler (an administrator: e.g. Debian `apt install git build-essential`)")
    if "cmake" in missing:
        hints.append("install CMake 3.14 or newer (administrator: `apt install cmake`), or in user space: "
                     "`python3 -m venv ~/cmake-venv && ~/cmake-venv/bin/pip install cmake ninja`, then add "
                     "~/cmake-venv/bin to PATH")
    if "nvcc (CUDA toolkit)" in missing:
        hints.append("a CUDA toolkit supported by the driver (`nvidia-smi` shows the maximum CUDA version) is "
                     "needed; rcsbench never installs it: install it (administrator) or pass --cuda-root DIR")
    return {"tools": tools, "missing": missing, "hints": hints}


def choose_backend(requested: str, gpus: list[dict], linux: bool, which=None,
                   cuda_root: str | None = None, env=None) -> dict:
    """Backend to prepare. auto: CUDA only if an NVIDIA GPU is visible and a CUDA toolkit is
    found, otherwise CPU (stated). HIP/Vulkan are not prepared by setup (experimental)."""
    env = os.environ if env is None else env
    which = which or shutil.which
    nvidia = [g for g in gpus if g.get("vendor") == "NVIDIA"]
    if requested in ("hip", "vulkan"):
        return {"backend": None, "reason": f"{requested} builds are experimental (no hardware validation): setup "
                "does not prepare them; build llama.cpp manually with -DGGML_HIP=ON or -DGGML_VULKAN=ON "
                "(docs/QUICKSTART.md) and check it with `rcsbench doctor`"}
    if requested == "cuda":
        if not nvidia:
            return {"backend": None, "reason": "no NVIDIA GPU visible (nvidia-smi): a CUDA engine would not be usable here"}
        return {"backend": "cuda", "reason": "requested"}
    if requested == "cpu":
        return {"backend": "cpu", "reason": "requested"}
    if nvidia and _cuda_compiler(which, cuda_root, env):
        return {"backend": "cuda", "reason": f"NVIDIA GPU visible ({nvidia[0].get('name')}) and a CUDA toolkit found"}
    why = "no NVIDIA GPU visible" if not nvidia else "an NVIDIA GPU is visible but no CUDA toolkit (nvcc) was found"
    return {"backend": "cpu", "reason": f"{why}: CPU engine (auto)"}


# ---------------------------------------------------------------- plan
def make_plan(engines: list[dict], release: dict | None, release_error: str | None, backend: dict,
              prereq: dict | None, root: str, linux: bool, reinstall: bool = False) -> dict:
    current = next((e for e in engines if e["status"] == "compatible"), None)
    plan = {"engines": engines, "current": current, "release": release, "release_error": release_error,
            "backend": backend, "prerequisites": prereq, "root": root, "destination": None,
            "action": "none", "blocked_by": [], "notes": []}
    if not linux:
        plan["blocked_by"].append(f"installation is not supported on {sys.platform}: run `rcsbench setup` "
                                  "under Linux or WSL2 (benchmarks need Linux)")
    if release is None:
        plan["blocked_by"].append(release_error or "no stable release determined")
    if backend.get("backend") is None:
        plan["blocked_by"].append(backend.get("reason") or "no usable backend")
    if prereq and prereq["missing"]:
        plan["blocked_by"].append("missing prerequisites: " + ", ".join(prereq["missing"]))
    if release and backend.get("backend"):
        dest = os.path.join(root, f"{release['tag']}-{backend['backend']}")
        plan["destination"] = dest
        installed = read_manifest(dest)
        same = installed and installed.get("commit") == release["commit"] and os.path.isfile(
            os.path.join(dest, "bin", "llama-bench"))
        if current and current.get("commit") and release["commit"].startswith(current["commit"]) \
                and backend["backend"] in current["backends"] and not reinstall:
            plan["notes"].append("the current engine already is this release with this backend: nothing to do")
        elif same and not reinstall:
            plan["notes"].append(f"{dest} already holds this release: nothing to do (--reinstall to rebuild it)")
        else:
            plan["action"] = "reinstall" if same else "install"
        if not release["validated_by_rcs"]:
            plan["notes"].append(f"{release['tag']} is newer than the revision validated by RCS "
                                 f"({VALIDATED_RELEASE['tag']}, commit {VALIDATED_RELEASE['commit'][:7]}): it will be "
                                 "checked after the build, but its measurements are not yet validated by RCS")
    if plan["blocked_by"] and plan["action"] != "none":
        plan["action"] = "blocked"
    return plan


def build_commands(plan: dict, staging: str, jobs: int, cuda_root: str | None = None, env=None) -> list[list[str]]:
    env = os.environ if env is None else env
    rel, backend = plan["release"], plan["backend"]["backend"]
    src, build = os.path.join(staging, "src"), os.path.join(staging, "src", "build")
    configure = ["cmake", "-S", src, "-B", build, "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF",
                 "-DBUILD_SHARED_LIBS=OFF", "-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON"]
    if backend == "cuda":
        configure += ["-DGGML_CUDA=ON", f"-DCMAKE_CUDA_COMPILER={_cuda_compiler(shutil.which, cuda_root, env)}"]
    return [["git", "clone", "--depth", "1", "--branch", rel["tag"], "--single-branch", CLONE_URL, src],
            ["git", "-C", src, "rev-parse", "HEAD"], configure,
            ["cmake", "--build", build, "-j", str(jobs), "--target", "llama-bench", "llama-simple"]]


def render_plan(plan: dict) -> str:
    L = ["RCS Benchmark - llama.cpp engine setup", ""]
    cur = plan["current"]
    if plan["engines"]:
        L.append("Engines found:")
        for e in plan["engines"]:
            tag = " [validated by RCS]" if e["validated_by_rcs"] else ""
            L.append(f"  - {e['origin']:<8} {e['status']:<15} {e['path']}  {e.get('detail') or ''}{tag}")
    else:
        L.append("Engines found: none (no --engine, no llama-bench in PATH, nothing in the managed directory)")
    L.append(f"Current engine: {cur['path'] + ' (' + (cur.get('version') or '?') + ', commit ' + (cur.get('commit') or '?') + ')' if cur else 'none compatible'}")
    rel = plan["release"]
    if rel:
        L.append(f"Latest stable release: {rel['tag']} (commit {rel['commit']}, published {rel.get('published_at') or 'unknown'}, "
                 f"source {rel['source']})")
    else:
        L.append(f"Latest stable release: unknown ({plan['release_error']})")
    b = plan["backend"]
    L.append(f"Proposed backend: {b.get('backend') or 'none'} ({b.get('reason')})")
    if plan["destination"]:
        L.append(f"Destination: {plan['destination']} (user directory managed by RCS; existing engines are kept)")
    if plan["action"] in ("install", "reinstall"):
        L += ["Operations after your consent:",
              f"  1. download: shallow git clone of tag {rel['tag']} from {CLONE_URL} (HTTPS) into a staging directory",
              f"  2. verify that the clone is commit {rel['commit']}",
              f"  3. compile with CMake ({b['backend'].upper()}, targets llama-bench and llama-simple; several minutes"
              + ("; CUDA builds take longer" if b["backend"] == "cuda" else "") + ")",
              "  4. check the new engine (version, options, devices"
              + (", CUDA device" if b["backend"] == "cuda" else "") + ") before activating it",
              "  5. activate it in its own directory; nothing else is changed; staging files are removed"]
    for n in plan["notes"]:
        L.append(f"Note: {n}")
    if plan["action"] != "none":  # nothing to install: blockers would only confuse
        for blk in plan["blocked_by"]:
            L.append(f"Cannot install: {blk}")
        for h in (plan["prerequisites"] or {}).get("hints", []):
            L.append(f"  -> {h}")
    return "\n".join(L) + "\n"


def confirm(question: str, input_fn=None, interactive: bool = True) -> bool:
    """Explicit yes only; default No; no answer (EOF) or Ctrl-C means No."""
    if not interactive:
        return False
    input_fn = input_fn or input  # resolved at call time
    try:
        return input_fn(f"{question} [y/N] ").strip().lower() in ("y", "yes", "o", "oui")
    except (EOFError, KeyboardInterrupt):
        return False


# ---------------------------------------------------------------- transactional install
def _tree_size(path: str) -> int:
    total = 0
    for r, _, fs in os.walk(path):
        for f in fs:
            p = os.path.join(r, f)
            if not os.path.islink(p):
                total += os.path.getsize(p)
    return total


def install(plan: dict, executor=None, jobs: int = 4, cuda_root: str | None = None, clock=time.time,
            env=None) -> dict:
    """Build `plan['release']` for `plan['backend']` and activate it, or change nothing.
    Returns the manifest of the activated engine. Raises SetupError (old state kept)."""
    if plan["action"] not in ("install", "reinstall"):
        raise SetupError("nothing to install")
    executor = executor or ProcessExecutor()
    rel, backend, root, dest = plan["release"], plan["backend"]["backend"], plan["root"], plan["destination"]
    os.makedirs(root, exist_ok=True)
    lock = os.path.join(root, ".setup.lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SetupError(f"another `rcsbench setup` is installing ({lock}); if none is running, remove that file") from None
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    staging = os.path.join(root, f".staging-{rel['tag']}-{backend}-{os.getpid()}")
    old = dest + f".previous-{os.getpid()}"
    try:
        shutil.rmtree(staging, ignore_errors=True)
        os.makedirs(staging)
        steps = build_commands(plan, staging, jobs, cuda_root, env)
        names = ("clone", "check", "configure", "build")
        logs = {}
        for name, argv in zip(names, steps):
            r = executor.run(argv, Limits(), TIMEOUTS.get(name, TIMEOUTS["check"]))
            logs[name] = {"status": r.status, "returncode": r.returncode}
            if r.status != SUCCESS:
                raise SetupError(f"{name} failed ({r.reason or r.status}); nothing was changed")
            if name == "check" and (r.stdout or "").strip() != rel["commit"]:
                raise SetupError(f"the clone is commit {(r.stdout or '').strip()!r}, not {rel['commit']}: refused")
            if name == "clone" and _tree_size(os.path.join(staging, "src")) > MAX_SOURCE_BYTES:
                raise SetupError("the downloaded source tree is unexpectedly large: refused")
        built = os.path.join(staging, "src", "build", "bin")
        final = os.path.join(staging, "engine")
        os.makedirs(os.path.join(final, "bin"))
        for exe in ("llama-bench", "llama-simple"):
            if not os.path.isfile(os.path.join(built, exe)):
                raise SetupError(f"the build produced no {exe}; nothing was changed")
            shutil.copy2(os.path.join(built, exe), os.path.join(final, "bin", exe))
        check = check_engine(os.path.join(final, "bin", "llama-bench"), executor, linux=True)
        problems = []
        if check["status"] != "compatible":
            problems.append(check["detail"] or check["status"])
        elif not rel["commit"].startswith(check["commit"] or "-"):
            problems.append(f"the new engine reports commit {check['commit']}, not {rel['commit'][:7]}")
        elif backend == "cuda" and "cuda" not in check["backends"]:
            problems.append("the new engine exposes no CUDA device: the CUDA backend is not usable")
        if problems:
            raise SetupError("the new engine failed its checks (" + "; ".join(problems) + "); it was not "
                             f"activated and the previous state is kept. The revision validated by RCS is "
                             f"{VALIDATED_RELEASE['tag']} (`rcsbench setup --version {VALIDATED_RELEASE['tag']}`)")
        manifest = {"schema": "rcsbench.engine", "tag": rel["tag"], "commit": rel["commit"], "backend": backend,
                    "source": CLONE_URL, "published_at": rel.get("published_at"),
                    "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(clock())),
                    "cmake": [a for a in steps[2] if a.startswith("-D")],  # options only, no build path
                    "steps": logs,
                    "checks": {k: check[k] for k in ("version", "commit", "backends", "devices", "missing_flags")},
                    "validated_by_rcs": rel["validated_by_rcs"],
                    "status": "validated_revision" if rel["validated_by_rcs"] else "installed_not_validated"}
        with open(os.path.join(final, MANIFEST), "w", encoding="utf-8", newline="\n") as f:
            json.dump(manifest, f, indent=2)
        moved = False
        try:  # activation: the previous engine comes back on any failure or interruption
            if os.path.exists(dest):
                os.rename(dest, old)
                moved = True
            os.rename(final, dest)
        except BaseException:
            if moved and not os.path.exists(dest):
                os.rename(old, dest)
            raise
        shutil.rmtree(old, ignore_errors=True)
        return manifest
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        try:
            os.unlink(lock)
        except OSError:
            pass
