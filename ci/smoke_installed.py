"""CI: exercise the essential commands of the INSTALLED package (run it with the venv's
python, from a directory outside the repository so the source tree is not imported).

Linux: --version, inventory + validate, validate the example manifests and the real-run
evidence, `probe --profile auto --dry-run` (no engine: explicit CPU fallback, nothing run),
non-zero exit codes for usage errors. Windows: the same minus what needs Linux.

Usage: VENV_PYTHON ci/smoke_installed.py REPO_ROOT WORK_DIR
"""
import glob
import json
import os
import shutil
import subprocess
import sys

REPO, WORK = sys.argv[1], sys.argv[2]
LINUX = sys.platform.startswith("linux")
FAILS = []


def rcs(*args, expect=0):
    exe = shutil.which("rcsbench", path=os.path.dirname(sys.executable))
    r = subprocess.run([exe, *args], capture_output=True, text=True, cwd=WORK)
    status = "ok" if r.returncode == expect else "FAIL"
    print(f"[{status}] rcsbench {' '.join(args)} -> {r.returncode} (expected {expect})")
    if r.returncode != expect:
        FAILS.append(args)
        print(r.stdout[-800:], r.stderr[-800:], sep="\n")
    return r


import rcsbench  # noqa: E402  (must come from site-packages, not from the repository)
if os.path.abspath(rcsbench.__file__).startswith(os.path.abspath(REPO)):
    sys.exit(f"rcsbench imported from the source tree ({rcsbench.__file__}), not from the install")

out = rcs("--version").stdout.strip()
if out != f"rcsbench {rcsbench.__version__}":
    FAILS.append(("--version",))
    print(f"[FAIL] --version printed {out!r}")
inv = os.path.join(WORK, "inventory.json")
rcs("inventory", "-o", inv, "--force")
rcs("validate", inv)
rcs("validate", os.path.join(WORK, "missing.json"), expect=1)
rcs("infer", "--engine", "/x", expect=2)                                   # no --model
rcs("setup", "--list")                                                     # local only: no network access
r = rcs("doctor", "--json", "--engine", os.path.join(WORK, "no-engine", "llama-bench"), expect=1)
if r.stdout and json.loads(r.stdout)["ready"] != 0:
    FAILS.append(("doctor ready",))
if LINUX:
    for p in sorted(glob.glob(os.path.join(REPO, "examples", "*.json"))):
        rcs("validate", p)
    def is_result(p):  # plans and dry-run outputs are not result documents
        with open(p, encoding="utf-8") as f:
            schema = json.load(f).get("schema", "")
        return schema in ("rcsbench.inventory", "rcsbench.results", "rcsbench.inference", "rcsbench.probe",
                          "rcsbench.probe-manifest")   # not plans, dry-runs or engine.json manifests
    evidence = [p for p in glob.glob(os.path.join(REPO, "validation", "**", "*.json"), recursive=True)
                if is_result(p)]
    for p in sorted(evidence):
        rcs("validate", p)
    engine = os.path.join(WORK, "no-engine", "llama-bench")
    r = rcs("probe", "--profile", "auto", "--engine", engine, "--dry-run")
    plan = json.loads(r.stdout) if r.returncode == 0 else {}
    if plan and plan["adaptive"]["backend"]["selected"] != "cpu":
        FAILS.append(("probe auto backend",))
else:
    rcs("infer", "--model", os.path.join(WORK, "m.gguf"), "--engine", os.path.join(WORK, "e"), expect=2)
print("smoke test:", "OK" if not FAILS else f"{len(FAILS)} failure(s)")
sys.exit(1 if FAILS else 0)
