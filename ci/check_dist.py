"""CI: check the built distributions (wheel + sdist) in DIST_DIR.

- exactly one wheel and one sdist, named with rcsbench.__version__;
- the wheel contains every rcsbench module, every bundled schema and the catalog, plus the
  licence and the console entry point;
- no test, validation evidence or build leftovers in the wheel.

Usage: python ci/check_dist.py DIST_DIR   (from the repository root)
"""
import glob
import os
import re
import sys
import tarfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def version() -> str:
    with open(os.path.join(ROOT, "rcsbench", "__init__.py"), encoding="utf-8") as f:
        return re.search(r'^__version__ = "([^"]+)"', f.read(), re.M).group(1)


def main(dist: str) -> int:
    v = version()
    wheels = glob.glob(os.path.join(dist, "*.whl"))
    sdists = glob.glob(os.path.join(dist, "*.tar.gz"))
    errs = []
    if len(wheels) != 1 or len(sdists) != 1:
        return print(f"expected 1 wheel and 1 sdist, found {wheels} {sdists}") or 1
    if f"-{v}-" not in os.path.basename(wheels[0]) or f"-{v}.tar.gz" not in sdists[0]:
        errs.append(f"distribution names do not carry rcsbench.__version__ {v}: {wheels[0]}, {sdists[0]}")
    names = set(zipfile.ZipFile(wheels[0]).namelist())
    want = {f"rcsbench/{os.path.basename(p)}" for p in glob.glob(os.path.join(ROOT, "rcsbench", "*.py"))}
    want |= {f"rcsbench/schema/{os.path.basename(p)}" for p in glob.glob(os.path.join(ROOT, "rcsbench", "schema", "*.json"))}
    want |= {f"rcsbench/catalog/{os.path.basename(p)}" for p in glob.glob(os.path.join(ROOT, "rcsbench", "catalog", "*.json"))}
    errs += [f"missing from wheel: {n}" for n in sorted(want - names)]
    meta = [n for n in names if n.endswith(".dist-info/METADATA")]
    if not meta or f"Version: {v}" not in zipfile.ZipFile(wheels[0]).read(meta[0]).decode():
        errs.append(f"wheel METADATA does not declare Version: {v}")
    if not any(n.endswith("entry_points.txt") for n in names):
        errs.append("no console entry point in the wheel")
    if not any("licenses/LICENSE" in n or n.endswith("/LICENSE") for n in names):
        errs.append("LICENSE missing from the wheel")
    bad = [n for n in names if n.startswith(("tests/", "validation/", "build/", "ci/"))]
    errs += [f"unexpected file in wheel: {n}" for n in bad]
    with tarfile.open(sdists[0]) as t:
        if not any(n.endswith("/pyproject.toml") for n in t.getnames()):
            errs.append("pyproject.toml missing from the sdist")
    for e in errs:
        print(e)
    print(f"wheel files: {len(names)}; version {v}; " + ("OK" if not errs else f"{len(errs)} error(s)"))
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
