"""Read-only access to the host. All host access goes through `System` so tests
can substitute a fixture root and fake commands."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass

from .model import FAILED, SUCCESS, TIMEOUT, UNAVAILABLE, UNLIMITED


@dataclass
class CmdResult:
    status: str
    stdout: str
    returncode: int | None
    reason: str | None


def default_runner(argv: list[str], timeout: float) -> CmdResult:
    """Run a read-only command with a fixed C locale, no stdin and a timeout.
    stderr is discarded on purpose: it may contain paths or host names."""
    exe = shutil.which(argv[0])
    if exe is None:
        return CmdResult(UNAVAILABLE, "", None, f"command not found: {argv[0]}")
    env = {"LC_ALL": "C", "LANG": "C", "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    try:
        p = subprocess.run([exe, *argv[1:]], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, text=True, errors="replace",
                           timeout=timeout, env=env, check=False)
    except subprocess.TimeoutExpired:
        return CmdResult(TIMEOUT, "", None, f"timed out after {timeout:g} s")
    except OSError as e:
        return CmdResult(FAILED, "", None, f"could not execute: {e.strerror or type(e).__name__}")
    if p.returncode == 0:
        return CmdResult(SUCCESS, p.stdout, 0, None)
    return CmdResult(FAILED, p.stdout, p.returncode, f"exit code {p.returncode}")


class System:
    """The real host, optionally re-rooted (for tests)."""

    def __init__(self, root: str = "/", runner=default_runner, timeout: float = 5.0):
        self.root = root
        self._runner = runner
        self.timeout = timeout

    def _p(self, path: str) -> str:
        return os.path.join(self.root, path.lstrip("/"))

    def read(self, path: str) -> tuple[str | None, str | None]:
        """Return (text, None) or (None, reason)."""
        try:
            with open(self._p(path), encoding="utf-8", errors="replace") as f:
                return f.read(), None
        except FileNotFoundError:
            return None, "not found"
        except PermissionError:
            return None, "permission denied"
        except OSError as e:
            return None, f"read error: {e.strerror or type(e).__name__}"

    def listdir(self, path: str) -> list[str]:
        try:
            return sorted(os.listdir(self._p(path)))
        except OSError:
            return []

    def isdir(self, path: str) -> bool:
        return os.path.isdir(self._p(path))

    def exists(self, path: str) -> bool:
        return os.path.exists(self._p(path))

    def run(self, argv: list[str]) -> CmdResult:
        return self._runner(argv, self.timeout)

    # --- process / interpreter facts (overridable in tests) ---
    def uname(self) -> dict | None:
        if not hasattr(os, "uname"):
            return None
        u = os.uname()  # nodename (host name) is deliberately not used
        return {"release": u.release, "version": u.version, "machine": u.machine}

    def affinity(self) -> set[int] | None:
        if not hasattr(os, "sched_getaffinity"):
            return None
        return set(os.sched_getaffinity(0))

    def rlimit_as(self):
        try:
            import resource
        except ImportError:
            return None
        soft, _hard = resource.getrlimit(resource.RLIMIT_AS)
        return UNLIMITED if soft == resource.RLIM_INFINITY else soft

    def euid(self) -> int | None:
        return os.geteuid() if hasattr(os, "geteuid") else None

    # --- storage checks for the authorized scratch directory (milestone 2) ---
    def statvfs(self, path: str) -> tuple[int, int]:
        """(bytes available to this user, filesystem size in bytes)."""
        st = os.statvfs(path)
        return st.f_bavail * st.f_frsize, st.f_blocks * st.f_frsize

    def o_direct_ok(self, directory: str) -> tuple[bool, str | None]:
        """Probe O_DIRECT support by opening (not writing) a probe file."""
        flag = getattr(os, "O_DIRECT", None)
        if flag is None:
            return False, "O_DIRECT not available on this platform"
        probe = os.path.join(directory, ".odirect-probe")
        try:
            fd = os.open(probe, os.O_CREAT | os.O_WRONLY | os.O_EXCL | flag, 0o600)
            os.close(fd)
            return True, None
        except OSError as e:
            return False, f"O_DIRECT open failed: {e.strerror or type(e).__name__}"
        finally:
            if os.path.lexists(probe):
                os.unlink(probe)

    def device_sectors_written(self, path: str) -> int | None:
        """Sectors written on the block device holding `path` (all processes)."""
        try:
            dev = os.stat(path).st_dev
            text, _ = self.read(f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}/stat")
            return int(text.split()[6]) if text else None
        except (OSError, AttributeError, IndexError, ValueError):
            return None

    # --- identifiers, used only to redact them from exports ---
    def hostnames(self) -> set[str]:
        import socket
        names = {socket.gethostname()}
        text, _ = self.read("/proc/sys/kernel/hostname")
        if text:
            names.add(text.strip())
        return names

    def usernames(self) -> set[str]:
        names = {os.environ.get(k, "") for k in ("USER", "LOGNAME", "USERNAME")}
        try:
            import getpass
            names.add(getpass.getuser())
        except Exception:
            pass
        return names

    def home(self) -> str | None:
        h = os.path.expanduser("~")
        return None if h == "~" else h
