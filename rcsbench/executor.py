"""Run one benchmark process under limits that are enforceable without root.

Applied in the child before exec: own session/process group, RLIMIT_CPU
(soft + hard), RLIMIT_FSIZE, RLIMIT_AS (optional), RLIMIT_CORE=0, CPU affinity
mask (bounds parallelism, NOT utilisation), optional nice (courtesy only).
On timeout or interruption the whole process group gets SIGTERM, then SIGKILL.
"""

from __future__ import annotations

import os
import sys
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass, field

from .model import FAILED, SUCCESS, TIMEOUT, UNAVAILABLE

STDERR_KEEP = 300  # characters of stderr kept for the failure reason
STDERR_TAIL_KEEP = 65536  # characters of stderr returned to callers (engine logs)
# llama.cpp -v writes the offload evidence (layers, buffers) while loading the model, i.e. at
# the start of a log that can reach hundreds of KiB: keep the head as well as the tail.
STDERR_HEAD_KEEP = 4 * 1024 * 1024


def keep_log(err: str) -> str:
    """Engine stderr returned to callers: whole if small, else head + tail with a marker."""
    if len(err) <= STDERR_HEAD_KEEP + STDERR_TAIL_KEEP:
        return err
    cut = len(err) - STDERR_HEAD_KEEP - STDERR_TAIL_KEEP
    return f"{err[:STDERR_HEAD_KEEP]}\n[rcsbench: {cut} characters omitted]\n{err[-STDERR_TAIL_KEEP:]}"


@dataclass
class Limits:
    cpu_seconds: int | None = None
    fsize_bytes: int | None = None
    as_bytes: int | None = None
    affinity: set[int] | None = None
    nice: int = 0

    def describe(self) -> dict:
        return {"rlimit_cpu_s": self.cpu_seconds, "rlimit_fsize_bytes": self.fsize_bytes,
                "rlimit_as_bytes": self.as_bytes,
                "affinity_cpus": None if self.affinity is None else len(self.affinity),
                "nice": self.nice}


@dataclass
class ExecResult:
    status: str
    stdout: str = ""
    returncode: int | None = None
    duration_s: float = 0.0
    reason_code: str | None = None
    reason: str | None = None
    extra: dict = field(default_factory=dict)


def _preexec(limits: Limits):
    def fn():
        import resource
        if limits.cpu_seconds:
            resource.setrlimit(resource.RLIMIT_CPU, (limits.cpu_seconds, limits.cpu_seconds + 5))
        if limits.fsize_bytes:
            resource.setrlimit(resource.RLIMIT_FSIZE, (limits.fsize_bytes, limits.fsize_bytes))
        if limits.as_bytes:
            resource.setrlimit(resource.RLIMIT_AS, (limits.as_bytes, limits.as_bytes))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if limits.affinity:
            os.sched_setaffinity(0, limits.affinity)
        if limits.nice:
            os.nice(limits.nice)
    return fn


class UnsupportedPlatform(OSError):
    pass


class ProcessExecutor:
    def __init__(self, kill_grace_s: float = 5.0):
        self.kill_grace_s = kill_grace_s

    def _kill_group(self, p: subprocess.Popen) -> None:
        for sig, wait in ((signal.SIGTERM, self.kill_grace_s), (signal.SIGKILL, None)):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                pass
            try:
                p.wait(timeout=wait)
                return
            except subprocess.TimeoutExpired:
                continue

    def run(self, argv: list[str], limits: Limits, timeout: float,
            redact: tuple[str, str] | None = None) -> ExecResult:
        exe = shutil.which(argv[0])
        if exe is None:
            return ExecResult(UNAVAILABLE, reason_code="tool_missing",
                              reason=f"command not found: {argv[0]}")
        if os.name != "posix":
            raise UnsupportedPlatform("benchmark processes need a POSIX system (Linux or WSL2): "
                                      f"process groups and resource limits are unavailable on {sys.platform}")
        env = {"LC_ALL": "C", "LANG": "C", "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        t0 = time.monotonic()
        try:
            p = subprocess.Popen([exe, *argv[1:]], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                 errors="replace", env=env, start_new_session=True,
                                 preexec_fn=_preexec(limits))
        except OSError as e:
            return ExecResult(FAILED, reason_code="tool_error",
                              reason=f"could not start: {e.strerror or type(e).__name__}")
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            self._kill_group(p)
            p.communicate()
            return ExecResult(TIMEOUT, returncode=p.returncode, duration_s=time.monotonic() - t0,
                              reason_code="timeout", reason=f"no completion within {timeout:g} s")
        except BaseException:  # interruption: never leave the benchmark running
            self._kill_group(p)
            raise
        dur = time.monotonic() - t0
        rc = p.returncode
        if rc == 0:  # stderr kept (head + tail) for callers that parse engine logs; scrubbed by them
            return ExecResult(SUCCESS, out, 0, dur, extra={"stderr": keep_log(err)})
        if redact:
            err = err.replace(*redact)
        tail = " ".join(err.split())[:STDERR_KEEP]
        if rc == -signal.SIGXCPU:  # sent by the kernel when RLIMIT_CPU is exceeded: direct evidence
            code, why = "safety_stop", "killed by SIGXCPU (RLIMIT_CPU: CPU-time limit exceeded)"
        elif rc == -signal.SIGKILL:
            # SIGKILL alone does not say who sent it: the RLIMIT_CPU hard limit, the OOM killer,
            # an external stop... Never attribute a cause without evidence (callers that observe
            # one, e.g. a cgroup OOM event, refine it).
            possible = (f"the RLIMIT_CPU hard limit ({limits.cpu_seconds + 5} s of CPU), " if limits.cpu_seconds
                        else "") + "the OOM killer, or a stop from outside"
            code, why = "tool_error", f"killed by SIGKILL; cause not determined (possible: {possible})"
        elif rc == -signal.SIGXFSZ:
            code, why = "safety_stop", "killed by SIGXFSZ (RLIMIT_FSIZE: file size cap)"
        elif rc < 0:
            code, why = "tool_error", f"killed by signal {-rc}"
        else:
            code, why = "tool_error", f"exit code {rc}"
        return ExecResult(FAILED, out, rc, dur, code, f"{why}: {tail}" if tail else why,
                          extra={"stderr": keep_log(err)})
