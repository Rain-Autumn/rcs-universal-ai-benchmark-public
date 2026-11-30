"""Common data model: every exported value is a *fact* with status and provenance."""

from __future__ import annotations

# Statuses shared by inventory facts and (later) benchmark measures.
SUCCESS = "success"            # value obtained
FAILED = "failed"              # attempted, but the source errored or was unparseable
INCOMPATIBLE = "incompatible"  # not applicable to this platform/configuration
UNAVAILABLE = "unavailable"    # source absent or not readable without privileges
TIMEOUT = "timeout"            # source did not answer within the time limit
INTERRUPTED = "interrupted"    # run stopped by a signal / user
STATUSES = (SUCCESS, FAILED, INCOMPATIBLE, UNAVAILABLE, TIMEOUT, INTERRUPTED)

# How the value was obtained.
OBSERVED = "observed"    # read as-is from a kernel file, syscall or tool output
DERIVED = "derived"      # computed deterministically from observed values
HEURISTIC = "heuristic"  # interpretation of indicators; not a measurement
KINDS = (OBSERVED, DERIVED, HEURISTIC)

UNLIMITED = "unlimited"  # value token for limits that are not set


def fact(value, *, source: str, unit: str | None = None, kind: str = OBSERVED,
         note: str | None = None) -> dict:
    """A successfully obtained value."""
    if value is None:
        raise ValueError("a successful fact needs a value")
    out = {"value": value, "unit": unit, "status": SUCCESS, "kind": kind,
           "source": source, "reason": None}
    if note:
        out["note"] = note
    return out


def missing(status: str, reason: str, *, source: str, unit: str | None = None,
            kind: str = OBSERVED, note: str | None = None) -> dict:
    """A value that could not be obtained, with the reason why."""
    if status == SUCCESS or status not in STATUSES:
        raise ValueError(f"invalid status for a missing fact: {status}")
    if not reason:
        raise ValueError("a missing fact needs a reason")
    out = {"value": None, "unit": unit, "status": status, "kind": kind,
           "source": source, "reason": reason}
    if note:
        out["note"] = note
    return out


def first_success(*facts: dict) -> dict:
    """Return the first successful fact, else the first one with all reasons joined."""
    for f in facts:
        if f["status"] == SUCCESS:
            return f
    out = dict(facts[0])
    out["reason"] = "; ".join(f"{f['source']}: {f['reason']}" for f in facts)
    return out
