"""Structured compaction status for the live status frame (issue #179 §4.5).

One compaction run = one ``CompactionStatus`` tracker = one stable ``id``. Every phase
update rides the existing status callback via
``agent._emit_status_kind("compaction", message, origin=..., extra={"compaction": {...}})``
and carries the exact same payload shape on ``_meta.hermes.compaction``:

    {
      "id": str,                    # same for every phase of this run
      "phase": str,                 # started|waiting|fallback|completed|resumed|failed|cancelled
      "method": str,                # native_inline|native_checkpoint|local_summary|prepared_summary
      "fallbackReason": str|None,
      "elapsedMs": int,
      "adopted": bool,              # True only on ``completed`` after the result was committed
      "retained": str|None,         # new_input|turn|tool_results
      "retryable": bool|None,
    }

Rules (all machine-checked in tests):
* No percentages ever; elapsed time is the only progress signal.
* ``completed`` is emitted only by the commit/adoption edge, never by a pass merely finishing.
* ``resumed`` is emitted only when the turn really continues execution.
* ``failed`` / ``cancelled`` always name what is retained and whether the user must retry.
* A status update is replaced in place by the host (same id); this module never repeats notices.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Optional

logger = logging.getLogger(__name__)

PHASES = ("started", "waiting", "fallback", "completed", "resumed", "failed", "cancelled")
METHODS = ("native_inline", "native_checkpoint", "local_summary", "prepared_summary")
RETAINED = ("new_input", "turn", "tool_results")
# The phase ladder is monotonic: `started` is never re-emitted once `waiting` was reached, and a
# terminal edge (failed/cancelled/completed) ends the ladder. `resumed` follows `completed`.
_PHASE_RANK = {
    "started": 0, "waiting": 1, "fallback": 2, "completed": 3, "failed": 3, "cancelled": 3, "resumed": 4,
}
_METHOD_LABELS = {
    "native_inline": "server-side native compaction",
    "native_checkpoint": "native checkpoint",
    "local_summary": "local text summary",
    "prepared_summary": "prepared background summary",
}
_WAITING_WHAT = {
    "local_summary": "the running compaction",
    "prepared_summary": "the running compaction",
    "native_checkpoint": "the native checkpoint",
    "native_inline": "the native checkpoint",
}

STATUS_KIND = "compaction"

# Fallback reasons are stable codes a host may localize; never prompt contents.
FALLBACK_UNSUPPORTED = "unsupported"
FALLBACK_REJECTED = "rejected"
FALLBACK_TIMEOUT = "timeout"
FALLBACK_EMPTY_CHECKPOINT = "empty_checkpoint"
FALLBACK_TOO_LARGE = "too_large"
FALLBACK_UNKNOWN_RESERVE = "unknown_reserve"
FALLBACK_ROUTE_CHANGED = "route_changed"
FALLBACK_STALE = "stale"
FALLBACK_ERROR = "error"


def _waiting_what(method: str) -> str:
    return _WAITING_WHAT.get(method, "the native checkpoint")


def _message_for(phase: str, method: str, fallback_reason: Optional[str], retained: Optional[str]) -> str:
    label = _METHOD_LABELS.get(method, "compaction")
    if phase == "started":
        return f"Context compaction started ({label})."
    if phase == "waiting":
        what = _waiting_what(method)
        return f"Waiting for {what} to finish before continuing this turn..."
    if phase == "fallback":
        return f"Switching compaction to {label} ({fallback_reason or 'unavailable'})."
    if phase == "completed":
        return f"Context compaction complete ({label})."
    if phase == "resumed":
        return "Resuming the turn with the compacted context..."
    if phase == "failed":
        keep = "your new message was saved" if retained == "new_input" else "the conversation is unchanged"
        return f"Context compaction failed — {keep}; retry to continue."
    if phase == "cancelled":
        keep = "your new message was saved" if retained == "new_input" else "the conversation is unchanged"
        retry = "" if retained != "new_input" else ""
        return f"Context compaction stopped — {keep}; send /compress or retry to continue.{retry}"
    return f"Context compaction ({phase})."


def routine_status_samples() -> tuple[str, ...]:
    """Every routine phase wording ``_message_for`` can produce, formatted from the same labels.

    Chat noise-filter tests iterate this, so a reworded phase cannot drift past the gateway's
    ``_TELEGRAM_NOISY_STATUS_RE`` (gateway/run.py) unnoticed.
    """
    samples: list[str] = []
    for method in METHODS:
        for phase in ("started", "waiting", "completed"):
            samples.append(_message_for(phase, method, None, None))
        samples.append(_message_for("fallback", method, FALLBACK_TIMEOUT, None))
        for retained in ("new_input", "turn"):
            samples.append(_message_for("failed", method, None, retained))
            samples.append(_message_for("cancelled", method, None, retained))
    samples.append(_message_for("resumed", "local_summary", None, None))
    return tuple(dict.fromkeys(samples))


def routine_status_regex_pattern() -> str:
    """Regex source matching every ``routine_status_samples()`` wording.

    The fallback reason is free-form (a stable code a host may localize), so it is wildcarded.
    The gateway registers this as routine compression progress; derive it, never hand-copy it.
    """
    import re

    parts: list[str] = []
    for method in METHODS:
        label = _METHOD_LABELS.get(method, "compaction")
        parts.append(re.escape(f"Context compaction started ({label})."))
        parts.append(re.escape(f"Context compaction complete ({label})."))
        parts.append(re.escape(f"Waiting for {_waiting_what(method)} to finish before continuing this turn..."))
        parts.append(re.escape(f"Switching compaction to {label} (") + r".+?" + re.escape(")."))
    parts.append(re.escape("Resuming the turn with the compacted context..."))
    for keep in ("your new message was saved", "the conversation is unchanged"):
        parts.append(re.escape(f"Context compaction failed — {keep}; retry to continue."))
        parts.append(re.escape(f"Context compaction stopped — {keep}; send /compress or retry to continue."))
    return "|".join(parts)


class CompactionStatus:
    """One compaction run's structured status tracker."""

    def __init__(self, agent: Any, *, method: str = "local_summary", run_id: Optional[str] = None) -> None:
        self.agent = agent
        self.id = run_id or uuid.uuid4().hex
        self.method = method if method in METHODS else "local_summary"
        self.started_at = time.monotonic()
        self.elapsed_ms = 0
        self.phase: Optional[str] = None
        self.retained: Optional[str] = None
        self.fallback_reason: Optional[str] = None
        self.adopted = False
        self.terminal = False
        self.resumed_emitted = False
        self.committed_turn_id: Optional[str] = None  # turn that accepted the completed compaction
        self.frozen_elapsed_ms: Optional[int] = None  # duration at the terminal edge (resumed reuses it)

    # -- payload -------------------------------------------------------------------------------------

    def _elapsed(self) -> int:
        if self.frozen_elapsed_ms is not None:
            return self.frozen_elapsed_ms
        elapsed = int(round((time.monotonic() - self.started_at) * 1000))
        self.elapsed_ms = max(self.elapsed_ms, max(0, elapsed))
        return self.elapsed_ms

    def payload(self, phase: str, *, method: Optional[str] = None,
                fallback_reason: Optional[str] = None, retained: Optional[str] = None,
                retryable: Optional[bool] = None, adopted: bool = False,
                elapsed_ms: Optional[int] = None) -> dict[str, Any]:
        if method is not None and method in METHODS:
            self.method = method
        if fallback_reason is not None:
            self.fallback_reason = str(fallback_reason)
        if retained is not None and retained in RETAINED:
            self.retained = retained
        if elapsed_ms is not None:
            self.elapsed_ms = max(self.elapsed_ms, max(0, int(elapsed_ms)))
        else:
            self._elapsed()
        return {
            "id": self.id,
            "phase": phase,
            "method": self.method,
            "fallbackReason": self.fallback_reason,
            "elapsedMs": self.elapsed_ms,
            "adopted": bool(phase == "completed" and adopted),
            "retained": self.retained,
            "retryable": retryable if isinstance(retryable, bool) else None,
        }

    # -- emission ------------------------------------------------------------------------------------

    def mark(self, phase: str, **kw: Any) -> dict[str, Any]:
        """Build the payload and record the phase without emitting (for callers that emit one frame)."""
        if phase not in PHASES:
            raise ValueError(f"unknown compaction phase: {phase}")
        if self.terminal and phase != "resumed":
            return self.payload(phase, **kw)
        if (
            phase != "resumed" and self.phase is not None
            and _PHASE_RANK[phase] < _PHASE_RANK[self.phase]
        ):
            # Monotonic ladder: a lifecycle that already moved on cannot step this run backwards
            # (e.g. a second `started` after `waiting`); the current phase stays authoritative.
            return self.payload(self.phase)
        data = self.payload(phase, **kw)
        self.phase = phase
        if phase in ("failed", "cancelled", "completed"):
            self.terminal = True
            self.frozen_elapsed_ms = data["elapsedMs"]  # elapsed time stops at the terminal edge
            if phase == "completed":
                self.committed_turn_id = getattr(self.agent, "_current_turn_id", None)
        if phase == "resumed":
            self.resumed_emitted = True
        return data

    def emit(self, phase: str, message: Optional[str] = None, **kw: Any) -> dict[str, Any]:
        if phase not in PHASES:
            raise ValueError(f"unknown compaction phase: {phase}")
        if self.terminal and phase not in ("resumed",):
            # One terminal edge per run; later edges (abort after commit, duplicate callbacks) are noise.
            return self.payload(phase, **kw)
        data = self.mark(phase, **kw)
        if data.get("phase") != phase:
            return data  # the ladder refused this edge (backwards or terminal): never emit it
        text = message or _message_for(phase, data["method"], data["fallbackReason"], data["retained"])
        agent = self.agent
        emit_kind = getattr(agent, "_emit_status_kind", None)
        extra = {"compaction": data}
        try:
            if callable(emit_kind):
                emit_kind(STATUS_KIND, text, origin="compaction_status", extra=extra)
            else:
                callback = getattr(agent, "status_callback", None)
                if callable(callback):
                    try:
                        callback(STATUS_KIND, text, compaction=data)
                    except TypeError:
                        callback(STATUS_KIND, text)
        except Exception:
            logger.debug("compaction status emit failed", exc_info=True)
        return data

    # -- phase helpers -------------------------------------------------------------------------------

    def started(self, message: Optional[str] = None, *, method: Optional[str] = None) -> dict[str, Any]:
        return self.emit("started", message, method=method)

    def waiting(self, message: Optional[str] = None, *, method: Optional[str] = None,
                retained: Optional[str] = None) -> dict[str, Any]:
        return self.emit("waiting", message, method=method, retained=retained)

    def fallback(self, reason: str, *, method: str = "local_summary",
                 message: Optional[str] = None) -> dict[str, Any]:
        return self.emit("fallback", message, method=method, fallback_reason=reason)

    def completed(self, message: Optional[str] = None, *, method: Optional[str] = None,
                  retained: Optional[str] = None) -> dict[str, Any]:
        """Commit/adoption edge only: ``adopted`` is true here and nowhere else."""
        return self.emit("completed", message, method=method, adopted=True, retained=retained)

    def resumed(self, message: Optional[str] = None, *, retained: Optional[str] = None) -> dict[str, Any]:
        return self.emit("resumed", message, retained=retained)

    def failed(self, message: Optional[str] = None, *, retained: Optional[str] = "turn",
               retryable: bool = True, method: Optional[str] = None) -> dict[str, Any]:
        return self.emit("failed", message, method=method, retained=retained, retryable=retryable)

    def cancelled(self, message: Optional[str] = None, *, retained: Optional[str] = "turn",
                  retryable: bool = True, method: Optional[str] = None) -> dict[str, Any]:
        return self.emit("cancelled", message, method=method, retained=retained, retryable=retryable)


def current(agent: Any) -> Optional[CompactionStatus]:
    status = getattr(agent, "_compaction_status_run", None)
    return status if isinstance(status, CompactionStatus) else None


def begin(agent: Any, *, method: str = "local_summary", message: Optional[str] = None,
          emit: bool = True) -> CompactionStatus:
    """Start a new run (replaces any previous tracker; the new id is distinct)."""
    status = CompactionStatus(agent, method=method)
    try:
        agent._compaction_status_run = status
    except Exception:
        pass
    if emit:
        status.started(message)
    return status


def ensure(agent: Any, *, method: str = "local_summary", message: Optional[str] = None) -> CompactionStatus:
    """Return the active run, starting one (with its ``started`` edge) only when none exists."""
    existing = current(agent)
    if existing is not None and not existing.terminal:
        return existing
    return begin(agent, method=method, message=message, emit=True)


def emit_resumed_if_needed(agent: Any) -> None:
    """Emit ``resumed`` once when the same accepted turn rebuilds its request after an adopted compaction.

    A later turn's first request is a new user prompt, not a resume: the compaction's
    ``committed_turn_id`` must match the turn that is building the request.
    """
    run = current(agent)
    if run is None or run.phase != "completed" or run.resumed_emitted:
        return
    if run.committed_turn_id != getattr(agent, "_current_turn_id", None):
        return
    try:
        run.resumed()
    except Exception:
        logger.debug("compaction resumed status failed", exc_info=True)


def clear_for_turn(agent: Any) -> None:
    """Drop a terminal run left by an earlier turn so its id / elapsed time cannot leak into this one."""
    run = current(agent)
    if run is None or not run.terminal:
        return
    try:
        agent._compaction_status_run = None
    except Exception:
        pass
