"""Structured compaction status for the live status frame (issues #179, #180 E).

One compaction run = one ``CompactionStatus`` tracker = one stable ``id``. Every phase update
rides the existing status callback via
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
      # Attempt-ledger fields (issue #192 P4): stable enums / non-negative ints / identifiers only,
      # never message, summary, prompt, error text or credentials; missing = null.
      "commitStatus": str|None,     # committed|aborted|failed|blocked|skipped|unknown|other
      "failureClass": str|None,     # closed compaction failure-class enum, "none" when clean
      "auxProvider": str|None,
      "auxModel": str|None,
      "tokensBefore": int|None,
      "tokensAfter": int|None,
      "effectiveThreshold": int|None,
      "contextLimit": int|None,
      "summaryGenerationMs": int|None,
      "auxCallDurationMs": int|None,
      "commitMs": int|None,
      "queueWaitMs": int|None,
    }

Rules:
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

# Closed enums for attempt-ledger fields; unknown values collapse to "other".
COMMIT_STATUSES = ("committed", "aborted", "failed", "blocked", "skipped", "unknown", "other")
ATTEMPT_FIELDS = (
    "commitStatus", "failureClass", "auxProvider", "auxModel", "tokensBefore", "tokensAfter",
    "effectiveThreshold", "contextLimit", "summaryGenerationMs", "auxCallDurationMs", "commitMs",
    "queueWaitMs",
)
_CANCELLED_FAILURE_CLASSES = frozenset({
    "commit_fence_cancelled", "stall_interrupted", "session_ownership_lost",
})
# Aborts that mean "compaction deliberately did nothing / was superseded", not a failure the
# user should be told to retry. Keep the status channel quiet for a new run on these.
_DELIBERATE_ABORT_CLASSES = frozenset({
    "would_grow", "no_progress", "empty_transcript", "attempt_superseded", "snapshot_stale",
})


def _closed_status(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip()
    return value if value in COMMIT_STATUSES else "other"


def _closed_failure_class(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        from agent.compaction.compaction_events import failure_class as _normalize

        return _normalize(value.strip())
    except Exception:
        return "other"


def _int_or_none(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _bounded_identifier(value: Any, max_length: int = 256) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()[:max_length] or None


def _message_for(phase: str, method: str, fallback_reason: Optional[str], retained: Optional[str]) -> str:
    label = {
        "native_inline": "server-side native compaction",
        "native_checkpoint": "native checkpoint",
        "local_summary": "local text summary",
        "prepared_summary": "prepared background summary",
    }.get(method, "compaction")
    if phase == "started":
        return f"Context compaction started ({label})."
    if phase == "waiting":
        what = "the running compaction" if method in ("local_summary", "prepared_summary") else "the native checkpoint"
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
        return f"Context compaction stopped — {keep}; send /compress or retry to continue."
    return f"Context compaction ({phase})."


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
        self.attempt_id: Optional[str] = None
        self.commit_status: Optional[str] = None
        self.failure_class: Optional[str] = None
        self.aux_provider: Optional[str] = None
        self.aux_model: Optional[str] = None
        self.tokens_before: Optional[int] = None
        self.tokens_after: Optional[int] = None
        self.effective_threshold: Optional[int] = None
        self.context_limit: Optional[int] = None
        self.summary_generation_ms: Optional[int] = None
        self.aux_call_duration_ms: Optional[int] = None
        self.commit_ms: Optional[int] = None
        self.queue_wait_ms: Optional[int] = None

    def apply_attempt(self, record: dict[str, Any]) -> None:
        """Hydrate the attempt-ledger fields from one content-free attempt telemetry record."""
        if not isinstance(record, dict):
            return
        attempt_id = record.get("attempt_id")
        self.attempt_id = attempt_id if isinstance(attempt_id, str) and attempt_id else self.attempt_id
        self.commit_status = _closed_status(record.get("commit_status"))
        self.failure_class = _closed_failure_class(record.get("failure_class"))
        self.aux_provider = _bounded_identifier(
            record.get("aux_provider") or record.get("summarizer_provider"), 64,
        )
        self.aux_model = _bounded_identifier(
            record.get("aux_model") or record.get("summarizer_model"), 256,
        )
        self.tokens_before = _int_or_none(record.get("tokens_before"))
        self.tokens_after = _int_or_none(record.get("tokens_after"))
        self.effective_threshold = _int_or_none(
            record.get("effective_threshold") if record.get("effective_threshold") is not None
            else record.get("threshold_tokens")
        )
        self.context_limit = _int_or_none(
            record.get("main_context_limit") if record.get("main_context_limit") is not None
            else record.get("context_limit")
        )
        self.summary_generation_ms = _int_or_none(record.get("summary_generation_ms"))
        self.aux_call_duration_ms = _int_or_none(record.get("aux_call_duration_ms"))
        self.commit_ms = _int_or_none(record.get("commit_ms"))
        self.queue_wait_ms = _int_or_none(record.get("queue_wait_ms"))

    # -- payload -------------------------------------------------------------------------------------

    def _elapsed(self) -> int:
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
            "commitStatus": self.commit_status,
            "failureClass": self.failure_class,
            "auxProvider": self.aux_provider,
            "auxModel": self.aux_model,
            "tokensBefore": self.tokens_before,
            "tokensAfter": self.tokens_after,
            "effectiveThreshold": self.effective_threshold,
            "contextLimit": self.context_limit,
            "summaryGenerationMs": self.summary_generation_ms,
            "auxCallDurationMs": self.aux_call_duration_ms,
            "commitMs": self.commit_ms,
            "queueWaitMs": self.queue_wait_ms,
        }

    # -- emission ------------------------------------------------------------------------------------

    def mark(self, phase: str, **kw: Any) -> dict[str, Any]:
        """Build the payload and record the phase without emitting (for callers that emit one frame)."""
        if phase not in PHASES:
            raise ValueError(f"unknown compaction phase: {phase}")
        data = self.payload(phase, **kw)
        if self.terminal and phase != "resumed":
            return data
        self.phase = phase
        if phase in ("failed", "cancelled", "completed"):
            self.terminal = True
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
    """Emit ``resumed`` once when a turn really builds the next request after an adopted compaction."""
    run = current(agent)
    if run is None or run.phase != "completed" or run.resumed_emitted:
        return
    try:
        run.resumed()
    except Exception:
        logger.debug("compaction resumed status failed", exc_info=True)


def _status_method_for(record: dict[str, Any]) -> str:
    method = str(record.get("method") or "").strip().lower()
    if record.get("prepared_summary") is True or method == "prepared_summary":
        return "prepared_summary"
    if method == "native_inline":
        return "native_inline"
    if method == "native_checkpoint" or record.get("route") == "codex_app_server" or method == "provider":
        return "native_checkpoint"
    return "local_summary"


def _attempt_terminal(record: dict[str, Any]) -> tuple[str, bool, Optional[bool]]:
    failure = _closed_failure_class(record.get("failure_class"))
    commit_status = _closed_status(record.get("commit_status"))
    retryable = record.get("retryable")
    retryable = retryable if isinstance(retryable, bool) else True
    if record.get("history_rewritten") is True or commit_status == "committed":
        return "completed", True, None
    if commit_status == "aborted" and (
        failure in _CANCELLED_FAILURE_CLASSES or "cancel" in (failure or "") or "interrupt" in (failure or "")
    ):
        return "cancelled", False, retryable
    if commit_status == "aborted" and failure in _DELIBERATE_ABORT_CLASSES:
        return "skipped", False, False
    return "failed", False, retryable


def record_attempt(agent: Any, record: dict[str, Any], *, emit: bool = True) -> Optional[dict[str, Any]]:
    """Feed one content-free attempt telemetry record into the existing status channel (#192 P4).

    Reuses the active run (same id/phase, monotonic host merge) when one is live; otherwise a
    new run is emitted only when a structured ``status_callback`` consumer is wired (ACP/gateway),
    so CLI-only agents keep their existing output. Never raises into compaction.
    """
    try:
        if not isinstance(record, dict):
            return None
        attempt_id = record.get("attempt_id") if isinstance(record.get("attempt_id"), str) else None
        run = current(agent)
        if run is not None and run.terminal and run.attempt_id and attempt_id and run.attempt_id == attempt_id:
            run.apply_attempt(record)
            return run.payload(run.phase or "failed")
        if run is not None and not run.terminal:
            method = _status_method_for(record)
            if method in METHODS:
                run.method = method
            run.apply_attempt(record)
            if emit and run.phase in PHASES:
                return run.emit(run.phase)
            return run.payload(run.phase or "waiting")
        if not emit or not callable(getattr(agent, "status_callback", None)):
            return None
        phase, _adopted, retryable = _attempt_terminal(record)
        if phase == "skipped":
            # Deliberate non-commit (would_grow/no_progress/superseded/stale snapshot): nothing
            # actionable happened, so do not emit a failure frame inviting a retry.
            return None
        run = begin(agent, method=_status_method_for(record), emit=False)
        run.attempt_id = attempt_id or run.attempt_id
        run.apply_attempt(record)
        if phase == "completed":
            return run.completed(retained="turn")
        if phase == "cancelled":
            return run.cancelled(retained="turn", retryable=bool(retryable))
        return run.failed(retained="turn", retryable=bool(retryable))
    except Exception:
        logger.debug("compaction status record_attempt failed", exc_info=True)
        return None
