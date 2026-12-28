"""Bounded wait + one automatic continuation for a deferred accepted turn (#180 D).

When a request is refused because it does not fit the window while a compatible prepared
compaction pass is running in this process, wait (bounded by
``compression.deferred_resume_max_seconds`` / ``agent.deferred_continuation_max_seconds``)
for that pass to publish. If it publishes a spliceable summary, arm exactly one forced
preflight pass and resume the same accepted input once: no new user input, no duplicated
tool work. Timeouts, cancellation and interrupts settle the explicit deferral terminal.
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MAX_WAIT_SECONDS = 120.0
MAX_WAIT_CEILING_SECONDS = 600.0
_POLL_SECONDS = 0.05


def max_wait_seconds(agent: Any) -> float:
    value = getattr(agent, "deferred_continuation_max_seconds", None)
    if value is None:
        try:
            from hermes_cli.config import load_config_readonly

            config = load_config_readonly() or {}
            section = config.get("compression") if isinstance(config, dict) else None
            if isinstance(section, dict):
                value = section.get("deferred_resume_max_seconds")
        except Exception:
            value = None
    try:
        seconds = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return DEFAULT_MAX_WAIT_SECONDS
    if seconds != seconds or seconds < 0:  # NaN or negative
        return DEFAULT_MAX_WAIT_SECONDS
    return min(seconds, MAX_WAIT_CEILING_SECONDS)


def _interrupted(agent: Any) -> bool:
    for attr in ("_interrupt_requested", "_cancelled"):
        if getattr(agent, attr, False) is True:
            return True
    check = getattr(agent, "is_interrupted", None)
    if callable(check):
        try:
            return bool(check())
        except Exception:
            return False
    return False


def _emit_waiting_status(agent: Any, max_wait: float) -> None:
    cb = getattr(agent, "status_callback", None)
    if not callable(cb):
        return
    try:
        from gateway.warning_notifications import DiagnosticText

        cb("lifecycle", DiagnosticText(
            f"Waiting for the running context compaction to finish (up to {max_wait:.0f}s)…"
        ))
    except Exception:
        pass


def wait_for_compatible_prepared_pass(agent: Any, messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Wait (bounded) for a compatible in-process prepared pass to publish.

    Returns a content-free outcome: ``ready``, ``reason``, ``worker_started``, ``waited_ms``.
    Never consumes or cancels the pass; the continuation's forced preflight splices it.
    """
    from agent.compaction.prepared_compaction import _mismatch

    outcome: dict[str, Any] = {
        "ready": False, "reason": "no_prepared_state", "worker_started": False, "waited_ms": 0,
    }
    compressor = getattr(agent, "context_compressor", None)
    state = getattr(compressor, "prepared_compaction", None)
    if compressor is None or state is None or not hasattr(compressor, "_plan_compaction_window"):
        return outcome
    if getattr(state, "_needs_provider_context", False):
        outcome["reason"] = "not_compatible"
        return outcome
    session_id = str(getattr(compressor, "_session_id", "") or getattr(agent, "session_id", "") or "")
    if not session_id:
        outcome["reason"] = "no_compatible_pass"
        return outcome
    try:
        working, _pruned, start, _end = compressor._plan_compaction_window(messages)
    except Exception:
        outcome["reason"] = "not_compatible"
        return outcome

    with state._lock:
        ready_entry = state._entry
    if ready_entry is not None and _mismatch(ready_entry, working, session_id, start) is None:
        outcome.update(ready=True, reason="ready_candidate", worker_started=False)
        return outcome

    pending = state.matching_running_pass(working, session_id, start)
    if pending is None:
        outcome["reason"] = "no_compatible_pass"
        return outcome
    outcome["worker_started"] = True
    started = time.monotonic()
    max_wait = max_wait_seconds(agent)
    _emit_waiting_status(agent, max_wait)
    logger.info(
        "Waiting for compatible prepared compaction (session=%s max_wait=%.1fs)", session_id, max_wait,
    )
    deadline = started + max_wait
    finished = False
    while True:
        try:
            pending.touch()
        except Exception:
            pass
        if pending.done.is_set():
            finished = True
            break
        if pending.cancelled.is_set():
            outcome["reason"] = "cancelled"
            break
        if _interrupted(agent):
            outcome["reason"] = "host_cancelled"
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            outcome["reason"] = "wait_timeout"
            break
        pending.done.wait(min(_POLL_SECONDS, remaining))
    outcome["waited_ms"] = int((time.monotonic() - started) * 1000)
    if not finished:
        return outcome
    if pending.cancelled.is_set():
        outcome["reason"] = "cancelled"
        return outcome
    with state._lock:
        entry = state._entry
    if entry is None:
        outcome["reason"] = "pass_failed"
        return outcome
    if _mismatch(entry, working, session_id, start) is not None:
        outcome["reason"] = "not_compatible"
        return outcome
    outcome.update(ready=True, reason="ready")
    return outcome


def arm_continuation(agent: Any, state: Any) -> None:
    """Arm one forced preflight pass that splices the published summary, then resume once."""
    try:
        agent._force_preflight_compaction = True
        agent._continuation_fit_guard = True
        agent._continuation_armed_this_turn = True
    except Exception:
        pass
    retry = getattr(state, "_retry", None)
    if retry is not None:
        try:
            retry.restart_with_compressed_messages = True
        except Exception:
            pass
    logger.info(
        "Deferred turn continues automatically after compatible prepared compaction (session=%s)",
        getattr(agent, "session_id", None) or "none",
    )
