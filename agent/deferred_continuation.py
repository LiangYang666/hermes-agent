"""Issue #180 D: bounded wait + automatic continuation for a deferred accepted turn.

A soft deferral (``RequestDeferred``) ends an accepted turn when its next request does not fit
and compression could not run on this attempt (cooldown, blocked guard, latch). If a *compatible*
prepared pass is already running in this process for the session's current history, waiting for
it inside a bounded deadline lets the turn continue once the pass publishes a spliceable summary:
the same accepted input, no new input, no duplicated tool work, one continuation.
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

# Upper bound on how long a deferred accepted turn waits for a compatible prepared pass before it
# settles explicitly. Overridable per agent (``agent.deferred_continuation_max_seconds``) or via
# ``compression.deferred_resume_max_seconds`` in config.
DEFAULT_MAX_WAIT_SECONDS = 120.0
MAX_WAIT_CEILING_SECONDS = 600.0
_POLL_SECONDS = 0.05


def _max_wait_seconds(agent: Any) -> float:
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


def wait_for_compatible_prepared_pass(agent: Any, messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Wait (bounded) for a compatible in-process prepared pass to publish, without consuming it.

    Returns a content-free outcome dict: ``ready`` (a spliceable summary is available now),
    ``reason`` (``ready`` / ``ready_candidate`` / ``no_compatible_pass`` / ``cancelled`` /
    ``host_cancelled`` / ``wait_timeout`` / ``pass_failed`` / ``stale`` / ``not_compatible`` /
    ``no_prepared_state``), ``worker_started`` (a background pass exists for this history),
    ``adopted_by_pass`` (false here — the splice happens in the forced preflight), and
    ``waited_ms``. It never leaves a waiter hook or a registry entry behind: the pending pass is
    owned by its PreparedCompaction state and unregisters itself when it finishes or is cancelled.
    """
    from agent.prepared_compaction import _revision_of, _revision_stale

    outcome: dict[str, Any] = {"ready": False, "reason": "no_prepared_state", "worker_started": False,
                               "waited_ms": 0}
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

    if state.has_ready_candidate():
        outcome.update(ready=True, reason="ready_candidate", worker_started=False)
        return outcome

    pending = state.matching_running_pass(working, session_id, start)
    if pending is None:
        outcome["reason"] = "no_compatible_pass"
        return outcome
    outcome["worker_started"] = True
    started = time.monotonic()
    deadline = started + _max_wait_seconds(agent)
    finished = False
    while True:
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
    # The pass completed without being cancelled: the summary is published either in this state
    # or in the process-wide ready table. Validate the revision that will back the splice.
    current_rev = None
    revision = getattr(pending, "revision", None)
    try:
        current_rev = _revision_of(compressor, session_id)
    except Exception:
        current_rev = None
    if revision is not None and _revision_stale(revision, current_rev):
        outcome["reason"] = "stale"
        return outcome
    if state.has_ready_candidate():
        outcome.update(ready=True, reason="ready")
        return outcome
    # Another state of this session owns the published entry; its registry key uses the same
    # durable scope, so the forced preflight's take() finds it. Ask only if the window still matches.
    from agent.prepared_compaction import _mismatch

    if _mismatch(pending.window, messages, session_id, start) is not None:
        outcome["reason"] = "not_compatible"
        return outcome
    outcome.update(ready=True, reason="ready")
    return outcome


def arm_continuation(agent: Any, state: Any) -> None:
    """Arm one forced preflight pass that splices the ready/published summary, then resend once."""
    try:
        agent._force_preflight_compaction = True
        agent._continuation_fit_guard = True
    except Exception:
        pass
    retry = getattr(state, "_retry", None)
    if retry is not None:
        try:
            retry.restart_with_compressed_messages = True
        except Exception:
            pass
    logger.info(
        "Deferred turn continues automatically after compatible prepared preparation (session=%s)",
        getattr(agent, "session_id", None) or "none",
    )
