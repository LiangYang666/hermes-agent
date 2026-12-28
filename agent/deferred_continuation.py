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
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Upper bound on how long a deferred accepted turn waits for a compatible prepared pass before it
# settles explicitly. Overridable per agent (``agent.deferred_continuation_max_seconds``) or via
# ``compression.deferred_resume_max_seconds`` in config.
DEFAULT_MAX_WAIT_SECONDS = 120.0
MAX_WAIT_CEILING_SECONDS = 600.0
_POLL_SECONDS = 0.05
# The worker releases its fence lease before the future's done callback records the commit
# (review r2 L2); a waiter that sees the fence gone waits this long for the callback instead of
# treating the pass as cancelled.
_FENCE_SETTLE_SECONDS = 2.0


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


def _compression_lock_signaled(agent: Any) -> bool:
    """A compression lock/holder (not a prepared pass) is what deferred this session."""
    sig = getattr(agent, "_compression_skipped_due_to_lock", None)
    if sig:
        return True
    from agent.compression_lock_attestation import deferred_session

    marker = deferred_session.get()
    return marker is not None and marker.session_id == getattr(agent, "session_id", None) and marker.active()


def _emit_waiting_status(agent: Any, max_wait: float) -> None:
    """Tell the user/gateway the turn is waiting on a compatible compaction (not stalled)."""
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


def _wait_for_detached_pass(
    agent: Any, session_id: str, compressor: Any, working: list[dict[str, Any]], start: int,
    outcome: dict[str, Any],
) -> bool:
    """Wait (bounded) for a compatible gateway detached hygiene pass; fills *outcome* when found."""
    from agent.detached_compression import find_compatible_detached_pass
    from agent.prepared_compaction import _registry_scope

    try:
        scope = _registry_scope(compressor)
    except Exception:
        return False
    entry = find_compatible_detached_pass(session_id, scope, working, start)
    if entry is None:
        return False
    outcome["worker_started"] = True
    started = time.monotonic()
    _max_wait = _max_wait_seconds(agent)
    _emit_waiting_status(agent, _max_wait)
    logger.info("Waiting for detached hygiene compaction to finish (session=%s max_wait=%.1fs)", session_id, _max_wait)
    deadline = started + _max_wait
    fence_lost_at: Optional[float] = None
    while not entry.done.is_set():
        if entry.cancelled.is_set():
            outcome["reason"] = "cancelled"
            break
        if entry.holder:
            from agent.compression_lock_attestation import is_in_place_fenced

            if not is_in_place_fenced(entry.holder) and not entry.done.is_set():
                # The worker withdraws its fence lease in a finally BEFORE the future's done
                # callback records the commit/cancel (review r2 L2). Give that callback a short
                # bounded settle instead of misreporting a committed pass as cancelled.
                if fence_lost_at is None:
                    fence_lost_at = time.monotonic()
                elif time.monotonic() - fence_lost_at >= _FENCE_SETTLE_SECONDS:
                    outcome["reason"] = "cancelled"
                    break
        if _interrupted(agent):
            outcome["reason"] = "host_cancelled"
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            outcome["reason"] = "wait_timeout"
            break
        entry.done.wait(min(_POLL_SECONDS, remaining))
    outcome["waited_ms"] = int((time.monotonic() - started) * 1000)
    if not entry.done.is_set():
        return True
    if entry.cancelled.is_set():
        outcome["reason"] = "cancelled"
        return True
    if not entry.committed:
        outcome["reason"] = "pass_failed"
        return True
    outcome.update(
        ready=True, reason="ready_detached", detached=True,
        detached_session_id=entry.new_session_id or session_id, _detached_entry=entry,
    )
    return True


def _load_committed_transcript(agent: Any, session_id: str) -> list[dict[str, Any]]:
    """Read the compacted transcript back from this agent's durable store."""
    compressor = getattr(agent, "context_compressor", None)
    candidates = (
        getattr(agent, "_session_db", None),
        getattr(agent, "persistence", None),
        getattr(compressor, "_session_db", None),
        getattr(compressor, "_persistence", None),
    )
    for store in candidates:
        if store is None:
            continue
        loader = getattr(store, "get_messages_as_conversation", None)
        if callable(loader):
            try:
                rows = loader(session_id, repair_alternation=False)
            except TypeError:
                rows = None
            except Exception:
                rows = None
            if rows:
                return [dict(r) for r in rows if isinstance(r, dict)]
        messages_api = getattr(store, "messages", None)
        read = getattr(messages_api, "read_conversation", None)
        if callable(read):
            try:
                target = session_id
                lineage = getattr(store, "lineage", None)
                if lineage is not None:
                    target = lineage.tip(session_id) or session_id
                from persistence.conversation.messages import ConversationRequest

                rows = [
                    m.as_openai_message()
                    for m in read(target, ConversationRequest(repair_alternation=False))
                ]
            except Exception:
                rows = None
            if rows:
                return [dict(r) for r in rows if isinstance(r, dict)]
    return []


def _accepted_turn_row(state: Any, messages: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    idx = getattr(state, "current_turn_user_idx", None)
    if isinstance(idx, int) and 0 <= idx < len(messages):
        row = messages[idx]
        if isinstance(row, dict) and row.get("role") == "user":
            return row
    for row in reversed(messages):
        if isinstance(row, dict) and row.get("role") == "user":
            return row
    return None


def _row_present(rows: list[dict[str, Any]], accepted: dict[str, Any]) -> int:
    uid = accepted.get("message_uid")
    if uid:
        for i in range(len(rows) - 1, -1, -1):
            row = rows[i]
            if isinstance(row, dict) and row.get("role") == "user" and row.get("message_uid") == uid:
                return i
    content = accepted.get("content")
    for i in range(len(rows) - 1, -1, -1):
        row = rows[i]
        if isinstance(row, dict) and row.get("role") == "user" and row.get("content") == content:
            return i
    return -1


def apply_detached_continuation(agent: Any, state: Any, outcome: dict[str, Any]) -> bool:
    """Reload the committed compacted transcript and prepare to resume the unsent step once.

    The accepted user row is already in the compacted transcript when the turn's start-persist
    landed before the watermark-fenced commit; otherwise it is appended unchanged (never a second
    user input). Returns False when the transcript cannot be read back.
    """
    from agent.detached_compression import consume_detached_pass

    session_id = str(outcome.get("detached_session_id") or getattr(agent, "session_id", "") or "")
    old_messages = list(getattr(state, "messages", None) or [])
    if not session_id or not old_messages:
        return False
    rows = _load_committed_transcript(agent, session_id)
    if not rows:
        return False
    accepted = _accepted_turn_row(state, old_messages)
    if accepted is None:
        return False
    idx = _row_present(rows, accepted)
    if idx < 0:
        rows.append(dict(accepted))
        idx = len(rows) - 1
    state.messages = rows
    try:
        state.conversation_history = list(rows)
    except Exception:
        pass
    try:
        state.current_turn_user_idx = idx
    except Exception:
        pass
    try:
        agent._last_compaction_in_place = True
        agent._last_compression_attempt_recorded = True
        agent._last_compression_attempt_in_place = True
        agent._compaction_escalated_key = None
    except Exception:
        pass
    entry = outcome.get("_detached_entry")
    if entry is not None:
        consume_detached_pass(entry)
    logger.info(
        "Resuming accepted turn from detached hygiene commit (session=%s rows=%d accepted_idx=%d)",
        session_id, len(rows), idx,
    )
    return True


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
    if compressor is None or not hasattr(compressor, "_plan_compaction_window"):
        if compressor is not None and _compression_lock_signaled(agent):
            outcome["reason"] = "lock"
        return outcome
    if state is not None and getattr(state, "_needs_provider_context", False):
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

    if state is not None and state.has_ready_candidate():
        outcome.update(ready=True, reason="ready_candidate", worker_started=False)
        return outcome

    pending = state.matching_running_pass(working, session_id, start) if state is not None else None
    if pending is None:
        # Issue #180 D: in production the holder is the gateway's detached hygiene worker (another
        # agent, no in-process prepared pass here). Look it up in the shared detached registry.
        if _wait_for_detached_pass(agent, session_id, compressor, working, start, outcome):
            return outcome
        outcome["reason"] = "lock" if _compression_lock_signaled(agent) else "no_compatible_pass"
        return outcome
    outcome["worker_started"] = True
    started = time.monotonic()
    _max_wait = _max_wait_seconds(agent)
    _emit_waiting_status(agent, _max_wait)
    deadline = started + _max_wait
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

    if _mismatch(pending.window, working, session_id, start) is not None:
        outcome["reason"] = "not_compatible"
        return outcome
    outcome.update(ready=True, reason="ready")
    return outcome


def arm_continuation(agent: Any, state: Any, *, detached: bool = False) -> None:
    """Arm one forced preflight pass that splices the ready/published summary, then resend once.

    ``detached=True`` means the committed transcript was already reloaded into the working
    messages (gateway detached hygiene commit): no second summary pass, only the fit guard and
    the compressed-messages restart.
    """
    try:
        if not detached:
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
        "Deferred turn continues automatically after compatible %s prepared preparation (session=%s)",
        "detached" if detached else "in-process", getattr(agent, "session_id", None) or "none",
    )
