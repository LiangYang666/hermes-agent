"""One compaction scheduling policy shared by every decision point.

Turn start, post-tool, pre-dispatch, final pre-send, background preparation and the
gateway hygiene pass all ask the same pure function what to do with the same inputs.
The answer is one of:

``none``        no compaction work (below the local trigger, a pass is in flight, or the
                current history already names the newest committed summary)
``native``      the final request carries server-side ``context_management`` and the full
                input plus a defensible output reserve fits the window with safety headroom
``background``  a local summary may run asynchronously while the request still fits
``sync``        a blocking local summary is required for safety (forced, provider overflow,
                rejected native compaction, over budget, or an unprovable output reserve)

Nothing here reads chat status or touches a compressor: it only reads the agent's current
conditions and returns a decision, so two checks on an unchanged request cannot disagree.
"""

from __future__ import annotations

import dataclasses
import logging
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Optional

from agent.native_compaction import (
    NATIVE_SAFE_SEND_HEADROOM_TOKENS, native_compaction_context_management, resolve_compact_threshold,
)
from agent.route_verdicts import route_visit

logger = logging.getLogger(__name__)

# Decision actions. Strings on purpose: they are logged, telemetered and asserted as-is.
NONE = "none"
NATIVE = "native"
BACKGROUND = "background"
SYNC = "sync"

# Wire-body keys that carry input: Chat/Anthropic, Responses, Bedrock Converse.
_INPUT_KEYS = ("messages", "input", "instructions", "system", "tools", "toolConfig")


@dataclass(frozen=True)
class CompactionRequest:
    """Every input the compaction decision depends on, and nothing else."""

    estimate: int
    window: Optional[int]
    local_threshold: int
    native_threshold: int
    native_enabled: bool
    output_reserve: Optional[int]
    history_key: tuple
    route_key: tuple
    forced: bool = False
    provider_overflow: bool = False
    rejected: bool = False
    in_flight: bool = False
    summary_named: bool = False


@dataclass(frozen=True)
class CompactionDecision:
    action: str
    reason: str


@dataclass(frozen=True)
class CompactionCommit:
    """The named durable compaction this agent last committed.

    ``conversation_revision`` is the store's fingerprint right after the commit; a resume or
    reload compares it with its snapshot so an older transcript cannot be restored over a
    newer committed summary. ``history_key_before`` is the history identity the summary
    replaced, so a second work request for the same history can be refused.
    """

    session_id: str
    summary_row_id: Optional[int]
    summary_uid: Optional[str]
    conversation_revision: Optional[tuple]
    trigger: Optional[str] = None
    history_key_before: tuple = ()


def _positive_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _nonneg_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def history_key_for(messages: Any) -> tuple:
    """Identity of a whole history (structure + durable uids + text digests)."""
    if not isinstance(messages, (list, tuple)):
        return ()
    from agent.prepared_compaction import prefix_identities

    try:
        return prefix_identities(list(messages), len(messages))
    except Exception:
        return ()


def payload_wire_estimate(payload: Any) -> int:
    """The same wire estimate the stale-call guard and the deferred fit check use."""
    if not isinstance(payload, dict):
        return 0
    try:
        from agent.chat_completion_helpers import estimate_request_context_tokens
        from agent.prompt_cache_lifecycle.miss import sent_body

        body = sent_body(payload)
        parts = [body[key] for key in _INPUT_KEYS if key in body]
        return max(0, int(estimate_request_context_tokens(parts)))
    except Exception:
        return 0


def resolve_output_reserve(agent: Any, payload: Any = None) -> tuple[Optional[int], str]:
    """The output tokens the next request must reserve, or ``(None, "unknown")``.

    An unknown budget is never silently turned into 0: every branch that treats the reserve
    as "nothing" undercounts the request against the window.
    """
    if isinstance(payload, dict):
        try:
            from agent.turn_api_request import _output_reserve

            cap = _output_reserve(agent, payload)
        except Exception:
            cap = 0
        if isinstance(cap, int) and not isinstance(cap, bool) and cap > 0:
            return cap, "payload"

    try:
        from agent.prepared_compaction import _next_output_reserve

        noted = _next_output_reserve(agent)
    except Exception:
        noted = None
    # A noted 0 means "the route sent no cap" — that is unknown, not "reserves nothing".
    if isinstance(noted, int) and not isinstance(noted, bool) and noted > 0:
        return noted, "noted_request"

    compressor = getattr(agent, "context_compressor", None)
    # Precedence unchanged from the original resolver: the compressor's route cap first, then the
    # agent's value; the policy and deferred_request_fits share this one resolver (#180 B/F2) and
    # must not shift its ordering (review r2 B1).
    candidates = [getattr(compressor, "max_tokens", None), getattr(agent, "max_tokens", None)]
    with suppress(Exception):
        from agent.agent_init import _compressor_max_tokens

        candidates.append(_compressor_max_tokens(agent))
    for value in candidates:
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value, "max_tokens"

    with suppress(Exception):
        from agent.models_dev import get_model_capabilities

        caps = get_model_capabilities(
            (getattr(agent, "provider", "") or ""), (getattr(agent, "model", "") or ""),
        )
        ceiling = getattr(caps, "max_output_tokens", None) if caps is not None else None
        if isinstance(ceiling, int) and not isinstance(ceiling, bool) and ceiling > 0:
            return ceiling, "model_catalog"

    knob = getattr(agent, "native_send_output_reserve_tokens", None)
    if isinstance(knob, int) and not isinstance(knob, bool) and knob > 0:
        return knob, "config"
    return None, "unknown"


def _native_enabled_for_agent(agent: Any) -> bool:
    if getattr(agent, "api_mode", None) != "codex_responses":
        return False
    try:
        from agent.codex_responses_adapter import classify_responses_route

        route = classify_responses_route(agent)
        return bool(native_compaction_context_management(
            agent, is_codex_backend=route.is_codex_backend,
            is_xai_responses=route.is_xai_responses, endpoint=route.endpoint,
        ))
    except Exception:
        return False


def _compaction_in_flight(agent: Any) -> bool:
    if getattr(agent, "_compaction_in_flight", False) is True:
        return True
    compressor = getattr(agent, "context_compressor", None)
    state = getattr(compressor, "prepared_compaction", None)
    if state is None:
        return False
    try:
        from agent.prepared_compaction import PreparedCompaction

        if isinstance(state, PreparedCompaction):
            return bool(state.has_running_pass())
    except Exception:
        return False
    return False


def get_compaction_commit(agent: Any) -> Optional[CompactionCommit]:
    commit = getattr(agent, "_compaction_commit", None)
    return commit if isinstance(commit, CompactionCommit) else None


def set_compaction_commit(agent: Any, commit: Optional[CompactionCommit]) -> Optional[CompactionCommit]:
    with suppress(Exception):
        agent._compaction_commit = commit
        agent._compaction_policy_memo = None
    return commit


def history_names_summary(messages: Any, row_id: Any = None, uid: Any = None) -> bool:
    """True when *messages* already carries the summary row named by its durable identity."""
    if not isinstance(messages, (list, tuple)):
        return False
    row_id = _positive_int(row_id)
    uid = uid if isinstance(uid, str) and uid else None
    if row_id is None and uid is None:
        return False
    for message in messages:
        if not isinstance(message, dict):
            continue
        if row_id is not None and message.get("_row_id") == row_id:
            return True
        if uid is not None and message.get("message_uid") == uid:
            return True
    return False


def _commit_summary_named(agent: Any, messages: Any) -> bool:
    commit = get_compaction_commit(agent)
    if commit is None or commit.session_id != (getattr(agent, "session_id", None) or ""):
        return False
    if history_names_summary(messages, commit.summary_row_id, commit.summary_uid):
        return True
    if commit.summary_row_id is None and commit.summary_uid is None and isinstance(messages, (list, tuple)):
        # An in-memory commit (no durable store) leaves the summary carrier without row ids.
        return any(
            isinstance(message, dict)
            and (message.get("_compressed_summary") or message.get("compaction_summary"))
            for message in messages
        )
    return False


def build_compaction_request(
    agent: Any, *, estimate: Any = None, messages: Any = None, payload: Any = None,
    force: bool = False, provider_overflow: bool = False,
) -> CompactionRequest:
    """Read the agent's current conditions once, into the pure decision input."""
    compressor = getattr(agent, "context_compressor", None)
    window = _positive_int(getattr(compressor, "context_length", None))
    local_threshold = _positive_int(getattr(compressor, "threshold_tokens", None)) or 0
    native_threshold = resolve_compact_threshold(
        getattr(agent, "codex_responses_compact_threshold", None), local_threshold,
    )
    if estimate is None:
        if payload is not None:
            estimate = payload_wire_estimate(payload)
        elif isinstance(messages, (list, tuple)) and messages:
            try:
                from agent.model_metadata import estimate_messages_tokens_rough

                estimate = estimate_messages_tokens_rough(list(messages))
            except Exception:
                estimate = 0
        else:
            estimate = 0
    estimate = _nonneg_int(estimate) or 0
    if isinstance(payload, dict):
        native_enabled = bool(payload.get("context_management"))
    else:
        native_enabled = _native_enabled_for_agent(agent)
    reserve, _source = resolve_output_reserve(agent, payload)
    route_key = (
        route_visit(agent), getattr(agent, "api_mode", None), getattr(agent, "provider", None),
        getattr(agent, "base_url", None), getattr(agent, "model", None),
    )
    rejected = getattr(agent, "_native_compaction_rejected", False) is True
    return CompactionRequest(
        estimate=estimate, window=window, local_threshold=local_threshold,
        native_threshold=native_threshold, native_enabled=native_enabled,
        output_reserve=reserve,
        history_key=history_key_for(messages) if isinstance(messages, (list, tuple)) else (),
        route_key=route_key, forced=bool(force), provider_overflow=bool(provider_overflow),
        rejected=rejected, in_flight=_compaction_in_flight(agent),
        summary_named=_commit_summary_named(agent, messages),
    )


def decide_compaction(request: CompactionRequest) -> CompactionDecision:
    """The single decision order. Pure: the same request always gives the same decision."""
    if request.forced:
        return CompactionDecision(SYNC, "forced")
    if request.provider_overflow:
        return CompactionDecision(SYNC, "provider_overflow")
    if request.rejected:
        return CompactionDecision(SYNC, "native_rejected")
    if request.estimate < request.local_threshold:
        return CompactionDecision(NONE, "below_local_threshold")
    if request.in_flight:
        return CompactionDecision(NONE, "in_flight")
    if request.summary_named:
        return CompactionDecision(NONE, "already_compacted")

    window, reserve = request.window, request.output_reserve
    if (
        request.native_enabled
        and request.estimate >= request.native_threshold
        and reserve is not None
        and window is not None
        and request.estimate + reserve + NATIVE_SAFE_SEND_HEADROOM_TOKENS <= window
    ):
        return CompactionDecision(NATIVE, "native_safe")
    if reserve is not None and window is not None and request.estimate + reserve <= window:
        return CompactionDecision(BACKGROUND, "background_room")
    if reserve is None or window is None:
        return CompactionDecision(SYNC, "unprovable_headroom")
    return CompactionDecision(SYNC, "over_budget")


def decision_key(request: CompactionRequest) -> tuple:
    """Every input of the decision, in a hashable key (memoisation + table tests)."""
    return (
        request.route_key, request.estimate, request.window, request.local_threshold,
        request.native_threshold, request.native_enabled, request.output_reserve,
        request.history_key, request.forced, request.provider_overflow, request.rejected,
        request.in_flight, request.summary_named,
    )


def decide_for_agent(
    agent: Any, *, estimate: Any = None, messages: Any = None, payload: Any = None,
    force: bool = False, provider_overflow: bool = False, local_threshold: Optional[int] = None,
) -> CompactionDecision:
    """Build the request, decide, and memoise the last decision on its complete input key.

    Same key → same decision, so two checks on an unchanged request cannot disagree; a
    route, model, history, payload or forced change alters the key and reassesses.
    """
    request = build_compaction_request(
        agent, estimate=estimate, messages=messages, payload=payload,
        force=force, provider_overflow=provider_overflow,
    )
    if local_threshold is not None:
        request = dataclasses.replace(request, local_threshold=int(local_threshold))
    key = decision_key(request)
    memo = getattr(agent, "_compaction_policy_memo", None)
    if isinstance(memo, tuple) and len(memo) == 2 and memo[0] == key:
        return memo[1]
    decision = decide_compaction(request)
    with suppress(Exception):
        agent._compaction_policy_memo = (key, decision)
    logger.debug(
        "compaction policy: action=%s reason=%s estimate=%s window=%s reserve=%s native=%s",
        decision.action, decision.reason, request.estimate, request.window,
        request.output_reserve, request.native_enabled,
    )
    return decision


def background_available(agent: Any) -> bool:
    """True when this agent has the prepared-compaction state a background pass needs."""
    compressor = getattr(agent, "context_compressor", None)
    state = getattr(compressor, "prepared_compaction", None)
    try:
        from agent.prepared_compaction import PreparedCompaction

        return isinstance(state, PreparedCompaction)
    except Exception:
        return False


def background_candidate_ready(agent: Any) -> bool:
    """True when a completed background summary is ready to splice (no new model call)."""
    compressor = getattr(agent, "context_compressor", None)
    state = getattr(compressor, "prepared_compaction", None)
    try:
        from agent.prepared_compaction import PreparedCompaction

        return isinstance(state, PreparedCompaction) and bool(state.has_ready_candidate())
    except Exception:
        return False


def _agent_store(agent: Any) -> Any:
    try:
        from agent.agent_init_session import agent_interface

        return agent_interface(agent)
    except Exception:
        return None


def record_compaction_commit(
    agent: Any, *, trigger: Optional[str] = None, history_key_before: tuple = (),
) -> Optional[CompactionCommit]:
    """Name the durable compaction that just committed (only call on the committed path)."""
    session_id = getattr(agent, "session_id", None) or ""
    store = _agent_store(agent)
    marker = revision = None
    if store is not None and session_id:
        with suppress(Exception):
            marker = store.messages.latest_active_summary(session_id)
        with suppress(Exception):
            rev = store.messages.conversation_revision(session_id, include_lineage=True)
            revision = tuple(rev.as_tuple()) if hasattr(rev, "as_tuple") else None
    commit = CompactionCommit(
        session_id=session_id,
        summary_row_id=_positive_int(getattr(marker, "row_id", None)) if marker is not None else None,
        summary_uid=getattr(marker, "message_uid", None) if marker is not None else None,
        conversation_revision=revision,
        trigger=trigger,
        history_key_before=tuple(history_key_before or ()),
    )
    return set_compaction_commit(agent, commit)


def commit_needs_adoption(agent: Any, messages: Any) -> bool:
    """True when this agent's named commit is not present in the live snapshot yet.

    Compares the named ``CompactionCommit`` and the store's conversation revision: a newer
    active summary (different identity than the commit) belongs to the generic adoption
    path, and a snapshot that already names the commit's summary needs nothing.
    """
    commit = get_compaction_commit(agent)
    if commit is None or not commit.session_id:
        return False
    if commit.session_id != (getattr(agent, "session_id", None) or ""):
        return False
    if commit.summary_row_id is None and commit.summary_uid is None:
        return False
    if history_names_summary(messages, commit.summary_row_id, commit.summary_uid):
        return False
    store = _agent_store(agent)
    if store is not None:
        with suppress(Exception):
            marker = store.messages.latest_active_summary(commit.session_id)
            if marker is not None:
                newer = (
                    commit.summary_row_id is not None
                    and int(getattr(marker, "row_id", -1)) != int(commit.summary_row_id)
                ) or (
                    commit.summary_uid is not None
                    and getattr(marker, "message_uid", None) != commit.summary_uid
                )
                if newer:
                    return False
    return True


def cached_snapshot_predates_summary(agent: Any, cached: Any, persisted: Any) -> bool:
    """True when the persisted snapshot names the store's newest summary and *cached* does not."""
    store = _agent_store(agent)
    session_id = getattr(agent, "session_id", None)
    if store is None or not session_id:
        return False
    with suppress(Exception):
        marker = store.messages.latest_active_summary(session_id)
        if marker is None:
            return False
        row_id, uid = getattr(marker, "row_id", None), getattr(marker, "message_uid", None)
        return history_names_summary(persisted, row_id, uid) and not history_names_summary(cached, row_id, uid)
    return False


def history_predates_latest_summary(agent: Any, messages: Any) -> bool:
    """True when the store's newest active summary is newer than what *messages* names."""
    store = _agent_store(agent)
    session_id = getattr(agent, "session_id", None)
    if store is None or not session_id:
        return False
    try:
        marker = store.messages.latest_active_summary(session_id)
    except Exception:
        return False
    if marker is None:
        return False
    return not history_names_summary(messages, getattr(marker, "row_id", None), getattr(marker, "message_uid", None))


def reload_history_if_predates_summary(agent: Any, messages: Any) -> Optional[list]:
    """Reload the durable transcript when the snapshot predates a committed summary.

    Returns the compacted rows (summary plus every durable tail row exactly once), or None
    when the snapshot is current (or the reload cannot prove it names the newest summary).
    """
    if not history_predates_latest_summary(agent, messages):
        return None
    store = _agent_store(agent)
    session_id = getattr(agent, "session_id", None)
    if store is None or not session_id:
        return None
    try:
        from persistence.conversation.messages import ConversationRequest

        marker = store.messages.latest_active_summary(session_id)
        records = store.messages.read_conversation(
            session_id, ConversationRequest(include_row_ids=True, repair_alternation=True),
        )
        rows = [record.as_openai_message() for record in records if hasattr(record, "as_openai_message")]
    except Exception:
        return None
    if not rows or marker is None:
        return None
    if not history_names_summary(rows, getattr(marker, "row_id", None), getattr(marker, "message_uid", None)):
        return None
    return rows


def compaction_decision_payload(decision: CompactionDecision) -> dict[str, Any]:
    """Content-free telemetry payload for a policy decision (``hermes.compaction``)."""
    return {"schema": "hermes.compaction", "kind": "policy_decision", "action": decision.action,
            "reason": decision.reason}
