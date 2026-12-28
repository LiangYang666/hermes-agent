"""Per-attempt request assembly for the conversation turn's retry loop: re-apply the
reasoning echo pad and prompt-cache decoration for the CURRENT provider (a fallback may
differ from the primary), build ``api_kwargs``, run the surrogate/ASCII chokepoints, Codex
preflight, OpenRouter cache bypass, provider per-request headers, the LLM request middleware,
the ``pre_api_request`` hook and the debug dump. Nothing here imports
``agent.conversation_loop`` at module level.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Any

from agent.message_sanitization import sanitize_outbound_kwargs, strip_images_for_rejecting_model
from agent.prepared_compaction import has_deferred_prepared_guard, note_output_reserve
from agent.prompt_cache_lifecycle import cancel_prompt_cache_warming, start_in_flight_prompt_cache_warming
from agent.prompt_cache_lifecycle.miss import sent_body, stage_request as stage_cache_miss_request
from hermes_cli.observability.shared_metrics_efficiency import observe_request_prefix, observe_request_tools
from utils import env_var_enabled

logger = logging.getLogger("agent.conversation_loop")


@dataclass
class ApiRequestBuild:
    """Always ``action == "fallthrough"``; the fields are the request-local values the caller
    rebinds for the attempt."""

    action: str
    api_messages: Any
    _moa_prepared_request: Any
    tools_for_api: Any
    api_kwargs: Any
    _original_api_kwargs: Any
    _llm_middleware_trace: Any


def _set_extra_header(api_kwargs: Any, key: str, value: str) -> None:
    """Copy-on-write header set (the dict may be shared with the transport's defaults)."""
    _xh = dict(api_kwargs.get("extra_headers") or {})
    _xh[key] = value
    api_kwargs["extra_headers"] = _xh


def _apply_user_turn_request_headers(agent: Any, api_kwargs: Any) -> None:
    """Provider per-request headers (turn attribution). Only the first payload built in a user turn (the
    first attempt of its first API call) is user-initiated, and it consumes the turn flag exactly once,
    whatever the route answers (or if its hook fails). Every later build of the turn (a 429/5xx retry, a
    fallback activation, a tool-loop follow-up) gets the route's default: the historical billing
    behaviour, kept on purpose."""
    if not getattr(agent, "_is_user_initiated_turn", False):
        return
    agent._is_user_initiated_turn = False
    from agent.provider_route_hooks import route_answer
    _request_headers = route_answer(
        "request_headers", provider=agent.provider or "", base_url=agent.base_url or "",
        model=agent.model or "", user_initiated=True, scope=agent)
    for _key, _value in (_request_headers or {}).items():
        _set_extra_header(api_kwargs, _key, _value)


def _fire_pre_api_request_hook(
    agent: Any, api_kwargs: Any, api_messages: Any, _llm_middleware_trace: Any, *, messages: Any,
    original_user_message: Any, approx_tokens: Any, total_chars: Any, retry_count: Any,
    api_call_count: Any, api_request_id: Any, api_start_time: Any, effective_task_id: Any,
    turn_id: Any,
) -> None:
    from agent.auxiliary_hooks import begin_loop_aux_attempt
    from agent.conversation_loop import _system_prompt_for_hooks

    if begin_loop_aux_attempt(agent, api_kwargs, api_request_id):
        return  # a plugin session fork: auxiliary work, never a turn request
    try:
        from hermes_cli.lifecycle import has_hook, invoke_hook as _invoke_hook
        if has_hook("pre_api_request"):
            request_messages = api_kwargs.get("messages")
            if not isinstance(request_messages, list):
                request_messages = api_kwargs.get("input")
            if not isinstance(request_messages, list):
                request_messages = api_messages
            # Shallow copies: plugins may retain the lists; deepcopy is costly.
            # ``request_messages``/``conversation_history`` are raw langfuse passthroughs.
            # Anthropic (``system``) and Responses/Codex (``instructions``) move the system
            # prompt out of messages; pass it for observability.
            _invoke_hook(
                "pre_api_request",
                task_id=effective_task_id,
                turn_id=turn_id,
                api_request_id=api_request_id,
                session_id=agent.session_id or "",
                user_message=original_user_message,
                conversation_history=list(messages),
                platform=agent.platform or "",
                model=agent.model,
                provider=agent.provider,
                base_url=agent.base_url,
                api_mode=agent.api_mode,
                api_call_count=api_call_count,
                retry_count=retry_count,
                request_messages=list(request_messages) if isinstance(request_messages, list) else [],
                system_prompt=_system_prompt_for_hooks(api_kwargs, request_messages),
                message_count=len(api_messages),
                tool_count=len(agent.tools or []),
                approx_input_tokens=approx_tokens,
                request_char_count=total_chars,
                max_tokens=agent.max_tokens,
                started_at=api_start_time,
                middleware_trace=list(_llm_middleware_trace),
                request=agent._api_request_payload_for_hook(api_kwargs),
            )
    except Exception:
        pass


def build_planned_kwargs(agent, api_messages, tools_for_api):
    """Build and scrub the planned request for a loop turn or its iteration-limit summary."""
    if tools_for_api == agent.tools:
        api_kwargs = agent._build_api_kwargs(api_messages)
    else:
        api_kwargs = agent._build_api_kwargs(api_messages, tools_for_api=tools_for_api)
    # This walk covers the non-message parts of the payload (tool descriptions,
    # extra_body, kwargs strings) — see sanitize_outbound_kwargs for the #50959 rationale.
    sanitize_outbound_kwargs(agent, api_kwargs)
    return api_kwargs


class RequestDeferred(Exception):
    """A main-turn request that no longer fits while its session's background compression runs."""


class RequestCompactionNeeded(Exception):
    """The final pre-send check requires a synchronous summary before this request may go out.

    One-shot per history identity: the conversation loop answers it with one forced preflight
    pass, and the same history cannot raise it again (insufficient progress ends the retries
    instead of looping).
    """

    def __init__(self, decision: Any = None, history_key: tuple = ()):
        super().__init__("compaction required before send")
        self.decision = decision
        self.history_key = history_key


class RequestOverBudgetTerminal(Exception):
    """A latched same-history request is still over budget after the one compaction pass.

    Issue #180 B: suppressing the duplicate escalation must never suppress the fit check. The
    measured payload did not fit (window/reserve/margin, own wire, tools and overrides), so the
    turn ends with an explicit terminal instead of sending an oversized request.
    """

    def __init__(self, decision: Any = None, history_key: tuple = (), wire: Any = None):
        super().__init__("request still exceeds the model window after compaction")
        self.decision = decision
        self.history_key = history_key
        self.wire = wire


def build_request_payload(
    agent: Any, *, api_messages: Any, _moa_prepared_request: Any, tools_for_api: Any,
    system_message: Any, api_call_count: Any, api_request_id: Any, effective_task_id: Any,
    turn_id: Any, deferred_pressure: int | None = None,
) -> ApiRequestBuild:
    """The provider payload through the LLM request middleware, with no turn hook fired: the
    turn loop's :func:`build_api_request` and off-turn side requests (``ctx.side_question``,
    which reports through ``pre/post_auxiliary_call``) share it. Only the main turn passes
    ``deferred_pressure``; it raises :class:`RequestDeferred` before any send effect."""
    from agent.conversation_loop import _redecorate_prompt_cache_for_provider

    # The real request about to go out refreshes the cache entry itself.
    cancel_prompt_cache_warming(agent, "new request in flight")
    agent._reset_stream_delivery_tracking()
    # Per-attempt first-chunk timestamp so a stale value never leaks into post_api_request.
    agent._last_api_first_chunk_at = agent._api_timing = None
    # api_messages was built for the primary; a fallback (DeepSeek / Kimi / MiMo) may
    # require reasoning_content — re-apply the echo-back pad (idempotent) and re-render
    # the prompt-cache decoration for the current provider.
    agent._reapply_reasoning_echo_for_provider(api_messages)
    api_messages, _moa_prepared_request, tools_for_api = (
        _redecorate_prompt_cache_for_provider(
            agent, api_messages, system_message=system_message, moa_prepared=_moa_prepared_request,
            tools_for_api=tools_for_api,
        )
    )
    # A model that rejected image content gets text only; history keeps the images.
    strip_images_for_rejecting_model(agent, api_messages)
    observe_request_tools(agent, tools_for_api)
    one_shot_cap = agent._ephemeral_max_output_tokens is not None  # the build consumes it
    api_kwargs = build_planned_kwargs(agent, api_messages, tools_for_api)
    if agent.api_mode == "codex_responses":
        from agent.codex_responses_adapter import drops_replay_item_ids

        api_kwargs = agent._get_transport().preflight_kwargs(
            api_kwargs, allow_stream=False, drop_replay_item_ids=drops_replay_item_ids(agent.base_url),
            sanitize_harmony_tokens=agent._is_codex_backend(),
        )
    # OpenRouter caching replays identical responses, even empty ones; an empty-response
    # retry must bypass the cache.
    if agent._empty_content_retries > 0 and agent._is_openrouter_url():
        _set_extra_header(api_kwargs, "X-OpenRouter-Cache", "false")
    _apply_user_turn_request_headers(agent, api_kwargs)
    planned_reserve = _output_reserve(agent, api_kwargs)
    from hermes_cli.middleware import RequestBlocked, SdkMiddlewareError, apply_llm_request_middleware
    try:
        _llm_request_mw = apply_llm_request_middleware(
            api_kwargs, task_id=effective_task_id, turn_id=turn_id, api_request_id=api_request_id,
            session_id=agent.session_id or "", platform=agent.platform or "", model=agent.model,
            provider=agent.provider, base_url=agent.base_url, api_mode=agent.api_mode,
            api_call_count=api_call_count,
        )
        api_kwargs = _llm_request_mw.payload
        _original_api_kwargs = _llm_request_mw.original_payload
        _llm_middleware_trace = _llm_request_mw.trace
    except (RequestBlocked, SdkMiddlewareError):
        raise
    except Exception:
        logger.warning("LLM request middleware failed; sending the request unmodified", exc_info=True)
        _original_api_kwargs = dict(api_kwargs)
        _llm_middleware_trace = []
    if deferred_pressure is not None:
        if not one_shot_cap:  # middleware may lower the cap of this request only
            note_output_reserve(agent, max(planned_reserve, _output_reserve(agent, api_kwargs)))
        # Issue #179: the shared policy's final pre-send check runs BEFORE the deferral guard when
        # the policy can still rescue the request (one forced preflight compaction, or waiting for
        # a compatible in-flight pass that will commit).
        #
        # A deferred marker for this session whose holder is NOT an in-process attested attempt is
        # a peer process's compression lock: the policy cannot rescue it (the durable lock belongs
        # to someone else, so a forced preflight pass would just be lock-skipped and refunded).
        # Skip the escalation and go straight to the fit check + soft defer. In-process holders
        # and the prepared-pass guard keep the rescue order.
        from agent.compression_lock_attestation import deferred_session, is_in_place_fenced

        marker = deferred_session.get()
        peer_deferred = (
            marker is not None
            and marker.session_id == getattr(agent, "session_id", None)
            and marker.active()
            and not is_in_place_fenced(marker.holder)
        )
        decision = None
        # Issue #180 D gateway topology: a live in-place attested holder (the detached hygiene
        # worker, or an in-process prepared pass) with a request that no longer fits defers to the
        # fit/wait path — never escalates a second compaction (checkpoint / summary) on top of it.
        in_place_deferred = (
            marker is not None
            and marker.session_id == getattr(agent, "session_id", None)
            and marker.active()
            and is_in_place_fenced(marker.holder)
        )
        # Only a DETACHED gateway hygiene holder (published in the process-wide registry) takes
        # precedence over the policy rescue: it compacts this same history synchronously and
        # cannot be sped up by escalating a second pass. An in-process prepared holder keeps the
        # #179 order (policy first, then deferral guard).
        if in_place_deferred:
            from agent.detached_compression import holder_has_detached_pass

            in_place_deferred = holder_has_detached_pass(agent.session_id, marker.holder)
        continuation_guard_early = bool(getattr(agent, "_continuation_fit_guard", False))
        if in_place_deferred and not continuation_guard_early and not deferred_request_fits(agent, api_kwargs, deferred_pressure):
            raise RequestDeferred(agent.session_id)
        if not peer_deferred and not in_place_deferred:
            decision = _maybe_require_presend_compaction(agent, api_messages, api_kwargs)
        # Issue #180 D: a compatible in-process prepared pass is a deferral guard too — a request
        # that no longer fits while that pass runs is deferred (then waited on, bounded) instead of
        # being sent over budget. The policy's "none / in_flight" answer must not bypass the fit check.
        in_flight_guard = (
            decision is not None and decision.action == "none" and decision.reason == "in_flight"
        )
        # After an automatic continuation the resumed request is the one that must prove it fits
        # (issue #180 D/B): the guard survives the restart until one request actually fits and goes out.
        continuation_guard = bool(getattr(agent, "_continuation_fit_guard", False))
        if (_deferred_marker_active(agent) or in_flight_guard or continuation_guard) and not deferred_request_fits(agent, api_kwargs, deferred_pressure):
            if continuation_guard:
                # Issue #180 D review F6: a resumed request that still does not fit is a clear,
                # non-retryable terminal (the same one the latch uses), never soft-defer "retry"
                # copy for a request that cannot fit unchanged.
                from agent.compaction_policy import history_key_for, payload_wire_estimate

                wire = payload_wire_estimate(api_kwargs)
                terminal_decision = (
                    decision if decision is not None and decision.action == "sync"
                    else _continuation_decision(agent, api_messages, api_kwargs)
                )
                raise RequestOverBudgetTerminal(
                    terminal_decision, history_key_for(api_messages), wire,
                )
            raise RequestDeferred(agent.session_id)
        from agent.compaction_status import emit_resumed_if_needed

        emit_resumed_if_needed(agent)
    from agent.prompt_cache_clock import record_attempt_sent
    try:
        agent._continuation_fit_guard = False  # this request fit and is the continuation/its retry
    except Exception:
        pass
    record_attempt_sent(agent, api_kwargs)
    return ApiRequestBuild(
        "fallthrough", api_messages, _moa_prepared_request, tools_for_api, api_kwargs,
        _original_api_kwargs, _llm_middleware_trace,
    )


def build_api_request(
    agent: Any, *, api_messages: Any, _moa_prepared_request: Any, tools_for_api: Any,
    system_message: Any, messages: Any, original_user_message: Any, approx_tokens: Any,
    total_chars: Any, retry_count: Any, api_call_count: Any, api_request_id: Any,
    api_start_time: Any, effective_task_id: Any, turn_id: Any, request_pressure_tokens: Any = None,
) -> ApiRequestBuild:
    """Assemble the attempt's request in the original order (every mutation happens BEFORE
    middleware/hooks/debug dumps observe the payload)."""
    from agent.conversation_loop import _moa_client_consumes_prepared_request

    built = build_request_payload(
        agent, api_messages=api_messages, _moa_prepared_request=_moa_prepared_request,
        tools_for_api=tools_for_api, system_message=system_message, api_call_count=api_call_count,
        api_request_id=api_request_id, effective_task_id=effective_task_id, turn_id=turn_id,
        deferred_pressure=request_pressure_tokens or 0,
    )
    # The request about to go out keeps its own prefix warm while its reply generates.
    start_in_flight_prompt_cache_warming(agent, built.api_kwargs)
    api_kwargs, api_messages, _moa_prepared_request = built.api_kwargs, built.api_messages, built._moa_prepared_request
    # Telemetry observes the built request, as before; the miss ledger observes in ``perform_api_call`` what
    # execution middleware actually sends, reusing these digests when that is this request untouched. Until
    # then no earlier attempt's facts stay in flight (a middleware short-circuit must not consume them).
    stage_cache_miss_request(agent, api_kwargs, observe_request_prefix(agent, api_kwargs))
    _fire_pre_api_request_hook(
        agent, api_kwargs, api_messages, built._llm_middleware_trace, messages=messages,
        original_user_message=original_user_message, approx_tokens=approx_tokens,
        total_chars=total_chars, retry_count=retry_count, api_call_count=api_call_count,
        api_request_id=api_request_id, api_start_time=api_start_time,
        effective_task_id=effective_task_id, turn_id=turn_id,
    )

    if env_var_enabled("HERMES_DUMP_REQUESTS"):
        agent._dump_api_request_debug(api_kwargs, reason="preflight")

    # Private to the in-process MoA facade; added after middleware/hooks/debug dumps so
    # none serializes it into the provider payload. Re-read the live client:
    # rotation/fallback/cleanup rebuild agent.client between attempts; a native OpenAI
    # client rejects this key (TypeError).
    if _moa_prepared_request is not None and agent.provider == "moa":
        if _moa_client_consumes_prepared_request(agent.client):
            api_kwargs["_moa_prepared_request"] = _moa_prepared_request
        else:
            logger.warning(
                "MoA client replaced mid-turn (client=%s); sending the "
                "prepared prompt without the MoA handshake",
                type(agent.client).__name__,
            )
    return built


def _maybe_require_presend_compaction(agent: Any, api_messages: Any, api_kwargs: Any) -> Any:
    """Final pre-send check on the REAL payload through the shared compaction policy.

    If the policy says ``sync`` (over budget, unknown budget, native disabled/rejected, forced),
    the request must not go out as-is: raise a one-shot :class:`RequestCompactionNeeded` so the
    turn loop runs one forced preflight pass. ``background`` kicks a prepared pass when the
    request still fits; ``native`` sends untouched. Returns the policy decision so the caller can
    tell a compatible running pass (``none / in_flight``) from a genuinely below-threshold history.
    """
    if not getattr(agent, "compression_enabled", False):
        return None
    if getattr(agent, "api_mode", None) == "codex_app_server":
        return None  # the app-server owns compaction on that route
    from agent.compaction_policy import BACKGROUND, SYNC, background_available, decide_for_agent, payload_wire_estimate

    decision = decide_for_agent(agent, messages=api_messages, payload=api_kwargs)
    if decision.action == BACKGROUND:
        if background_available(agent):
            from agent.prepared_compaction import maybe_prepare

            maybe_prepare(
                agent, api_messages, origin="pre_dispatch", estimate=payload_wire_estimate(api_kwargs),
            )
        return decision
    if decision.action != SYNC:
        return decision
    if decision.reason == "native_rejected":
        # A provider's rejection only makes the server-side branch unavailable; it needs a
        # local summary only once the request actually crosses the local trigger. A below-
        # threshold retry after rejecting context_management must go out unchanged.
        local_threshold = getattr(getattr(agent, "context_compressor", None), "threshold_tokens", 0) or 0
        if payload_wire_estimate(api_kwargs) < local_threshold:
            return decision
    from agent.compaction_policy import history_key_for

    history_key = history_key_for(api_messages)
    if history_key and getattr(agent, "_compaction_escalated_key", None) == history_key:
        # Issue #180 B: the one-shot latch suppresses the duplicate *work* (no second forced
        # preflight pass), never the fit check. Measure THIS payload (own wire/tools/overrides,
        # own reserve via the SAME resolver the policy used, margin; unknown is not zero): a
        # fitting retry may go out, an over-budget one ends in an explicit terminal. When the
        # reserve or window cannot be proven we cannot claim "still over budget" — keep the
        # parent behaviour (send) with a warning instead of fabricating a terminal (issue #180 B
        # review F2: unprovable_headroom with wire far below the window must still be sent).
        from agent.compaction_policy import resolve_output_reserve

        wire = payload_wire_estimate(api_kwargs)
        reserve, reserve_source = resolve_output_reserve(agent, api_kwargs)
        window = getattr(getattr(agent, "context_compressor", None), "context_length", None)
        known_window = isinstance(window, int) and not isinstance(window, bool) and window > 0
        if reserve is None or not known_window or wire <= 0:
            logger.warning(
                "Compaction policy already escalated for this history (%s); reserve=%s(%s) window=%s "
                "wire~%s — cannot prove over budget, sending as before",
                decision.reason, reserve, reserve_source, window, f"{wire:,}",
            )
            return decision
        if deferred_request_fits(agent, api_kwargs, wire):
            logger.info(
                "Compaction policy already escalated for this history (%s); request fits (~%s tokens) — sending",
                decision.reason, f"{wire:,}",
            )
            return decision
        logger.error(
            "Compaction policy still over budget for the same history (%s) — wire ~%s reserve %s window %s; refusing the send",
            decision.reason, f"{wire:,}", reserve, window,
        )
        raise RequestOverBudgetTerminal(decision, history_key, wire)
    try:
        agent._compaction_escalated_key = history_key
    except Exception:
        pass
    raise RequestCompactionNeeded(decision, history_key)


def begin_forced_preflight(agent: Any, state: Any, exc: RequestCompactionNeeded) -> None:
    """Answer :class:`RequestCompactionNeeded` with one forced preflight pass on the next iteration."""
    try:
        agent._force_preflight_compaction = True
    except Exception:
        pass
    retry = getattr(state, "_retry", None)
    if retry is not None:
        retry.restart_with_compressed_messages = True
    logger.info(
        "Final pre-send compaction required (%s); forcing one preflight pass",
        getattr(getattr(exc, "decision", None), "reason", "unknown"),
    )


def _continuation_decision(agent: Any, api_messages: Any, api_kwargs: Any) -> Any:
    """Policy decision for a terminal refusal when the pre-send check produced none (or none)."""
    try:
        from agent.compaction_policy import CompactionDecision, decide_for_agent

        decision = decide_for_agent(agent, messages=api_messages, payload=api_kwargs)
        if decision.action == "sync":
            return decision
        return CompactionDecision("sync", "over_budget")
    except Exception:
        return None


def _deferred_marker_active(agent: Any) -> bool:
    """This session's deferral, and only while the compression that justified it still runs
    (or this retry cycle still owes its prepared-deferral wire fit check)."""
    from agent.compression_lock_attestation import deferred_session

    marker = deferred_session.get()
    if marker is not None and marker.session_id == agent.session_id and marker.active():
        return True
    return has_deferred_prepared_guard(agent)


# Wire-body keys that carry input: Chat/Anthropic, Responses, Bedrock Converse.
_INPUT_KEYS = ("messages", "input", "instructions", "system", "tools", "toolConfig")


def _output_reserve(agent: Any, payload: dict[str, Any]) -> int:
    """Output tokens the provider sets aside for this request; 0 on an uncapped route."""
    extract = getattr(agent, "_requested_output_cap_from_api_kwargs", None)
    if not callable(extract):
        return 0
    overrides = payload.get("extra_body") if isinstance(payload.get("extra_body"), dict) else {}
    caps = (extract(part) for part in (sent_body(payload), overrides))
    return max((cap for cap in caps if cap is not None), default=0)


def deferred_request_fits(agent: Any, payload: Any, pressure: int) -> bool:
    """Whether the request as sent fits the window: ``extra_body`` (where ``request_overrides``
    land) replaces same-named top-level keys on the wire, including ``messages``/``tools`` and the
    output cap. ``pressure`` is a floor under the wire estimate.

    The reserve comes from the SAME resolver the compaction policy uses
    (:func:`agent.compaction_policy.resolve_output_reserve`), so this fit check and the
    policy's decision cannot disagree. ``None`` (unknown) is never zero and never a proof of
    fit (issue #180 A/B review F2).
    """
    from agent.chat_completion_helpers import estimate_request_context_tokens
    from agent.compaction_policy import resolve_output_reserve
    from agent.conversation_compression_deadline import request_exceeds_model_window

    if not isinstance(payload, dict) or type(pressure) is not int or pressure < 0:
        return False
    body = sent_body(payload)
    wire = estimate_request_context_tokens([body[key] for key in _INPUT_KEYS if key in body])
    reserve, _source = resolve_output_reserve(agent, payload)
    if not (isinstance(reserve, int) and not isinstance(reserve, bool) and reserve > 0):
        return False  # unknown reserve is not zero
    return wire > 0 and request_exceeds_model_window(agent, max(pressure, wire) + reserve) is False


def refund_unsent_api_attempt(agent: Any, state: Any) -> None:
    """Undo one unsent iteration's API counter and budget charge (never a retry or grace call)."""
    if state.retry_count:
        return
    state.api_call_count = max(0, state.api_call_count - 1)
    agent._api_call_count = state.api_call_count
    if not state._iteration_budget_charged:
        return
    if agent.iteration_budget is not None:
        agent.iteration_budget.refund()
    state._iteration_budget_charged = False


def handle_refused_api_attempt(agent: Any, state: Any, exc: BaseException) -> dict[str, Any] | None:
    """Withhold the first blocked user prompt, refund the unsent attempt, and end the turn.
    A policy veto is a completed turn; a crashed plugin wrapper is a failed one; a deferred
    request is a soft ``compression_deferred`` turn."""
    from agent.conversation_loop import _compression_deferred_result, _turn_without_loop
    from hermes_cli.middleware import RequestBlocked, SdkMiddlewareError

    if isinstance(exc, RequestDeferred):
        # Issue #180 D: a compatible in-process prepared pass that releases within the bounded
        # deadline lets the accepted turn continue the unsent step automatically (one forced
        # preflight splices the summary, then the same attempt is rebuilt and sent once). No new
        # input, no tool re-run. Anything else settles with an explicit terminal.
        from agent.deferred_continuation import arm_continuation, wait_for_compatible_prepared_pass

        outcome = wait_for_compatible_prepared_pass(agent, state.messages)
        already_armed = bool(getattr(agent, "_continuation_armed_this_turn", False))
        if outcome.get("ready") and not already_armed:
            if outcome.get("detached"):
                # Issue #180 D gateway topology: the detached hygiene pass committed the compacted
                # transcript. Reload it (no new input, accepted row kept once) and resume the
                # unsent step; no second summary pass is forced.
                from agent.deferred_continuation import apply_detached_continuation

                if not apply_detached_continuation(agent, state, outcome):
                    outcome["reason"] = "detached_reload_failed"
                    outcome["ready"] = False
                else:
                    refund_unsent_api_attempt(agent, state)
                    arm_continuation(agent, state, detached=True)
                    return None
            else:
                refund_unsent_api_attempt(agent, state)
                arm_continuation(agent, state)
                return None
        if outcome.get("ready"):
            # Issue #180 D review nit: one continuation arm per turn. A second ready->arm would
            # loop without a new decision, so settle the explicit terminal instead. The terminal
            # refunds the unsent attempt itself (review r2 L1: refund exactly once).
            from agent.conversation_loop import _over_budget_terminal_result

            try:
                agent._continuation_fit_guard = False
            except Exception:
                pass
            return _over_budget_terminal_result(
                agent, state, RequestOverBudgetTerminal(None, (), outcome.get("wire")),
            )
        refund_unsent_api_attempt(agent, state)
        try:
            agent._continuation_fit_guard = False
        except Exception:
            pass
        agent._persist_session(state.messages, state.conversation_history)
        return _compression_deferred_result(
            agent, state.messages, state.api_call_count, reason=outcome.get("reason") or "lock",
            continuation=outcome,
        )
    if isinstance(exc, SdkMiddlewareError):
        state.failed = True

    if isinstance(exc, RequestBlocked) and state.api_call_count <= 1 and state.retry_count == 0:
        from agent.turn_context import _withhold_blocked_prompt

        index = state.current_turn_user_idx
        if 0 <= index < len(state.messages) and state.messages[index].get("role") == "user":
            _withhold_blocked_prompt(agent, state.messages[index], state.original_user_message)
    refund_unsent_api_attempt(agent, state)
    return _turn_without_loop(agent, state, str(exc))
