"""Acceptance tests for issue hermes-studio #178 (unified compaction scheduling).

AC1: one continuous replay through post-tool -> pre-dispatch -> captured outbound request
     with no state reset: zero synchronous summaries, ``context_management`` present.
AC2: unknown/insufficient reserve, native disabled/rejected, model switch, forced, provider
     overflow and in-flight are handled conservatively; at most one escalation per history
     key; background work does not block dispatch when the request fits.
AC3: a summary committed while tool results arrive is adopted into the next request and a
     resumed history (summary plus every tail message/tool result exactly once); a second
     adoption is a no-op; stale/skipped/failed attempts emit no completion and name no commit.

The policy decision-order table and memoisation cover every row of the single rule.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import compaction_policy as cp
from agent.conversation_compression import COMPACTION_DONE_STATUS
from agent.prepared_compaction import PreparedCompaction
from persistence.conversation.messages import ConversationRequest
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle  # noqa: F401

HISTORY = [{"role": "user", "content": "hello"}]
MESSAGES_3 = [
    {"role": "user", "content": "question one"},
    {"role": "assistant", "content": "answer one"},
    {"role": "user", "content": "question two"},
]


# --------------------------------------------------------------------------- helpers


def _site_agent(**over):
    compressor = SimpleNamespace(
        threshold_tokens=231_200, context_length=272_000, max_tokens=32_768,
        last_prompt_tokens=233_686, awaiting_real_usage_after_compression=False,
        should_compress=lambda tokens, **kw: tokens >= 231_200,
        should_compress_info=lambda tokens, **kw: (tokens >= 231_200, None),
        protect_first_n=3, protect_last_n=20,
        get_active_compression_failure_cooldown=lambda: None,
        prepared_compaction=None,
        _fallback_compression_streak=0, _refill_watch=None,
        _summary_failure_cooldown_until=0, _micro_compact_enabled=False,
    )
    agent = SimpleNamespace(
        api_mode="codex_responses", provider="openai-codex", model="gpt-5.6",
        base_url="https://chatgpt.com/backend-api/codex",
        codex_responses_native_compaction=True, codex_responses_compact_threshold=None,
        compression_enabled=True, compression_checkpoint_required=False,
        _native_compaction_rejected=False, _codex_reasoning_replay_enabled=True,
        context_compressor=compressor, tools=None, max_tokens=32_768, session_id="s1",
        _request_pressure_anchored=True, platform="cli",
        _clear_context_overflow_warn=lambda: None, _safe_print=lambda *_a: None,
        _emit_status=lambda *a: None, _emit_diagnostic_status=lambda *a: None,
        _warn_context_overflow_blocked=lambda *a: None,
        _compress_context=MagicMock(return_value=([{"role": "user", "content": "compressed"}], "system")),
        _persist_user_message_idx=0, _current_turn_message_uid=None,
        _deferred_prepared_pass=None,
        iteration_budget=SimpleNamespace(refund=MagicMock()),
        _api_call_count=1, _interrupt_requested=False,
    )
    for key, value in over.items():
        if key == "compressor_over":
            for k, v in value.items():
                setattr(compressor, k, v)
        else:
            setattr(agent, key, value)
    return agent


def _post_tool(agent, messages=None):
    from agent.turn_preflight import compress_after_tool_results

    with (
        patch("agent.turn_preflight.ensure_compression_feasibility_checked"),
        patch("agent.turn_preflight.conversation_history_after_compression", return_value=[]),
        patch("agent.turn_preflight._reanchor", return_value=0),
        patch("agent.conversation_loop._should_skip_model_call_for_reference_handoff", return_value=False),
    ):
        return compress_after_tool_results(
            agent, messages=list(messages or HISTORY), system_message="sys", user_message="hi",
            active_system_prompt="sys", conversation_history=[], compression_attempts=0,
            max_compression_attempts=3, effective_task_id="t", final_response="", turn_exit_reason=None,
            current_turn_user_idx=0,
        )


def _preflight_gate(agent, *, pressure=233_686, messages=None, blocked=False, overflow=False):
    from agent.turn_preflight_gate import run_preflight_gate

    with (
        patch("agent.turn_preflight.ensure_compression_feasibility_checked"),
        patch("agent.turn_preflight.conversation_history_after_compression", return_value=[]),
        patch("agent.turn_preflight._reanchor", return_value=0),
        patch("agent.conversation_loop._should_skip_model_call_for_reference_handoff", return_value=False),
        patch("agent.turn_context._review_fork_first_request_pending", return_value=False),
    ):
        return run_preflight_gate(
            agent, request_pressure_tokens=pressure, _moa_prepared_request=None,
            pending_moa_prepared_request=None, messages=list(messages or MESSAGES_3),
            system_message="sys", user_message="hi", active_system_prompt="sys",
            conversation_history=[], api_call_count=1, compression_attempts=0,
            max_compression_attempts=3, effective_task_id="t", final_response="", failed=False,
            _turn_exit_reason=None, _compression_timeout_exhausted=False,
            _preflight_compression_blocked=blocked, _provider_overflow_recovery_pending=overflow,
            _last_preflight_pressure=None,
        )


def _req(**over):
    values = dict(
        estimate=233_686, window=272_000, local_threshold=231_200, native_threshold=223_008,
        native_enabled=True, output_reserve=32_768, history_key=(("user", None, "h"),),
        route_key=(0, "codex_responses", "openai-codex", "https://chatgpt.com/backend-api/codex", "gpt-5.6"),
    )
    values.update(over)
    return cp.CompactionRequest(**values)


def _policy_agent(**over):
    compressor = SimpleNamespace(
        threshold_tokens=100_000, context_length=200_000, max_tokens=10_000, last_prompt_tokens=150_000,
    )
    agent = SimpleNamespace(
        api_mode="chat_completions", provider="test-provider", model="test/model",
        base_url="https://example.test/v1", context_compressor=compressor, max_tokens=10_000,
        compression_enabled=True, session_id="memo-session", _route_visit=0,
    )
    for key, value in over.items():
        setattr(agent, key, value)
    return agent


# --------------------------------------------------------------------------- decision order


@pytest.mark.parametrize(
    "over, action, reason",
    [
        ({"forced": True}, "sync", "forced"),
        ({"forced": True, "estimate": 1}, "sync", "forced"),
        ({"provider_overflow": True}, "sync", "provider_overflow"),
        ({"rejected": True}, "sync", "native_rejected"),
        ({"estimate": 231_199}, "none", "below_local_threshold"),
        ({"in_flight": True}, "none", "in_flight"),
        ({"summary_named": True}, "none", "already_compacted"),
        ({}, "native", "native_safe"),
        ({"native_enabled": False}, "background", "background_room"),
        ({"estimate": 223_007, "local_threshold": 200_000}, "background", "background_room"),  # native threshold not reached
        ({"output_reserve": None}, "sync", "unprovable_headroom"),
        ({"window": None}, "sync", "unprovable_headroom"),
        ({"native_enabled": False, "output_reserve": None}, "sync", "unprovable_headroom"),
        # Native headroom (4096) is short but the request itself still fits: background.
        ({"window": 233_686 + 32_768 + 4_095}, "background", "background_room"),
        # Over budget even without headroom: synchronous recovery.
        ({"window": 233_686 + 32_768 - 1}, "sync", "over_budget"),
        # Exact boundary includes the headroom.
        ({"window": 233_686 + 32_768 + 4_096}, "native", "native_safe"),
        # A forced/overflow/rejected row wins over native regardless of the rest.
        ({"rejected": True, "native_enabled": False, "output_reserve": None}, "sync", "native_rejected"),
    ],
)
def test_decision_order_table(over, action, reason):
    decision = cp.decide_compaction(_req(**over))
    assert (decision.action, decision.reason) == (action, reason)


def test_decision_order_is_total_and_respects_priority():
    """Lower rows never override an earlier row (the priority order is part of the contract)."""
    rows = [
        ({"forced": True, "provider_overflow": True, "rejected": True, "in_flight": True}, "forced"),
        ({"provider_overflow": True, "rejected": True, "in_flight": True}, "provider_overflow"),
        ({"rejected": True, "in_flight": True}, "native_rejected"),
        ({"estimate": 1, "in_flight": True, "summary_named": True}, "below_local_threshold"),
        ({"in_flight": True, "summary_named": True}, "in_flight"),
        ({"summary_named": True}, "already_compacted"),
    ]
    for over, reason in rows:
        decision = cp.decide_compaction(_req(**over))
        assert decision.reason == reason, over


# --------------------------------------------------------------------------- memoisation


def test_decide_for_agent_memoises_on_full_decision_inputs(monkeypatch):
    agent = _policy_agent()
    calls = []
    real = cp.decide_compaction

    def counting(request):
        calls.append(request)
        return real(request)

    monkeypatch.setattr(cp, "decide_compaction", counting)
    messages = [{"role": "user", "content": "hi"}]
    first = cp.decide_for_agent(agent, estimate=150_000, messages=messages)
    second = cp.decide_for_agent(agent, estimate=150_000, messages=messages)
    assert first == second and len(calls) == 1, "same full input key must be a memo hit"

    # Every decision input is in the key: estimate, route/model, history, forced, payload.
    cp.decide_for_agent(agent, estimate=150_001, messages=messages)
    assert len(calls) == 2
    agent.model = "test/other-model"
    cp.decide_for_agent(agent, estimate=150_001, messages=messages)
    assert len(calls) == 3, "model switch must reassess"
    agent._route_visit = 1
    cp.decide_for_agent(agent, estimate=150_001, messages=messages)
    assert len(calls) == 4, "a new route visit must reassess"
    cp.decide_for_agent(agent, estimate=150_001, messages=messages + [{"role": "assistant", "content": "ok"}])
    assert len(calls) == 5, "history change must reassess"
    cp.decide_for_agent(agent, estimate=150_001, messages=messages, force=True)
    assert len(calls) == 6, "forced must reassess"
    payload = {"messages": [{"role": "user", "content": "hi"}], "context_management": [{"type": "compaction"}]}
    cp.decide_for_agent(agent, messages=messages, payload=payload)
    assert len(calls) == 7, "payload (native_enabled/estimate/reserve) change must reassess"
    cp.decide_for_agent(agent, messages=messages, payload=payload)
    assert len(calls) == 7, "identical payload must memo-hit again"


def test_model_switch_reassesses_at_site_level():
    agent = _site_agent()
    assert cp.decide_for_agent(agent, estimate=233_686, messages=HISTORY).action == "native"
    agent.provider, agent.base_url, agent.model = "openai", "https://api.openai.com/v1", "gpt-4o"
    decision = cp.decide_for_agent(agent, estimate=233_686, messages=HISTORY)
    assert decision.action == "background"
    # The memo must not keep the old route's native decision.
    assert cp.decide_for_agent(agent, estimate=233_686, messages=HISTORY) == decision


# --------------------------------------------------------------------------- reserve resolution


def test_resolve_output_reserve_never_turns_unknown_into_zero(monkeypatch):
    agent = _site_agent()
    monkeypatch.setattr("agent.models_dev.get_model_capabilities", lambda *_a, **_k: None)
    assert cp.resolve_output_reserve(agent) == (32_768, "max_tokens")

    agent.max_tokens = None
    agent.context_compressor.max_tokens = None
    assert cp.resolve_output_reserve(agent) == (None, "unknown")

    # A noted zero from the previous request is "the route sent no cap", not "reserve nothing".
    agent._noted_output_reserve = (None, 0)
    from agent.prepared_compaction import _output_cap_inputs

    agent._noted_output_reserve = (_output_cap_inputs(agent), 0)
    assert cp.resolve_output_reserve(agent) == (None, "unknown")

    # A positive noted reserve wins over max_tokens.
    agent._noted_output_reserve = (_output_cap_inputs(agent), 12_345)
    assert cp.resolve_output_reserve(agent) == (12_345, "noted_request")

    # The payload's own cap is authoritative for the final check.
    payload = {"messages": [], "max_tokens": 4_096}
    agent._requested_output_cap_from_api_kwargs = lambda part: 4_096 if isinstance(part, dict) else None
    assert cp.resolve_output_reserve(agent, payload) == (4_096, "payload")


# --------------------------------------------------------------------------- AC1


def test_ac1_continuous_replay_zero_sync_summaries_and_context_management():
    from tests.fixtures.compaction_scheduling import driver

    result = driver.run_scenario()
    observations = result["observations"]
    scenario = result["scenario"]
    assert scenario["anchored_after_tools"] == 233_686
    assert scenario["computed_local_threshold"] == 231_200
    assert scenario["computed_native_threshold"] == 223_008
    assert observations["post_tool_decision"] == "native"
    assert observations["pre_dispatch_decision"] == "native"
    assert observations["presend_decision"] == "native"
    assert observations["post_tool_sync_summaries"] == 0
    assert observations["pre_dispatch_sync_summaries"] == 0
    assert observations["sync_summaries_before_send"] == 0
    assert observations["outbound_context_management"] is True
    assert observations["outbound_compaction_threshold"] == 223_008


# --------------------------------------------------------------------------- AC2


def test_ac2_unknown_reserve_is_conservative_at_both_sites(monkeypatch):
    agent = _site_agent(
        api_mode="chat_completions", provider="test", base_url="https://example.test/v1",
        max_tokens=None, compressor_over={"max_tokens": None, "prepared_compaction": None},
    )
    monkeypatch.setattr("agent.models_dev.get_model_capabilities", lambda *_a, **_k: None)

    decision = cp.decide_for_agent(agent, estimate=233_686, messages=HISTORY)
    assert (decision.action, decision.reason) == ("sync", "unprovable_headroom")
    _post_tool(agent)
    assert agent._compress_context.call_count == 1
    _preflight_gate(agent)
    assert agent._compress_context.call_count == 2


def test_ac2_insufficient_reserve_and_native_rejection_fall_back_to_sync():
    # Reserve too large for the window.
    agent = _site_agent(max_tokens=65_536, compressor_over={"max_tokens": 65_536})
    decision = cp.decide_for_agent(agent, estimate=233_686, messages=HISTORY)
    assert (decision.action, decision.reason) == ("sync", "over_budget")
    _post_tool(agent)
    assert agent._compress_context.call_count == 1

    # Native rejected by the provider on this route.
    rejected = _site_agent(_native_compaction_rejected=True)
    decision = cp.decide_for_agent(rejected, estimate=233_686, messages=HISTORY)
    assert (decision.action, decision.reason) == ("sync", "native_rejected")
    _post_tool(rejected)
    assert rejected._compress_context.call_count == 1


def test_ac2_native_disabled_background_site_falls_back_to_sync_without_prepared_state():
    agent = _site_agent(
        api_mode="chat_completions", provider="openai", model="gpt-4o",
        base_url="https://api.openai.com/v1", compressor_over={"prepared_compaction": None},
    )
    decision = cp.decide_for_agent(agent, estimate=233_686, messages=HISTORY)
    assert decision.action == "background"
    _post_tool(agent)
    assert agent._compress_context.call_count == 1


def test_ac2_forced_escalation_bypasses_native_block_and_clears_flag():
    agent = _site_agent(_force_preflight_compaction=True)
    verdict = _preflight_gate(agent, blocked=True)
    assert verdict.action == "continue"
    assert agent._compress_context.call_count == 1
    assert agent._force_preflight_compaction is False
    assert agent._compress_context.call_args.kwargs.get("bypass_cooldown") is True


def test_ac2_provider_overflow_forces_sync_even_when_native_is_safe():
    agent = _site_agent()
    verdict = _preflight_gate(agent, overflow=True)
    assert verdict.action == "continue"
    assert agent._compress_context.call_count == 1
    assert agent._compress_context.call_args.kwargs.get("bypass_cooldown") is True


def test_ac2_in_flight_blocks_second_background_pass_but_sync_can_take_it():
    agent = _site_agent(
        api_mode="chat_completions", provider="test", base_url="https://example.test/v1",
        _compaction_in_flight=True, compressor_over={"prepared_compaction": None},
    )
    decision = cp.decide_for_agent(agent, estimate=233_686, messages=HISTORY)
    assert (decision.action, decision.reason) == ("none", "in_flight")
    state = PreparedCompaction()
    assert state._blocked(agent, agent.context_compressor, "tool-batch", tokens=233_686, messages=HISTORY) is True
    _post_tool(agent)
    # In flight is not "no work": the synchronous path takes/waits on the running pass.
    assert agent._compress_context.call_count == 1


def test_ac2_at_most_one_escalation_per_history_key():
    from agent.turn_api_request import (
        RequestCompactionNeeded, RequestOverBudgetTerminal, _maybe_require_presend_compaction,
        begin_forced_preflight,
    )

    agent = _site_agent(
        api_mode="chat_completions", provider="test", base_url="https://example.test/v1",
        compressor_over={"context_length": 20_000, "threshold_tokens": 10_000, "max_tokens": 10_000},
        max_tokens=10_000,
    )
    api_messages = [{"role": "user", "content": "x" * 60_000}]  # ~15k tokens, over threshold
    payload = {"messages": api_messages}

    with pytest.raises(RequestCompactionNeeded) as first:
        _maybe_require_presend_compaction(agent, api_messages, payload)
    assert first.value.decision.action == "sync"
    assert agent._compaction_escalated_key

    # Same history key: one escalation only, never a loop. Issue #180 B: the latch suppresses the
    # duplicate work, never the fit check — this payload is still over the window, so it is refused
    # with an explicit terminal instead of being returned for send.
    with pytest.raises(RequestOverBudgetTerminal) as second:
        _maybe_require_presend_compaction(agent, api_messages, payload)
    assert second.value.decision.action == "sync"

    # A different history may escalate once more.
    with pytest.raises(RequestCompactionNeeded):
        _maybe_require_presend_compaction(agent, api_messages + [{"role": "assistant", "content": "ok"}], payload)

    state = SimpleNamespace(_retry=SimpleNamespace(restart_with_compressed_messages=False))
    exc = RequestCompactionNeeded(cp.CompactionDecision("sync", "over_budget"), ("key",))
    begin_forced_preflight(agent, state, exc)
    assert agent._force_preflight_compaction is True
    assert state._retry.restart_with_compressed_messages is True


def test_ac2_background_does_not_block_dispatch_when_there_is_room():
    from agent.turn_api_request import _maybe_require_presend_compaction

    state = PreparedCompaction()
    state.maybe_prepare = MagicMock(return_value=None)
    agent = _site_agent(
        api_mode="chat_completions", provider="test", base_url="https://example.test/v1",
        compressor_over={"prepared_compaction": state},
    )
    decision = cp.decide_for_agent(agent, estimate=233_686, messages=HISTORY)
    assert (decision.action, decision.reason) == ("background", "background_room")

    _post_tool(agent)
    assert agent._compress_context.call_count == 0
    assert state.maybe_prepare.call_args.args[3] == "tool-batch"

    verdict = _preflight_gate(agent)
    assert verdict.action == "fallthrough"
    assert agent._compress_context.call_count == 0
    assert state.maybe_prepare.call_count == 2
    assert state.maybe_prepare.call_args.args[3] == "pre_dispatch"

    payload = {"messages": [{"role": "user", "content": "x" * 940_000}]}  # ~235k tokens, fits with reserve
    _maybe_require_presend_compaction(agent, payload["messages"], payload)
    assert state.maybe_prepare.call_count == 3
    assert agent._compress_context.call_count == 0


def test_ac2_presend_escalation_leaves_retry_loop_for_one_forced_preflight_pass(monkeypatch):
    """RequestCompactionNeeded must not spin the inner retry loop: it arms a preflight pass."""
    from dataclasses import dataclass

    from agent import conversation_loop as cl
    from agent.turn_api_request import RequestCompactionNeeded

    @dataclass
    class _Verdict:
        action: str = "fallthrough"

    def _noop(agent):
        return _Verdict()

    builds = []

    def _build(agent):
        builds.append(1)
        raise RequestCompactionNeeded(cp.CompactionDecision("sync", "over_budget"), ("history",))

    monkeypatch.setattr(cl, "nous_rate_limit_guard", _noop)
    monkeypatch.setattr(cl, "build_api_request", _build)
    monkeypatch.setattr(cl, "perform_api_call", _noop)
    monkeypatch.setattr(cl, "check_api_response", _noop)
    agent = SimpleNamespace(_force_preflight_compaction=False)
    state = SimpleNamespace(
        retry_count=0, max_retries=3,
        _retry=SimpleNamespace(restart_with_compressed_messages=False),
    )
    assert cl._run_api_retry_loop(agent, state) is None
    assert len(builds) == 1, "the escalation must leave the retry loop, not rebuild in it"
    assert agent._force_preflight_compaction is True
    assert state._retry.restart_with_compressed_messages is True


def test_ac2_gateway_hygiene_skips_detached_pass_when_native_owns_the_route(monkeypatch):
    import asyncio

    from gateway.run import GatewayRunner

    native_agent = _site_agent(session_id="gw-s1")
    chat_agent = _site_agent(
        api_mode="chat_completions", provider="test", base_url="https://example.test/v1",
        session_id="gw-s1", compressor_over={"context_length": 272_000, "threshold_tokens": 231_200},
    )
    hs = SimpleNamespace(
        model="gpt-5.6", provider="openai-codex", base_url="https://chatgpt.com/backend-api/codex",
        config_context_length=None, threshold_pct=0.85, hard_msg_limit=5000, compression_enabled=True,
        api_key="", data={},
    )
    session_entry = SimpleNamespace(session_id="gw-s1", last_prompt_tokens=233_686)
    history = list(MESSAGES_3)

    async def _ctx(*_a, **_k):
        return 272_000

    async def _inactive(*_a, **_k):
        return False

    monkeypatch.setattr("agent.model_metadata.get_model_context_length_async", _ctx)
    monkeypatch.setattr("gateway.run_turn_hygiene.compression_active_for_decision", _inactive)

    def _plan(agent):
        monkeypatch.setattr("gateway.run._cached_agent_for_hygiene", lambda *_a, **_k: agent)
        return asyncio.run(GatewayRunner._hmwa_hygiene_plan(
            SimpleNamespace(persistence=None, _HygienePlan=GatewayRunner._HygienePlan),
            hs, history, session_entry, "gw:1",
        ))

    assert _plan(native_agent).needs_compress is False, "native owns the route: no detached local pass"
    assert _plan(chat_agent).needs_compress is True, "no native branch: hygiene still compacts locally"


def test_ac2_prepared_blocked_is_driven_by_the_policy(monkeypatch):
    state = PreparedCompaction()
    messages = HISTORY
    known = _site_agent(
        api_mode="chat_completions", provider="openai", model="gpt-4o",
        base_url="https://api.openai.com/v1", max_tokens=10_000,
        compressor_over={"prepared_compaction": state},
    )
    # Known reserve with room -> a background pass may start (band floor respected).
    assert state._blocked(known, known.context_compressor, "tool-batch", tokens=233_686, messages=messages) is False
    # Explicit estimate above the band starts even when last_prompt_tokens lags below it.
    known.context_compressor.last_prompt_tokens = 1_000
    assert state._blocked(known, known.context_compressor, "tool-batch", tokens=233_686, messages=messages) is False
    # Below the band (local threshold override 0.88*threshold) -> blocked.
    assert state._blocked(known, known.context_compressor, "tool-batch", tokens=150_000, messages=messages) is True

    # Unknown reserve -> conservative: no background pass.
    unknown = _site_agent(
        api_mode="chat_completions", provider="test", base_url="https://example.test/v1",
        max_tokens=None, compressor_over={"prepared_compaction": state, "max_tokens": None},
    )
    monkeypatch.setattr("agent.models_dev.get_model_capabilities", lambda *_a, **_k: None)
    assert state._blocked(unknown, unknown.context_compressor, "tool-batch", tokens=233_686, messages=messages) is True

    # Native safe -> blocked (the server-side compaction owns the request).
    native = _site_agent(compressor_over={"prepared_compaction": state})
    assert state._blocked(native, native.context_compressor, "tool-batch", tokens=233_686, messages=messages) is True

    # In-flight flag -> blocked.
    in_flight = _site_agent(
        api_mode="chat_completions", provider="test", base_url="https://example.test/v1",
        _compaction_in_flight=True, compressor_over={"prepared_compaction": state},
    )
    assert state._blocked(in_flight, in_flight.context_compressor, "tool-batch", tokens=233_686, messages=messages) is True


# --------------------------------------------------------------------------- AC3 / #165


def _build_store_agent(db, session_id: str, *, compressor=None):
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
            quiet_mode=True, persistence=db, session_id=session_id,
            skip_context_files=True, skip_memory=True,
        )
    agent._compression_feasibility_checked = True
    agent.compression_in_place = True
    if compressor is not None:
        agent.context_compressor = compressor
    return agent


def _stub_compressor(compress_fn):
    compressor = MagicMock()
    compressor.compress.side_effect = compress_fn
    compressor.compression_count = 0
    compressor.last_prompt_tokens = 0
    compressor.last_completion_tokens = 0
    compressor._last_summary_error = None
    compressor._last_compress_aborted = False
    compressor._last_aux_model_failure_model = None
    compressor._last_aux_model_failure_error = None
    return compressor


def test_ac3_commit_adoption_resume_and_truthful_completion(tmp_path: Path):
    from agent.context_compressor import SUMMARY_PREFIX, _DB_PERSISTED_MARKER
    from agent.conversation_compression_adoption import adopt_committed_summary
    from agent.turn_iteration_prep import prepare_iteration
    from agent.compaction_policy import (
        cached_snapshot_predates_summary, commit_needs_adoption, get_compaction_commit,
        history_key_for, history_predates_latest_summary, reload_history_if_predates_summary,
    )

    db = storage_handle(tmp_path)
    sid = "AC3_COMMIT_ADOPTION"
    seed_session(db, sid, "cli")
    seed_messages(
        db, sid,
        {"role": "user", "content": "old question 1 " + ("history " * 400)},
        {"role": "assistant", "content": "old answer 1 " + ("answer " * 400)},
        {"role": "user", "content": "old question 2 " + ("history " * 400)},
        {"role": "assistant", "content": "old answer 2 " + ("answer " * 400)},
        {"role": "user", "content": "old question 3 " + ("history " * 400)},
        {"role": "assistant", "content": "old answer 3 " + ("answer " * 400)},
    )
    old_history = [
        message.as_openai_message()
        for message in db.messages.read_conversation(sid, ConversationRequest(repair_alternation=True))
    ]
    assert len(old_history) == 6

    compress_entered = threading.Event()
    release_compress = threading.Event()

    def _slow_compress(messages, **_kwargs):
        compress_entered.set()
        assert release_compress.wait(timeout=5.0)
        return [{
            "role": "user",
            "content": f"{SUMMARY_PREFIX}\nold history summarized",
            "_compressed_summary": True,
        }]

    background = _build_store_agent(db, sid, compressor=_stub_compressor(_slow_compress))
    background_result = {}

    def _run_background():
        background_result["result"] = background._compress_context(
            list(old_history), "sys", approx_tokens=120_000, trigger="gateway_hygiene",
        )

    worker = threading.Thread(target=_run_background, daemon=True)
    worker.start()
    assert compress_entered.wait(timeout=5.0), "background compaction never reached compress()"

    # Foreground turn: loaded the pre-compaction history, then tool results arrived and were
    # flushed while the background summary was still running.
    foreground = _build_store_agent(db, sid)
    foreground_messages = [
        message.as_openai_message()
        for message in db.messages.read_conversation(sid, ConversationRequest(repair_alternation=True))
    ]
    current_turn_user_idx = len(foreground_messages)
    foreground_messages.append({"role": "user", "content": "CURRENT TASK"})
    foreground._persist_user_message_idx = current_turn_user_idx
    foreground._flush_messages_to_session_db(foreground_messages, None)
    foreground_messages.append({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call_ac3",
            "type": "function",
            "function": {"name": "read_file", "arguments": "{\"path\": \"x\"}"},
        }],
    })
    foreground_messages.append({
        "role": "tool", "tool_call_id": "call_ac3", "tool_name": "read_file",
        "content": "TOOL RESULT PAYLOAD",
    })
    foreground._flush_messages_to_session_db(foreground_messages, None)
    foreground_messages.append({"role": "assistant", "content": "still thinking"})

    release_compress.set()
    worker.join(timeout=10.0)
    assert not worker.is_alive()
    assert background_result.get("result") is not None
    latest = db.messages.latest_active_summary(sid)
    assert latest is not None

    # The committed summary is named on the committing agent (truthful completion + record).
    commit = get_compaction_commit(background)
    assert commit is not None
    assert commit.session_id == sid
    assert commit.summary_row_id == int(latest.row_id)
    assert commit.summary_uid == latest.message_uid
    assert commit.trigger == "gateway_hygiene"
    assert commit.conversation_revision is not None
    assert commit.history_key_before == history_key_for(old_history)
    assert commit_needs_adoption(background, old_history) is True
    assert commit_needs_adoption(background, [
        {"role": "user", "content": "summary", "_row_id": int(latest.row_id), "message_uid": latest.message_uid},
    ]) is False

    # Next request: prepare_iteration adopts the committed summary plus every tail row once.
    result = prepare_iteration(
        foreground, messages=foreground_messages, api_call_count=1,
        user_message="CURRENT TASK", current_turn_user_idx=current_turn_user_idx,
    )
    adopted = result.messages
    assert "old history summarized" in str(adopted[0].get("content"))
    anchor = result.current_turn_user_idx
    tail = adopted[anchor:]
    roles = [m.get("role") for m in tail]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert "CURRENT TASK" in str(tail[0]["content"])
    assert tail[1]["tool_calls"][0]["id"] == "call_ac3"
    assert tail[2]["content"] == "TOOL RESULT PAYLOAD"
    assert tail[3]["content"] == "still thinking"
    assert not tail[3].get(_DB_PERSISTED_MARKER), "unflushed increment must stay unstamped"
    # Every tail message/tool result appears exactly once (alternation repair may merge an
    # adjacent user turn into the anchor row, never duplicate it).
    assert sum(1 for m in adopted if "CURRENT TASK" in str(m.get("content"))) == 1
    assert sum(1 for m in adopted if m.get("tool_call_id") == "call_ac3") == 1
    assert sum(1 for m in adopted if m.get("content") == "TOOL RESULT PAYLOAD") == 1
    assert sum(1 for m in adopted if m.get("content") == "still thinking") == 1
    assert not any(m.get("content") == "old answer 1 " + ("answer " * 400) for m in adopted)

    # A second adoption at the next boundary is a no-op.
    before = [dict(m) for m in adopted]
    again = prepare_iteration(
        foreground, messages=adopted, api_call_count=2,
        user_message="CURRENT TASK", current_turn_user_idx=result.current_turn_user_idx,
    )
    assert again.messages == before
    assert again.current_turn_user_idx == result.current_turn_user_idx

    # A commit recorded on this agent adopts even through the commit-record trigger.
    fresh = _build_store_agent(db, sid)
    fresh._compaction_commit = commit
    fresh_messages = list(old_history) + [{"role": "user", "content": "COMMIT PATH"}]
    fresh._persist_user_message_idx = len(old_history)
    commit_adoption = adopt_committed_summary(fresh, fresh_messages, len(old_history))
    assert commit_adoption is not None
    assert "old history summarized" in str(fresh_messages[0].get("content"))
    assert sum(1 for m in fresh_messages if m.get("content") == "COMMIT PATH") == 1
    assert adopt_committed_summary(fresh, fresh_messages, commit_adoption.current_turn_user_idx) is None

    # Resumed history: an older snapshot reloads the compacted transcript with the summary and
    # every durable tail row exactly once.
    resumed = _build_store_agent(db, sid)
    resumed._compaction_commit = commit
    stale_snapshot = list(old_history)
    assert history_predates_latest_summary(resumed, stale_snapshot) is True
    reloaded = reload_history_if_predates_summary(resumed, stale_snapshot)
    assert reloaded is not None
    assert "old history summarized" in str(reloaded[0].get("content"))
    task_index = next(
        index for index, message in enumerate(reloaded)
        if "CURRENT TASK" in str(message.get("content"))
    )
    assert reloaded[task_index]["role"] == "user"
    assert reloaded[task_index + 1]["tool_calls"][0]["id"] == "call_ac3"
    assert reloaded[task_index + 2]["role"] == "tool"
    assert reloaded[task_index + 2]["content"] == "TOOL RESULT PAYLOAD"
    assert sum(1 for m in reloaded if "CURRENT TASK" in str(m.get("content"))) == 1
    assert sum(1 for m in reloaded if m.get("tool_call_id") == "call_ac3") == 1
    assert sum(1 for m in reloaded if m.get("content") == "TOOL RESULT PAYLOAD") == 1
    assert not any(m.get("content") == "old answer 1 " + ("answer " * 400) for m in reloaded)
    assert not any(m.get("content") == "still thinking" for m in reloaded)
    assert history_predates_latest_summary(resumed, reloaded) is False
    assert reload_history_if_predates_summary(resumed, reloaded) is None
    assert cached_snapshot_predates_summary(resumed, stale_snapshot, reloaded) is True
    assert cached_snapshot_predates_summary(resumed, reloaded, reloaded) is False

    # Stale, lock-skipped and failed attempts emit no completion and name no commit.
    events = []
    stale_agent = _build_store_agent(db, sid)
    stale_agent.status_callback = lambda kind, text: events.append((kind, text))
    returned, _ = stale_agent._compress_context(
        list(old_history), "sys", approx_tokens=120_000, force=True, snapshot_is_current=lambda: False,
    )
    assert returned is stale_agent._session_messages or isinstance(returned, list)
    assert ("compacted", COMPACTION_DONE_STATUS) not in events
    assert get_compaction_commit(stale_agent) is None

    skip_agent = _build_store_agent(db, sid)
    skip_events = []
    skip_agent.status_callback = lambda kind, text: skip_events.append((kind, text))
    assert db.coordination.try_acquire_compression_lock(session_id=sid, holder="winner", ttl_seconds=60)
    try:
        skip_agent._compress_context(list(old_history), "sys", approx_tokens=120_000)
    finally:
        db.coordination.release_compression_lock(session_id=sid, holder="winner")
    assert ("compacted", COMPACTION_DONE_STATUS) not in skip_events
    assert get_compaction_commit(skip_agent) is None

    fail_events = []
    failing = _build_store_agent(
        db, sid, compressor=_stub_compressor(lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom"))),
    )
    failing.status_callback = lambda kind, text: fail_events.append((kind, text))
    try:
        failing._compress_context(list(old_history), "sys", approx_tokens=120_000, force=True)
    except Exception:
        pass
    assert ("compacted", COMPACTION_DONE_STATUS) not in fail_events
    assert get_compaction_commit(failing) is None
