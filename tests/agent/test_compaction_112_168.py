"""Failing-before reproductions for issue #168 on Hermes v1.1.2.

#168 asks that a native-capable Codex Responses route gets the server-side ``context_management``
chance before a blocking local text summary starts — while keeping local fallback when native is
unavailable, rejected or has no proven headroom.

On v1.1.2 the only native/local ordering is a static 8,192-token threshold gap
(``native_compaction.py:29,123-140``); the preflight and post-tool decision sites never test
whether the next outbound request is actually safe with native context management. A tool
batch that crosses both thresholds therefore starts a synchronous local summary immediately.

These tests drive the real ``compress_after_tool_results`` and ``run_preflight_compression``
decision points with a fake agent and a recording ``_compress_context`` (zero provider I/O).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.compaction.turn.preflight_flow import (
    PreflightGateVerdict,
    TurnCompactionGuard,
    compress_after_tool_results,
    run_preflight_compression,
)

WINDOW = 272_000
THRESHOLD = 231_200
RESERVE = 16_000
ESTIMATE = 240_016


def _native_route_agent(*, reserve=RESERVE, estimate=ESTIMATE) -> SimpleNamespace:
    compressor = SimpleNamespace(
        threshold_tokens=THRESHOLD,
        context_length=WINDOW,
        max_tokens=reserve,
        last_prompt_tokens=estimate,
        last_real_prompt_tokens=estimate,
        awaiting_real_usage_after_compression=False,
        should_compress=lambda tokens, **_kw: tokens >= THRESHOLD,
        should_compress_info=lambda tokens, **_kw: (tokens >= THRESHOLD, None),
        should_defer_preflight_to_real_usage=lambda _tokens: False,
        protect_first_n=3,
        protect_last_n=20,
        get_active_compression_failure_cooldown=lambda: None,
        prepared_compaction=None,
        _fallback_compression_streak=0,
        _refill_watch=None,
        _summary_failure_cooldown_until=0.0,
    )
    agent = SimpleNamespace(
        api_mode="codex_responses",
        provider="openai-codex",
        base_url="https://chatgpt.com/backend-api/codex",
        model="gpt-5.6",
        codex_responses_native_compaction="auto",
        codex_responses_compact_threshold=None,
        compression_enabled=True,
        compression_checkpoint_required=False,
        _native_compaction_rejected=False,
        _codex_reasoning_replay_enabled=True,
        runtime_capabilities={"native_compaction": True},
        capabilities={},
        context_compressor=compressor,
        tools=None,
        max_tokens=reserve,
        session_id="sess-168",
        _request_pressure_anchored=True,
        _usage_anchor=None,
        _deferred_prepared_pass=None,
        _interrupt_requested=False,
        platform="cli",
        _clear_context_overflow_warn=lambda: None,
        _safe_print=lambda *_a, **_kw: None,
        _emit_status=lambda *_a, **_kw: None,
        _emit_diagnostic_status=lambda *_a, **_kw: None,
        _emit_warning=lambda *_a, **_kw: None,
        _warn_context_overflow_blocked=lambda *_a, **_kw: None,
        _persist_session=lambda *_a, **_kw: None,
        _compress_context=MagicMock(
            return_value=([{"role": "user", "content": "LOCAL SUMMARY"}], "sys")
        ),
        _last_compression_outcome=None,
        iteration_budget=SimpleNamespace(refund=MagicMock()),
        _api_call_count=1,
        _current_turn_message_uid=None,
        _persist_user_message_idx=0,
    )
    return agent


def _post_tool(agent, messages):
    with (
        patch("agent.compaction._feasibility.ensure_compression_feasibility_checked"),
        patch("agent.conversation_loop._should_skip_model_call_for_reference_handoff", return_value=False),
    ):
        return compress_after_tool_results(
            agent, messages=list(messages), system_message="sys", user_message="go on",
            active_system_prompt="sys", conversation_history=list(messages),
            compression_attempts=0, max_compression_attempts=3,
            final_response=None, turn_exit_reason=None, current_turn_user_idx=0,
            turn_compaction_guard=TurnCompactionGuard(), effective_task_id="t-168",
        )


def _preflight(agent, messages, pressure=ESTIMATE):
    v = PreflightGateVerdict(
        action="fallthrough", pending_moa_prepared_request=None, messages=list(messages),
        active_system_prompt="sys", conversation_history=list(messages), api_call_count=1,
        compression_attempts=0, final_response=None, failed=False, _turn_exit_reason=None,
        _compression_timeout_exhausted=False, _preflight_compression_blocked=False,
        _provider_overflow_recovery_pending=False, _last_preflight_pressure=None,
    )
    with (
        patch("agent.compaction._feasibility.ensure_compression_feasibility_checked"),
        patch("agent.conversation_loop._maybe_grow_local_window", return_value=None),
        patch("agent.conversation_loop._should_skip_model_call_for_reference_handoff", return_value=False),
    ):
        return run_preflight_compression(
            agent, v, compressor=agent.context_compressor, request_pressure_tokens=pressure,
            provider_overflow_preflight=False, defer_preflight=lambda _t: False,
            moa_prepared_request=None, system_message="sys", user_message="go on",
            max_compression_attempts=3, effective_task_id="t-168",
            turn_compaction_guard=TurnCompactionGuard(),
        )


def _messages():
    return [
        {"role": "user", "content": "start"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "tool_name": "read_file", "content": "x" * 400_000},
        {"role": "user", "content": "continue"},
    ]


def test_post_tool_native_safe_does_not_start_local_summary():
    agent = _native_route_agent()
    verdict = _post_tool(agent, _messages())
    assert agent._compress_context.call_count == 0, (
        "a tool batch on a native-capable route whose next request fits "
        f"(estimate={ESTIMATE} + reserve={RESERVE} + margin 4096 <= {WINDOW}) started a "
        "synchronous local summary instead of letting native context_management run"
    )
    assert verdict.compression_attempts == 0


def test_preflight_native_safe_does_not_start_local_summary():
    agent = _native_route_agent()
    v = _preflight(agent, _messages(), pressure=ESTIMATE)
    assert agent._compress_context.call_count == 0, (
        "pre-request check on a native-capable route whose next request fits started a "
        "synchronous local summary instead of leaving the request to native context_management"
    )
    assert v.action == "fallthrough"


def test_uncapped_native_route_is_inline_native_and_non_native_still_falls_back():
    """#192 P1: uncapped on a native route reserves 0 (server owns compaction); an uncapped
    non-native route still takes the conservative local fallback."""
    agent = _native_route_agent(reserve=None)
    agent.context_compressor.max_tokens = None
    verdict = _post_tool(agent, _messages())
    assert agent._compress_context.call_count == 0, (
        "an uncapped native-capable route must go inline_native (reserve=0), not local summary"
    )
    assert verdict.compression_attempts == 0

    non_native = _native_route_agent(reserve=None)
    non_native.context_compressor.max_tokens = None
    non_native.codex_responses_native_compaction = False
    _post_tool(non_native, _messages())
    assert non_native._compress_context.call_count == 1, (
        "an uncapped non-native route must keep the conservative local fallback"
    )


def test_native_disabled_route_keeps_local_fallback():
    agent = _native_route_agent()
    agent.codex_responses_native_compaction = False
    _post_tool(agent, _messages())
    assert agent._compress_context.call_count == 1
