"""#168: native Responses compaction gets the first shot when the next request is safe.

Covers the eligibility/safety helper and both decision sites (post-tool and preflight):
- non-native routes, disabled/rejected native, checkpoint gate, below native threshold,
  unknown window and unsafe next requests all fall back to local compression;
- a proven-safe native-eligible next request skips local llm_summary;
- output reserve and the extra headroom are part of the safety margin.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.native_compaction import (
    NATIVE_SAFE_SEND_HEADROOM_TOKENS, native_compaction_safe_for_next_request,
)
from agent.turn_preflight import compress_after_tool_results


def _codex_agent(**over):
    compressor = SimpleNamespace(
        threshold_tokens=231_200, context_length=272_000, max_tokens=None,
        last_prompt_tokens=240_000, awaiting_real_usage_after_compression=False,
        should_compress=lambda tokens: tokens >= 231_200,
        should_compress_info=lambda tokens, **kw: (tokens >= 231_200, None),
        protect_first_n=3, protect_last_n=20,
    )
    agent = SimpleNamespace(
        api_mode="codex_responses", provider="openai-codex", model="gpt-5.6",
        base_url="https://chatgpt.com/backend-api/codex",
        _base_url_hostname="chatgpt.com", _base_url_lower="https://chatgpt.com/backend-api/codex",
        codex_responses_native_compaction=True, codex_responses_compact_threshold=None,
        compression_enabled=True, compression_checkpoint_required=False,
        _native_compaction_rejected=False, _codex_reasoning_replay_enabled=True,
        context_compressor=compressor, tools=None, max_tokens=24_000, session_id="s1",
        _clear_context_overflow_warn=lambda: None,
        _safe_print=lambda *_a: None,
        _compress_context=MagicMock(return_value=([{"role": "user", "content": "compressed"}], "system")),
        _persist_user_message_idx=0, _current_turn_message_uid=None,
        _deferred_prepared_pass=None,
    )
    for key, value in over.items():
        if key == "compressor_over":
            for k, v in value.items():
                setattr(compressor, k, v)
        else:
            setattr(agent, key, value)
    return agent


_HISTORY = [{"role": "user", "content": "hello"}]


def test_safe_native_request_prefers_native():
    agent = _codex_agent()
    assert native_compaction_safe_for_next_request(agent, request_tokens=240_016, messages=_HISTORY)


def test_unsafe_next_request_falls_back_to_local():
    agent = _codex_agent(compressor_over={"context_length": 244_000})
    assert not native_compaction_safe_for_next_request(agent, request_tokens=240_016, messages=_HISTORY)


def test_output_reserve_counts_toward_safety():
    agent = _codex_agent(compressor_over={"max_tokens": 65_536})
    assert not native_compaction_safe_for_next_request(agent, request_tokens=240_016, messages=_HISTORY)
    agent = _codex_agent(max_tokens=65_536)
    assert not native_compaction_safe_for_next_request(agent, request_tokens=240_016, messages=_HISTORY)


def test_exact_boundary_includes_headroom():
    est = 240_016
    reserve = 32_000
    window = est + reserve + NATIVE_SAFE_SEND_HEADROOM_TOKENS
    agent = _codex_agent(compressor_over={"context_length": window, "max_tokens": reserve})
    assert native_compaction_safe_for_next_request(agent, request_tokens=est, messages=_HISTORY)
    agent = _codex_agent(compressor_over={"context_length": window - 1, "max_tokens": reserve})
    assert not native_compaction_safe_for_next_request(agent, request_tokens=est, messages=_HISTORY)


def test_non_native_routes_and_disabled_native_fall_back():
    assert not native_compaction_safe_for_next_request(
        _codex_agent(api_mode="chat_completions"), request_tokens=240_016, messages=_HISTORY)
    assert not native_compaction_safe_for_next_request(
        _codex_agent(codex_responses_native_compaction=False), request_tokens=240_016, messages=_HISTORY)
    assert not native_compaction_safe_for_next_request(
        _codex_agent(_native_compaction_rejected=True), request_tokens=240_016, messages=_HISTORY)
    assert not native_compaction_safe_for_next_request(
        _codex_agent(compression_checkpoint_required=True), request_tokens=240_016, messages=_HISTORY)
    assert not native_compaction_safe_for_next_request(
        _codex_agent(provider="openai", base_url="https://api.openai.com/v1", model="gpt-4o"),
        request_tokens=240_016, messages=_HISTORY)


def test_below_native_threshold_and_unknown_window_fail_closed():
    # Explicit threshold above the estimate: the server would not compact this request.
    agent = _codex_agent(codex_responses_compact_threshold=245_000,
                         compressor_over={"threshold_tokens": 250_000})
    assert not native_compaction_safe_for_next_request(agent, request_tokens=240_016, messages=_HISTORY)
    assert not native_compaction_safe_for_next_request(
        _codex_agent(compressor_over={"context_length": None}), request_tokens=240_016, messages=_HISTORY)
    assert not native_compaction_safe_for_next_request(_codex_agent(), request_tokens=None, messages=None)


def test_unknown_output_reserve_is_not_treated_as_zero():
    # #178: an unknown reserve must never degrade to "reserves nothing"; the policy fails
    # closed to local recovery unless the budget is provably known.
    agent = _codex_agent(max_tokens=None)
    with patch("agent.models_dev.get_model_capabilities", return_value=None):
        assert not native_compaction_safe_for_next_request(
            agent, request_tokens=240_016, messages=_HISTORY)


def test_messages_estimate_used_when_no_request_tokens():
    agent = _codex_agent()
    with patch("agent.codex_responses_adapter.estimate_native_responses_preflight_tokens", return_value=230_000):
        assert native_compaction_safe_for_next_request(agent, messages=_HISTORY)
    with patch("agent.codex_responses_adapter.estimate_native_responses_preflight_tokens", return_value=220_000):
        assert not native_compaction_safe_for_next_request(agent, messages=_HISTORY)


def _post_tool(agent):
    with (
        patch("agent.turn_preflight.ensure_compression_feasibility_checked"),
        patch("agent.turn_preflight.defer_for_running_prepared", return_value=False),
        patch("agent.turn_preflight.conversation_history_after_compression", return_value=[]),
        patch("agent.conversation_loop._should_skip_model_call_for_reference_handoff", return_value=False),
    ):
        return compress_after_tool_results(
            agent, messages=list(_HISTORY), system_message="sys", user_message="hi",
            active_system_prompt="sys", conversation_history=[], compression_attempts=0,
            max_compression_attempts=3, effective_task_id="t", final_response="", turn_exit_reason=None,
            current_turn_user_idx=0,
        )


def test_post_tool_defers_local_summary_to_safe_native_compaction():
    agent = _codex_agent()
    verdict = _post_tool(agent)
    assert verdict.messages == _HISTORY
    assert agent._compress_context.call_count == 0


def test_post_tool_local_fallback_when_native_unsafe_or_unavailable():
    for agent in (
        _codex_agent(compressor_over={"context_length": 244_000}),
        _codex_agent(codex_responses_native_compaction=False),
        _codex_agent(api_mode="chat_completions"),
        _codex_agent(compression_checkpoint_required=True),
    ):
        _post_tool(agent)
        assert agent._compress_context.call_count == 1


def _preflight(agent):
    from agent.turn_context_compaction import _preflight_compression
    out = SimpleNamespace(messages=list(_HISTORY), active_system_prompt="sys",
                          conversation_history=[], current_turn_user_idx=0, compressed=False)
    calls = []
    with (
        patch("agent.turn_context._review_fork_first_request_pending", return_value=False),
        patch("agent.turn_context._should_run_preflight_estimate", return_value=True),
        patch("agent.turn_context._preflight_request_tokens", return_value=240_000),
        patch("agent.conversation_loop._maybe_grow_local_window", return_value=None),
        patch("agent.turn_context_compaction._run_preflight_passes",
              side_effect=lambda *a, **k: calls.append(1)),
        patch("agent.turn_context_compaction._engine_preflight_maintenance",
              side_effect=lambda *a, **k: calls.append("engine")),
    ):
        _preflight_compression(agent, out, "sys", "hi", "t")
    return calls


def test_preflight_defers_local_summary_to_safe_native_compaction():
    assert _preflight(_codex_agent()) == []


def test_preflight_local_fallback_when_native_unsafe_or_unavailable():
    assert _preflight(_codex_agent(compressor_over={"context_length": 244_000})) == [1]
    assert _preflight(_codex_agent(codex_responses_native_compaction=False)) == [1]
