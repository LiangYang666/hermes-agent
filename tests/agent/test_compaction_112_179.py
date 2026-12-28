"""Failing-before reproductions for issue #179 on Hermes v1.1.2.

#179 remaining mechanisms:
1. A soft compression deferral carries a non-empty ``error`` and gateway settlement classifies
   any populated error as a failed turn (``admitted_turn_failed``).
2. Automatic post-tool pressure never selects the explicit native ``compaction_trigger``
   checkpoint request: ``compaction_trigger`` is reachable only through manual ``/compress``
   (``force=True`` and no focus).

Tests drive the real settlement helper and the real ``compress_context`` dispatch with a
controlled transport (recorded ``client.responses.create``), never a live provider.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.conversation_loop import _compression_deferred_result
from gateway.session_results import prepare_result


def _deferred_agent():
    return SimpleNamespace(
        session_id="sess-179-defer",
        _compression_skipped_due_to_lock="other-holder",
        _flush_status_buffer=lambda: None,
    )


def test_soft_deferral_settles_completed_not_failed():
    result = _compression_deferred_result(
        _deferred_agent(), [{"role": "user", "content": "retry me"}], 3,
    )
    row = {"payload": {"text": "retry me"}}
    outcome, stored = prepare_result(
        row, result.get("final_response") or "", "completed", {"result": result, "usage": {}},
    )
    assert outcome != "failed", (
        "a soft compression deferral (failed=False, compression_deferred=True) settled as "
        f"failed: outcome={outcome!r} result={result!r}"
    )
    assert stored["result"].get("failed") is False
    assert stored["result"].get("compression_deferred") is True


def test_soft_deferral_result_has_no_error_and_names_retry():
    result = _compression_deferred_result(
        _deferred_agent(), [{"role": "user", "content": "retry me"}], 0,
    )
    assert result["failed"] is False
    assert result["compression_deferred"] is True
    assert "error" not in result or not result.get("error"), (
        "settlement classifies any non-empty error as failed; a soft deferral must not "
        f"carry one: {result!r}"
    )
    assert result.get("retryable") is True, "soft deferral must tell the caller it is retryable"
    copy = str(result.get("final_response") or "").lower()
    assert "retry" in copy


def _checkpoint_agent(*, responses_create):
    from agent.context_compressor import ContextCompressor
    from agent.transports.codex import ResponsesApiTransport

    model = "gpt-6.3-astra"
    provider = "openai-codex"
    base_url = "https://chatgpt.com/backend-api/codex"
    api_mode = "codex_responses"
    compressor = ContextCompressor(
        model=model, provider=provider, base_url=base_url, api_mode=api_mode, quiet_mode=True,
    )
    compressor.context_length = 272_000
    compressor.threshold_tokens = 231_200
    compressor.max_tokens = 16_000
    client = SimpleNamespace(responses=SimpleNamespace(create=responses_create))
    return SimpleNamespace(
        model=model, provider=provider, base_url=base_url, api_mode=api_mode,
        codex_responses_native_compaction="auto", codex_responses_compact_threshold=None,
        compression_enabled=True, compression_checkpoint_required=False, compression_in_place=True,
        context_compressor=compressor, client=client, tools=None,
        session_id="sess-179-checkpoint", max_tokens=16_000,
        _cached_system_prompt="You are helpful.",
        _codex_reasoning_replay_enabled=True,
        _get_transport=lambda: ResponsesApiTransport(),
        _resolved_api_call_timeout=lambda: 30.0,
        _emit_warning=lambda *_a, **_k: None,
        _emit_status=lambda *_a, **_k: None,
        _session_db=None, _todo_store=SimpleNamespace(format_for_injection=lambda: "", has_items=lambda: False),
        _memory_manager=None,
        _compression_feasibility_checked=True, _retain_seeded_system_prompt=True,
        _invalidate_system_prompt=lambda: None,
        _build_system_prompt=lambda **_kw: "You are helpful.",
        _clear_preflight_cache=lambda: None,
        _notify_context_engine_compression=lambda *_a, **_k: None,
        _is_using_custom_context_engine=False,
        _ephemeral_system_prompt=None,
        _prompt_builder_snapshot=None,
        commit_memory_session=lambda *_a, **_kw: None,
        _db_message_count=0, _last_flushed_message_count=0,
    )


def test_automatic_pressure_uses_explicit_native_checkpoint_before_local_summary():
    """Ordinary inference cannot fit the window, but an explicit ``compaction_trigger``
    checkpoint request (after bounding the oversized tool result) fits: the automatic
    path must send one checkpoint request instead of burning a blocking local summary."""
    from agent.conversation_compression import compress_context

    captured: list[dict] = []

    def fake_create(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(
            status="completed",
            output=[SimpleNamespace(type="compaction", id="cmp_179_auto", encrypted_content="enc_179_auto")],
        )

    agent = _checkpoint_agent(responses_create=fake_create)
    local_calls: list = []

    def fake_local_compress(msgs, **_kw):
        local_calls.append(msgs)
        return [{"role": "user", "content": "[CONTEXT COMPACTION] LOCAL"}]

    agent.context_compressor.compress = fake_local_compress
    oversized_tool = "HEAD " + ("x" * 1_067_000) + " TAIL"
    messages = [
        {"role": "user", "content": "Start the work."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_179", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "call_179", "tool_name": "read_file", "content": oversized_tool},
        {"role": "user", "content": "Continue with the large task."},
    ]

    compacted, _prompt = compress_context(
        agent, messages, "You are helpful.", approx_tokens=267_000, trigger="post_tool", force=False,
    )

    assert len(captured) == 1, (
        "automatic pressure did not send an explicit native checkpoint request: "
        f"checkpoint_calls={len(captured)} local_calls={len(local_calls)}"
    )
    sent = captured[0]
    sent_input = sent.get("input") or (sent.get("extra_body") or {}).get("input") or []
    assert sent_input and sent_input[-1] == {"type": "compaction_trigger"}, (
        f"checkpoint request missing compaction_trigger tail: {sent_input[-1:]!r}"
    )
    assert not any(isinstance(m, dict) and m.get("role") == "tool" and "x" * 5000 in str(m.get("content"))
                   for m in sent_input), "checkpoint request must carry a bounded tool result"
    assert local_calls == [], "a blocking local text summary ran despite a safe explicit checkpoint"
    items = [item for message in compacted for item in (message.get("codex_reasoning_items") or [])]
    assert any(item.get("type") == "compaction" and item.get("encrypted_content") == "enc_179_auto"
               for item in items), "the returned checkpoint was not adopted into the transcript"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"force": False, "focus_topic": "focus on one file"},
        {"force": True, "focus_topic": "focus on one file"},
    ],
)
def test_focused_summary_never_uses_explicit_native_checkpoint(kwargs):
    """Existing behavior control: a focused summary stays local."""
    from agent.compaction.native_compaction import try_native_manual_compaction

    called = False

    def fake_create(**_kwargs):
        nonlocal called
        called = True
        return SimpleNamespace(output=[])

    agent = _checkpoint_agent(responses_create=fake_create)
    assert try_native_manual_compaction(
        agent,
        [{"role": "user", "content": "focus me"}, {"role": "assistant", "content": "ok"}],
        system_message="You are helpful.", **kwargs,
    ) is None
    assert called is False
