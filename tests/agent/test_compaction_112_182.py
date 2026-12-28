"""Failing-before reproductions for issue #182 (safe GPT native compaction priority over an
already-running text summary) on Hermes v1.1.2.

#182 removes the ambiguity in #179/#180: compatibility alone must not give an unfinished text
summary priority. The distinguishing test is whether a safe native request can proceed
**before the text worker is released** (extending the timeout does not pass).

v1.1.2 still calls ``defer_for_running_prepared`` / ``PreparedCompaction._await`` and has no
automatic ``compaction_trigger`` path, so an over-window post-tool decision waits for the
blocked text worker and/or burns a blocking local summary instead of dispatching a safe
explicit native checkpoint.

Tests use the real ``PreparedCompaction`` worker gate, the real ``compress_after_tool_results``
decision and the real ``compress_context`` dispatch with a controlled transport.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from agent.compaction.prepared_compaction import PreparedCompaction
from agent.compaction.turn.preflight_flow import TurnCompactionGuard, compress_after_tool_results
from agent.conversation_compression import compress_context
from agent.transports.codex import ResponsesApiTransport


def _make_agent(*, responses_create, messages):
    from agent.context_compressor import ContextCompressor

    model = "gpt-6.3-astra"
    provider = "openai-codex"
    base_url = "https://chatgpt.com/backend-api/codex"
    compressor = ContextCompressor(
        model=model, provider=provider, base_url=base_url, api_mode="codex_responses", quiet_mode=True,
    )
    compressor.context_length = 272_000
    compressor.threshold_tokens = 231_200
    compressor.max_tokens = 16_000
    compressor._session_id = "sess-182"
    compressor.prepared_compaction = PreparedCompaction()
    client = SimpleNamespace(responses=SimpleNamespace(create=responses_create))
    return SimpleNamespace(
        model=model, provider=provider, base_url=base_url, api_mode="codex_responses",
        codex_responses_native_compaction="auto", codex_responses_compact_threshold=None,
        compression_enabled=True, compression_checkpoint_required=False, compression_in_place=True,
        context_compressor=compressor, client=client, tools=None,
        session_id="sess-182", max_tokens=16_000,
        _cached_system_prompt="You are helpful.",
        _codex_reasoning_replay_enabled=True,
        _get_transport=lambda: ResponsesApiTransport(),
        _resolved_api_call_timeout=lambda: 30.0,
        _emit_warning=lambda *_a, **_k: None,
        _emit_status=lambda *_a, **_k: None,
        _safe_print=lambda *_a, **_k: None,
        _warn_context_overflow_blocked=lambda *_a, **_k: None,
        _persist_session=lambda *_a, **_k: None,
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
        _request_pressure_anchored=True,
        _deferred_prepared_pass=None,
        _interrupt_requested=False,
        platform="cli",
        _clear_context_overflow_warn=lambda: None,
        iteration_budget=SimpleNamespace(refund=lambda: None),
        _api_call_count=1,
        _persist_user_message_idx=0,
        _current_turn_message_uid=None,
        _started_at=time.monotonic(),
    )


def _messages(*, tool_chars=1_067_000):
    return [
        {"role": "user", "content": "earlier question one"},
        {"role": "assistant", "content": "earlier answer one"},
        {"role": "user", "content": "earlier question two"},
        {"role": "assistant", "content": "earlier answer two"},
        {"role": "user", "content": "Start the work."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_182", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "call_182", "tool_name": "read_file",
         "content": "HEAD " + ("x" * tool_chars) + " TAIL"},
        {"role": "user", "content": "Continue with the large task."},
    ]


def _blocked_pending(agent, gate: threading.Event):
    """Install a real PreparedCompaction pass blocked on *gate* for this agent's history."""
    from tests.agent.test_prepared_compaction_defer import _make_pending

    cc = agent.context_compressor
    msgs = _messages()
    pending, thread = _make_pending(cc, msgs, agent.session_id, release=gate)
    return pending, thread, msgs


def _short_clock(monkeypatch):
    """Controlled clock: any foreground wait for the text pass expires quickly, so neither
    test can hang and a waiting implementation is visibly distinguished from dispatching."""
    import agent.auxiliary_client as aux

    monkeypatch.setattr(aux, "_effective_aux_timeout", lambda *_a, **_k: 0.05)
    monkeypatch.setattr(aux, "_current_aux_stream_deadline", lambda: None)


def _run_post_tool(agent, msgs, *, monkeypatch):
    from unittest.mock import patch

    from agent.compaction.turn import preflight_flow as pf

    summary_calls: list = []

    def fake_generate(turns, focus_topic=None, **_kw):
        summary_calls.append(turns)
        return agent.context_compressor._with_summary_prefix("LOCAL SUMMARY")

    monkeypatch.setattr(agent.context_compressor, "_generate_summary", fake_generate)
    agent.context_compressor.last_prompt_tokens = 267_000  # over window - reserve

    def _delegate(messages, system_message, **kw):
        return compress_context(agent, messages, system_message, **kw)

    agent._compress_context = _delegate

    with (
        patch("agent.compaction._feasibility.ensure_compression_feasibility_checked"),
        patch.object(pf, "_project_instead_of_summary", lambda *a, **k: a[2] if len(a) > 2 else msgs),
        patch("agent.conversation_loop._should_skip_model_call_for_reference_handoff", return_value=False),
    ):
        verdict = compress_after_tool_results(
            agent, messages=list(msgs), system_message="You are helpful.", user_message="run tool",
            active_system_prompt="You are helpful.", conversation_history=list(msgs),
            compression_attempts=0, max_compression_attempts=3, final_response=None,
            turn_exit_reason=None, current_turn_user_idx=len(msgs) - 1,
            turn_compaction_guard=TurnCompactionGuard(), effective_task_id="t-182",
        )
    return verdict, summary_calls


def test_explicit_native_checkpoint_dispatches_before_text_worker_release(monkeypatch, tmp_path):
    """#182 §5: ordinary inference unsafe, explicit trigger supported and independently safe,
    text worker held beyond the wait deadline -> before releasing the worker the turn must
    observe one ``compaction_trigger`` request, zero blocking text summaries, one adoption."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(parents=True, exist_ok=True)
    _short_clock(monkeypatch)

    captured: list[dict] = []

    def fake_create(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(
            status="completed",
            output=[SimpleNamespace(type="compaction", id="cmp_182", encrypted_content="enc_182")],
        )

    agent = _make_agent(responses_create=fake_create, messages=_messages())
    gate = threading.Event()
    _pending, thread, msgs = _blocked_pending(agent, gate)
    started = time.monotonic()
    try:
        verdict, summary_calls = _run_post_tool(agent, msgs, monkeypatch=monkeypatch)
        elapsed = time.monotonic() - started
        assert len(captured) == 1, (
            "the explicit native checkpoint did not dispatch before the text worker was "
            f"released: checkpoint_calls={len(captured)} local_summaries={len(summary_calls)}"
        )
        sent = captured[0]
        sent_input = sent.get("input") or (sent.get("extra_body") or {}).get("input") or []
        assert sent_input and sent_input[-1] == {"type": "compaction_trigger"}
        assert summary_calls == [], "a blocking text summary ran although a safe checkpoint fit"
        assert elapsed < 3.0, "the turn waited on the blocked text worker instead of dispatching"
        assert pending.done.is_set() is False and pending.cancelled.is_set() is False, (
            "the text worker was cancelled/closed merely because the foreground wait ended"
        )
        items = [item for m in verdict.messages for item in (m.get("codex_reasoning_items") or [])]
        assert any(item.get("type") == "compaction" and item.get("encrypted_content") == "enc_182"
                   for item in items), "the returned checkpoint was not adopted into the transcript"
    finally:
        gate.set()
        thread.join(timeout=5.0)


def test_inline_safe_native_control_does_not_wait_on_worker(monkeypatch, tmp_path):
    """Control: when ordinary inference itself is safe with native context_management, the
    post-tool check must not run a sync summary, must not request a checkpoint and must not
    block on the running text worker."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(parents=True, exist_ok=True)
    captured: list[dict] = []

    def fake_create(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(output=[])

    agent = _make_agent(responses_create=fake_create, messages=_messages())
    gate = threading.Event()
    _pending, thread, msgs = _blocked_pending(agent, gate)
    started = time.monotonic()
    try:
        monkeypatch.setattr(agent.context_compressor, "last_prompt_tokens", 240_016)
        from unittest.mock import patch

        from agent.compaction.turn import preflight_flow as pf

        summary_calls: list = []
        agent.context_compressor._generate_summary = lambda *a, **k: summary_calls.append(1) or "LOCAL"
        agent._compress_context = lambda *a, **k: summary_calls.append("compress") or (msgs, "sys")

        with (
            patch("agent.compaction._feasibility.ensure_compression_feasibility_checked"),
            patch.object(pf, "_project_instead_of_summary", lambda *a, **k: msgs),
            patch("agent.conversation_loop._should_skip_model_call_for_reference_handoff", return_value=False),
        ):
            verdict = compress_after_tool_results(
                agent, messages=list(msgs), system_message="You are helpful.", user_message="run tool",
                active_system_prompt="You are helpful.", conversation_history=list(msgs),
                compression_attempts=0, max_compression_attempts=3, final_response=None,
                turn_exit_reason=None, current_turn_user_idx=len(msgs) - 1,
                turn_compaction_guard=TurnCompactionGuard(), effective_task_id="t-182-ctl",
            )
        elapsed = time.monotonic() - started
    finally:
        gate.set()
        thread.join(timeout=5.0)

    assert verdict.compression_attempts == 0
    assert summary_calls == [], f"inline-safe request ran a summary: {summary_calls}"
    assert captured == [], "inline-safe request should use context_management, not a checkpoint request"
    assert elapsed < 2.0, "inline-safe request waited on the background text worker"


def test_late_text_worker_cannot_overwrite_a_newer_context(monkeypatch, tmp_path):
    """Control: a prepared pass planned over an older prefix cannot splice after the live
    history changed (later tool result appended); releasing it late is a harmless miss."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(parents=True, exist_ok=True)
    agent = _make_agent(responses_create=lambda **_k: SimpleNamespace(output=[]), messages=_messages())
    gate = threading.Event()
    _pending, thread, msgs = _blocked_pending(agent, gate)
    try:
        gate.set()
        thread.join(timeout=5.0)
        cc = agent.context_compressor
        working, _pruned, start, end = cc._plan_compaction_window(msgs)
        assert end > start
        changed = list(working)
        changed[start] = {**changed[start], "content": "REWRITTEN BY NEWER CONTEXT"}
        taken = cc.prepared_compaction.take(
            changed, agent.session_id, start, eligible=True,
        )
        assert taken is None, "a stale prepared candidate spliced over a rewritten window"
    finally:
        gate.set()


def test_unsupported_route_never_sends_a_checkpoint(monkeypatch, tmp_path):
    """Negative control: a non-Codex route keeps the local fallback and never sends an
    explicit native checkpoint request."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(parents=True, exist_ok=True)
    called: list = []

    def fake_create(**kwargs):
        called.append(kwargs)
        return SimpleNamespace(output=[])

    agent = _make_agent(responses_create=fake_create, messages=_messages())
    agent.api_mode = "chat_completions"
    agent.provider = "openrouter"
    agent.base_url = "https://openrouter.ai/api/v1"
    local_calls: list = []
    agent.context_compressor.compress = lambda msgs, **_kw: local_calls.append(msgs) or msgs

    compress_context(agent, _messages(), "You are helpful.", approx_tokens=267_000,
                     trigger="post_tool", force=False)
    assert called == [], "unsupported route sent a compaction_trigger request"
    assert len(local_calls) == 1, "unsupported route must keep the local fallback"
