"""Acceptance tests for issue hermes-studio #179 (native checkpoint recovery + structured status).

Covers, per the issue's §4 expected behavior and §5 acceptance:

A. Final pre-send precedence: the shared policy runs before the deferral guard; a request the
   policy can rescue gets one forced compaction instead of a soft defer; a soft deferral is never
   settled as failed by ``gateway.session_results.prepare_result``.
B. Explicit native checkpoint: when ordinary inference is unsafe but a smaller ``compaction_trigger``
   request is independently safe and supported, one checkpoint request is sent (subscription-shaped
   Responses route, no standalone ``/responses/compact``), oversized tool results are bounded with
   call/result pairing kept, the checkpoint is validated/adopted, and every unsupported/rejected/
   empty/timeout/too-large/unknown-reserve/route-switch case falls back to the local summary.
C. Overlap-aware prepared compaction: compatible prefix work is reused, identical history never
   starts a duplicate pass, a stale revision cannot overwrite a newer context, and later tool
   results survive exactly once.
D. Bounded: waits/retries bound; deferred turn names what ran, retained input and retry.
E. Structured status wire shape: ``_meta.hermes.statusKind == "compaction"`` and the exact
   ``_meta.hermes.compaction`` object, phases emitted by real code paths.
"""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from agent import compaction_status as cs
from agent.compaction_status import CompactionStatus
from agent.compression_lock_attestation import DeferredSession, deferred_session
from agent.native_manual_compaction import (
    automatic_native_checkpoint_eligible,
    bound_tool_results,
    try_native_manual_compaction,
    wrap_compress_with_native_manual,
)

COMPACTION_KEYS = [
    "id", "phase", "method", "fallbackReason", "elapsedMs", "adopted", "retained", "retryable",
]


# --------------------------------------------------------------------------- helpers


def _status_agent():
    """An agent object whose ``_emit_status_kind`` mirrors the real status-output path."""
    events: list[dict[str, Any]] = []

    class _Agent:
        session_id = "status-session"

        def _emit_status_kind(self, kind, message, *, origin, extra=None):
            events.append({"kind": kind, "message": message, "origin": origin, **(extra or {})})

    agent = _Agent()
    agent.events = events
    return agent


def _checkpoint_agent(
    *, window: int = 272_000, reserve: int | None = 16_000, max_tokens: int | None = 16_000,
    responses_create=None, model: str = "gpt-6.3-astra", provider: str = "openai-codex",
    base_url: str = "https://chatgpt.com/backend-api/codex", api_mode: str = "codex_responses",
    tools=None,
):
    from agent.context_compressor import ContextCompressor

    compressor = ContextCompressor(
        model=model, provider=provider, base_url=base_url, api_mode=api_mode, quiet_mode=True,
    )
    compressor.context_length = window
    compressor.threshold_tokens = int(window * 0.85)
    compressor.max_tokens = max_tokens

    def _default_create(**kwargs):
        return SimpleNamespace(
            status="completed",
            output=[SimpleNamespace(type="compaction", id="cmp_179", encrypted_content="enc_179_blob")],
        )

    client = SimpleNamespace(responses=SimpleNamespace(create=responses_create or _default_create))
    agent = SimpleNamespace(
        model=model, provider=provider, base_url=base_url, api_mode=api_mode,
        codex_responses_native_compaction="auto", codex_responses_compact_threshold=None,
        compression_enabled=True, compression_checkpoint_required=False, compression_in_place=True,
        context_compressor=compressor, client=client, tools=tools,
        session_id="sess-179", max_tokens=max_tokens,
        _cached_system_prompt="You are helpful.",
        _codex_reasoning_replay_enabled=True,
        _get_transport=lambda: __import__(
            "agent.transports.codex", fromlist=["ResponsesApiTransport"],
        ).ResponsesApiTransport(),
        _resolved_api_call_timeout=lambda: 30.0,
        _emit_warning=lambda *_a, **_k: None,
        _emit_status=lambda *_a, **_k: None,
        _session_db=None, _todo_store=None, _memory_manager=None,
        _compression_feasibility_checked=True, _retain_seeded_system_prompt=True,
    )
    return agent


_MESSAGES = [
    {"role": "user", "content": "Remember canary DELTA-42."},
    {"role": "assistant", "content": "Noted DELTA-42."},
    {"role": "user", "content": "Continue the task."},
]


def _fake_post_tool_agent(**over):
    compressor = SimpleNamespace(
        threshold_tokens=231_200, context_length=272_000, max_tokens=32_768,
        last_prompt_tokens=233_686, awaiting_real_usage_after_compression=False,
        should_compress=lambda tokens, **kw: tokens >= 231_200,
        should_compress_info=lambda tokens, **kw: (tokens >= 231_200, None),
        protect_first_n=3, protect_last_n=20,
        get_active_compression_failure_cooldown=lambda: None,
        prepared_compaction=None, _fallback_compression_streak=0, _refill_watch=None,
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


# --------------------------------------------------------------------------- A. precedence & settlement


def test_presend_policy_runs_before_deferral_guard():
    """A deferred marker + a request the policy can rescue raises RequestCompactionNeeded, not
    RequestDeferred: the turn takes the one forced preflight pass instead of losing the turn."""
    from agent.turn_api_request import RequestCompactionNeeded, RequestDeferred, build_request_payload
    from tests.agent.test_413_compression import _new_test_agent

    agent = _new_test_agent()
    agent._empty_content_retries = 0
    agent.session_id = "test-deferred"
    agent.context_compressor.context_length = 100_000
    agent.context_compressor.threshold_tokens = 50_000
    agent.max_tokens = 40_000
    big = [{"role": "user", "content": "x" * 240_000}]  # ~60k tokens + 40k reserve > 100k window
    # An in-process attested holder still gets the policy's rescue chance first.
    from agent.compression_lock_attestation import attest_in_place_fenced, lease_bound, withdraw

    holder = "holder-inproc-1"
    attest_in_place_fenced(holder, lease_bound(60))
    marker = DeferredSession("test-deferred", holder, lambda: True)
    token = deferred_session.set(marker)
    try:
        with pytest.raises(RequestCompactionNeeded) as exc:
            build_request_payload(
                agent, api_messages=big, _moa_prepared_request=None, tools_for_api=[],
                system_message="sys", api_call_count=1, api_request_id="r1",
                effective_task_id="t1", turn_id="turn-1", deferred_pressure=0,
            )
    finally:
        deferred_session.reset(token)
        withdraw(holder)
    assert exc.value.decision.action == "sync"
    assert exc.value.decision.reason == "over_budget"


def test_peer_process_deferred_marker_skips_policy_escalation():
    """A deferred marker whose holder is NOT an in-process attested attempt is a peer process's
    compression lock: the policy cannot rescue it, so the final check goes straight to the fit
    check + soft defer (no wasted forced-preflight cycle)."""
    from agent.turn_api_request import RequestDeferred, build_request_payload
    from tests.agent.test_413_compression import _new_test_agent

    agent = _new_test_agent()
    agent._empty_content_retries = 0
    agent.session_id = "test-deferred-peer"
    agent.context_compressor.context_length = 100_000
    agent.context_compressor.threshold_tokens = 50_000
    agent.max_tokens = 40_000
    big = [{"role": "user", "content": "x" * 240_000}]
    marker = DeferredSession("test-deferred-peer", "peer-holder", lambda: True)  # unattested holder
    token = deferred_session.set(marker)
    try:
        with pytest.raises(RequestDeferred):
            build_request_payload(
                agent, api_messages=big, _moa_prepared_request=None, tools_for_api=[],
                system_message="sys", api_call_count=1, api_request_id="r1",
                effective_task_id="t1", turn_id="turn-1", deferred_pressure=0,
            )
    finally:
        deferred_session.reset(token)
    assert getattr(agent, "_compaction_escalated_key", None) is None, "no forced-preflight escalation was armed"
    assert not getattr(agent, "_force_preflight_compaction", False)


def test_deferral_guard_still_defers_when_policy_cannot_rescue():
    from agent.turn_api_request import RequestDeferred, build_request_payload
    from tests.agent.test_413_compression import _new_test_agent

    agent = _new_test_agent()
    agent._empty_content_retries = 0
    agent.session_id = "test-deferred"
    agent.context_compressor.context_length = 100_000
    agent.context_compressor.threshold_tokens = 500_000  # below local trigger: policy says none
    agent.max_tokens = 40_000
    big = [{"role": "user", "content": "x" * 240_000}]
    marker = DeferredSession("test-deferred", "holder-1", lambda: True)
    token = deferred_session.set(marker)
    try:
        with pytest.raises(RequestDeferred):
            build_request_payload(
                agent, api_messages=big, _moa_prepared_request=None, tools_for_api=[],
                system_message="sys", api_call_count=1, api_request_id="r1",
                effective_task_id="t1", turn_id="turn-1", deferred_pressure=0,
            )
    finally:
        deferred_session.reset(token)


@pytest.mark.parametrize("api_calls", [0, 12])
def test_soft_deferral_is_never_settled_as_failed(api_calls):
    """Gateway settlement classifies by ``failed`` or ``error``; a soft deferral (non-empty
    message, ``compression_deferred=True``) must stay non-failed for zero and many prior calls."""
    from gateway.session_results import prepare_result

    msg = "Context compression is already running. Your message was saved; retry."
    row = {"payload": {"text": "new prompt"}}
    result = {"result": {
        "final_response": msg, "messages": [], "failed": False, "completed": False,
        "api_calls": api_calls, "compression_deferred": True, "error": msg,
        "retained": "new_input", "accepted_input": True, "retryable": True,
    }}
    outcome, stored = prepare_result(row, msg, "completed", result)
    assert outcome != "failed"
    assert stored["result"].get("failed") is False
    assert stored["result"].get("compression_deferred") is True
    assert stored["result"].get("final_response") == msg

    # A real failure is still failed.
    failed = {"result": {"final_response": "boom", "messages": [], "failed": True, "error": "boom"}}
    outcome2, _ = prepare_result(row, "boom", "completed", failed)
    assert outcome2 == "failed"


def test_compression_deferred_result_has_no_error_and_names_retry():
    from agent.conversation_loop import _compression_deferred_result

    agent = _fake_post_tool_agent(session_id="sid-defer")
    agent._compression_skipped_due_to_lock = "holder"
    agent._flush_status_buffer = lambda: None
    result = _compression_deferred_result(agent, [{"role": "user", "content": "hi"}], 0)
    assert result["failed"] is False
    assert result["compression_deferred"] is True
    assert "error" not in result, "settlement must not find a non-empty error on a soft deferral"
    assert result["retained"] == "new_input" and result["accepted_input"] is True
    assert result["retryable"] is True
    assert "saved" in result["final_response"] and "retry" in result["final_response"].lower()
    # Structured status: waiting then cancelled, naming the retained input and retry.
    phases = [e["compaction"]["phase"] for e in agent.events] if hasattr(agent, "events") else []
    assert phases == []  # this stub agent has no status emitter; the real path is tested below


# --------------------------------------------------------------------------- B. explicit native checkpoint


def test_explicit_checkpoint_one_request_no_blocking_summary_one_continuation():
    """Unsafe ordinary inference + safe, supported explicit trigger: one checkpoint request, no
    blocking local summary, continuation uses the returned checkpoint. The client only exposes
    ``responses.create`` (subscription-shaped route, no standalone ``/responses/compact``)."""
    captured: list[dict[str, Any]] = []

    def fake_create(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(
            status="completed",
            output=[SimpleNamespace(type="compaction", id="cmp_1", encrypted_content="enc_blob_1")],
        )

    agent = _checkpoint_agent(responses_create=fake_create)
    assert automatic_native_checkpoint_eligible(agent) is True
    local_calls = []
    wrapped = wrap_compress_with_native_manual(
        agent, lambda msgs, **kw: local_calls.append(msgs) or msgs,
        system_message="System prompt", force=False, focus_topic=None, trigger="pre_api",
    )
    result = wrapped(list(_MESSAGES), current_tokens=260_000)
    assert len(captured) == 1, "exactly one checkpoint request"
    sent = captured[0]
    assert sent["stream"] is True
    body = sent.get("extra_body") or {}
    assert "context_management" not in body and "context_management" not in sent
    input_items = body.get("input") or []
    assert input_items[-1] == {"type": "compaction_trigger"}
    assert local_calls == [], "no blocking text summary on the explicit checkpoint path"
    assert result is not None
    items = [i for m in result for i in (m.get("codex_reasoning_items") or [])]
    assert any(i.get("type") == "compaction" and i.get("encrypted_content") == "enc_blob_1" for i in items)
    assert agent._last_native_checkpoint_decision["commit_outcome"] == "checkpoint_attached"
    assert agent._last_native_checkpoint_decision["reason"] is None
    # Decision metadata carries no prompt contents.
    blob = json.dumps(agent._last_native_checkpoint_decision, default=str)
    assert "DELTA-42" not in blob and "Remember canary" not in blob


def test_checkpoint_route_switch_discards_result():
    def fake_create(**kwargs):
        agent.model = "gpt-6.1-sol"
        return SimpleNamespace(
            status="completed",
            output=[SimpleNamespace(type="compaction", id="cmp_2", encrypted_content="enc_blob_2")],
        )

    agent = _checkpoint_agent(responses_create=fake_create)
    from agent.compaction_status import begin

    run = begin(agent, method="native_checkpoint", emit=True)
    local_calls = []
    wrapped = wrap_compress_with_native_manual(
        agent, lambda msgs, **kw: local_calls.append(msgs) or msgs,
        system_message="System prompt", force=False, focus_topic=None, trigger="post_tool",
    )
    out = wrapped(list(_MESSAGES))
    assert local_calls, "fallback local summary runs after the checkpoint is discarded"
    assert not any(i.get("type") == "compaction" for m in out for i in (m.get("codex_reasoning_items") or []))
    assert run.method == "local_summary" and run.fallback_reason == "route_changed"


def test_oversized_tool_results_are_bounded_for_the_checkpoint_request():
    big = "HEAD" + ("x" * 50_000) + "TAIL"
    messages = [
        {"role": "user", "content": "read the file"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "tool_name": "read_file", "content": big},
    ]
    bounded, trimmed, elided = bound_tool_results(messages, 400)
    assert trimmed == 1 and elided > 40_000
    # call/result pairing kept
    assert bounded[1]["tool_calls"][0]["id"] == "call_1"
    assert bounded[2]["role"] == "tool" and bounded[2]["tool_call_id"] == "call_1"
    body = bounded[2]["content"]
    assert len(body) < 1000
    assert "omitted" in body and "recoverable" in body
    assert "HEAD" in body and "TAIL" in body


def test_checkpoint_request_too_large_falls_back_without_dispatch():
    captured = []

    def fake_create(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(status="completed", output=[])

    # Window far too small even for the bounded request with the 4096 margin + 16000 reserve.
    agent = _checkpoint_agent(responses_create=fake_create, window=20_000, reserve=16_000)
    local_calls = []
    wrapped = wrap_compress_with_native_manual(
        agent, lambda msgs, **kw: local_calls.append(msgs) or msgs,
        system_message="System prompt", force=False, focus_topic=None, trigger="pre_api",
    )
    out = wrapped(list(_MESSAGES))
    assert captured == [], "an oversized checkpoint request is never dispatched"
    assert local_calls and out is not None
    assert agent._last_native_checkpoint_decision["reason"] == "too_large"


def test_checkpoint_unsupported_route_falls_back():
    captured = []
    agent = _checkpoint_agent(
        responses_create=lambda **kw: captured.append(kw), model="test/model", provider="nous",
        base_url="https://inference-api.nousresearch.com/v1", api_mode="chat_completions",
        reserve=None, max_tokens=None,
    )
    outcome: dict[str, Any] = {}
    result = try_native_manual_compaction(
        agent, list(_MESSAGES), system_message="System prompt", force=False,
        focus_topic=None, automatic=True, outcome=outcome,
    )
    assert result is None and captured == [] and outcome["reason"] == "unsupported"


def test_checkpoint_unknown_reserve_is_not_zero(monkeypatch):
    captured = []
    agent = _checkpoint_agent(
        responses_create=lambda **kw: captured.append(kw), reserve=None, max_tokens=None,
    )
    agent.context_compressor.max_tokens = None
    monkeypatch.setattr("agent.models_dev.get_model_capabilities", lambda *_a, **_k: None)
    outcome: dict[str, Any] = {}
    result = try_native_manual_compaction(
        agent, list(_MESSAGES), system_message="System prompt", force=False,
        focus_topic=None, automatic=True, outcome=outcome,
    )
    assert result is None and captured == []
    assert outcome["reason"] == "unknown_reserve"
    assert outcome["decision"]["reserve"] is None


@pytest.mark.parametrize(
    "create, reason",
    [
        (lambda **kw: (_ for _ in ()).throw(RuntimeError("400 unsupported compaction_trigger")), "rejected"),
        (lambda **kw: (_ for _ in ()).throw(TimeoutError("timed out")), "timeout"),
        (lambda **kw: SimpleNamespace(status="completed", output=[]), "empty_checkpoint"),
        (lambda **kw: SimpleNamespace(status="incomplete", output=[
            SimpleNamespace(type="compaction", encrypted_content="partial")]), "empty_checkpoint"),
    ],
)
def test_checkpoint_failures_fall_back_and_emit_fallback_phase(create, reason):
    agent = _checkpoint_agent(responses_create=create)
    agent.events = []
    agent._emit_status_kind = lambda kind, message, *, origin, extra=None: agent.events.append(
        {"kind": kind, "extra": extra, "message": message}
    )
    run = cs.begin(agent, method="native_checkpoint", emit=False)
    run.mark("started", method="native_checkpoint")
    local_calls = []
    wrapped = wrap_compress_with_native_manual(
        agent, lambda msgs, **kw: local_calls.append(msgs) or msgs,
        system_message="System prompt", force=False, focus_topic=None, trigger="overflow",
    )
    out = wrapped(list(_MESSAGES))
    assert out is not None and local_calls
    phases = [e["extra"]["compaction"]["phase"] for e in agent.events if e.get("extra")]
    assert "fallback" in phases
    fallback = next(e["extra"]["compaction"] for e in agent.events if e.get("extra") and e["extra"]["compaction"]["phase"] == "fallback")
    assert fallback["method"] == "local_summary"
    assert fallback["fallbackReason"] == reason


def test_focused_manual_summary_stays_local():
    captured = []
    agent = _checkpoint_agent(responses_create=lambda **kw: captured.append(kw))
    local_calls = []
    wrapped = wrap_compress_with_native_manual(
        agent, lambda msgs, **kw: local_calls.append(msgs) or msgs,
        system_message="System", force=True, focus_topic="keep WAL details",
    )
    wrapped(list(_MESSAGES))
    assert captured == [] and len(local_calls) == 1, "explicit focused summary is preserved"


# --------------------------------------------------------------------------- boundary sweep (272000 / 4096)


@pytest.mark.parametrize(
    "estimate, boundary_reserve",
    [(266_878, 1026), (234_693, 33_211)],
)
def test_boundary_sweep_routes_by_captured_requests(estimate, boundary_reserve):
    """Window 272000, safety margin 4096: sweep positive reserves on both sides of the boundary
    plus unknown. Assertions are on the captured outbound request, not status text."""
    from agent.compaction_policy import decide_for_agent, payload_wire_estimate
    from agent.turn_api_request import RequestCompactionNeeded, build_request_payload
    from tests.agent.test_413_compression import _new_test_agent

    def _wire(agent, msgs):
        return payload_wire_estimate(agent._build_api_kwargs(msgs, tools_for_api=[]))

    def _build(reserve):
        agent = _new_test_agent()
        agent._empty_content_retries = 0
        agent.session_id = "sweep"
        agent.provider = "openai-codex"
        agent.model = "gpt-5.6"
        agent.base_url = "https://chatgpt.com/backend-api/codex"
        agent.context_compressor.context_length = 272_000
        agent.context_compressor.threshold_tokens = 231_200
        agent.max_tokens = reserve
        agent.context_compressor.max_tokens = reserve
        agent.codex_responses_native_compaction = True
        agent.codex_responses_compact_threshold = None
        agent._native_compaction_rejected = False
        agent._codex_reasoning_replay_enabled = True
        agent._request_pressure_anchored = True
        agent._prepare_messages_for_non_vision_model = lambda msgs: msgs
        agent.tools = []
        agent._build_api_kwargs = lambda messages, tools_for_api=None: {
            "messages": list(messages), "tools": list(tools_for_api or []),
            "context_management": [{"type": "compaction", "compact_threshold": 223_008}],
        }
        # Calibrate the padding so the real payload wire estimate equals the scenario number.
        msgs = [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "q"},
        ]
        base = _wire(agent, msgs)
        pad = max(0, (estimate - base) * 4)
        for _ in range(40):
            msgs[0]["content"] = "u" * pad
            wire = _wire(agent, msgs)
            if wire == estimate:
                break
            delta = (estimate - wire) * 4
            if delta == 0:
                delta = 1 if estimate > wire else -1
            pad = max(1, pad + delta)
            if abs(estimate - wire) <= 1:
                for adj in range(-8, 9):
                    msgs[0]["content"] = "u" * max(1, pad + adj)
                    if _wire(agent, msgs) == estimate:
                        pad = max(1, pad + adj)
                        break
                break
        msgs[0]["content"] = "u" * pad
        return agent, msgs

    def _decide(agent, msgs):
        kwargs = agent._build_api_kwargs(msgs, tools_for_api=[])
        return decide_for_agent(agent, messages=msgs, payload=kwargs)

    # <= boundary: native inline, captured outbound request carries context_management.
    for reserve in (boundary_reserve - 1, boundary_reserve):
        agent, msgs = _build(reserve)
        decision = _decide(agent, msgs)
        assert decision.action == "native", (estimate, reserve, decision)
        built = build_request_payload(
            agent, api_messages=msgs, _moa_prepared_request=None, tools_for_api=[],
            system_message="sys", api_call_count=1, api_request_id="r", effective_task_id="t",
            turn_id="turn", deferred_pressure=0,
        )
        assert built.api_kwargs.get("context_management"), "native inline request carries context_management"
        assert payload_wire_estimate(built.api_kwargs) + reserve + 4096 <= 272_000

    # just over the headroom: still fits the window, background only, no forced compaction.
    agent, msgs = _build(boundary_reserve + 1)
    decision = _decide(agent, msgs)
    assert decision.action == "background", (estimate, boundary_reserve + 1, decision)
    built = build_request_payload(
        agent, api_messages=msgs, _moa_prepared_request=None, tools_for_api=[],
        system_message="sys", api_call_count=1, api_request_id="r", effective_task_id="t",
        turn_id="turn", deferred_pressure=0,
    )
    assert payload_wire_estimate(built.api_kwargs) + (boundary_reserve + 1) <= 272_000

    # over the window: forced preflight compaction is required (never an oversize send).
    agent, msgs = _build(boundary_reserve + 5_000)
    decision = _decide(agent, msgs)
    assert decision.action == "sync"
    with pytest.raises(RequestCompactionNeeded):
        build_request_payload(
            agent, api_messages=msgs, _moa_prepared_request=None, tools_for_api=[],
            system_message="sys", api_call_count=1, api_request_id="r", effective_task_id="t",
            turn_id="turn", deferred_pressure=0,
        )

    # unknown reserve: never treated as zero -> unprovable headroom -> sync.
    agent, msgs = _build(None)
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("agent.models_dev.get_model_capabilities", lambda *_a, **_k: None)
    try:
        decision = _decide(agent, msgs)
    finally:
        monkeypatch.undo()
    assert (decision.action, decision.reason) == ("sync", "unprovable_headroom")


# --------------------------------------------------------------------------- C/D. prepared compaction overlap & staleness


def _prepared_compactor():
    from tests.agent.test_prepared_compaction import _agent as _pc_agent, _compressor, _messages

    cc = _compressor()
    return cc, _pc_agent, _messages


def test_overlapping_prefix_pass_is_not_duplicated_across_states():
    """A second state (turn handoff) sees the first state's running pass for a compatible prefix:
    no duplicate pass starts, and its result is reusable."""
    from agent import prepared_compaction as pc
    from tests.agent.test_prepared_compaction import _agent as _pc_agent, _compressor, _messages

    cc = _compressor()
    msgs = _messages(30)
    gate = threading.Event()
    cc.gate = gate
    shared = "scope-shared-session"
    with patch.object(pc, "_registry_scope", lambda _c, fallback=None: shared):
        first = pc.maybe_prepare(_pc_agent(cc), msgs, origin="tool-batch")
        assert first is not None
        assert pc._running_for_session(cc._session_id, shared), "process-wide pass visibility"
        # A second compressor of the same session (its own PreparedCompaction state) must not
        # start a duplicate pass for the same/overlapping prefix.
        other = _compressor()
        duplicate = pc.maybe_prepare(_pc_agent(other), msgs + _messages(2)[1:], origin="tool-batch")
        assert duplicate is None, "overlapping prefix must reuse the running pass, not duplicate it"
        assert other.prepared_compaction._pending is None, "no second pass was spawned"
        gate.set()
        first.join(5.0)
        from tests.waiting import wait_until

        wait_until(lambda: cc.prepared_compaction.has_ready_candidate(), what="first pass published")
        # The other state takes the published compatible summary without a new model call.
        entry = cc.prepared_compaction._entry
        assert entry is not None
        taken = other.prepared_compaction.take(
            msgs, cc._session_id, entry.compress_start, eligible=True, compressor=other,
        )
        assert taken is not None and "Summary v1" in taken.summary
        assert len(other.calls) == 0, "only the shared first pass ran a summary call"
        assert len(cc.calls) == 1, "the shared first pass ran exactly one summary call"


def test_new_input_during_and_after_preparation_is_preserved_once():
    from agent import prepared_compaction as pc
    from tests.waiting import wait_until

    cc, _agent_fn, _messages = _prepared_compactor()
    msgs = _messages(30)
    gate = threading.Event()
    cc.gate = gate
    thread = pc.maybe_prepare(_agent_fn(cc), msgs, origin="tool-batch")
    assert thread is not None

    # New prompt arrives WHILE the pass runs; the splice keeps it verbatim in the tail exactly once.
    grown = msgs + [{"role": "user", "content": "NEW PROMPT DURING PREP"}]
    gate.set()
    thread.join(5.0)
    wait_until(lambda: cc.prepared_compaction.has_ready_candidate(), what="prepared summary")
    compressed = cc.compress(grown, current_tokens=cc.threshold_tokens + 1)
    assert sum(1 for m in compressed if m.get("content") == "NEW PROMPT DURING PREP") == 1
    assert any("Summary v1" in str(m.get("content", "")) for m in compressed)

    # New prompt AFTER preparation (candidate ready) is also kept exactly once.
    cc2, _agent_fn2, _messages2 = _prepared_compactor()
    msgs2 = _messages2(30)
    thread2 = pc.maybe_prepare(_agent_fn2(cc2), msgs2, origin="tool-batch")
    assert thread2 is not None
    thread2.join(5.0)
    wait_until(lambda: cc2.prepared_compaction.has_ready_candidate(), what="prepared summary")
    grown2 = msgs2 + [{"role": "user", "content": "NEW PROMPT AFTER PREP"}]
    compressed2 = cc2.compress(grown2, current_tokens=cc2.threshold_tokens + 1)
    assert sum(1 for m in compressed2 if m.get("content") == "NEW PROMPT AFTER PREP") == 1
    assert any("Summary v1" in str(m.get("content", "")) for m in compressed2)


def test_stale_revision_candidate_cannot_splice():
    from agent import prepared_compaction as pc
    from agent.prepared_compaction import PreparedCompaction, PreparedSummary

    cc, _agent_fn, _messages = _prepared_compactor()
    msgs = _messages(30)
    state = PreparedCompaction()
    cc.prepared_compaction = state
    thread = pc.maybe_prepare(_agent_fn(cc), msgs, origin="tool-batch")
    assert thread is not None
    thread.join(5.0)
    from tests.waiting import wait_until

    wait_until(lambda: state.has_ready_candidate(), what="prepared summary")
    entry = state._entry

    # A newer committed revision invalidates the candidate.
    state._entry = type(entry)(*entry.__dict__.items()) if False else entry
    cc_rev = ("rev", 2)
    with patch.object(pc, "_revision_of", return_value=cc_rev):
        # tag the candidate with an older revision
        object.__setattr__(entry, "revision", ("rev", 1))
        taken = state.take(msgs, cc._session_id, 3, eligible=True, compressor=cc)
    assert taken is None, "a stale revision must not splice over a newer context"
    assert state._entry is None


# --------------------------------------------------------------------------- E. structured status contract


def test_compaction_status_emits_exact_fields_across_phases():
    agent = _status_agent()
    run = cs.begin(agent, method="native_checkpoint", emit=False)
    started = run.started()
    assert list(started) == COMPACTION_KEYS
    assert started["phase"] == "started" and started["id"] == run.id
    assert started["adopted"] is False and started["retryable"] is None

    # Waiting for a prepared/running task, then a fallback with a named reason.
    waiting = run.waiting(retained="new_input")
    assert waiting["phase"] == "waiting" and waiting["retained"] == "new_input"
    fallback = run.fallback(cs.FALLBACK_TIMEOUT, method="local_summary")
    assert fallback["phase"] == "fallback"
    assert fallback["method"] == "local_summary" and fallback["fallbackReason"] == "timeout"
    assert fallback["adopted"] is False

    completed = run.completed()
    assert completed["phase"] == "completed" and completed["adopted"] is True
    assert completed["elapsedMs"] >= started["elapsedMs"]
    resumed = run.resumed()
    assert resumed["phase"] == "resumed" and resumed["id"] == run.id
    assert resumed["adopted"] is False
    # No duplicate terminal edges after completion.
    assert run.failed()["phase"] == "failed" and agent.events[-1]["compaction"]["phase"] == "resumed"

    # Every emitted frame uses the unified status kind and carries the object under `compaction`.
    for event in agent.events:
        assert event["kind"] == "compaction" and event["origin"] == "compaction_status"
        assert list(event["compaction"]) == COMPACTION_KEYS

    # failed / cancelled name what is retained and whether retry is needed.
    failed = CompactionStatus(agent).failed(retained="tool_results", retryable=False)
    assert failed["phase"] == "failed" and failed["retained"] == "tool_results"
    assert failed["retryable"] is False
    cancelled = CompactionStatus(agent).cancelled(retained="new_input", retryable=True)
    assert cancelled["phase"] == "cancelled" and cancelled["retryable"] is True
    assert cancelled["adopted"] is False


def test_acp_wire_shape_status_kind_and_compaction_object():
    from acp_adapter.events import make_status_update

    compaction = {
        "id": "run-1", "phase": "completed", "method": "native_checkpoint",
        "fallbackReason": None, "elapsedMs": 1234, "adopted": True,
        "retained": "turn", "retryable": None,
    }
    update = make_status_update("compacted", "Context compaction complete", None, None, compaction)
    wire = update.model_dump(by_alias=True)
    hermes = wire["_meta"]["hermes"]
    assert hermes["statusKind"] == "compaction"
    assert hermes["text"] == "Context compaction complete"
    assert list(hermes["compaction"]) == COMPACTION_KEYS
    assert hermes["compaction"] == compaction

    # No compaction detail -> old frame shape unchanged (no key on the wire).
    legacy = make_status_update("compacting", "Compacting context").model_dump(by_alias=True)
    assert "compaction" not in legacy["_meta"]["hermes"]
    assert legacy["_meta"]["hermes"]["statusKind"] == "compacting"

    # make_status_update with no text still returns None.
    assert make_status_update("compaction", "", None, None, compaction) is None


def test_acp_projection_forwards_compaction_from_status_update():
    from acp_adapter.gateway_reply import GatewayReplyMixin

    updates = []

    class _Conn:
        async def session_update(self, session_id, update):
            updates.append((session_id, update))

    class _Reply(GatewayReplyMixin):
        _conn = _Conn()

    reply = _Reply()
    compaction = {
        "id": "run-2", "phase": "waiting", "method": "native_checkpoint",
        "fallbackReason": None, "elapsedMs": 42, "adopted": False,
        "retained": "new_input", "retryable": None,
    }
    asyncio.run(reply._project_side_update("status.update", "sid", "editor", {
        "kind": "compaction", "text": "Waiting for the native checkpoint...", "compaction": compaction,
    }))
    assert len(updates) == 1
    hermes = updates[0][1].model_dump(by_alias=True)["_meta"]["hermes"]
    assert hermes["statusKind"] == "compaction"
    assert hermes["compaction"] == compaction


def test_local_viewer_status_update_carries_compaction_and_kind():
    from gateway.config import Platform
    from gateway.run_turn_runner import TurnRunner

    published = []
    turn = object.__new__(TurnRunner)
    turn._ctx = SimpleNamespace(
        source=SimpleNamespace(platform=Platform.LOCAL, chat_id="chat", chat_type="dm"),
        mute_notification_reply=False, _status_adapter=object(), _run_still_current=lambda: True,
        session_key="agent:main:local:dm:chat", run_generation=1, user_config={},
    )
    turn._runner = SimpleNamespace()
    turn._approval_owner = (SimpleNamespace(sessions={"s": SimpleNamespace()}), "s", 1)
    turn._publish_execution = lambda kind, payload: published.append((kind, payload)) or True

    compaction = {
        "id": "run-3", "phase": "started", "method": "local_summary",
        "fallbackReason": None, "elapsedMs": 0, "adopted": False,
        "retained": None, "retryable": None,
    }
    turn._status_callback_sync("compacting", "Context compaction started.", compaction=compaction)
    assert len(published) == 1
    kind, payload = published[0]
    assert kind == "status.update"
    assert payload["kind"] == "compaction"
    assert payload["compaction"] == compaction


def test_status_output_passes_compaction_kwarg_only_when_signature_accepts():
    from agent.status_output import StatusOutputMixin

    calls = []

    class _A(StatusOutputMixin):
        def _vprint(self, *_a, **_k):
            pass

        def status_callback(self, kind, message, *, compaction=None):
            calls.append((kind, message, compaction))

    agent = _A()
    payload = {"id": "r", "phase": "started", "method": "local_summary", "fallbackReason": None,
               "elapsedMs": 1, "adopted": False, "retained": None, "retryable": None}
    agent._emit_status_kind("compaction", "hi", origin="test", extra={"compaction": payload})
    assert calls == [("compaction", "hi", payload)]

    # A legacy callback with no room for extra kwargs keeps working unchanged.
    legacy = []

    class _B(StatusOutputMixin):
        def _vprint(self, *_a, **_k):
            pass

        def status_callback(self, kind, message):
            legacy.append((kind, message))

    _B()._emit_status_kind("compaction", "hi", origin="test", extra={"compaction": payload})
    assert legacy == [("compaction", "hi")]


def test_deferred_compaction_emits_waiting_then_cancelled_with_real_emitter():
    """The real deferred-result path emits structured waiting + cancelled phases."""
    from agent.conversation_loop import _compression_deferred_result

    events = []
    agent = _fake_post_tool_agent(session_id="sid-defer2")
    agent._compression_skipped_due_to_lock = "holder"
    agent._flush_status_buffer = lambda: None
    agent._emit_status_kind = lambda kind, message, *, origin, extra=None: events.append(
        {"kind": kind, "message": message, "extra": extra}
    )
    result = _compression_deferred_result(agent, [{"role": "user", "content": "hi"}], 0)
    phases = [e["extra"]["compaction"]["phase"] for e in events]
    assert phases == ["waiting", "cancelled"]
    assert events[-1]["extra"]["compaction"]["retained"] == "new_input"
    assert events[-1]["extra"]["compaction"]["retryable"] is True
    assert events[0]["extra"]["compaction"]["id"] == events[-1]["extra"]["compaction"]["id"]
    assert result["failed"] is False and "error" not in result


# --------------------------------------------------------------------------- real dispatch + settlement


def test_unsafe_request_never_goes_out_unchanged_and_recovers_once():
    """Controlled transport: an unsafe request is compacted before dispatch, sent once, and the
    turn continues to its final answer."""
    from tests.agent.test_413_compression import _mock_response, _new_test_agent

    agent = _new_test_agent()
    agent._empty_content_retries = 0
    agent.context_compressor.context_length = 100_000
    agent.context_compressor.threshold_tokens = 50_000
    agent.max_tokens = 40_000
    huge = "x" * 240_000
    first = {"role": "user", "content": huge}
    compress_calls = []

    def fake_compress(messages, system_message, **kwargs):
        compress_calls.append(kwargs)
        compressed = [{"role": "assistant", "content": "compressed summary"}, {"role": "user", "content": "hello"}]
        return compressed, "system"

    agent._compress_context = fake_compress
    sent_payloads = []
    create = agent.client.chat.completions.create

    def _create(**kwargs):
        sent_payloads.append(kwargs)
        return _mock_response(content="ok", finish_reason="stop")

    create.side_effect = _create

    with patch.object(agent, "_persist_session"), patch.object(agent, "_save_trajectory"), \
            patch.object(agent, "_cleanup_task_resources"), patch("hermes_cli.lifecycle.has_hook", return_value=False):
        result = agent.run_conversation(
            huge,
            conversation_history=[
                {"role": "user", "content": "previous question"},
                {"role": "assistant", "content": "previous answer"},
            ],
        )

    assert result["completed"], result
    assert len(compress_calls) >= 1, "the unsafe request took the forced preflight compaction"
    assert len(sent_payloads) == 1, "recovery continues with exactly one model call"
    sent_body = json.dumps(sent_payloads[0].get("messages") or [], default=str)
    assert huge not in sent_body, "the unchanged oversize request was never dispatched"


def test_continuous_tool_turn_dispatches_once_and_settles_after_recovery():
    """A tool round runs once; the recovery pass compacts before the next model call and the
    unsent step resumes once — no replay of the tool sequence — and settlement is not failed."""
    from gateway.session_results import prepare_result
    from tests.agent.test_413_compression import _mock_response, _new_test_agent

    agent = _new_test_agent()
    agent._empty_content_retries = 0
    agent.context_compressor.context_length = 200_000
    agent.context_compressor.threshold_tokens = 130_000
    agent.context_compressor.last_prompt_tokens = 130_000
    agent.context_compressor.last_completion_tokens = 5_000
    tc = SimpleNamespace(
        id="tc179", type="function",
        function=SimpleNamespace(name="web_search", arguments='{"query":"big"}'),
    )
    tool_resp = _mock_response(content="", finish_reason="stop", tool_calls=[tc])
    ok_resp = _mock_response(content="Done after recovery", finish_reason="stop")
    responses = [tool_resp, ok_resp]

    tool_calls = []

    def _tool(name, arguments, *a, **k):
        tool_calls.append((name, arguments))
        return "HEAD-179 " + ("y" * 240_000) + " TAIL-179"

    compressed_returns = []

    def _compress(messages, system_message, **kw):
        # Compacted history keeps the call/result pair exactly once with a bounded result.
        out = [
            {"role": "assistant", "content": "compressed summary"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "tc179", "type": "function", "function": {"name": "web_search", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "tc179", "content": "HEAD-179 [bounded] TAIL-179"},
        ]
        compressed_returns.append(out)
        return out, "compressed system"

    agent._compress_context = _compress
    sent = []

    def _record(**kwargs):
        sent.append(kwargs)
        return responses.pop(0)

    agent.client.chat.completions.create.side_effect = _record

    with (
        patch("tools.calls.handle_function_call", side_effect=_tool),
        patch.object(agent, "_persist_session"), patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("hello")

    assert result["completed"] is True
    assert result["final_response"] == "Done after recovery"
    assert len(tool_calls) == 1, "the tool sequence is never replayed"
    assert len(compressed_returns) == 1, "one recovery pass"
    assert len(sent) == 2, "one initial call + one continuation"
    last_body = json.dumps(sent[-1].get("messages") or [], default=str)
    assert last_body.count("tc179") >= 1
    assert last_body.count("HEAD-179") == 1, "the tool result is retained exactly once"
    assert "y" * 1000 not in last_body, "the bounded result replaced the oversized output"
    outcome, stored = prepare_result(
        {"payload": {"text": "hello"}}, result.get("final_response"), "completed", {"result": result, "usage": {}},
    )
    assert outcome != "failed" and stored["result"]["completed"] is True


def test_gateway_settlement_of_deferred_result_keeps_turn_visible():
    """A deferred turn's message settles non-failed and stays readable to ACP viewers."""
    from gateway.session_results import prepare_result
    from agent.conversation_loop import _compression_deferred_result

    events = []
    agent = _fake_post_tool_agent(session_id="sid-settle")
    agent._compression_skipped_due_to_lock = "other-holder"
    agent._flush_status_buffer = lambda: None
    agent._emit_status_kind = lambda kind, message, *, origin, extra=None: events.append(extra)
    result = _compression_deferred_result(agent, [{"role": "user", "content": "follow-up"}], 3)
    row = {"payload": {"text": "follow-up"}}
    outcome, stored = prepare_result(row, result["final_response"], "completed", {"result": result, "usage": {}})
    assert outcome != "failed"
    assert stored["result"]["final_response"]
    assert "retry" in stored["result"]["final_response"].lower()


def test_compaction_status_contract_has_no_percentage():
    agent = _status_agent()
    run = CompactionStatus(agent, method="native_inline")
    for phase in ("started", "waiting", "fallback", "completed", "resumed", "failed", "cancelled"):
        msg = cs._message_for(phase, "native_inline", "timeout", "new_input")
        assert "%" not in msg, (phase, msg)


# --------------------------------------------------------------------------- review fixes (B1/M1-M4/m1-m5/nits)


def test_prepared_summary_survives_an_appended_tool_result_with_a_durable_store(tmp_path):
    """M1: a durable prepared summary planned at revision N is still adopted after the transcript
    merely GREW (a tool result persisted between plan and take). The appended rows are the
    harmless tail the splice preserves verbatim."""
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tests.gateway.fixtures.storage_handles import storage_handle
    from tests.waiting import wait_until

    cc, _agent_fn, _messages = _prepared_compactor()
    msgs = _messages(30)
    db = storage_handle(tmp_path)
    seed_session(db, "S1", "cli")
    for message in msgs:
        seed_messages(db, "S1", {"role": message["role"], "content": message["content"]})
    cc._persistence = db
    cc._session_db = db
    cc._session_id = "S1"
    before = db.messages.conversation_revision("S1", include_lineage=True).as_tuple()

    from agent import prepared_compaction as pc

    thread = pc.maybe_prepare(_agent_fn(cc), msgs, origin="tool-batch")
    assert thread is not None
    thread.join(5.0)
    wait_until(lambda: cc.prepared_compaction.has_ready_candidate(), what="prepared summary")
    entry = cc.prepared_compaction._entry
    assert entry is not None and entry.revision == before

    # A later tool result lands in the durable transcript: revision count/max grow.
    seed_messages(
        db, "S1",
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_after", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "call_after", "content": "appended tool result"},
    )
    grown = db.messages.conversation_revision("S1", include_lineage=True).as_tuple()
    assert grown[1] > before[1] and grown[2] > before[2], "the append moved the whole-session revision"
    assert not pc._revision_stale(entry.revision, grown), "a pure append is not stale"

    taken = cc.prepared_compaction.take(msgs, "S1", entry.compress_start, eligible=True, compressor=cc)
    assert taken is not None, "the compatible summary must still be adopted after an append"
    assert "Summary" in taken.summary


def test_revision_stale_scopes_to_covered_rows():
    """M1: only removals, lineage changes or in-place rewrites of the covered rows are stale."""
    from agent.prepared_compaction import _revision_stale

    ids = ("S1",)
    assert _revision_stale((ids, 5, 10, 7), (ids, 5, 10, 7)) is False
    assert _revision_stale((ids, 5, 10, 7), (ids, 7, 12, 7)) is False, "append tail is harmless"
    assert _revision_stale((ids, 5, 10, 7), (ids, 5, 8, 7)) is True, "rows removed / rewound"
    assert _revision_stale((ids, 5, 10, 7), (ids, 5, 10, 8)) is True, "in-place rewrite of covered rows"
    assert _revision_stale((ids, 5, 10, 7), (ids, 6, 11, 8)) is True, "append plus in-place rewrite is stale"
    assert _revision_stale((ids, 5, 10, 7), (("S2",), 5, 10, 7)) is True, "lineage changed"
    assert _revision_stale(("rev", 1), ("rev", 2)) is True, "opaque revision shape is strict"


@pytest.mark.parametrize("trigger", ["idle", "gateway_hygiene", "slash", "engine_preflight", None])
def test_non_pressure_triggers_keep_the_local_summarizer(trigger):
    """M2: a hygiene/idle/maintenance pass must shrink the stored transcript, which a native
    checkpoint cannot do, so no automatic checkpoint request is attempted for those triggers."""
    captured: list[dict[str, Any]] = []
    agent = _checkpoint_agent(responses_create=lambda **kw: captured.append(kw))
    local_calls: list[Any] = []
    wrapped = wrap_compress_with_native_manual(
        agent, lambda msgs, **kw: local_calls.append(msgs) or msgs,
        system_message="System prompt", force=False, focus_topic=None, trigger=trigger,
    )
    out = wrapped(list(_MESSAGES))
    assert captured == [], f"no checkpoint request for trigger {trigger!r}"
    assert len(local_calls) == 1 and out is not None


@pytest.mark.parametrize("trigger", ["pre_api", "post_tool", "pre_dispatch", "final_presend", "overflow", "turn_start_threshold"])
def test_pressure_triggers_allow_the_explicit_checkpoint(trigger):
    captured: list[dict[str, Any]] = []
    agent = _checkpoint_agent(responses_create=lambda **kw: captured.append(kw))
    wrapped = wrap_compress_with_native_manual(
        agent, lambda msgs, **kw: msgs,
        system_message="System prompt", force=False, focus_topic=None, trigger=trigger,
    )
    assert wrapped(list(_MESSAGES)) is not None
    assert len(captured) == 1, f"one explicit checkpoint for pressure trigger {trigger!r}"


def test_manual_compress_labels_native_checkpoint_and_terminal_carries_the_effective_method():
    """m2: a manual /compress that actually runs a native checkpoint is labelled native_checkpoint
    from the start and the terminal frame carries the method that took effect."""
    from agent.conversation_compression import _announce_compression_start, _emit_compaction_terminal

    captured: list[dict[str, Any]] = []

    def create(**kw):
        captured.append(kw)
        return SimpleNamespace(
            status="completed",
            output=[SimpleNamespace(type="compaction", id="cmp_manual", encrypted_content="enc_manual")],
        )

    agent = _checkpoint_agent(responses_create=create)
    events: list[dict[str, Any]] = []
    agent._emit_status_kind = lambda kind, message, *, origin, extra=None: events.append(
        {"kind": kind, "message": message, "extra": extra}
    )
    agent._current_turn_id = "turn-manual"
    _announce_compression_start(
        agent, message_count=3, approx_tokens=260_000, focus_topic=None, force=True,
        deferred=False, trigger="manual",
    )
    run = cs.current(agent)
    assert run is not None and run.method == "native_checkpoint"
    wrapped = wrap_compress_with_native_manual(
        agent, lambda msgs, **kw: msgs, system_message="System prompt", force=True,
        focus_topic=None, trigger="manual",
    )
    assert wrapped(list(_MESSAGES)) is not None and len(captured) == 1
    _emit_compaction_terminal(agent, committed=True)
    completed = [
        e["extra"]["compaction"] for e in events
        if e.get("extra") and e["extra"]["compaction"]["phase"] == "completed"
    ]
    assert completed and completed[-1]["method"] == "native_checkpoint"


def test_auto_on_non_pressure_trigger_is_labelled_local_summary():
    from agent.conversation_compression import _announce_compression_start

    agent = _checkpoint_agent()
    _announce_compression_start(
        agent, message_count=3, approx_tokens=260_000, focus_topic=None, force=False,
        deferred=False, trigger="gateway_hygiene",
    )
    assert cs.current(agent).method == "local_summary"


def test_emit_compaction_terminal_never_emits_a_second_terminal_edge():
    """m3: a run that already reached a terminal phase must not post a second terminal frame."""
    from agent.conversation_compression import _emit_compaction_terminal

    agent = _status_agent()
    run = cs.begin(agent, method="local_summary", emit=False)
    run.started()
    _emit_compaction_terminal(agent, committed=True)
    after_first = len(agent.events)
    _emit_compaction_terminal(agent, committed=True)
    _emit_compaction_terminal(agent, committed=False)
    assert len(agent.events) == after_first
    assert run.phase == "completed"


def test_ready_summary_registry_is_bounded_and_scope_tokens_stay_stable():
    """m4: the process-wide ready table is TTL/cap bounded, and a compressor that cannot hold the
    scope attribute gets one stable fallback token instead of a fresh uuid per call."""
    from dataclasses import replace
    import time

    from agent import prepared_compaction as pc
    from agent.prepared_compaction import PreparedSummary

    identities = pc.prefix_identities([{"role": "user", "content": f"m{i}"} for i in range(3)], 3)

    def entry(sid: str) -> PreparedSummary:
        return PreparedSummary(sid, 0, 3, identities, "Summary text", "body")

    class _Slotted:
        __slots__ = ()

    slotted = _Slotted()
    token_1 = pc._registry_scope(slotted)
    token_2 = pc._registry_scope(slotted)
    assert token_1 == token_2, "the fallback token is stable for the same slotted engine"
    assert pc._registry_scope(_Slotted()) != token_1, "distinct engines keep distinct scopes"

    pc._READY_SUMMARIES.clear()
    try:
        for i in range(pc._READY_SUMMARIES_MAX_KEYS + 8):
            pc._publish_ready(entry(f"S{i}"), "scope-bounded")
        assert len(pc._READY_SUMMARIES) <= pc._READY_SUMMARIES_MAX_KEYS

        pc._READY_SUMMARIES.clear()
        pc._publish_ready(entry("SOLD"), "scope-ttl")
        key = ("SOLD", "scope-ttl")
        pc._READY_SUMMARIES[key][0] = replace(
            pc._READY_SUMMARIES[key][0],
            published_at=time.monotonic() - pc._READY_SUMMARY_TTL_SECONDS - 5,
        )
        pc._publish_ready(entry("SNEW"), "scope-ttl")
        assert key not in pc._READY_SUMMARIES, "an expired entry is dropped on the next publish"
    finally:
        pc._READY_SUMMARIES.clear()


def test_resumed_only_for_the_same_turn_and_elapsed_freezes_at_completion():
    """m1: `resumed` belongs to the turn that accepted the compaction, and its elapsed time is the
    completion duration (not a clock that keeps ticking into the next turn)."""
    agent = _status_agent()
    agent._current_turn_id = "turn-1"
    run = cs.begin(agent, method="local_summary", emit=False)
    run.started()
    completed = run.completed()
    assert run.committed_turn_id == "turn-1"

    # A later turn's first request is a new prompt, not a resume of this compaction.
    agent._current_turn_id = "turn-2"
    before = len(agent.events)
    cs.emit_resumed_if_needed(agent)
    assert len(agent.events) == before

    # Same turn: exactly one resumed edge, holding the completion duration.
    agent._current_turn_id = "turn-1"
    run.started_at -= 5.0
    cs.emit_resumed_if_needed(agent)
    cs.emit_resumed_if_needed(agent)
    resumed = [e for e in agent.events if e["compaction"]["phase"] == "resumed"]
    assert len(resumed) == 1
    assert resumed[0]["compaction"]["elapsedMs"] == completed["elapsedMs"]

    # Turn-start reset drops a terminal tracker but leaves an in-flight one alone.
    agent._current_turn_id = "turn-2"
    cs.clear_for_turn(agent)
    assert cs.current(agent) is None
    running = cs.begin(agent, emit=False)
    running.started()
    cs.clear_for_turn(agent)
    assert cs.current(agent) is running


def test_provider_error_mentioning_timeout_is_not_labelled_timeout():
    """nit: timeout detection is typed / guard-event based, never a substring of the error."""

    def fake_create(**kwargs):
        raise RuntimeError("400 unsupported parameter: timeout hint")

    agent = _checkpoint_agent(responses_create=fake_create)
    outcome: dict[str, Any] = {}
    result = try_native_manual_compaction(
        agent, list(_MESSAGES), system_message="System prompt", force=True, focus_topic=None,
        outcome=outcome,
    )
    assert result is None and outcome["reason"] == "rejected"


def test_compaction_phase_ladder_never_regresses():
    """nit: a second lifecycle cannot move the phase ladder backwards (started after waiting)."""
    agent = _status_agent()
    run = cs.begin(agent, method="local_summary", emit=False)
    run.started()
    run.waiting()
    before = len(agent.events)
    payload = run.started()
    assert payload["phase"] == "waiting"
    assert run.phase == "waiting"
    assert len(agent.events) == before


def test_unattributable_checkpoint_estimate_refuses_the_send(monkeypatch):
    """M4: an estimate that cannot be attributed is None, never 0 — the fit check refuses to send."""
    from agent.native_manual_compaction import _checkpoint_fit, _request_estimate

    agent = _checkpoint_agent()
    unknown_body = {"input": "x" * 100, "mystery_history": [{"content": "y"}]}
    assert _request_estimate(unknown_body) is None
    fits, info = _checkpoint_fit(agent, unknown_body)
    assert fits is False and info["reason"] == "unknown_estimate"


def test_checkpoint_fit_refuses_when_the_estimator_raises(monkeypatch):
    from agent.native_manual_compaction import _checkpoint_fit, _request_estimate

    agent = _checkpoint_agent()
    monkeypatch.setattr(
        "agent.chat_completion_helpers.estimate_request_context_tokens",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("estimator unavailable")),
    )
    assert _request_estimate({"input": "x"}) is None
    fits, info = _checkpoint_fit(agent, {"input": "x"})
    assert fits is False and info["reason"] == "unknown_estimate"


def test_unknown_estimate_never_dispatches_a_checkpoint_request(monkeypatch):
    from agent import native_manual_compaction as nmc

    captured: list[dict[str, Any]] = []
    agent = _checkpoint_agent(responses_create=lambda **kw: captured.append(kw))
    monkeypatch.setattr(nmc, "_request_estimate", lambda _kwargs: None)
    outcome: dict[str, Any] = {}
    result = try_native_manual_compaction(
        agent, list(_MESSAGES), system_message="System prompt", force=False, focus_topic=None,
        automatic=True, outcome=outcome,
    )
    assert result is None and captured == []
    assert outcome["reason"] == "unknown_estimate"


def test_portable_fixture_179_fixed_expectations_hold():
    """The portable fixture (boundary sweeps + precedence + settlement + status) matches the
    fixed expectations on this branch."""
    import sys
    from pathlib import Path

    fixture_dir = Path(__file__).resolve().parents[1] / "fixtures" / "compaction_scheduling"
    sys.path.insert(0, str(fixture_dir))
    try:
        import driver_179

        observations = driver_179.run_scenario()["observations"]
    finally:
        if str(fixture_dir) in sys.path:
            sys.path.remove(str(fixture_dir))
    expectations = json.loads((fixture_dir / "expectations_179.fixed.json").read_text(encoding="utf-8"))
    mismatches = {
        key: (expected, observations.get(key))
        for key, expected in expectations.items()
        if key not in {"expect", "description"} and observations.get(key) != expected
    }
    assert mismatches == {}, mismatches
