"""Regression tests for issue #192 (P1-P4) on Hermes v1.1.2.

P1: tri-state output-reserve semantics shared by decision + send-side admission gate.
P2-a: native checkpoint guard reads auxiliary.<task>.no_progress_timeout and clamps budget.
P2-b: compaction lifecycle items count as progress; text/reasoning sensitivity unchanged.
P3: bounded native retry policy, private retry pool, interrupt/fallback/commit semantics.
P4: attempt-ledger fields ride the existing compaction status channel (ACP + telemetry).
"""

from __future__ import annotations

import inspect
import json
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from tests.agent.test_native_manual_compaction import _make_agent, _sample_messages


# --------------------------------------------------------------------------- P1


def _p1_agent(*, max_tokens=None, compressor_max_tokens=None):
    compressor = SimpleNamespace(
        max_tokens=compressor_max_tokens, context_length=272_000, threshold_tokens=231_200,
    )
    return SimpleNamespace(
        api_mode="codex_responses", provider="openai-codex",
        base_url="https://chatgpt.com/backend-api/codex", model="gpt-6.3-astra",
        max_tokens=max_tokens, context_compressor=compressor,
        compression_enabled=True, compression_checkpoint_required=False,
        codex_responses_native_compaction="auto", client=None, tools=None,
        _codex_reasoning_replay_enabled=True,
    )


def test_p1_reserve_tri_state_matches_send_gate(monkeypatch):
    from agent.compaction import decision as D
    from agent.compaction import conversation_compression_deadline as deadline

    monkeypatch.setattr(D, "_native_payload", lambda agent: [{"type": "context_management"}])

    uncapped = _p1_agent()
    d = D.decide_compaction(uncapped, pressure_tokens=200_000, messages=[])
    assert (d.method, d.reason, d.reserve) == ("inline_native", "ordinary_fits", 0)
    assert deadline.configured_output_reserve(uncapped) == d.reserve == 0
    assert deadline.request_fits_with_output_reserve(uncapped, 200_000) is True

    capped = _p1_agent(max_tokens=8192)
    d = D.decide_compaction(capped, pressure_tokens=200_000, messages=[])
    assert (d.method, d.reason, d.reserve) == ("inline_native", "ordinary_fits", 8192)
    assert deadline.configured_output_reserve(capped) == d.reserve == 8192

    compressor_capped = _p1_agent(compressor_max_tokens=4096)
    d = D.decide_compaction(compressor_capped, pressure_tokens=200_000, messages=[])
    assert d.method == "inline_native" and d.reserve == 4096
    assert deadline.configured_output_reserve(compressor_capped) == 4096

    # Non-native uncapped stays conservatively unknown in the decision, but the send-side
    # admission gate keeps the historical "uncapped -> 0" semantics so the #163542 pause guard
    # still admits a request that fits the window.
    monkeypatch.setattr(D, "_native_payload", lambda agent: None)
    non_native = _p1_agent()
    d = D.decide_compaction(non_native, pressure_tokens=200_000, messages=[])
    assert (d.method, d.reason, d.reserve) == ("local_summary", "native_unsupported", None)
    assert D.resolve_output_reserve(non_native, native_route=False) is None
    assert deadline.configured_output_reserve(non_native) == 0
    assert deadline.request_fits_with_output_reserve(non_native, 1_000) is True

    from agent.compaction.turn.preflight_flow import TurnCompactionGuard

    guard = TurnCompactionGuard()
    guard.paused = True
    assert guard.admits_skip(non_native, 100_000) is True
    assert guard.admits_skip(non_native, 300_000) is False


# --------------------------------------------------------------------------- P2


def test_p2b_compaction_events_count_as_progress_without_losing_stall_sensitivity():
    from agent.codex_runtime import _codex_event_has_content as has

    events = {
        "text_delta": ({"type": "response.output_text.delta", "delta": "hi"}, True),
        "reasoning_delta": ({"type": "response.reasoning_summary_text.delta", "delta": "x"}, True),
        "empty_text_delta": ({"type": "response.output_text.delta", "delta": ""}, False),
        "function_call_added": ({"type": "response.output_item.added", "item": {
            "type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"}}, True),
        "function_call_added_empty": ({"type": "response.output_item.added", "item": {
            "type": "function_call"}}, False),
        "compaction_item_added": ({"type": "response.output_item.added", "item": {
            "type": "compaction", "encrypted_content": "OPAQUE"}}, True),
        "compaction_item_done": ({"type": "response.output_item.done", "item": {
            "type": "compaction", "encrypted_content": "OPAQUE"}}, True),
        "response_created": ({"type": "response.created"}, False),
        "response_in_progress": ({"type": "response.in_progress"}, False),
        "keepalive": ({"type": "response.keepalive"}, False),
        "output_item_done_text": ({"type": "response.output_item.done", "item": {
            "type": "message", "content": []}}, False),
    }
    for label, (event, expected) in events.items():
        assert bool(has(event)) is expected, label


def test_p2a_native_guard_reads_task_override_and_clamps_budget(monkeypatch):
    from agent import auxiliary_client as aux
    from agent.compaction import native_compaction as NC
    from agent.compaction import native_retry as NR

    recorded: list[float] = []
    real_guard = aux._CodexStreamGuard

    class RecordingGuard(real_guard):
        def __init__(self, client, total, no_progress_timeout=None):
            super().__init__(client, total, no_progress_timeout=no_progress_timeout)
            recorded.append(self.no_progress_timeout)

    monkeypatch.setattr(aux, "_CodexStreamGuard", RecordingGuard)
    # A completed checkpoint with no retry path.
    def ok(**kwargs):
        return SimpleNamespace(
            status="completed",
            output=[SimpleNamespace(type="compaction", id="cmp", encrypted_content="opaque")],
        )

    # Default: no task override -> native 180s window (budget 300 does not clamp it).
    monkeypatch.setattr(aux, "_get_task_no_progress_timeout", lambda task: None)
    agent = _make_agent(responses_create=ok)
    agent._resolved_api_call_timeout = lambda: 300.0
    assert NR.NATIVE_NO_PROGRESS_SECONDS == 180.0
    assert NC.try_native_manual_compaction(
        agent, _sample_messages(), system_message="Sys", force=True, focus_topic=None,
    ) is not None
    assert recorded[-1] == 180.0

    # Configured override is honoured.
    monkeypatch.setattr(aux, "_get_task_no_progress_timeout", lambda task: 120.0)
    agent2 = _make_agent(responses_create=ok)
    agent2._resolved_api_call_timeout = lambda: 300.0
    assert NC.try_native_manual_compaction(
        agent2, _sample_messages(), system_message="Sys", force=True, focus_topic=None,
    ) is not None
    assert recorded[-1] == 120.0

    # Configured override is still clamped to the remaining total budget.
    agent3 = _make_agent(responses_create=ok)
    agent3._resolved_api_call_timeout = lambda: 5.0
    assert NC.try_native_manual_compaction(
        agent3, _sample_messages(), system_message="Sys", force=True, focus_topic=None,
    ) is not None
    assert recorded[-1] <= 5.0


# --------------------------------------------------------------------------- P3 policy


class _StatusError(Exception):
    def __init__(self, code: int, headers: dict | None = None):
        super().__init__(f"http {code}")
        self.status_code = code
        self.response = SimpleNamespace(status_code=code, headers=headers or {})


def test_p3_retry_classification_backoff_and_retry_after():
    from agent.compaction import native_retry as R

    assert R.NATIVE_NO_PROGRESS_SECONDS == 180.0
    assert tuple(R.NATIVE_RETRY_BACKOFFS) == (1.0, 3.0)
    assert R.MAX_RETRY_AFTER_SECONDS == 30.0

    for exc in (TimeoutError(), httpx.ReadError("reset"), httpx.ConnectError("refused"),
                OSError(32, "EPIPE"), OSError(60, "ETIMEDOUT"), OSError(104, "ECONNRESET"),
                _StatusError(429), _StatusError(503)):
        assert R.classify_failure(exc) == "retry", repr(exc)
    for exc in (OSError(1, "EPERM"), _StatusError(401), _StatusError(403), _StatusError(400),
                _StatusError(404), _StatusError(422), ValueError("bad")):
        assert R.classify_failure(exc) == "fallback", repr(exc)

    # SDK-wrapped connect/read failures before a stream exists (the normal responses.create
    # shape) must still retry, while an HTTP status error keeps its status semantics.
    import openai

    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    assert R.classify_failure(openai.APIConnectionError(request=request)) == "retry"
    assert R.classify_failure(openai.APITimeoutError(request=request)) == "retry"
    try:
        try:
            raise httpx.ConnectError("refused")
        except httpx.ConnectError as cause:
            raise openai.APIConnectionError(request=request) from cause
    except openai.APIConnectionError as wrapped:
        assert R.classify_failure(wrapped) == "retry"
    sdk_auth = openai.AuthenticationError(
        "bad key", response=httpx.Response(401, request=request), body=None,
    )
    assert R.classify_failure(sdk_auth) == "fallback"

    plain = _StatusError(503)
    assert [R.retry_delay(plain, i) for i in (0, 1, 2, 7)] == [1.0, 3.0, 3.0, 3.0]
    assert R.retry_delay(_StatusError(429, {"Retry-After": "5"}), 0) == 5.0
    assert R.retry_delay(_StatusError(429, {"retry-after": "600"}), 0) == 30.0
    assert R.retry_delay(_StatusError(503, {"Retry-After": "0"}), 0) == 1.0


def test_p3_interruptible_backoff_stops_immediately_or_waits():
    from agent.compaction import native_retry as R

    class Flag:
        def __init__(self):
            self._interrupt_requested = False

    flag = Flag()
    flag._interrupt_requested = True
    t0 = time.monotonic()
    assert R.interruptible_backoff(flag, 5.0) is True
    assert time.monotonic() - t0 < 0.1

    clear = Flag()
    t0 = time.monotonic()
    assert R.interruptible_backoff(clear, 0.2) is False
    elapsed = time.monotonic() - t0
    assert 0.15 <= elapsed < 0.8

    pending = Flag()
    timer = threading.Timer(0.05, setattr, (pending, "_interrupt_requested", True))
    timer.start()
    t0 = time.monotonic()
    try:
        assert R.interruptible_backoff(pending, 5.0) is True
    finally:
        timer.cancel()
    assert time.monotonic() - t0 < 1.0


# --------------------------------------------------------------------------- P3 integration


def _success_response():
    return SimpleNamespace(
        status="completed",
        output=[SimpleNamespace(type="compaction", id="cmp_retry", encrypted_content="opaque_blob")],
    )


def _record_commit(agent):
    commits: list[int] = []
    original = agent.context_compressor.note_native_compaction_checkpoint

    def wrapped():
        commits.append(1)
        return original()

    agent.context_compressor.note_native_compaction_checkpoint = wrapped
    return commits


def test_p3_transient_failure_retries_on_private_pool_and_commits_once(monkeypatch):
    from agent.compaction import native_compaction as NC
    from agent.compaction import native_retry as NR

    shared_calls: list[dict] = []
    private_calls: list[dict] = []

    def shared_create(**kwargs):
        shared_calls.append(kwargs)
        if len(shared_calls) == 1:
            raise httpx.ReadError("connection reset before headers")
        return _success_response()

    def private_create(**kwargs):
        private_calls.append(kwargs)
        return _success_response()

    build_calls: list[bool] = []
    private_client = SimpleNamespace(
        responses=SimpleNamespace(create=private_create), close=lambda: None,
    )

    def build_private(agent):
        build_calls.append(True)
        return private_client

    delays: list[float] = []
    monkeypatch.setattr(NC, "_build_private_retry_client", build_private)
    monkeypatch.setattr(NR, "interruptible_backoff", lambda guard, seconds: delays.append(seconds) or False)

    agent = _make_agent(responses_create=shared_create)
    commits = _record_commit(agent)
    compacted = NC.try_native_manual_compaction(
        agent, _sample_messages(), system_message="Sys", force=True, focus_topic=None,
    )
    assert compacted is not None
    assert len(shared_calls) == 1
    assert len(private_calls) == 1, "retry must use the freshly built private client"
    assert build_calls == [True]
    assert delays == [1.0]
    assert commits == [1], "checkpoint must be committed exactly once"


def test_p3_bounded_retries_exhaust_then_fallback(monkeypatch):
    from agent.compaction import native_compaction as NC
    from agent.compaction import native_retry as NR

    shared_calls: list[int] = []
    private_calls: list[int] = []

    def shared_create(**kwargs):
        shared_calls.append(1)
        raise httpx.ConnectError("connect failed")

    def private_create(**kwargs):
        private_calls.append(1)
        raise httpx.ConnectError("connect failed")

    private_client = SimpleNamespace(
        responses=SimpleNamespace(create=private_create), close=lambda: None,
    )
    delays: list[float] = []
    monkeypatch.setattr(NC, "_build_private_retry_client", lambda agent: private_client)
    monkeypatch.setattr(NR, "interruptible_backoff", lambda guard, seconds: delays.append(seconds) or False)

    agent = _make_agent(responses_create=shared_create)
    commits = _record_commit(agent)
    assert NC.try_native_manual_compaction(
        agent, _sample_messages(), system_message="Sys", force=True, focus_topic=None,
    ) is None
    assert len(shared_calls) == 1
    assert len(private_calls) == 2, "initial attempt plus at most two bounded retries"
    assert delays == [1.0, 3.0]
    assert commits == []


def test_p3_guard_no_progress_timeout_falls_back_without_retry(monkeypatch):
    from agent import auxiliary_client as aux
    from agent.compaction import native_compaction as NC
    from agent.compaction import native_retry as NR

    real_guard = aux._CodexStreamGuard

    class TimedOutGuard(real_guard):
        def __init__(self, client, total, no_progress_timeout=None):
            super().__init__(client, total, no_progress_timeout=no_progress_timeout)
            self.timed_out.set()

    monkeypatch.setattr(aux, "_CodexStreamGuard", TimedOutGuard)
    calls: list[int] = []
    built: list[int] = []
    slept: list[float] = []

    def create(**kwargs):
        calls.append(1)
        raise TimeoutError("no-progress timeout")

    monkeypatch.setattr(NC, "_build_private_retry_client", lambda agent: built.append(1) or None)
    monkeypatch.setattr(NR, "interruptible_backoff", lambda guard, seconds: slept.append(seconds) or False)

    agent = _make_agent(responses_create=create)
    commits = _record_commit(agent)
    assert NC.try_native_manual_compaction(
        agent, _sample_messages(), system_message="Sys", force=True, focus_topic=None,
    ) is None
    assert len(calls) == 1, "a guard no-progress timeout must not be retried"
    assert built == [] and slept == [] and commits == []


@pytest.mark.parametrize("exc", [_StatusError(401), _StatusError(400), ValueError("bad request")])
def test_p3_auth_and_parameter_errors_fall_back_without_retry(monkeypatch, exc):
    from agent.compaction import native_compaction as NC
    from agent.compaction import native_retry as NR

    calls: list[int] = []

    def create(**kwargs):
        calls.append(1)
        raise exc

    built: list[int] = []
    slept: list[float] = []
    monkeypatch.setattr(NC, "_build_private_retry_client", lambda agent: built.append(1) or None)
    monkeypatch.setattr(NR, "interruptible_backoff", lambda guard, seconds: slept.append(seconds) or False)

    agent = _make_agent(responses_create=create)
    commits = _record_commit(agent)
    assert NC.try_native_manual_compaction(
        agent, _sample_messages(), system_message="Sys", force=True, focus_topic=None,
    ) is None
    assert len(calls) == 1
    assert built == [] and slept == [] and commits == []


def test_p3_interrupt_stops_without_retry_or_fallback(monkeypatch):
    from agent.auxiliary_client import AuxiliaryExplicitCancellation, aux_interrupt_protection
    from agent.compaction import native_compaction as NC
    from agent.compaction import native_retry as NR

    cancel = threading.Event()
    calls: list[int] = []

    def create(**kwargs):
        calls.append(1)
        cancel.set()
        raise httpx.ReadError("closed by user")

    built: list[int] = []
    slept: list[float] = []
    monkeypatch.setattr(NC, "_build_private_retry_client", lambda agent: built.append(1) or None)
    monkeypatch.setattr(NR, "interruptible_backoff", lambda guard, seconds: slept.append(seconds) or False)

    agent = _make_agent(responses_create=create)
    commits = _record_commit(agent)
    with aux_interrupt_protection(cancel_check=cancel.is_set):
        with pytest.raises(AuxiliaryExplicitCancellation):
            NC.try_native_manual_compaction(
                agent, _sample_messages(), system_message="Sys", force=True, focus_topic=None,
            )
    assert len(calls) == 1
    assert built == [] and slept == [] and commits == []


def test_p3_private_retry_client_uses_shared_false_and_zero_sdk_retries(monkeypatch):
    from agent import codex_headers, process_bootstrap, served_model, ssl_verify
    from agent.compaction import native_compaction as NC

    built: list[tuple] = []
    fake_http = object()

    def fake_build(url, *, verify=True, shared=True, async_mode=False):
        built.append((url, shared))
        return fake_http

    captured: dict = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def close(self):
            pass

    monkeypatch.setattr(process_bootstrap, "build_keepalive_http_client", fake_build)
    monkeypatch.setattr(process_bootstrap, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(ssl_verify, "resolve_httpx_verify", lambda **kw: True)
    monkeypatch.setattr(codex_headers, "apply_required_codex_headers", lambda *a, **kw: None)
    monkeypatch.setattr(served_model, "install_llm_response_hook", lambda client: client)

    agent = SimpleNamespace(
        base_url="https://api.example.com/v1",
        _client_kwargs={
            "api_key": "test-key", "base_url": "https://api.example.com/v1",
            "http_client": object(), "max_retries": 5,
        },
    )
    client = NC._build_private_retry_client(agent)
    assert client is not None
    assert built == [("https://api.example.com/v1", False)]
    assert captured["http_client"] is fake_http
    assert captured["max_retries"] == 0


def test_p3_private_retry_client_preserves_tls_and_closes_on_constructor_failure(monkeypatch):
    from agent import codex_headers, process_bootstrap, served_model, ssl_verify
    from agent.compaction import native_compaction as NC

    resolve_calls: list[dict] = []
    build_calls: list[tuple] = []
    closed: list[int] = []

    class FakeHTTP:
        def close(self):
            closed.append(1)

    def fake_resolve(**kw):
        resolve_calls.append(kw)
        return "VERIFY_OBJ"

    def fake_build(url, *, verify=True, shared=True, async_mode=False):
        build_calls.append((url, verify, shared))
        return FakeHTTP()

    class FailingOpenAI:
        def __init__(self, **kwargs):
            raise RuntimeError("constructor failed")

    monkeypatch.setattr(process_bootstrap, "build_keepalive_http_client", fake_build)
    monkeypatch.setattr(process_bootstrap, "OpenAI", FailingOpenAI)
    monkeypatch.setattr(ssl_verify, "resolve_httpx_verify", fake_resolve)
    monkeypatch.setattr(codex_headers, "apply_required_codex_headers", lambda *a, **kw: None)
    monkeypatch.setattr(served_model, "install_llm_response_hook", lambda client: client)

    agent = SimpleNamespace(
        base_url="https://api.openai.com/v1",
        _client_kwargs={
            "api_key": "test-key", "base_url": "https://api.openai.com/v1",
            "ssl_ca_cert": "/tmp/company-ca.pem", "ssl_verify": False,
        },
    )
    assert NC._build_private_retry_client(agent) is None
    assert resolve_calls == [{
        "ca_bundle": "/tmp/company-ca.pem", "ssl_verify": False,
        "base_url": "https://api.openai.com/v1",
    }]
    assert build_calls == [("https://api.openai.com/v1", "VERIFY_OBJ", False)]
    assert closed == [1], "a private http client must be closed when OpenAI() construction fails"


# --------------------------------------------------------------------------- P3-b pool


def test_p3b_build_keepalive_http_client_shared_flag_and_private_pools(monkeypatch):
    from agent import process_bootstrap
    from agent.process_bootstrap import build_keepalive_http_client

    for name in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy",
                 "all_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    process_bootstrap.close_shared_transports()
    try:
        params = inspect.signature(build_keepalive_http_client).parameters
        assert "shared" in params and params["shared"].default is True

        shared_a = build_keepalive_http_client("https://api.example.com/v1")
        shared_b = build_keepalive_http_client("https://api.example.com/v1")
        private_a = build_keepalive_http_client("https://api.example.com/v1", shared=False)
        private_b = build_keepalive_http_client("https://api.example.com/v1", shared=False)
        try:
            assert type(shared_a._transport).__name__ == "_SharedTransport"
            assert shared_a._transport._inner is shared_b._transport._inner

            assert type(private_a._transport).__name__ == "HTTPTransport"
            assert not hasattr(private_a._transport, "_inner")
            assert private_a._transport._pool is not shared_a._transport._inner._pool
            assert private_a._transport._pool is not private_b._transport._pool
        finally:
            for client in (shared_a, shared_b, private_a, private_b):
                client.close()
    finally:
        process_bootstrap.close_shared_transports()


# --------------------------------------------------------------------------- P4


def _status_frames_agent():
    frames: list[tuple] = []

    def callback(kind, text, **kwargs):
        frames.append((kind, text, kwargs.get("compaction")))

    return SimpleNamespace(status_callback=callback), frames


def test_p4_status_payload_defaults_null_and_hydrates_content_free_fields():
    from agent.compaction import status as S

    run = S.CompactionStatus(SimpleNamespace(), method="local_summary")
    default = run.payload("started")
    for key in S.ATTEMPT_FIELDS:
        assert key in default and default[key] is None, key
    for old_key in ("id", "phase", "method", "fallbackReason", "elapsedMs", "adopted", "retained", "retryable"):
        assert old_key in default

    run.apply_attempt({
        "attempt_id": "att-1",
        "commit_status": "committed",
        "failure_class": "none",
        "aux_provider": "openrouter",
        "aux_model": "gpt-summary",
        "tokens_before": 12000,
        "tokens_after": 3200,
        "effective_threshold": 9000,
        "context_limit": 10000,
        "summary_generation_ms": 420,
        "aux_call_duration_ms": 450,
        "commit_ms": 12,
        "queue_wait_ms": 7,
        # Anything outside the allow-list must never reach the status frame.
        "messages": "SECRET PROMPT BODY",
        "summary": "SECRET SUMMARY",
        "error": "Authorization: Bearer TESTTOKEN123",
    })
    data = run.payload("completed", adopted=True)
    assert data["phase"] == "completed" and data["adopted"] is True
    assert data["commitStatus"] == "committed"
    assert data["failureClass"] == "none"
    assert data["auxProvider"] == "openrouter" and data["auxModel"] == "gpt-summary"
    assert data["tokensBefore"] == 12000 and data["tokensAfter"] == 3200
    assert data["effectiveThreshold"] == 9000 and data["contextLimit"] == 10000
    assert data["summaryGenerationMs"] == 420 and data["auxCallDurationMs"] == 450
    assert data["commitMs"] == 12 and data["queueWaitMs"] == 7
    serialized = json.dumps(data)
    for secret in ("SECRET", "TESTTOKEN123"):
        assert secret not in serialized
    assert "messages" not in data and "summary" not in data and "error" not in data


def test_p4_unknown_enum_collapses_and_bad_types_degrade_to_null():
    from agent.compaction import status as S

    run = S.CompactionStatus(SimpleNamespace(), method="local_summary")
    run.apply_attempt({
        "commit_status": "invented-status",
        "failure_class": "free text with prompt content",
        "aux_model": 123,
        "tokens_before": "not-an-int",
        "summary_generation_ms": True,
    })
    data = run.payload("failed")
    assert data["commitStatus"] == "other"
    assert data["failureClass"] == "other"
    assert data["auxModel"] is None
    assert data["tokensBefore"] is None
    assert data["summaryGenerationMs"] is None


def test_p4_record_attempt_emits_terminal_frames_and_reuses_active_run():
    from agent.compaction import status as S

    agent, frames = _status_frames_agent()
    completed = S.record_attempt(agent, {
        "attempt_id": "att-ok", "method": "llm_summary", "commit_status": "committed",
        "failure_class": "none", "history_rewritten": True, "tokens_before": 500,
        "aux_provider": "openrouter", "aux_model": "sum-model", "messages": "SECRET PROMPT",
    })
    assert completed["phase"] == "completed" and completed["adopted"] is True
    assert completed["method"] == "local_summary"
    assert completed["commitStatus"] == "committed" and completed["failureClass"] == "none"
    assert completed["tokensBefore"] == 500 and completed["auxModel"] == "sum-model"
    assert completed["effectiveThreshold"] is None and completed["failureClass"] != "other"
    assert len(frames) == 1 and frames[0][0] == "compaction"
    assert "SECRET" not in json.dumps(frames[0][2])

    agent2, frames2 = _status_frames_agent()
    failed = S.record_attempt(agent2, {
        "attempt_id": "att-fail", "method": "llm_summary", "commit_status": "failed",
        "failure_class": "summary_server_failure",
    })
    assert failed["phase"] == "failed" and failed["adopted"] is False
    assert failed["commitStatus"] == "failed"
    assert failed["failureClass"] == "summary_server_failure"
    assert failed["retryable"] is True
    assert len(frames2) == 1

    agent3, frames3 = _status_frames_agent()
    cancelled = S.record_attempt(agent3, {
        "attempt_id": "att-cancel", "method": "llm_summary", "commit_status": "aborted",
        "failure_class": "commit_fence_cancelled",
    })
    assert cancelled["phase"] == "cancelled" and cancelled["adopted"] is False
    assert cancelled["failureClass"] == "commit_fence_cancelled"

    # Active run: same id is reused, no parallel channel is created.
    agent4, frames4 = _status_frames_agent()
    run = S.begin(agent4, method="local_summary")
    started_id = run.id
    S.record_attempt(agent4, {
        "attempt_id": "att-active", "commit_status": "failed", "failure_class": "summary_server_failure",
    })
    assert S.current(agent4) is run and run.id == started_id
    assert all(frame[2]["id"] == started_id for frame in frames4)
    assert frames4[-1][2]["failureClass"] == "summary_server_failure"


@pytest.mark.parametrize("failure_class", [
    "would_grow", "no_progress", "empty_transcript", "attempt_superseded", "snapshot_stale",
])
def test_p4_deliberate_aborts_do_not_emit_retry_failure(failure_class):
    from agent.compaction import status as S

    agent, frames = _status_frames_agent()
    result = S.record_attempt(agent, {
        "attempt_id": f"att-{failure_class}", "method": "llm_summary",
        "commit_status": "aborted", "failure_class": failure_class,
    })
    assert result is None
    assert frames == []
    assert S.current(agent) is None


def test_p4_telemetry_attempt_ledger_reaches_status_channel(monkeypatch):
    from agent.compaction import conversation_compression_telemetry as T

    frames: list[tuple] = []
    agent, _ = _status_frames_agent()
    agent.status_callback = lambda kind, text, **kw: frames.append((kind, text, kw.get("compaction")))
    agent.session_id = "sess-p4"
    agent.provider = "openrouter"
    agent.model = "main-model"
    agent.base_url = "https://openrouter.ai/api/v1"
    agent.api_mode = "chat_completions"
    agent._compression_attempt_id = "att-telemetry"
    agent.context_compressor = SimpleNamespace(
        _last_compression_telemetry={
            "attempt_id": "att-telemetry", "method": "llm_summary",
            "tokens_before": 900, "tokens_after": 300, "tokens_reclaimed": 600,
            "summarizer_provider": "openrouter", "summarizer_model": "sum-model-x",
            "threshold_tokens": 2000, "context_limit": 4000,
            "summary_generation_ms": 40, "aux_call_duration_ms": 50,
            "queue_wait_ms": 2,
        },
        context_length=4000, _resolved_context_length=4000, _threshold_tokens=2000,
    )
    monkeypatch.setattr(T, "_log_attempt_record", lambda payload: None)
    monkeypatch.setattr(T, "publish_attempt", lambda agent, payload: None)
    import hermes_cli.observability.shared_metrics_events as SME

    monkeypatch.setattr(SME, "finish_compression_attempt", lambda *a, **kw: None)

    T._emit_compression_attempt_telemetry(
        agent, started_at=time.monotonic() - 0.01, commit_status="committed",
        split_status="in_place_committed", history_rewritten=True,
    )
    assert frames, "attempt telemetry never reached status_callback"
    payload = frames[-1][2]
    assert payload["phase"] == "completed" and payload["adopted"] is True
    assert payload["commitStatus"] == "committed"
    assert payload["failureClass"] is None
    assert payload["method"] == "local_summary"
    assert payload["auxProvider"] == "openrouter" and payload["auxModel"] == "sum-model-x"
    assert payload["tokensBefore"] == 900 and payload["tokensAfter"] == 300
    assert payload["effectiveThreshold"] == 2000 and payload["contextLimit"] == 4000
    assert payload["summaryGenerationMs"] == 40 and payload["auxCallDurationMs"] == 50
    assert payload["queueWaitMs"] == 2 and payload["commitMs"] is None


def test_p4_acp_frame_maps_attempt_fields_and_legacy_payload_defaults_null():
    from acp_adapter.events import make_status_update
    from agent.compaction import status as S

    legacy = {
        "id": "cmp-legacy", "phase": "failed", "method": "local_summary",
        "fallbackReason": None, "elapsedMs": 55, "adopted": False,
        "retained": "turn", "retryable": True,
    }
    update = make_status_update("compacting", "failed", None, None, compaction=legacy)
    data = update.field_meta["hermes"]["compaction"]
    for old_key in ("id", "phase", "method", "fallbackReason", "elapsedMs", "adopted", "retained", "retryable"):
        assert data[old_key] == legacy[old_key]
    for key in S.ATTEMPT_FIELDS:
        assert key in data and data[key] is None, key

    full = {
        **legacy,
        "commitStatus": "failed", "failureClass": "timeout", "auxProvider": "openrouter",
        "auxModel": "sum-model", "tokensBefore": 1000, "tokensAfter": None,
        "effectiveThreshold": 2100, "contextLimit": 3000, "summaryGenerationMs": 80,
        "auxCallDurationMs": 90, "commitMs": 4, "queueWaitMs": 1,
    }
    update2 = make_status_update("compacting", "failed", None, None, compaction=full)
    data2 = update2.field_meta["hermes"]["compaction"]
    for key, value in full.items():
        assert data2[key] == value, key
