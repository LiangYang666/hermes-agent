"""Failing-before reproduction for issue #180 D on Hermes v1.1.2: a soft compression deferral
must continue the turn once a compatible prepared pass commits (not merely settle as a
completed/deferred shell with steps unsent or duplicated).

Scenario (the #179/#178 topology): one accepted turn, one counted tool action, a compatible
prepared pass held on a gate, the summary-failure cooldown armed and an attested in-process
deferral marker. The real ``run_conversation`` loop and real request builder run offline with
a controlled provider transport; the gate opens within the continuation deadline.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

from agent.compaction.prepared_compaction import PreparedCompaction, maybe_prepare

WINDOW = 250_000
RESERVE = 16_000
THRESHOLD = 200_000


def _deferred_turn(*, release_after: float, max_wait: float = 10.0, cancel_after: float | None = None):
    from agent.compaction.compression_lock_attestation import (
        DeferredSession, attest_in_place_fenced, deferred_session, lease_bound, withdraw,
    )
    from tests.agent.test_413_compression import _mock_response, _new_test_agent

    agent = _new_test_agent()
    agent._empty_content_retries = 0
    agent.deferred_continuation_max_seconds = max_wait
    cc = agent.context_compressor
    cc.context_length = WINDOW
    cc.threshold_tokens = THRESHOLD
    cc.max_tokens = RESERVE
    agent.max_tokens = RESERVE
    agent._request_pressure_anchored = True
    cc.last_real_prompt_tokens = 225_000
    cc.prepared_compaction = PreparedCompaction()

    gate = threading.Event()
    summary_calls: list[str] = []

    def _generate_summary(turns, focus_topic=None, memory_context="", bypass_cooldown=False):
        summary_calls.append(threading.current_thread().name)
        if threading.current_thread().name == "compaction-prepare":
            gate.wait(30.0)
        return cc._with_summary_prefix("Summary v1 of the prior turns.")

    cc._generate_summary = _generate_summary
    prior = []
    for i in range(15):
        prior.append({"role": "user", "content": f"q{i} " + ("p" * 30_000)})
        prior.append({"role": "assistant", "content": f"a{i} " + ("q" * 30_000)})
    messages = prior + [{"role": "user", "content": "hello"}]
    cc.last_prompt_tokens = 240_000
    thread = maybe_prepare(agent, messages, origin="tool-batch")
    if thread is None:
        return {"error": "prepare returned no worker"}
    cc._summary_failure_cooldown_until = time.monotonic() + 60

    sess = cc._session_id
    holder = "issue180d-holder"
    attest_in_place_fenced(holder, lease_bound(60))
    marker_active = threading.Event()
    marker_active.set()
    marker = DeferredSession(sess, holder, lambda: marker_active.is_set())
    token = deferred_session.set(marker)

    tc = SimpleNamespace(id="tc-d", type="function", function=SimpleNamespace(
        name="web_search", arguments='{"query":"big"}'))
    responses = [
        _mock_response(content="", finish_reason="stop", tool_calls=[tc]),
        _mock_response(content="Done after continuation", finish_reason="stop"),
    ]
    sent: list[dict] = []
    tool_calls: list[tuple] = []
    compress_calls: list[dict] = []
    real_compress = agent._compress_context

    release_timer: dict = {}

    def _record(**kwargs):
        if not sent and "release" not in release_timer:
            t = threading.Timer(release_after, _release)
            t.start()
            release_timer["release"] = t
        sent.append(kwargs)
        return responses.pop(0) if responses else _mock_response(content="extra", finish_reason="stop")

    agent.client.chat.completions.create.side_effect = _record
    cancel_holder: dict = {}

    def _tool(name, arguments, *a, **k):
        tool_calls.append((name, arguments))
        if cancel_after is not None:
            def _cancel():
                agent._interrupt_requested = True

            ct = threading.Timer(cancel_after, _cancel)
            ct.start()
            cancel_holder["timer"] = ct
        return "HEAD-D " + ("y" * 42_000) + " TAIL-D"

    def _compress(*args, **kwargs):
        compress_calls.append(kwargs)
        return real_compress(*args, **kwargs)

    agent._compress_context = _compress

    def _release():
        gate.set()
        marker_active.clear()

    try:
        with (
            patch("tools.calls.handle_function_call", side_effect=_tool),
            patch.object(agent, "_persist_session"), patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("hello", conversation_history=prior)
    finally:
        gate.set()
        marker_active.clear()
        deferred_session.reset(token)
        withdraw(holder)
        if "release" in release_timer:
            release_timer["release"].cancel()
        if "timer" in cancel_holder:
            cancel_holder["timer"].cancel()
    return {
        "result": result, "sent": sent, "tool_calls": tool_calls, "compress_calls": compress_calls,
        "summary_calls": summary_calls, "agent": agent,
    }


def test_deferred_turn_continues_unsent_step_once_after_prepared_pass_commits():
    out = _deferred_turn(release_after=0.4)
    assert "error" not in out, out
    result = out["result"]
    assert result.get("completed") is True and not result.get("compression_deferred"), (
        "the deferred turn settled without continuing once the compatible prepared pass "
        f"committed: completed={result.get('completed')!r} "
        f"compression_deferred={result.get('compression_deferred')!r} "
        f"error={result.get('error')!r} sent={len(out['sent'])} tool_calls={out['tool_calls']}"
    )
    assert result.get("final_response") == "Done after continuation", (
        f"unexpected final response: {result.get('final_response')!r}"
    )
    assert len(out["sent"]) == 2, f"expected exactly one continuation send, got {len(out['sent'])}"
    assert out["tool_calls"] == [("web_search", {"query": "big"})], (
        f"tool side effects must stay once: {out['tool_calls']}"
    )
    assert result.get("api_calls") == 2


def test_cancelled_deferred_turn_never_continues():
    out = _deferred_turn(release_after=2.0, cancel_after=0.15, max_wait=2.0)
    assert "error" not in out, out
    assert out["sent"] == [] or all(
        "Done after continuation" not in str(m) for m in out["sent"]
    ), "a cancelled turn must not continue after compression commits"
    assert not (out["result"].get("completed") and out["result"].get("final_response") == "Done after continuation")
