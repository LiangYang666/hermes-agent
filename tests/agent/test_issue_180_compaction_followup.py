"""Issue #180 (fork side): A next ordinary request, B same-history retry fit check,
C durable-store registry scope, D automatic continuation of a deferred accepted turn."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests/fixtures/compaction_scheduling"
if str(FIXTURES) not in sys.path:
    sys.path.insert(0, str(FIXTURES))

import driver as base  # noqa: E402
import driver_179 as p179  # noqa: E402

WINDOW = 272_000
RESERVE = 16_000
MARGIN = 4_096
THRESHOLD = 231_200


def _scenario():
    return json.loads((FIXTURES / "scenario_179.json").read_text())


# --------------------------------------------------------------------------- A


def _a_messages():
    tool_body = "HEAD " + ("x" * 1_067_000) + " TAIL"
    messages = [
        {"role": "user", "content": "Start the work. " + ("p" * 400)},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "tool_name": "read_file", "content": tool_body},
        {"role": "user", "content": "Continue with the large task."},
    ]
    return messages, tool_body


def test_issue_180_a_next_ordinary_request_uses_adopted_bounded_tool_result():
    """A: one checkpoint, zero blocking summaries, one continuation; the next ordinary request
    carries the bounded representation (with a retrievable sentinel), never the covered bulk."""
    from agent.compaction_policy import decide_for_agent, payload_wire_estimate
    from agent.turn_api_request import RequestCompactionNeeded, build_request_payload
    from agent.turn_preflight_gate import run_preflight_gate

    messages, tool_body = _a_messages()
    scenario = _scenario()
    config_text = p179._config_text(scenario)
    checkpoint_calls = []

    def recording_checkpoint(**kwargs):
        body = kwargs.get("extra_body") or kwargs
        items = body.get("input") or []
        checkpoint_calls.append({
            "chars": len(json.dumps(body)),
            "ends_with_trigger": bool(items) and items[-1] == {"type": "compaction_trigger"},
            "n_items": len(items),
        })
        return SimpleNamespace(
            status="completed",
            output=[SimpleNamespace(type="compaction", id="cmp_180", encrypted_content="enc_180")],
        )

    with base._hermes_home(config_text):
        agent, compressor = base._build_agent(scenario)
        agent.max_tokens = RESERVE
        compressor.max_tokens = RESERVE
        compressor.last_prompt_tokens = 0
        summary_calls = []
        compressor._generate_summary = lambda *a, **k: summary_calls.append(1) or "Summary"
        fake_client = SimpleNamespace(
            responses=SimpleNamespace(create=recording_checkpoint), close=lambda *a, **k: None,
        )
        api_messages = [{"role": "system", "content": base.SYSTEM_MESSAGE}] + messages
        with patch.object(agent, "client", fake_client), \
             patch("agent.models_dev.get_model_capabilities", lambda *a, **k: None):
            payload_before = agent._build_api_kwargs(api_messages, tools_for_api=[])
            wire_before = payload_wire_estimate(payload_before)
            with pytest.raises(RequestCompactionNeeded) as exc:
                build_request_payload(
                    agent, api_messages=api_messages, _moa_prepared_request=None,
                    tools_for_api=[], system_message=base.SYSTEM_MESSAGE,
                    api_call_count=1, api_request_id="180a-1", effective_task_id="180a",
                    turn_id="turn-a", deferred_pressure=wire_before,
                )
            assert exc.value.decision.reason == "over_budget"
            agent._force_preflight_compaction = True
            gate = run_preflight_gate(
                agent, request_pressure_tokens=wire_before, _moa_prepared_request=None,
                pending_moa_prepared_request=None, messages=messages,
                system_message=base.SYSTEM_MESSAGE, user_message="Continue with the large task.",
                active_system_prompt=base.SYSTEM_MESSAGE, conversation_history=None,
                api_call_count=1, compression_attempts=0, max_compression_attempts=3,
                effective_task_id="180a", final_response=None, failed=False,
                _turn_exit_reason=None, _compression_timeout_exhausted=False,
                _preflight_compression_blocked=False, _provider_overflow_recovery_pending=False,
                _last_preflight_pressure=None,
            )
            decision = getattr(agent, "_last_native_checkpoint_decision", None) or {}
            after = gate.messages
            assistant_row = next(m for m in after if m.get("role") == "assistant")
            tool_rows = [m for m in after if m.get("role") == "tool"]
            # Next ORDINARY request (production builder, checkpoint replay + context_management).
            api_after = [{"role": "system", "content": base.SYSTEM_MESSAGE}] + [
                m for m in after if m.get("role") != "system"
            ]
            payload_after = agent._build_api_kwargs(api_after, tools_for_api=[])
            wire_after = payload_wire_estimate(payload_after)
            decision_after = decide_for_agent(agent, messages=api_after, payload=payload_after)
            import os

            archive_home = Path(os.environ["HERMES_HOME"])

    # counts: one checkpoint, no blocking text summary, checkpoint adopted on the tool_calls row
    assert gate.action == "continue"
    assert len(checkpoint_calls) == 1 and checkpoint_calls[0]["ends_with_trigger"] is True
    assert summary_calls == [], "zero blocking text summaries"
    assert decision.get("commit_outcome") == "committed" and decision.get("bounded_adopted") is True
    assert decision["trimmed_tool_results"] == 1
    # both requests independently: input + reserve + margin <= window
    assert decision["estimate"] + RESERVE + MARGIN <= WINDOW
    assert wire_after + RESERVE + MARGIN <= WINDOW
    assert wire_before + RESERVE + MARGIN > WINDOW, "red before the fix (266,942 wire)"
    assert decision_after.action == "none"
    # covered bulk does not reappear; task / later input / tool facts once; pairing valid
    items = payload_after.get("input") or []
    rendered = json.dumps(items, default=str)
    assert "x" * 5000 not in rendered
    assert sum(1 for i in items if i.get("type") == "compaction") == 1
    calls = [i for i in items if i.get("type") == "function_call"]
    outputs = [i for i in items if i.get("type") == "function_call_output"]
    assert len(calls) == 1 and len(outputs) == 1
    assert calls[0]["call_id"] == outputs[0]["call_id"] == "call_1"
    assert len(assistant_row.get("codex_reasoning_items") or []) >= 1
    assert len(tool_rows) == 1 and tool_rows[0]["tool_call_id"] == "call_1"
    assert "Start the work." in rendered and "Continue with the large task." in rendered
    assert "HEAD " in rendered and " TAIL" in rendered
    # sentinel: the bounded marker names an archived original readable WITHOUT re-running the tool
    bounded_body = tool_rows[0]["content"]
    assert "omitted" in bounded_body and "recoverable" in bounded_body
    assert "cache/pruned/" in bounded_body and "read_file" in bounded_body
    sentinel = bounded_body.split("cache/pruned/", 1)[1].split()[0].strip(" .]}")
    assert sentinel
    archived_path = archive_home / "cache/pruned" / sentinel
    assert archived_path.is_file(), f"archive sentinel missing: {archived_path}"
    assert archived_path.read_text(encoding="utf-8") == tool_body


def test_issue_180_a_bounded_request_that_cannot_fit_never_dispatches():
    """A: if even the bounded checkpoint cannot fit, fail closed (no dispatch, no recovery loop)."""
    captured = []

    def fake_create(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(status="completed", output=[])

    from agent.native_manual_compaction import wrap_compress_with_native_manual
    from tests.agent.test_issue_179_compaction_recovery import _checkpoint_agent, _MESSAGES

    agent = _checkpoint_agent(responses_create=fake_create, window=20_000, reserve=16_000)
    local_calls = []
    wrapped = wrap_compress_with_native_manual(
        agent, lambda msgs, **kw: local_calls.append(msgs) or msgs,
        system_message="System prompt", force=False, focus_topic=None, trigger="pre_api",
    )
    out = wrapped(list(_MESSAGES))
    assert captured == []
    assert local_calls and out is not None
    assert agent._last_native_checkpoint_decision["reason"] == "too_large"


# --------------------------------------------------------------------------- B


@pytest.mark.parametrize("estimate,reserve", [(266_878, 16_000), (234_693, 40_000)])
def test_issue_180_b_same_history_retry_measures_fit_and_terminates_over_budget(estimate, reserve):
    """B: call2 on the same unchanged history must re-measure the payload; over budget -> terminal."""
    from agent.compaction_policy import payload_wire_estimate
    from agent.turn_api_request import (
        RequestCompactionNeeded, RequestOverBudgetTerminal, build_request_payload,
    )

    messages = [
        {"role": "user", "content": "Start the work. " + ("p" * 400)},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "tool_name": "read_file", "content": "small body"},
        {"role": "assistant", "content": "y" * 2000},
        {"role": "user", "content": "Continue with the large task."},
    ]
    scenario = _scenario()
    config_text = p179._config_text(scenario)
    with base._hermes_home(config_text):
        agent, compressor = base._build_agent(scenario)
        agent.max_tokens = reserve
        compressor.max_tokens = reserve
        compressor.last_prompt_tokens = 0
        aligned = p179._calibrate(agent, messages, estimate)
        assert aligned == estimate
        api_messages = [{"role": "system", "content": base.SYSTEM_MESSAGE}] + messages
        with patch("agent.models_dev.get_model_capabilities", lambda *a, **k: None):
            with pytest.raises(RequestCompactionNeeded) as first:
                build_request_payload(
                    agent, api_messages=api_messages, _moa_prepared_request=None,
                    tools_for_api=[], system_message=base.SYSTEM_MESSAGE,
                    api_call_count=1, api_request_id="180b-1", effective_task_id="180b",
                    turn_id="turn-b", deferred_pressure=estimate,
                )
            assert first.value.decision.reason == "over_budget"
            with pytest.raises(RequestOverBudgetTerminal) as second:
                build_request_payload(
                    agent, api_messages=api_messages, _moa_prepared_request=None,
                    tools_for_api=[], system_message=base.SYSTEM_MESSAGE,
                    api_call_count=1, api_request_id="180b-2", effective_task_id="180b",
                    turn_id="turn-b", deferred_pressure=estimate,
                )
            terminal = second.value
            assert payload_wire_estimate is not None
            assert isinstance(terminal.wire, int) and terminal.wire > WINDOW - reserve
            assert terminal.decision.reason == "over_budget"
            # explicit terminal outcome shape (real turn helper)
            from agent.conversation_loop import _over_budget_terminal_result

            state = SimpleNamespace(
                messages=api_messages, conversation_history=None, api_call_count=1, retry_count=0,
                _iteration_budget_charged=False, _retry=None,
            )
            with patch.object(agent, "_persist_session"):
                result = _over_budget_terminal_result(agent, state, terminal)
            assert result["completed"] is False and result["failed"] is True
            assert result["compression_exhausted"] is True
            assert result["failure_retryable"] is False
            assert result["automatic_continuation"] is False
            assert result["retained"] == "new_input" and result["accepted_input"] is True
            assert result["next_user_action"] == "compress_or_new"
            assert result["turn_exit_reason"] == "context_compression_exhausted"
            assert "/compress" in result["final_response"] and "/new" in result["final_response"]


def test_issue_180_b_fit_boundaries_unknown_reserve_schema_growth_and_route_switch():
    """B: exact fit fits, one token over does not, unknown reserve is not zero, late tool-schema
    growth is measured on the real payload, and a route's own cap is the reserve used."""
    from agent.compaction_policy import payload_wire_estimate
    from agent.turn_api_request import deferred_request_fits
    from tests.agent.test_413_compression import _new_test_agent

    agent = _new_test_agent()
    agent._empty_content_retries = 0
    agent.context_compressor.context_length = 100_000
    agent.context_compressor.threshold_tokens = 50_000
    agent.max_tokens = 20_000
    payload = {"messages": [{"role": "user", "content": "hello"}]}
    wire = payload_wire_estimate(payload)
    assert wire > 0

    # exact fit at the window
    agent.context_compressor.context_length = wire + 20_000
    assert deferred_request_fits(agent, payload, wire) is True
    # one token over
    agent.context_compressor.context_length = wire + 20_000 - 1
    assert deferred_request_fits(agent, payload, wire) is False

    # unknown reserve is not zero: no cap on the payload, agent.max_tokens and compressor max unknown
    agent.max_tokens = None
    agent.context_compressor.max_tokens = None
    agent.context_compressor.context_length = 1_000_000
    assert deferred_request_fits(agent, payload, wire) is False

    # payload's own cap wins (route switch): override cap 20k applies to this payload
    payload_capped = {"messages": [{"role": "user", "content": "hello"}], "extra_body": {"max_tokens": 20_000}}
    agent.context_compressor.context_length = wire + 20_000 + 10
    assert deferred_request_fits(agent, payload_capped, wire) is True
    agent.context_compressor.context_length = wire + 20_000 - 1
    assert deferred_request_fits(agent, payload_capped, wire) is False

    # late tool-schema growth: wire (with tools/instructions) exceeds the stale pressure floor
    agent.max_tokens = 20_000
    big_tool = {"type": "function", "function": {
        "name": "big", "description": "d" * 120_000, "parameters": {"type": "object", "properties": {}},
    }}
    payload_grown = {"messages": [{"role": "user", "content": "hello"}], "tools": [big_tool]}
    grown_wire = payload_wire_estimate(payload_grown)
    assert grown_wire > wire + 20_000
    agent.context_compressor.context_length = grown_wire + 20_000 - 1
    assert deferred_request_fits(agent, payload_grown, wire) is False  # stale floor cannot hide it
    agent.context_compressor.context_length = grown_wire + 20_000
    assert deferred_request_fits(agent, payload_grown, wire) is True


# --------------------------------------------------------------------------- C


def _c_store_run(shared_handle: bool):
    import tempfile
    from agent import prepared_compaction as pc
    from tests.agent.test_prepared_compaction import _agent, _compressor, _messages
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tests.gateway.fixtures.storage_handles import _HANDLES, storage_handle
    from tests.waiting import wait_until

    home = Path(tempfile.mkdtemp(prefix="issue180c-"))
    db1 = storage_handle(home)
    db2 = db1 if shared_handle else storage_handle(home)
    seed_session(db1, "S1", "cli")
    msgs = _messages(30)
    for m in msgs:
        seed_messages(db1, "S1", {"role": m["role"], "content": m["content"]})
    cc1, cc2 = _compressor(session_id="S1"), _compressor(session_id="S1")
    for cc, db in ((cc1, db1), (cc2, db2)):
        cc._persistence = db
        cc._session_db = db
    gate = threading.Event()
    cc1.gate = gate
    cc2.gate = gate
    try:
        t1 = pc.maybe_prepare(_agent(cc1), msgs, origin="tool-batch")
        t2 = pc.maybe_prepare(_agent(cc2), msgs + _messages(2)[1:], origin="tool-batch")
        workers_started = int(t1 is not None) + int(t2 is not None)
        gate.set()
        for t in (t1, t2):
            if t is not None:
                t.join(5.0)
        wait_until(
            lambda: not pc._running_for_session("S1", pc._registry_scope(cc1))
            and not pc._running_for_session("S1", pc._registry_scope(cc2)),
            what="prepared passes to finish",
        )
        return {
            "scope1": pc._registry_scope(cc1),
            "scope2": pc._registry_scope(cc2),
            "workers_started": workers_started,
            "calls1": len(cc1.calls),
            "calls2": len(cc2.calls),
        }
    finally:
        while _HANDLES:
            _HANDLES.pop().close()


def test_issue_180_c_two_durable_handles_share_one_scope_and_one_worker():
    """C: two independent writable handles on one durable store+session share the scope -> one
    compatible worker, no duplicate pass (red before: two scopes, two workers)."""
    control = _c_store_run(True)
    distinct = _c_store_run(False)
    assert control["scope1"] == control["scope2"]
    assert control["workers_started"] == 1 and control["calls1"] == 1 and control["calls2"] == 0
    assert distinct["scope1"] == distinct["scope2"], "scope must follow the durable store, not the handle"
    assert distinct["scope1"].startswith("store:")
    assert distinct["workers_started"] == 1 and distinct["calls1"] == 1 and distinct["calls2"] == 0


def test_issue_180_c_unrelated_stores_with_same_session_id_never_share():
    """C: identical session id on a different durable store keeps a different scope (no shared work)."""
    import tempfile
    from agent import prepared_compaction as pc
    from tests.agent.test_prepared_compaction import _compressor
    from tests.gateway.fixtures.storage_handles import storage_handle

    cc1, cc2 = _compressor(session_id="SAME"), _compressor(session_id="SAME")
    home_a, home_b = Path(tempfile.mkdtemp(prefix="issue180c-a-")), Path(tempfile.mkdtemp(prefix="issue180c-b-"))
    db_a, db_b = storage_handle(home_a), storage_handle(home_b)
    try:
        for cc, db in ((cc1, db_a), (cc2, db_b)):
            cc._persistence = db
            cc._session_db = db
        assert pc._registry_scope(cc1) != pc._registry_scope(cc2)
    finally:
        db_a.close()
        db_b.close()


def test_issue_180_c_cancellation_cleans_the_registry_slot():
    """C: a cancelled pass unregisters itself so no stale running entry survives."""
    from agent import prepared_compaction as pc
    from tests.agent.test_prepared_compaction import _agent, _compressor, _messages
    from tests.waiting import wait_until

    cc = _compressor(session_id="S-CANCEL")
    gate = threading.Event()
    cc.gate = gate
    msgs = _messages(30)
    t = pc.maybe_prepare(_agent(cc), msgs, origin="tool-batch")
    assert t is not None
    scope = pc._registry_scope(cc)
    pending = cc.prepared_compaction._pending
    assert pending is not None
    assert pc._running_for_session("S-CANCEL", scope) == [pending]
    pending.cancel("cancelled")
    gate.set()
    t.join(5.0)
    wait_until(lambda: not pc._running_for_session("S-CANCEL", scope), what="pass cancelled and unregistered")
    assert cc.prepared_compaction._pending is None


# --------------------------------------------------------------------------- D


def _d_turn(*, release_after: float, max_wait: float = 60.0, cancel_after: float | None = None):
    """Real turn path: accepted turn with one counted tool action, compatible prepared pass held,
    summary cooldown armed and an attested in-process deferral marker (the #179 topology)."""
    from agent.compression_lock_attestation import (
        DeferredSession, attest_in_place_fenced, deferred_session, lease_bound, withdraw,
    )
    from agent.prepared_compaction import PreparedCompaction, maybe_prepare
    from tests.agent.test_413_compression import _mock_response, _new_test_agent

    agent = _new_test_agent()
    agent._empty_content_retries = 0
    agent.deferred_continuation_max_seconds = max_wait
    cc = agent.context_compressor
    cc.context_length = WINDOW
    cc.threshold_tokens = THRESHOLD
    cc.max_tokens = RESERVE
    agent.max_tokens = RESERVE
    cc.prepared_compaction = PreparedCompaction()

    gate = threading.Event()
    summary_calls = []

    def _generate_summary(turns, focus_topic=None, memory_context="", bypass_cooldown=False):
        summary_calls.append(threading.current_thread().name)
        if threading.current_thread().name == "compaction-prepare":
            gate.wait(30.0)
        return cc._with_summary_prefix("Summary v1 of the prior turns.")

    cc._generate_summary = _generate_summary
    prior = []
    for i in range(15):
        prior.append({"role": "user", "content": f"q{i} " + ("p" * 33_000)})
        prior.append({"role": "assistant", "content": f"a{i} " + ("q" * 33_000)})
    messages = prior + [{"role": "user", "content": "hello"}]
    cc.last_prompt_tokens = 240_000
    thread = maybe_prepare(agent, messages, origin="tool-batch")
    if thread is None:
        return {"error": "prepare=none"}
    # A summary-failure cooldown blocks a new synchronous summary this turn.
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
    responses = [_mock_response(content="", finish_reason="stop", tool_calls=[tc]),
                 _mock_response(content="Done after continuation", finish_reason="stop")]
    sent = []
    tool_calls = []
    compress_calls = []
    real_compress = agent._compress_context

    def _record(**kwargs):
        sent.append(kwargs)
        return responses.pop(0) if responses else _mock_response(content="extra", finish_reason="stop")

    agent.client.chat.completions.create.side_effect = _record

    cancel_holder = {}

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

    timer = threading.Timer(release_after, _release)
    timer.start()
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
        timer.cancel()
        if "timer" in cancel_holder:
            cancel_holder["timer"].cancel()
    return {
        "result": result, "sent": sent, "tool_calls": tool_calls, "compress_calls": compress_calls,
        "summary_calls": summary_calls, "agent": agent,
    }


def _tokens_of_chat_send(kwargs) -> int:
    from agent.model_metadata import estimate_messages_tokens_rough

    return estimate_messages_tokens_rough(kwargs.get("messages") or [])


def test_issue_180_d_release_within_deadline_continues_only_the_unsent_step_once():
    """D: release compatible preparation within the deadline, without new input: one worker, one
    adoption splice, one continuation of the unsent model call, one total tool side effect."""
    out = _d_turn(release_after=0.4)
    assert "error" not in out
    result = out["result"]
    assert result["completed"] is True and result["failed"] is False
    assert result["final_response"] == "Done after continuation"
    assert len(out["tool_calls"]) == 1, "one total tool side effect"
    assert len(out["summary_calls"]) == 1, "only the held worker summary; no second summary model call"
    assert len(out["compress_calls"]) == 1, "one forced adoption splice"
    assert len(out["sent"]) == 2, "one initial model call + exactly one continuation"
    # every sent request fits the window (estimate + reserve <= window)
    for sent in out["sent"]:
        assert _tokens_of_chat_send(sent) + RESERVE <= WINDOW
    first_body = json.dumps(out["sent"][0].get("messages") or [], default=str)
    second_body = json.dumps(out["sent"][1].get("messages") or [], default=str)
    assert len(second_body) < len(first_body) / 2, "the continuation is built from the spliced history"
    assert out["result"]["final_response"] == "Done after continuation"
    # Real gateway settlement (runner `_handle_message`, restart one device) is covered in
    # tests/gateway/test_detached_hygiene_continuation.py; this in-process test only covers the
    # deferred-turn wait/continuation counts.


def test_issue_180_d_timeout_settles_explicit_terminal_and_late_completion_does_not_resurrect():
    """D: if compatible preparation does not finish within the bounded wait, the accepted turn ends
    with an explicit terminal (what ran, retained input, no automatic continuation, user action);
    a late completion afterwards cannot resurrect that turn."""
    out = _d_turn(release_after=2.5, max_wait=0.25)
    result = out["result"]
    assert result["completed"] is False and result["failed"] is False
    assert result["compression_deferred"] is True
    assert result["automatic_continuation"] is False
    assert result["continuation_reason"] == "wait_timeout"
    assert result["continuation_worker_started"] is True
    assert result["continuation_waited_ms"] >= 200
    assert result["retained"] == "new_input" and result["accepted_input"] is True
    assert result["next_user_action"] == "compress_or_retry"
    assert "saved" in result["final_response"].lower()
    assert len(out["tool_calls"]) == 1 and len(out["sent"]) == 1
    assert result["final_response"]


def test_issue_180_d_cancellation_never_continues_the_turn():
    """D: a cancelled accepted turn does not auto-continue after the compatible pass releases."""
    out = _d_turn(release_after=2.0, cancel_after=0.15, max_wait=2.0)
    result = out["result"]
    assert result.get("completed") is not True
    assert result["compression_deferred"] is True
    assert result.get("automatic_continuation") is False
    assert result["continuation_reason"] in ("host_cancelled", "cancelled")
    assert result["retained"] == "new_input"
    assert len(out["sent"]) == 1 and len(out["tool_calls"]) == 1


# --------------------------------------------------------------------------- A (archive unavailable, F7)

def test_issue_180_a_archive_unavailable_never_adopts_bounded_and_falls_back():
    """A: with no archive backend, the bounded form has no real sentinel pointer for the elided
    row, so it must NOT be adopted: the original stays whole and the ordinary safe fallback runs."""
    from agent.native_manual_compaction import wrap_compress_with_native_manual
    from tests.agent.test_issue_179_compaction_recovery import _checkpoint_agent

    body = "HEAD " + ("x" * 100_000) + " TAIL"
    messages = [
        {"role": "user", "content": "Start the work."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "tool_name": "read_file", "content": body},
        {"role": "user", "content": "Continue."},
    ]
    checkpoint_calls = []

    def fake_create(**kwargs):
        checkpoint_calls.append(kwargs)
        return SimpleNamespace(status="completed", output=[])

    # window 30k / reserve 16k: the full 100k-char body cannot fit even before margin, the bounded
    # form would fit — the only path that would otherwise adopt it.
    agent = _checkpoint_agent(responses_create=fake_create, window=30_000, reserve=16_000)
    agent.max_tokens = 16_000
    agent.context_compressor.max_tokens = 16_000
    local_calls = []

    def local_fallback(msgs, **kw):
        local_calls.append(list(msgs))
        return list(msgs)

    with patch("tools.results._archive_backend", lambda *a, **k: None):
        out = wrap_compress_with_native_manual(
            agent, local_fallback, system_message="System prompt", force=False,
            focus_topic=None, trigger="pre_api",
        )(list(messages))

    decision = agent._last_native_checkpoint_decision or {}
    assert checkpoint_calls == [], "no checkpoint request without a recoverable bounded form"
    assert decision.get("bounded_adopted") is not True
    assert decision.get("reason") == "archive_unavailable"
    assert local_calls, "existing safe local fallback ran"
    tool_rows = [m for m in out if m.get("role") == "tool"]
    assert tool_rows and tool_rows[0]["content"] == body, "original tool result kept whole"
    assert "tool result omitted" not in tool_rows[0]["content"]


def test_issue_180_a_archive_unavailable_keeps_full_body_when_unbounded_fits():
    """A (positive control): if the original fits, the checkpoint uses it whole — never a bounded
    marker claiming recoverability without an archive pointer."""
    from agent.native_manual_compaction import wrap_compress_with_native_manual
    from tests.agent.test_issue_179_compaction_recovery import _checkpoint_agent

    body = "HEAD " + ("x" * 100_000) + " TAIL"
    messages = [
        {"role": "user", "content": "Start the work."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "tool_name": "read_file", "content": body},
        {"role": "user", "content": "Continue."},
    ]
    captured = []

    def fake_create(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(
            status="completed",
            output=[SimpleNamespace(type="compaction", id="cmp_180", encrypted_content="enc")],
        )

    agent = _checkpoint_agent(responses_create=fake_create, window=60_000, reserve=16_000)
    agent.max_tokens = 16_000
    agent.context_compressor.max_tokens = 16_000
    with patch("tools.results._archive_backend", lambda *a, **k: None):
        out = wrap_compress_with_native_manual(
            agent, lambda msgs, **kw: msgs, system_message="System prompt", force=False,
            focus_topic=None, trigger="pre_api",
        )(list(messages))

    decision = agent._last_native_checkpoint_decision or {}
    assert decision.get("ok") is True
    assert decision.get("bounded_adopted") is not True
    assert "tool result omitted" not in json.dumps(out, default=str)
    assert any(" TAIL" in json.dumps(call, default=str) for call in captured)


def test_issue_180_a_bounded_marker_and_archive_pointer_detected_at_every_limit():
    """A review F7: detection is structural (any offset/size), not a fixed 400-char header window
    nor a <2,000-char length window."""
    from agent.native_manual_compaction import bound_tool_results, is_bounded_tool_result
    from tools.results import has_archive_pointer

    original = "a" * 50_000 + " MIDDLE " + "b" * 50_000
    for limit in (4000, 1000, 400, 120):
        bounded, trimmed, elided = bound_tool_results(
            [{"role": "tool", "tool_call_id": "c1", "tool_name": "t", "content": original}], limit,
        )
        body = bounded[0]["content"]
        assert trimmed == 1 and elided > 0
        assert is_bounded_tool_result(body), f"marker beyond header window at limit={limit}"
        assert "recoverable" in body

    pointer = " — full result: ~/.hermes/cache/pruned/sess-tool-c1.txt"
    long_pointer = ("z" * 5_000) + pointer
    assert has_archive_pointer(long_pointer), "pointer beyond 2,000 chars must still count"
    assert has_archive_pointer(pointer)
    assert not has_archive_pointer("z" * 5000)
    assert not has_archive_pointer(None)


# --------------------------------------------------------------------------- B (latch fits / unknown reserve)

def test_issue_180_b_latched_retry_that_fits_is_sent_not_terminated():
    """B review F2: the one-shot latch suppresses duplicate work only; a retry whose own wire
    fits is sent (no fabricated terminal)."""
    from agent.compaction_policy import CompactionDecision
    from agent.turn_api_request import RequestCompactionNeeded, _maybe_require_presend_compaction
    from tests.agent.test_413_compression import _new_test_agent

    agent = _new_test_agent()
    agent._empty_content_retries = 0
    agent.context_compressor.context_length = 100_000
    agent.context_compressor.threshold_tokens = 50_000
    agent.max_tokens = 20_000
    agent.context_compressor.max_tokens = 20_000
    api_messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}]
    api_kwargs = {"messages": api_messages}
    with patch("agent.compaction_policy.decide_for_agent",
               return_value=CompactionDecision("sync", "over_budget")):
        with pytest.raises(RequestCompactionNeeded):
            _maybe_require_presend_compaction(agent, api_messages, api_kwargs)
        decision = _maybe_require_presend_compaction(agent, api_messages, api_kwargs)
    assert decision.reason == "over_budget"


def test_issue_180_b_latched_retry_with_unknown_reserve_keeps_sending():
    """B review F2: unknown reserve is not zero and is not proof of over-budget either; the latch
    retry keeps the parent send behaviour instead of raising a terminal on an unprovable payload."""
    from agent.compaction_policy import CompactionDecision
    from agent.turn_api_request import RequestCompactionNeeded, _maybe_require_presend_compaction
    from tests.agent.test_413_compression import _new_test_agent

    agent = _new_test_agent()
    agent._empty_content_retries = 0
    agent.context_compressor.context_length = 100_000
    agent.context_compressor.threshold_tokens = 50_000
    agent.max_tokens = None
    agent.context_compressor.max_tokens = None
    agent.native_send_output_reserve_tokens = None
    api_messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}]
    api_kwargs = {"messages": api_messages}
    with patch("agent.models_dev.get_model_capabilities", lambda *a, **k: None), \
         patch("agent.compaction_policy.decide_for_agent",
               return_value=CompactionDecision("sync", "unprovable_headroom")):
        with pytest.raises(RequestCompactionNeeded):
            _maybe_require_presend_compaction(agent, api_messages, api_kwargs)
        decision = _maybe_require_presend_compaction(agent, api_messages, api_kwargs)
    assert decision.reason == "unprovable_headroom"


# --------------------------------------------------------------------------- C (SessionDB-only, store file)

def test_issue_180_c_sessiondb_only_scope_and_distinct_store_files():
    """C review F4/nit: a SessionDB-only agent has a durable scope shared with a Persistence handle
    on the same store, and two distinct store files in one home never collide."""
    import tempfile
    from agent import prepared_compaction as pc
    from persistence_assembly import open_persistence, profile_scope
    from hermes_state import SessionDB

    home = Path(tempfile.mkdtemp(prefix="issue180c-f4-"))
    handle = open_persistence(profile_scope(home=home))
    try:
        db = SessionDB(db_path=str(home / "state.db"))

        class _Comp:
            _persistence = None
            _session_db = db

        token = pc._registry_scope(_Comp())
        assert token.startswith("store:")
        assert token == pc._durable_scope_token(handle)
        assert pc._registry_scope(_Comp()) == token
    finally:
        handle.close()

    a = SimpleNamespace(db_path=str(home / "a.db"))
    b = SimpleNamespace(db_path=str(home / "b.db"))
    same_a = SimpleNamespace(db_path=str(home / "a.db"))
    ta, tb, ta2 = pc._durable_scope_token(a), pc._durable_scope_token(b), pc._durable_scope_token(same_a)
    assert ta and tb and ta != tb
    assert ta == ta2


# --------------------------------------------------------------------------- D review F6 and peers

def test_issue_180_d_continuation_guard_refuses_wire_unfit_as_explicit_terminal():
    """D review F6: a guarded continuation that still does not fit ends in the explicit terminal,
    and the per-turn flags never leak onto the next turn."""
    from agent.turn_api_request import RequestOverBudgetTerminal, build_request_payload
    from tests.agent.test_413_compression import _new_test_agent, _mock_response

    agent = _new_test_agent()
    agent._empty_content_retries = 0
    agent.context_compressor.context_length = 200
    agent.context_compressor.threshold_tokens = 150
    agent.max_tokens = 100
    agent.context_compressor.max_tokens = 100
    agent._continuation_fit_guard = True
    api_messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "x" * 4_000}]
    from agent.compaction_policy import CompactionDecision
    with patch("agent.compaction_policy.decide_for_agent",
               return_value=CompactionDecision("none", "already_compacted")):
        with pytest.raises(RequestOverBudgetTerminal) as exc:
            build_request_payload(
                agent, api_messages=api_messages, _moa_prepared_request=None,
                tools_for_api=[], system_message="sys", api_call_count=1,
                api_request_id="180d-1", effective_task_id="180d", turn_id="turn-d",
                deferred_pressure=10_000,
            )
    assert exc.value.decision.action == "sync"

    # Next turn: leaked flags are cleared at turn start, so a normal request is sent.
    agent._continuation_fit_guard = True
    agent._force_preflight_compaction = True
    agent.context_compressor.context_length = 100_000
    agent.context_compressor.threshold_tokens = 90_000
    agent.max_tokens = 1_000
    agent.context_compressor.max_tokens = 1_000
    agent.client.chat.completions.create.return_value = _mock_response(content="ok", finish_reason="stop")
    with patch.object(agent, "_persist_session"), patch.object(agent, "_save_trajectory"), \
         patch.object(agent, "_cleanup_task_resources"):
        result = agent.run_conversation("hello")
    assert result.get("completed") is True and result.get("failed") is False
    assert not getattr(agent, "_continuation_fit_guard", False)
    assert not getattr(agent, "_force_preflight_compaction", False)


def test_issue_180_d_peer_lock_wait_reason_is_not_reported_as_window_unfit():
    """D review nit: a peer compression lock surfaces as 'already running', never as a window-fit
    failure, and does not arm a continuation."""
    from agent.deferred_continuation import wait_for_compatible_prepared_pass
    from agent.conversation_loop import _compression_deferred_result
    from tests.agent.test_413_compression import _new_test_agent

    agent = SimpleNamespace(
        session_id="sess-peer-180", _compression_skipped_due_to_lock="peer-process",
        context_compressor=SimpleNamespace(_session_id="sess-peer-180", context_length=100_000),
        compression_enabled=True,
    )
    messages = [{"role": "user", "content": "hello"}]
    outcome = wait_for_compatible_prepared_pass(agent, messages)
    assert outcome["ready"] is False
    assert outcome["reason"] == "lock"
    result = _compression_deferred_result(agent, messages, outcome.get("waited_ms", 0), reason="lock")
    assert result["compression_deferred"] is True and result["automatic_continuation"] is False
    assert "already running" in result["final_response"]
    assert "does not fit" not in result["final_response"].lower()


def test_issue_180_d_continuation_preflight_never_sends_second_checkpoint_for_same_history():
    """D review F6: the forced continuation preflight must not send a repeated compaction_trigger
    for identical input after one checkpoint already committed."""
    from agent.native_manual_compaction import try_native_manual_compaction
    from tests.agent.test_issue_179_compaction_recovery import _checkpoint_agent

    captured = []

    def fake_create(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(
            status="completed",
            output=[SimpleNamespace(type="compaction", id="cmp_180", encrypted_content="enc")],
        )

    agent = _checkpoint_agent(responses_create=fake_create, window=200_000, reserve=16_000)
    agent.max_tokens = 16_000
    agent.context_compressor.max_tokens = 16_000
    messages = [
        {"role": "user", "content": "Remember canary DELTA-42."},
        {"role": "assistant", "content": "Noted DELTA-42."},
        {"role": "user", "content": "Continue."},
    ]
    first = try_native_manual_compaction(
        agent, messages, system_message="System", force=False, focus_topic=None, automatic=True,
    )
    assert first is not None and len(captured) == 1
    second = try_native_manual_compaction(
        agent, messages, system_message="System", force=False, focus_topic=None, automatic=True,
    )
    assert second is None
    assert len(captured) == 1, "identical history must not send a second compaction_trigger"
    assert (agent._last_native_checkpoint_decision or {}).get("reason") == "already_checkpointed"
