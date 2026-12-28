"""Failing-before reproductions for issue #180 on Hermes v1.1.2.

A. After a native checkpoint is adopted, the next ordinary request must not replay the bulk
   tool output the checkpoint already covers; it must carry a bounded representation while
   keeping call/result pairing and a recoverable sentinel.
B. Calling ``build_request_payload`` twice on the same agent and unchanged over-budget history
   (a recovery that made no progress) must not bypass the final fit veto: zero over-budget
   ordinary sends, including retries. v1.1.2 only applies the fit guard when a deferred marker
   is active (``turn_api_request.py:195-199``).
C. Two handles to the same durable store + session must share one prepared pass: one worker,
   one adoption, not two per-compressor pass states (``prepared_compaction.py:434-455``).
E. Structured compaction status must reach Studio: the ACP ``_meta.hermes`` status frame and
   the gateway ``status.update`` carry a ``compaction`` object beside the sentence.
"""

from __future__ import annotations

import inspect
import json
import os
import threading
from pathlib import Path
from unittest.mock import patch

import pytest


# --------------------------------------------------------------------------- A


def _checkpoint_replay_agent():
    from agent.compaction.native_compaction import _build_compacted_messages
    from agent.context_compressor import ContextCompressor

    model = "gpt-5.6"
    provider = "openai-codex"
    base_url = "https://chatgpt.com/backend-api/codex"
    compressor = ContextCompressor(
        model=model, provider=provider, base_url=base_url, api_mode="codex_responses", quiet_mode=True,
    )
    compressor.context_length = 272_000
    compressor.threshold_tokens = 231_200
    compressor.max_tokens = 16_000
    from types import SimpleNamespace

    agent = SimpleNamespace(
        model=model, provider=provider, base_url=base_url, api_mode="codex_responses",
        codex_responses_native_compaction="auto", codex_responses_compact_threshold=None,
        compression_enabled=True, compression_checkpoint_required=False,
        _codex_reasoning_replay_enabled=True,
        runtime_capabilities={"native_compaction": True},
        capabilities={},
        context_compressor=compressor,
        max_tokens=16_000,
        session_id="sess-180-a",
    )
    return agent, _build_compacted_messages


def test_next_ordinary_replay_after_checkpoint_does_not_carry_covered_bulk(tmp_path, monkeypatch):
    """#180 A: checkpoint + oversized tool result. The next ordinary Responses replay must stay
    inside the window and carry a bounded representation (with a recoverable sentinel), never
    the covered bulk reappearing."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(parents=True, exist_ok=True)
    from agent.codex_responses_adapter import native_replay_route, native_responses_replay_items

    agent, build_compacted = _checkpoint_replay_agent()
    tool_body = "HEAD " + ("x" * 1_067_000) + " TAIL"
    messages = [
        {"role": "user", "content": "Start the work."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_180", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "call_180", "tool_name": "read_file", "content": tool_body},
        {"role": "user", "content": "Continue with the large task."},
    ]
    checkpoint_item = {
        "type": "compaction",
        "id": "cmp_180_a",
        "encrypted_content": "enc_180_payload",
        "_issuer_kind": "codex_backend",
        "_issuer_model": "gpt-5.6",
    }
    adopted = build_compacted(messages, [checkpoint_item])
    items = native_responses_replay_items(native_replay_route(agent), adopted)
    assert isinstance(items, list) and items, "native replay route did not produce wire items"
    rendered = json.dumps(items, default=str)

    assert ("x" * 5000) not in rendered, (
        "the next ordinary request after an adopted checkpoint replayed the covered bulk "
        f"({len(rendered)} chars)"
    )
    assert "HEAD " in rendered and "TAIL" in rendered, "tool facts around the elided middle must survive"
    assert any(
        isinstance(item, dict) and item.get("type") == "compaction"
        and item.get("encrypted_content") == "enc_180_payload"
        for item in items
    ), "the adopted checkpoint itself must still be replayed"
    calls = [i for i in items if isinstance(i, dict) and i.get("type") == "function_call"]
    outputs = [i for i in items if isinstance(i, dict) and i.get("type") == "function_call_output"]
    assert len(calls) == 1 and len(outputs) == 1
    assert calls[0].get("call_id") == outputs[0].get("call_id") == "call_180"
    bounded = "".join(str(i.get("output") or i.get("content") or "") for i in outputs)
    assert "omit" in bounded.lower() or "recover" in bounded.lower(), (
        "the bounded tool result must state that the elided middle is omitted/recoverable"
    )


# --------------------------------------------------------------------------- B


def _payload_agent():
    from tests.agent.test_413_compression import _new_test_agent

    agent = _new_test_agent()
    agent._empty_content_retries = 0
    agent.context_compressor.context_length = 1_200
    agent.context_compressor.threshold_tokens = 600
    agent.max_tokens = 200
    return agent


def _attempt_build(agent, messages, pressure):
    from agent.turn_api_request import build_request_payload

    return build_request_payload(
        agent, api_messages=[{"role": "system", "content": "sys"}, *messages],
        _moa_prepared_request=None, tools_for_api=[], system_message="sys",
        api_call_count=1, api_request_id="180b", effective_task_id="t-180b",
        turn_id="turn-180b", deferred_pressure=pressure,
    )


def test_same_history_retry_cannot_bypass_the_final_fit_veto():
    """#180 B: two builds on the same agent and unchanged over-budget history with no active
    deferred marker must both be refused before any send (zero over-budget ordinary sends)."""
    from agent.turn_api_request import RequestDeferred

    agent = _payload_agent()
    messages = [{"role": "user", "content": "x" * 20_000}]
    pressure = 5_000

    for attempt in range(2):
        with pytest.raises(Exception) as exc_info:
            _attempt_build(agent, messages, pressure)
        exc = exc_info.value
        assert isinstance(exc, RequestDeferred) or "OverBudget" in type(exc).__name__, (
            f"attempt {attempt + 1} raised an unexpected refusal {type(exc).__name__}: {exc}"
        )


def test_unknown_reserve_is_not_treated_as_zero_at_final_fit():
    agent = _payload_agent()
    agent.max_tokens = None
    agent.context_compressor.max_tokens = None
    agent.context_compressor.context_length = 1_000_000
    messages = [{"role": "user", "content": "hello"}]
    with pytest.raises(Exception):
        _attempt_build(agent, messages, 500)


# --------------------------------------------------------------------------- C


def _handle_agent(home: Path, db, session_id: str):
    from tests.agent.test_prepared_compaction_defer import _new_real_agent
    from tests.gateway.fixtures.storage_handles import storage_handle

    # Build an AIAgent bound to this durable handle and session.
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        (home / "config.yaml").write_text(
            "compression:\n  enabled: true\n  prepare_ahead: true\n", encoding="utf-8",
        )
        from tests.fixtures.storage_seed import seed_session

        seed_session(db, session_id, "cli")
        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            quiet_mode=True,
            persistence=db,
            session_id=session_id,
            skip_context_files=True,
            skip_memory=True,
        )
    agent.client = type("_Client", (), {})()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.save_trajectories = False
    agent.max_tokens = 1_024
    cc = agent.context_compressor
    cc.context_length = 300_000
    cc.threshold_tokens = 100_000
    cc.tail_token_budget = 600
    return agent, cc


def _c_messages():
    from tests.agent.test_prepared_compaction_defer import _messages

    return _messages(30)


def _c_run(shared_handle: bool):
    import tempfile

    from agent.compaction import prepared_compaction as pc
    from tests.gateway.fixtures.storage_handles import storage_handle

    home = Path(tempfile.mkdtemp(prefix="c112-"))
    (home / "hermes_home").mkdir(parents=True, exist_ok=True)
    with patch.dict(os.environ, {"HERMES_HOME": str(home / "hermes_home")}):
        db1 = storage_handle(home / "hermes_home")
        db2 = db1 if shared_handle else storage_handle(home / "hermes_home")
        agent1, cc1 = _handle_agent(home / "hermes_home", db1, "S-180-C")
        agent2, cc2 = _handle_agent(home / "hermes_home", db2, "S-180-C")
        cc1._session_id = cc2._session_id = "S-180-C"
        msgs = _c_messages()
        cc1.last_prompt_tokens = cc2.last_prompt_tokens = 95_000
        gate = threading.Event()
        started: list[str] = []

        def summarise_factory(tag):
            def summarise(turns, focus_topic=None, **_kw):
                started.append(tag)
                gate.wait(timeout=10.0)
                return f"PREPARED-{tag}"
            return summarise

        try:
            cc1._generate_summary = summarise_factory("one")
            cc2._generate_summary = summarise_factory("two")
            t1 = pc.maybe_prepare(agent1, msgs, origin="turn_end")
            t2 = pc.maybe_prepare(agent2, msgs + [{"role": "user", "content": "tail"}], origin="turn_end")
            workers = int(t1 is not None) + int(t2 is not None)
            gate.set()
            for thread in (t1, t2):
                if thread is not None:
                    thread.join(timeout=5.0)
            return {
                "workers": workers,
                "started": list(started),
                "scopes": (getattr(cc1, "_prepared_compaction_scope", None),
                           getattr(cc2, "_prepared_compaction_scope", None)),
            }
        finally:
            gate.set()
            for cc in (cc1, cc2):
                try:
                    cc.prepared_compaction.discard("test cleanup", "test")
                except Exception:
                    pass


def test_two_handles_on_one_durable_store_and_session_start_one_worker(monkeypatch):
    """#180 C: independent handles to one durable store + session share a single prepared
    pass/worker; the second handle must not start a duplicate pass."""
    with patch.dict(os.environ, {"HERMES_HOME": str(Path("/tmp"))}):
        out = _c_run(shared_handle=False)
    assert out["workers"] == 1, (
        f"two handles of one durable store started {out['workers']} prepared workers "
        f"(started={out['started']})"
    )
    assert len(out["started"]) == 1, f"duplicate summary billing: {out['started']}"


# --------------------------------------------------------------------------- E


COMPACTION = {
    "id": "cmp-op-1", "phase": "waiting", "method": "native_checkpoint",
    "fallbackReason": None, "elapsedMs": 1200, "adopted": False,
    "retained": "turn", "retryable": True,
}


def test_acp_status_frame_carries_structured_compaction_object():
    """#179/#180 E: Studio's ACP wire shape — ``_meta.hermes.statusKind == "compaction"`` and
    the structured ``compaction`` object ride beside the sentence."""
    from acp_adapter.events import make_status_update

    update = make_status_update(
        "compacting", "waiting for compression", None, None, compaction=COMPACTION,
    )
    assert update is not None
    payload = update.field_meta["hermes"]
    assert payload.get("statusKind") == "compaction", (
        f"ACP status frame dropped the unified statusKind: {payload!r}"
    )
    assert payload.get("compaction", {}).get("id") == "cmp-op-1"
    for key in ("phase", "method", "fallbackReason", "elapsedMs", "adopted", "retained", "retryable"):
        assert key in payload["compaction"]


def test_gateway_status_update_carries_compaction_object():
    """The gateway status callback must accept and publish the structured compaction object."""
    from gateway.run_turn_progress import GatewayTurnProgressMixin

    params = inspect.signature(GatewayTurnProgressMixin._status_callback_sync).parameters
    assert "compaction" in params, (
        "gateway status_callback cannot receive the structured compaction object; "
        "_call_callback drops the detail for lack of a matching parameter"
    )
