"""Failing-before reproductions for issue #165 on Hermes v1.1.2.

#165 has two mechanisms:
1. An aborted compression attempt (lock contended / stale snapshot / cancelled fence) still
   emits the *success* terminal copy ``COMPACTION_DONE_STATUS`` because ``_abort_lease`` /
   ``compress_context`` call ``lifecycle.complete(force_terminal=True)`` and
   ``CompactionLifecycle.complete`` reuses the committed wording for any forced terminal edge.
2. A background compaction that commits while a foreground turn is in flight never reaches
   that turn: ``prepare_iteration`` has no adoption step, so the next model call replays the
   pre-commit transcript and the current turn keeps the obsolete history.

Both tests drive the real production entry points offline (no provider request).
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

from agent.context_engine.host import CompactionLifecycle
from agent.conversation_compression import (
    COMPACTION_DONE_STATUS,
    _Attempt,
    _abort_lease,
    _emit_compaction_done,
)


def _status_agent(events: list[tuple[str, str]]) -> SimpleNamespace:
    def _status_callback(kind, message, **_kw):
        events.append((kind, message))

    return SimpleNamespace(
        session_id="sess-165-abort",
        status_callback=_status_callback,
        _emit_status=lambda *_a, **_kw: None,
        _cached_system_prompt="system prompt",
        _build_system_prompt=lambda **_kw: "system prompt",
        context_compressor=SimpleNamespace(_resolved_context_length=None, _threshold_tokens=None),
    )


def test_abort_lease_never_emits_success_copy():
    """A lock-contended abort must retire the compacting state WITHOUT announcing success."""
    events: list[tuple[str, str]] = []
    agent = _status_agent(events)
    lifecycle = CompactionLifecycle(
        agent, True, deferred=False, emit_done=lambda: _emit_compaction_done(agent),
    )
    attempt = _Attempt(snapshot={}, generation=0, started_at=0.0, seed={"attempt_id": "a-165"})

    _abort_lease(agent, lifecycle, "system prompt", attempt, "lock_contended")

    assert ("compacted", COMPACTION_DONE_STATUS) not in events, (
        "an aborted attempt reused the committed success copy: "
        f"{events!r}"
    )
    assert all("complete" not in str(message).lower() for _kind, message in events), (
        f"abort emitted success wording: {events!r}"
    )


def _build_agent(db, session_id: str):
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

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
    agent._compression_feasibility_checked = True
    agent.compression_in_place = True
    agent._cached_system_prompt = "sys"
    return agent


def test_prepare_iteration_adopts_newer_committed_summary_and_keeps_live_tail(tmp_path):
    """A commit that landed after this turn snapshotted history must be adopted mid-turn:
    the next iteration sends the summary prefix (not the obsolete rows) plus this turn's
    un-flushed tail exactly once."""
    from persistence.conversation.messages import NewMessage
    from tests.fixtures.storage_read import conversation
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tests.gateway.fixtures.storage_handles import storage_handle
    from agent.turn_iteration_prep import prepare_iteration

    db = storage_handle(tmp_path)
    session_id = "S-165-ADOPT"
    seed_session(db, session_id, "cli")
    seed_messages(
        db,
        session_id,
        {"role": "user", "content": "old question one"},
        {"role": "assistant", "content": "old answer one"},
        {"role": "user", "content": "old question two"},
        {"role": "assistant", "content": "old answer two"},
    )
    agent = _build_agent(db, session_id)
    live = conversation(db, session_id)
    live.append({"role": "user", "content": "LIVE TURN INPUT"})
    current_turn_user_idx = len(live) - 1

    # Another owner (gateway hygiene / sibling pass) commits an in-place compaction while
    # this turn is running: the durable session now holds only the new summary row.
    db.messages.compact(
        session_id,
        [NewMessage.from_live({
            "role": "user", "content": "[CONTEXT COMPACTION] NEW COMMITTED SUMMARY",
            "_compressed_summary": True,
        })],
    )

    prepare_iteration(
        agent, messages=live, api_call_count=1, user_message="LIVE TURN INPUT",
        current_turn_user_idx=current_turn_user_idx, active_system_prompt="sys",
    )

    contents = [str(m.get("content")) for m in live]
    assert any("NEW COMMITTED SUMMARY" in c for c in contents), (
        "the next iteration kept replaying the pre-commit history instead of adopting "
        f"the committed summary: {contents!r}"
    )
    assert contents.count("LIVE TURN INPUT") == 1, (
        f"the live turn's un-flushed tail must survive exactly once: {contents!r}"
    )
    assert "old question one" not in contents and "old question two" not in contents, (
        f"obsolete pre-commit rows survived adoption: {contents!r}"
    )
