"""Regression tests for truthful compaction status + in-flight turn adoption (#165).

1. A lock contender / stale snapshot starts no lifecycle and claims no success; a started
   attempt that aborts closes with the explicit non-success terminal wording.
2. A background in-place compaction committed while a foreground turn is in flight is
   adopted at the next model-call boundary, preserving the foreground turn's tail and
   leaving unflushed rows unstamped so they still persist.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.conversation_compression import (
    COMPACTION_ABORTED_STATUS,
    COMPACTION_DONE_STATUS,
    COMPACTION_STATUS,
    _emit_compaction_done,
    _emit_compaction_terminal,
)
from agent.context_engine.host import CompactionLifecycle


def _lifecycle(agent, status_emitted: bool):
    return CompactionLifecycle(
        agent, status_emitted, deferred=False,
        emit_done=lambda: _emit_compaction_done(agent),
        emit_aborted=lambda: _emit_compaction_terminal(agent, committed=False),
    )
from persistence.conversation.messages import ConversationRequest
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle  # noqa: F401 (autouse fixture)


def _build_agent(db, session_id: str, *, compressor=None):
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
    if compressor is not None:
        agent.context_compressor = compressor
    return agent


def _stub_compressor(compress_fn):
    compressor = MagicMock()
    compressor.compress.side_effect = compress_fn
    compressor.compression_count = 0
    compressor.last_prompt_tokens = 0
    compressor.last_completion_tokens = 0
    compressor._last_summary_error = None
    compressor._last_compress_aborted = False
    compressor._last_aux_model_failure_model = None
    compressor._last_aux_model_failure_error = None
    return compressor


class TestTruthfulStatus:
    def test_started_lifecycle_aborted_uses_non_success_terminal_and_committed_uses_success(self):
        events = []
        agent = SimpleNamespace(status_callback=lambda kind, text: events.append((kind, text)))

        aborted = _lifecycle(agent, True)
        aborted.complete()
        assert events == [("compacted", COMPACTION_ABORTED_STATUS)]
        assert COMPACTION_DONE_STATUS not in [text for _, text in events]

        events.clear()
        committed = _lifecycle(agent, True)
        committed.commit_status = "committed"
        committed.complete()
        assert events == [("compacted", COMPACTION_DONE_STATUS)]

    def test_unannounced_lifecycle_emits_nothing_on_abort(self):
        events = []
        agent = SimpleNamespace(status_callback=lambda kind, text: events.append((kind, text)))
        lifecycle = _lifecycle(agent, False)
        lifecycle.complete(force_terminal=True)
        assert events == []

    def test_repeated_calls_while_lock_is_held_skip_without_attempt_status(self, tmp_path: Path, caplog):
        db = storage_handle(tmp_path)
        sid = "LOCK_SKIP_NO_RESTART"
        seed_session(db, sid, "discord")
        assert db.coordination.try_acquire_compression_lock(session_id=sid, holder="winner", ttl_seconds=60)
        agent = _build_agent(db, sid)
        events = []
        agent.status_callback = lambda kind, text: events.append((kind, text))
        messages = [{"role": "user", "content": f"m{i}"} for i in range(20)]

        with caplog.at_level("INFO", logger="agent.conversation_compression"):
            for _ in range(4):
                returned, _prompt = agent._compress_context(messages, "sys", approx_tokens=120_000)

        assert returned is messages
        assert agent._compression_skipped_due_to_lock == "winner"
        assert [kind for kind, _ in events] == ["warn"]
        assert not any("compression_attempt" in rec.getMessage() for rec in caplog.records)

    def test_snapshot_stale_does_not_announce_or_claim_success(self, tmp_path: Path):
        db = storage_handle(tmp_path)
        sid = "SNAPSHOT_STALE_STATUS"
        seed_session(db, sid, "discord")
        agent = _build_agent(db, sid)
        events = []
        agent.status_callback = lambda kind, text: events.append((kind, text))
        messages = [{"role": "user", "content": f"m{i}"} for i in range(20)]

        returned, _prompt = agent._compress_context(
            messages, "sys", approx_tokens=120_000, force=True, snapshot_is_current=lambda: False
        )

        assert returned is messages
        assert events == []
        assert ("compacted", COMPACTION_DONE_STATUS) not in events


class TestAdoptExternalCompaction:
    def test_in_flight_turn_adopts_background_in_place_summary_and_keeps_tail(self, tmp_path: Path):
        from agent.context_compressor import SUMMARY_PREFIX
        from agent.conversation_compression_adoption import maybe_adopt_external_compaction
        from agent.context_compressor import _DB_PERSISTED_MARKER

        db = storage_handle(tmp_path)
        sid = "ADOPT_BACKGROUND_SUMMARY"
        seed_session(db, sid, "cli")
        seed_messages(
            db, sid,
            {"role": "user", "content": "old question 1 " + ("history " * 400)},
            {"role": "assistant", "content": "old answer 1 " + ("answer " * 400)},
            {"role": "user", "content": "old question 2 " + ("history " * 400)},
            {"role": "assistant", "content": "old answer 2 " + ("answer " * 400)},
            {"role": "user", "content": "old question 3 " + ("history " * 400)},
            {"role": "assistant", "content": "old answer 3 " + ("answer " * 400)},
        )
        old_history = [
            message.as_openai_message()
            for message in db.messages.read_conversation(sid, ConversationRequest(repair_alternation=True))
        ]
        assert len(old_history) == 6

        compress_entered = threading.Event()
        release_compress = threading.Event()

        def _slow_compress(messages, **_kwargs):
            compress_entered.set()
            assert release_compress.wait(timeout=5.0)
            return [{
                "role": "user",
                "content": f"{SUMMARY_PREFIX}\nold history summarized",
                "_compressed_summary": True,
            }]

        background = _build_agent(db, sid, compressor=_stub_compressor(_slow_compress))
        background_result = {}

        def _run_background():
            background_result["result"] = background._compress_context(
                list(old_history), "sys", approx_tokens=120_000, trigger="gateway_hygiene"
            )

        worker = threading.Thread(target=_run_background, daemon=True)
        worker.start()
        assert compress_entered.wait(timeout=5.0), "background compaction never acquired the lease and dispatched"

        foreground = _build_agent(db, sid)
        # Foreground loaded the same pre-compaction history (live replay has markers + uids, no row ids).
        foreground_messages = [
            message.as_openai_message()
            for message in db.messages.read_conversation(sid, ConversationRequest(repair_alternation=True))
        ]
        current_turn_user_idx = len(foreground_messages)
        foreground_messages.append({"role": "user", "content": "CURRENT TASK"})
        foreground._persist_user_message_idx = current_turn_user_idx
        foreground._flush_messages_to_session_db(foreground_messages, None)
        # The foreground turn continues while background compression is still running.
        foreground_messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "read_file", "arguments": "{\"path\": \"x\"}"},
            }],
        })
        foreground_messages.append({
            "role": "tool",
            "tool_call_id": "call_1",
            "tool_name": "read_file",
            "content": "tool output",
        })
        foreground._flush_messages_to_session_db(foreground_messages, None)
        # One more unflushed increment exists only in memory.
        foreground_messages.append({"role": "assistant", "content": "still thinking"})
        assert foreground_messages[current_turn_user_idx]["role"] == "user"

        release_compress.set()
        worker.join(timeout=10.0)
        assert not worker.is_alive()
        assert background_result.get("result") is not None
        assert db.coordination.get_compression_lock_holder(session_id=sid) is None
        latest = db.messages.latest_active_summary(sid)
        assert latest is not None

        adopted = maybe_adopt_external_compaction(foreground, foreground_messages, current_turn_user_idx)

        assert adopted is not None
        assert adopted.summary_row_id == int(latest.row_id)
        # The new summary leads the transcript; the archived old turns are gone.
        assert "old history summarized" in str(foreground_messages[0]["content"])
        assert not any(str(m.get("content")).startswith("old answer 1") for m in foreground_messages)
        # This turn's user row and tool round survive after the summary, with fresh durable ids.
        assert foreground_messages[adopted.current_turn_user_idx]["content"] == "CURRENT TASK"
        tail = foreground_messages[adopted.current_turn_user_idx:]
        assert [m.get("role") for m in tail[:4]] == ["user", "assistant", "tool", "assistant"]
        assert tail[-1]["content"] == "still thinking"
        assert not tail[-1].get(_DB_PERSISTED_MARKER), "unflushed increment must stay unstamped"
        assert tail[1].get(_DB_PERSISTED_MARKER) is True
        assert isinstance(tail[1].get("_row_id"), int), "cloned durable row identity must be carried"
        assert foreground._persist_user_message_idx == adopted.current_turn_user_idx

        # A second check at the next boundary is a cheap no-op (summary is already named).
        assert maybe_adopt_external_compaction(foreground, foreground_messages, adopted.current_turn_user_idx) is None
        # The adopted history names the live summary and holds no archived identity: the
        # next compression attempt is not refused as snapshot_stale.
        from agent.conversation_compression_watermark import held_history_predates_commit
        assert held_history_predates_commit(sid, foreground_messages, persistence=db) is False

        # The next flush persists only the unflushed increment, never duplicates the cloned rows.
        before_ids = set(db.messages.active_message_ids(sid))
        foreground._flush_messages_to_session_db(foreground_messages, None)
        after_ids = set(db.messages.active_message_ids(sid))
        assert len(after_ids) == len(before_ids) + 1
        durable_after = [
            m.as_openai_message()
            for m in db.messages.read_conversation(sid, ConversationRequest(repair_alternation=True))
        ]
        assert durable_after[-1].get("content") == "still thinking"

    def test_prepare_iteration_performs_adoption_before_request_assembly(self, tmp_path: Path):
        """The public pre-request hook adopts at the model-call boundary and returns the new anchor."""
        from agent.context_compressor import SUMMARY_PREFIX
        from agent.turn_iteration_prep import prepare_iteration
        from persistence.conversation.messages import NewMessage

        db = storage_handle(tmp_path)
        sid = "ADOPT_PREPARE_HOOK"
        seed_session(db, sid, "cli")
        seed_messages(
            db, sid,
            {"role": "user", "content": "old q"},
            {"role": "assistant", "content": "old a"},
        )
        old_history = [
            message.as_openai_message()
            for message in db.messages.read_conversation(sid, ConversationRequest(repair_alternation=True))
        ]
        foreground = _build_agent(db, sid)
        messages = list(old_history) + [{"role": "user", "content": "CURRENT QUESTION"}]
        idx = len(old_history)
        # Background in-place compaction archives the durable old rows and inserts a summary.
        db.messages.compact(
            sid,
            [NewMessage.from_live({"role": "user", "content": f"{SUMMARY_PREFIX}\nsummary from background",
                                   "_compressed_summary": True})],
            watermark=None,
        )

        result = prepare_iteration(
            foreground, messages=messages, api_call_count=1,
            user_message="CURRENT QUESTION", current_turn_user_idx=idx,
        )

        assert result.current_turn_user_idx == 1
        assert result.messages[1].get("content") == "CURRENT QUESTION"
        assert "summary from background" in str(result.messages[0].get("content"))
        assert not any(m.get("content") == "old a" for m in result.messages)
