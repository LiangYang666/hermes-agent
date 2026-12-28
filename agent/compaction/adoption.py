"""Adopt an in-place compaction committed by another path into a live foreground turn (#165).

Background gateway hygiene (or any other surface) may commit a durable in-place compaction
while a foreground turn is mid-flight.  The foreground snapshot then predates the commit:
its next model call would replay the old history, and its next compression attempt would
fail the stale-snapshot guard.  Instead of blocking the foreground until the background
summary finishes, each iteration boundary checks the durable transcript for a summary row
that is newer than the snapshot and, when one exists, replaces the obsolete prefix in the
live transcript while preserving this turn's unflushed tail.

Safety boundary: only the in-flight turn's tail (from ``current_turn_user_idx`` onward) is
kept live; durable rows before the first matching current-turn row become the new prefix
(the new summary plus any durable rows before the turn).  Flushed rows keep their cloned
row identities so subsequent flushes do not duplicate them; unflushed rows stay unstamped
and flush normally after the summary.  If the anchor cannot be identified, no adoption is
attempted and the next turn loads the compacted transcript from storage.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

from session_rules.turns import _DB_PERSISTED_MARKER

logger = logging.getLogger("agent.conversation_compression")

# Identity-bearing keys copied from the durable clone onto the matching live row. The
# clone owns a fresh row id/snapshot after archive_and_compact; leaving the live row's
# stale (archived) id would make later flushes/rewrites target an inactive row.
_IDENTITY_CARRY_KEYS = (
    "_row_id",
    "_db_row_snapshot",
    "message_uid",
    "_tool_call_uids",
    "_tool_call_uid",
    "_absorbed_row_ids",
    "_absorbed_message_uids",
    "_merged_turn_prefix",
    "_merged_durable_rows",
    "_unnamed_durable_rows",
    "_retired_durable_rows",
)


@dataclass(frozen=True, slots=True)
class ExternalCompactionAdoption:
    """Result of adopting an external in-place compaction into a live turn."""

    messages: list
    current_turn_user_idx: int
    summary_row_id: int


@dataclass(frozen=True, slots=True)
class _SummaryMarker:
    row_id: int
    message_uid: Optional[str]


def _row_id(message: Any) -> Optional[int]:
    if not isinstance(message, dict):
        return None
    value = message.get("_row_id")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _uid(message: Any) -> Optional[str]:
    if not isinstance(message, dict):
        return None
    value = message.get("message_uid")
    return value if isinstance(value, str) and value else None


def _names_summary(messages: list, marker: _SummaryMarker) -> bool:
    marker_id = int(marker.row_id)
    marker_uid = marker.message_uid if isinstance(marker.message_uid, str) and marker.message_uid else None
    for message in messages:
        if not isinstance(message, dict):
            continue
        if _row_id(message) == marker_id:
            return True
        if marker_uid is not None and _uid(message) == marker_uid:
            return True
    return False


def _durable_messages(store: Any, session_id: str) -> list:
    """Read the durable active transcript, preserving row identity and summary markers."""
    from persistence.conversation.messages import ConversationRequest

    records = store.messages.read_conversation(
        session_id,
        ConversationRequest(include_row_ids=True, repair_alternation=True),
    )
    return [
        record.as_openai_message()
        for record in records
        if hasattr(record, "as_openai_message")
    ]


def latest_active_summary(store: Any, session_id: str) -> Optional[tuple[_SummaryMarker, list]]:
    """The newest active compressed-summary row from the durable store, with the transcript."""
    try:
        durable = _durable_messages(store, session_id)
    except Exception:
        return None
    for row in reversed(durable):
        if not isinstance(row, dict) or not row.get("_compressed_summary"):
            continue
        rid = _row_id(row)
        if rid is None:
            continue
        uid = _uid(row)
        return _SummaryMarker(row_id=rid, message_uid=uid), durable
    return None


def maybe_adopt_external_compaction(
    agent: Any, messages: list, current_turn_user_idx: Any
) -> Optional[ExternalCompactionAdoption]:
    """Adopt a newer durable summary into ``messages`` at a model-call boundary, preserving the
    in-flight turn's tail. Returns the new anchor or ``None`` when nothing was adopted.

    Mutates ``messages`` in place so every holder (loop state, ``agent._session_messages``)
    sees the adopted transcript. Fails open: any storage/projection error leaves the turn
    untouched and the next turn resumes from the durable compacted transcript.
    """
    from agent.agent_init_session import agent_interface

    if not isinstance(messages, list) or not messages:
        return None
    if not isinstance(current_turn_user_idx, int) or not (0 <= current_turn_user_idx < len(messages)):
        return None
    anchor = messages[current_turn_user_idx]
    if not isinstance(anchor, dict) or anchor.get("role") != "user":
        return None
    sid = getattr(agent, "session_id", None)
    if not sid:
        return None
    store = agent_interface(agent)
    if store is None:
        return None
    found = latest_active_summary(store, sid)
    if found is None:
        return None
    marker, durable = found
    if not durable or not _names_summary(durable, marker):
        return None
    if _names_summary(messages, marker):
        return None

    live_tail = messages[current_turn_user_idx:]
    live_ids = {rid for rid in (_row_id(m) for m in live_tail) if rid is not None}
    live_uids = {uid for uid in (_uid(m) for m in live_tail) if uid is not None}
    durable_by_id: dict[int, dict] = {}
    durable_by_uid: dict[str, dict] = {}
    for row in durable:
        rid, uid = _row_id(row), _uid(row)
        if rid is not None:
            durable_by_id[rid] = row
        if uid is not None:
            durable_by_uid[uid] = row
    first_match: Optional[int] = None
    for index, row in enumerate(durable):
        rid, uid = _row_id(row), _uid(row)
        if (rid is not None and rid in live_ids) or (uid is not None and uid in live_uids):
            first_match = index
            break
    prefix = durable[:first_match] if first_match is not None else durable
    if not _names_summary(prefix, marker):
        # The summary would be lost by this merge — never adopt a partial prefix.
        return None

    merged_tail: list[Any] = []
    for message in live_tail:
        if not isinstance(message, dict):
            merged_tail.append(message)
            continue
        match = None
        rid = _row_id(message)
        if rid is not None:
            match = durable_by_id.get(rid)
        if match is None:
            uid = _uid(message)
            if uid is not None:
                match = durable_by_uid.get(uid)
        if match is not None:
            for key in _IDENTITY_CARRY_KEYS:
                if key in match:
                    message[key] = match[key]
                else:
                    message.pop(key, None)
            message[_DB_PERSISTED_MARKER] = True
        merged_tail.append(message)

    new_anchor_idx = len(prefix)
    previous_count = len(messages)
    messages[:] = [*prefix, *merged_tail]
    agent._persist_user_message_idx = new_anchor_idx
    if isinstance(getattr(agent, "_session_messages", None), list):
        agent._session_messages = messages
    agent._db_flush_scan_prefix = None
    logger.info(
        "adopted external in-place compaction (session=%s summary_row=%s messages=%d->%d anchor=%d)",
        sid, marker.row_id, previous_count, len(messages), new_anchor_idx,
    )
    return ExternalCompactionAdoption(
        messages=messages, current_turn_user_idx=new_anchor_idx, summary_row_id=int(marker.row_id)
    )
