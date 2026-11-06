"""ACP update builders shared by the live gateway projection and history replay."""

import uuid
from typing import Any

from acp.schema import AgentPlanUpdate, PlanEntry

from .tools import _json_loads_maybe


# ACP plans only support pending/in_progress/completed. Cancelled tasks are kept
# as terminal entries so the client's full-list replacement doesn't drop them.
_PLAN_STATUS = {"pending": "pending", "in_progress": "in_progress", "completed": "completed", "cancelled": "completed"}


def make_status_update(kind: Any = "lifecycle", text: Any = "", items: Any = None,
                       truncated: Any = None, **_kwargs: Any) -> Any | None:
    """A Hermes status line as the ACP frame a host can read — or None when it carries nothing.

    WHY THIS SHAPE. ACP has no status object, and inventing a ``sessionUpdate`` type would be
    invisible to every existing client while breaking the ones that validate the schema. ``_meta`` is
    the extension door the protocol DOES leave open, so the carrier is an ordinary thought chunk with
    an EMPTY text block and the sentence in ``_meta.hermes``::

        {"sessionUpdate": "agent_thought_chunk",
         "content": {"type": "text", "text": ""},
         "_meta": {"hermes": {"kind": "status", "statusKind": "lifecycle", "text": "👁️ …"}}}

    A client that does not know the extension renders nothing (an empty thought), which is the honest
    degradation — better than a fake line in the transcript that would then be persisted as something
    the agent never said. Status lines are EPHEMERAL: they describe what the process is doing now, so
    hosts show the latest one for the running turn and forget it at turn-end.

    ``items`` rides the same frame (memory recall: ``[{"text", "tags"?, "type"?}]``) so a host can
    expand "recalled 8 memories" into the sentences that were recalled. A provider that reports only
    a count emits exactly what it emitted before — no empty keys on the wire.
    """
    import acp as _acp
    line = str(text or "").strip()
    if not line:
        return None
    update = _acp.update_agent_thought_text("")
    payload: dict[str, Any] = {"kind": "status", "statusKind": str(kind or "lifecycle"), "text": line}
    if isinstance(items, (list, tuple)) and items:
        payload["items"] = list(items)
    if truncated:
        payload["truncated"] = True
    # ``field_meta`` is the model attribute; serialisation goes through ``model_dump(by_alias=True)``,
    # which is what puts it on the wire as ``_meta``.
    update.field_meta = {"hermes": payload}
    return update


def _build_plan_update_from_todo_result(result: Any) -> AgentPlanUpdate | None:
    """Translate Hermes' todo tool result into ACP's native plan update.

    Zed renders ``sessionUpdate: plan`` as its first-class task panel, so the
    todo state is exposed natively rather than only as a tool-call transcript."""
    if not isinstance(result, str) or not result.strip():
        return None
    data = _json_loads_maybe(result)
    if not isinstance(data, dict) or not isinstance(data.get("todos"), list):
        return None

    entries: list[PlanEntry] = []
    for item in data["todos"]:
        if not isinstance(item, dict):
            continue
        content = str(item.get("content") or item.get("id") or "").strip()
        if not content:
            continue
        raw_status = str(item.get("status") or "pending").strip()
        if raw_status == "cancelled":
            content = f"[cancelled] {content}"
        entries.append(PlanEntry(content=content, priority="medium", status=_PLAN_STATUS.get(raw_status, "pending")))
    return AgentPlanUpdate(session_update="plan", entries=entries)


# ------------------------------------------------------------------
# Assistant message identity
# ------------------------------------------------------------------


class AssistantMessageIdAllocator:
    """Allocates stable per-message ids for streamed assistant chunks.

    ACP clients group streamed ``agent_message_chunk`` / ``agent_thought_chunk``
    deltas into one assistant reply by ``messageId`` and use a NEW id to start
    the next reply (root-reply replacement semantics). Without ids, a client
    that replaces "the current assistant message" on each chunk collapses
    separate autonomous turns into one bubble.

    One allocator lives per ACP session; a contiguous run of deltas shares
    ``current()`` and ``close()`` marks the message finished so the next delta
    allocates a fresh id. Ids are UUID4 strings because the ACP schema requires
    UUID-format message ids, and a fresh UUID can never collide with an earlier
    turn's id.
    """

    def __init__(self) -> None:
        self._active: str | None = None

    def current(self) -> str:
        """Return the active message id, allocating one if none is open."""
        if self._active is None:
            self._active = str(uuid.uuid4())
        return self._active

    def close(self) -> None:
        """End the active message; the next chunk starts a new id."""
        self._active = None
