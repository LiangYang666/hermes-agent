"""ACP update builders shared by the live gateway projection and history replay."""

import uuid
from pathlib import Path
from typing import Any

from acp.schema import AgentPlanUpdate, PlanEntry

from .tools import _json_loads_maybe


# ACP plans only support pending/in_progress/completed. Cancelled tasks are kept
# as terminal entries so the client's full-list replacement doesn't drop them.
_PLAN_STATUS = {"pending": "pending", "in_progress": "in_progress", "completed": "completed", "cancelled": "completed"}


def make_status_update(kind: Any = "lifecycle", text: Any = "", items: Any = None,
                       truncated: Any = None, compaction: Any = None, **_kwargs: Any) -> Any | None:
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

    ``statusKind`` is the producer's structured kind (see :data:`STATUS_KINDS`); it is written
    verbatim so a host can branch on ``memory`` / ``compacting`` / ``compacted`` instead of
    pattern-matching English text. It defaults to ``lifecycle``, keeping old callers unchanged.
    """
    import acp as _acp
    line = str(text or "").strip()
    if not line:
        return None
    update = _acp.update_agent_thought_text("")
    payload: dict[str, Any] = {"kind": "status", "statusKind": str(kind or "lifecycle"), "text": line}
    if isinstance(compaction, dict):
        # Issue #179 §4.5: the structured compaction object rides beside the sentence and the
        # frame's statusKind is the single unified value ``compaction``.
        payload["statusKind"] = "compaction"
        payload["compaction"] = {
            "id": compaction.get("id"),
            "phase": compaction.get("phase"),
            "method": compaction.get("method"),
            "fallbackReason": compaction.get("fallbackReason"),
            "elapsedMs": compaction.get("elapsedMs"),
            "adopted": bool(compaction.get("adopted")),
            "retained": compaction.get("retained"),
            "retryable": compaction.get("retryable"),
            # Attempt-ledger fields (#192 P4); missing keys degrade to null, old keys unchanged.
            "commitStatus": compaction.get("commitStatus"),
            "failureClass": compaction.get("failureClass"),
            "auxProvider": compaction.get("auxProvider"),
            "auxModel": compaction.get("auxModel"),
            "tokensBefore": compaction.get("tokensBefore"),
            "tokensAfter": compaction.get("tokensAfter"),
            "effectiveThreshold": compaction.get("effectiveThreshold"),
            "contextLimit": compaction.get("contextLimit"),
            "summaryGenerationMs": compaction.get("summaryGenerationMs"),
            "auxCallDurationMs": compaction.get("auxCallDurationMs"),
            "commitMs": compaction.get("commitMs"),
            "queueWaitMs": compaction.get("queueWaitMs"),
        }
    if isinstance(items, (list, tuple)) and items:
        payload["items"] = list(items)
    if truncated:
        payload["truncated"] = True
    # ``field_meta`` is the model attribute; serialisation goes through ``model_dump(by_alias=True)``,
    # which is what puts it on the wire as ``_meta``.
    update.field_meta = {"hermes": payload}
    return update


def make_background_update(tasks: Any) -> Any | None:
    """The owner's background processes as the ACP frame a host draws (issue #22).

    Same door as a status line — an empty thought chunk with the payload in ``_meta.hermes`` — but a
    different KIND: this is state (the whole list, replacing the last one), not a sentence. ``tasks``
    keeps the owner's own shape (``{id, command, pid, status, uptimeSeconds, exitCode?,
    notifyOnComplete, kind}``), so a host's reader is the one it already had.
    """
    if not isinstance(tasks, (list, tuple)):
        return None
    import acp as _acp
    update = _acp.update_agent_thought_text("")
    # ``field_meta`` is the model attribute; ``model_dump(by_alias=True)`` puts it on the wire as ``_meta``.
    update.field_meta = {"hermes": {"kind": "background", "tasks": list(tasks)}}
    return update


def make_goal_update(goal: Any, *, revision: Any = "") -> Any | None:
    """The owner's persistent goal as an ACP state frame (``_meta.hermes.kind == "goal"``).

    Goal state is STATE, like ``background``: the whole snapshot replaces the previous one, and a
    ``None`` goal is the explicit "no goal / cleared" value a host uses to retire the goal bar.
    ``revision`` lets the adapter avoid re-sending an unchanged snapshot on every attach.
    """
    if goal is not None and not isinstance(goal, dict):
        return None
    import acp as _acp
    update = _acp.update_agent_thought_text("")
    payload: dict[str, Any] = {"kind": "goal", "goal": goal}
    if isinstance(revision, str) and revision:
        payload["revision"] = revision
    update.field_meta = {"hermes": payload}
    return update


def make_project_skills_update(root: str, count: int) -> Any:
    """「这个仓库有 N 个项目 skill 没启用」 as the ACP frame a host turns into a decidable card.

    Same door again — an empty thought chunk, payload in ``_meta.hermes`` — but a KIND of its own:
    it is a QUESTION (trust this repo or not), not state, and the answer comes back as
    ``set_config_option("project_skills", …)``, so a host must not treat it as a status line it
    can forget at turn-end. Until answered the repo's skills are simply not loaded, and without
    this frame no non-interactive surface ever said so.
    """
    import acp as _acp
    update = _acp.update_agent_thought_text("")
    update.field_meta = {"hermes": {
        "kind": "project_skills",
        "state": "untrusted",
        "root": str(root),
        "skillCount": int(count),
        "text": f"这个仓库有 {count} 个项目 skill 未启用（{Path(str(root)).name}）",
    }}
    return update


def make_tool_inventory_update(inventory: Any) -> Any | None:
    """The enabled tools' schemas as one ACP frame the cockpit caches for its usage preview.

    Same extension door as the status/background/skills notices — an empty thought chunk with a
    ``kind`` of its own in ``_meta.hermes`` — so a client that does not know the key renders nothing
    (an empty thought) and the transcript is untouched. ``inventory`` is the
    ``tools.schema`` result: ``{"tools": [...], "truncated": bool}``; a bare tool list is accepted
    for older callers. A payload that large is state, not a sentence, so it is safe to replace
    wholesale on every attach.
    """
    if isinstance(inventory, dict):
        tools = inventory.get("tools")
        truncated = bool(inventory.get("truncated"))
    elif isinstance(inventory, list):
        tools, truncated = inventory, False
    else:
        return None
    if not isinstance(tools, list):
        return None
    import acp as _acp
    update = _acp.update_agent_thought_text("")
    update.field_meta = {"hermes": {"kind": "tool_inventory", "tools": tools, "truncated": truncated}}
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


# ``todo`` was renamed to ``todo_list`` upstream; live turns carry the new name while
# persisted history still replays under the old one, so both spellings emit plans.
_TODO_TOOL_NAMES = frozenset({"todo", "todo_list"})

# Structured ``_meta.hermes.statusKind`` values a host can branch on without regex-guessing the
# sentence (issue #134). ``lifecycle`` stays the default so old callers keep their wire shape;
# ``memory`` / ``compacting`` / ``compacted`` are emitted by the producer alongside the text.
# This is a producer vocabulary, NOT a validation whitelist: ``make_status_update`` passes any
# kind through verbatim so custom kinds and older/newer peers keep interoperating.
STATUS_KINDS = frozenset({"lifecycle", "memory", "compacting", "compacted", "warn", "fallback"})


def _is_todo_call(tool_name: Any, arguments: Any) -> bool:
    """True when a step-callback / replay entry names the todo tool.

    Covers three shapes: the current name (``todo_list``), the pre-rename name
    (``todo``, still in persisted history), and the tool-search bridge — a deferred
    ``todo_list`` reaches the transcript as ``tool_call`` whose arguments carry the
    underlying name."""
    if tool_name in _TODO_TOOL_NAMES:
        return True
    if tool_name != "tool_call":
        return False
    try:
        from tools.deferral import resolve_underlying_call
        underlying, _, err = resolve_underlying_call(
            arguments if isinstance(arguments, dict) else _json_loads_maybe(arguments) or {}
        )
        return not err and underlying in _TODO_TOOL_NAMES
    except Exception:
        return False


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
