"""Callback factories for bridging AIAgent events to ACP notifications.

Each factory returns a callable with the signature AIAgent expects for its
callbacks. AIAgent runs in a worker thread while the event loop lives on the
main thread, so updates are pushed via ``conn.session_update()`` scheduled
thread-safely onto the loop.
"""

import asyncio
import logging
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict

import acp
from acp.schema import AgentPlanUpdate, PlanEntry

from .tools import (
    _json_loads_maybe, build_tool_abandoned, build_tool_complete, build_tool_start, coerce_tool_args,
    make_tool_call_id,
)

logger = logging.getLogger(__name__)

# ACP plans only support pending/in_progress/completed. Cancelled tasks are kept
# as terminal entries so the client's full-list replacement doesn't drop them.
_PLAN_STATUS = {"pending": "pending", "in_progress": "in_progress", "completed": "completed", "cancelled": "completed"}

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
    underlying name (display layers already unwrap it; plan emission must too)."""
    if tool_name in _TODO_TOOL_NAMES:
        return True
    if tool_name != "tool_call":
        return False
    try:
        # The bridge moved out of ``tools.tool_search`` into ``tools.deferral`` (1.0); the old name
        # is refused rather than aliased under the strict compat finder.
        from tools.deferral import resolve_underlying_call

        underlying, _, err = resolve_underlying_call(
            arguments if isinstance(arguments, dict) else _json_loads_maybe(arguments) or {}
        )
        return not err and underlying in _TODO_TOOL_NAMES
    except Exception:
        return False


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


def _send_update(conn: acp.Client, session_id: str, loop: asyncio.AbstractEventLoop, update: Any) -> None:
    """Fire-and-forget an ACP session update from a worker thread."""
    from agent.async_utils import safe_schedule_threadsafe

    future = safe_schedule_threadsafe(
        conn.session_update(session_id, update), loop, logger=logger, log_message="Failed to send ACP update",
    )
    if future is None:
        return
    try:
        future.result(timeout=5)
    except Exception:
        logger.debug("Failed to send ACP update", exc_info=True)


def _upgrade_queue(tool_call_ids: dict[str, deque[str]], name: str) -> deque[str] | None:
    """Fetch the per-tool FIFO of pending call IDs, upgrading a legacy bare-string entry in place."""
    queue: Any = tool_call_ids.get(name)
    if isinstance(queue, str):
        queue = tool_call_ids[name] = deque([queue])
    return queue


def close_tool_call(
    conn: acp.Client, session_id: str, loop: asyncio.AbstractEventLoop, tool_call_ids: dict[str, deque[str]],
    tool_call_meta: dict[str, dict[str, Any]], name: str, result: Any = None, is_error: bool = False,
) -> str | None:
    """Close the oldest open ACP tool call for ``name``; returns its id, or None when none is open."""
    queue = _upgrade_queue(tool_call_ids, name)
    if not queue:
        return None
    tc_id = queue.popleft()
    meta = tool_call_meta.pop(tc_id, {})
    _send_update(conn, session_id, loop, build_tool_complete(
        tc_id, name, result=str(result) if result is not None else None,
        function_args=meta.get("args"), snapshot=meta.get("snapshot"), is_error=is_error,
    ))
    if not queue:
        tool_call_ids.pop(name, None)
    return tc_id


def flush_open_tool_calls(
    conn: acp.Client, session_id: str, loop: asyncio.AbstractEventLoop, tool_call_ids: dict[str, deque[str]],
    tool_call_meta: dict[str, dict[str, Any]],
) -> int:
    """Close every tool call still open at the end of a turn, and report how many there were.

    A tool blocked by scope, guardrail or an editor permission prompt never
    projects ``tool.completed``, so without this its bubble stays ``in_progress``
    forever and clients read the turn as one that never ran a tool."""
    open_calls = [(name, list(queue)) for name, queue in list(tool_call_ids.items()) if queue]
    flushed = 0
    for name, ids in open_calls:
        for tc_id in ids:
            tool_call_meta.pop(tc_id, None)
            _send_update(conn, session_id, loop, build_tool_abandoned(tc_id, name))
            flushed += 1
        tool_call_ids.pop(name, None)
    if flushed:
        logger.debug("Flushed %d ACP tool call(s) left open at turn end", flushed)
    return flushed


def make_tool_progress_cb(
    conn: acp.Client, session_id: str, loop: asyncio.AbstractEventLoop, tool_call_ids: dict[str, deque[str]],
    tool_call_meta: dict[str, dict[str, Any]],
    edit_approval_policy_getter: Callable[[], tuple[str, str | None]] | None = None,
    turn_state: dict[str, Any] | None = None,
) -> Callable:
    """Create a ``tool_progress_callback`` for AIAgent.

    Signature: ``tool_progress_callback(event_type, name, preview, args, **kwargs)``.
    Emits ``ToolCallStart`` for ``tool.started`` and tracks IDs in a FIFO per tool
    name so parallel same-name calls complete against the right ACP tool call.
    ``tool.completed`` closes that call with its own result — the step callback
    only fires on the *next* step, which leaves a turn's last tools open."""

    def _tool_progress(event_type: str, name: str | None = None, preview: str | None = None, args: Any = None, **kwargs) -> None:
        if event_type == "tool.completed" and name:
            if turn_state is not None:
                turn_state["saw_completion"] = True
            # The executor's verdict: a cancelled/errored tool may return plain text the heuristic misses.
            close_tool_call(
                conn, session_id, loop, tool_call_ids, tool_call_meta, name, kwargs.get("result"),
                is_error=bool(kwargs.get("is_error")),
            )
            return
        if event_type != "tool.started" or not name:
            return
        args = coerce_tool_args(args)
        tc_id = make_tool_call_id()
        queue = _upgrade_queue(tool_call_ids, name)
        if queue is None:
            queue = tool_call_ids[name] = deque()
        queue.append(tc_id)

        snapshot = None
        if name in {"write_file", "patch", "skill_manage"}:
            try:
                from agent.display import capture_local_edit_snapshot

                # Turns run with task_id=session_id, the key the terminal backend is resolved by.
                snapshot = capture_local_edit_snapshot(name, args, task_id=session_id)
            except Exception:
                logger.debug("Failed to capture ACP edit snapshot for %s", name, exc_info=True)
        tool_call_meta[tc_id] = {"args": args, "snapshot": snapshot}

        edit_diff = None
        if name in {"write_file", "patch"} and edit_approval_policy_getter is not None:
            try:
                from acp_adapter.edit_approval import build_edit_proposal, should_auto_approve_edit

                proposal = build_edit_proposal(name, args, session_id)
                if proposal is not None:
                    policy, cwd = edit_approval_policy_getter()
                    if should_auto_approve_edit(proposal, policy, cwd):
                        edit_diff = proposal
            except Exception:
                logger.debug("Failed to prepare auto-approved ACP edit diff for %s", name, exc_info=True)

        _send_update(conn, session_id, loop, build_tool_start(tc_id, name, args, edit_diff=edit_diff))

    return _tool_progress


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
        self._last: str | None = None

    def current(self) -> str:
        """Return the active message id, allocating one if none is open."""
        if self._active is None:
            self._active = self._last = str(uuid.uuid4())
        return self._active

    def last(self) -> str | None:
        """Return the most recently allocated id (open or closed)."""
        return self._last

    def close(self) -> None:
        """End the active message; the next chunk starts a new id."""
        self._active = None


def _make_text_cb(
    conn: acp.Client, session_id: str, loop: asyncio.AbstractEventLoop, wrap: Callable[[str], Any],
    message_ids: AssistantMessageIdAllocator | None = None,
) -> Callable:
    # ``None`` is the flush sentinel Hermes core sends between assistant messages
    # (before tool execution / at end of stream): it closes the active messageId so
    # the next delta opens a new bubble instead of merging into the previous one.
    def _cb(text: str | None) -> None:
        if text:
            update = wrap(text)
            if message_ids is not None:
                update.message_id = message_ids.current()
            _send_update(conn, session_id, loop, update)
        elif text is None and message_ids is not None:
            message_ids.close()

    return _cb


def make_thinking_cb(
    conn: acp.Client, session_id: str, loop: asyncio.AbstractEventLoop,
    message_ids: AssistantMessageIdAllocator | None = None,
) -> Callable:
    """Create a ``thinking_callback`` for AIAgent."""
    return _make_text_cb(conn, session_id, loop, acp.update_agent_thought_text, message_ids)


def make_message_cb(
    conn: acp.Client, session_id: str, loop: asyncio.AbstractEventLoop,
    message_ids: AssistantMessageIdAllocator | None = None,
) -> Callable:
    """Create a callback that streams agent response text to the editor."""
    return _make_text_cb(conn, session_id, loop, acp.update_agent_message_text, message_ids)


def make_step_cb(
    conn: acp.Client, session_id: str, loop: asyncio.AbstractEventLoop, tool_call_ids: dict[str, deque[str]],
    tool_call_meta: dict[str, dict[str, Any]], turn_state: dict[str, Any] | None = None,
) -> Callable:
    """Create a ``step_callback(api_call_count: int, prev_tools: list)`` for AIAgent."""

    def _step(api_call_count: int, prev_tools: Any = None) -> None:
        if not isinstance(prev_tools, list):
            return
        for tool_info in prev_tools:
            tool_name = result = function_args = None
            if isinstance(tool_info, dict):
                tool_name = tool_info.get("name") or tool_info.get("function_name")
                # Key presence, not truthiness: "", 0 and False are real results (#10845).
                result = tool_info.get("result") if "result" in tool_info else tool_info.get("output")
                function_args = tool_info.get("arguments") or tool_info.get("args")
            elif isinstance(tool_info, str):
                tool_name = tool_info

            if not tool_name:
                continue
            # ``tool.completed`` already closed this call with its own result;
            # this callback is the fallback for runtimes that never project one.
            if not (turn_state or {}).get("saw_completion"):
                queue = _upgrade_queue(tool_call_ids, tool_name)
                if not queue:
                    continue
                tc_id = queue.popleft()
                meta = tool_call_meta.pop(tc_id, {})
                # ``prev_tools`` carries the wire ``arguments`` JSON *string*; the content
                # builders index it as a dict, so an uncoerced string raised inside this
                # (swallowed) callback and the bubble never closed.
                _send_update(conn, session_id, loop, build_tool_complete(
                    tc_id, tool_name, result=str(result) if result is not None else None,
                    function_args=coerce_tool_args(function_args) if function_args else meta.get("args"),
                    snapshot=meta.get("snapshot"),
                ))
                if not queue:
                    tool_call_ids.pop(tool_name, None)
            if _is_todo_call(tool_name, function_args) and (plan_update := _build_plan_update_from_todo_result(result)) is not None:
                _send_update(conn, session_id, loop, plan_update)

    return _step
