"""Edit diffs reach exactly one surface: the approval card in Ask mode, or the tool card when
an edit auto-approves without a card (Accept Edits / Don't Ask)."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from acp_adapter.edit_approval import (
    build_acp_edit_tool_call,
    build_edit_proposal,
    should_auto_approve_edit,
)
from acp_adapter.gateway_server import GatewayACPAgent


def _agent(tmp_path, policy: str) -> GatewayACPAgent:
    agent = GatewayACPAgent()
    agent._snapshots["s"] = {"info": {
        "cwd": str(tmp_path), "edit_approval_policy": policy, "terminal_backend": "local",
    }}
    agent._gateway = AsyncMock()
    agent._conn = AsyncMock()
    return agent


async def _start(agent, tool_name: str, args: dict):
    await agent._project_tool(
        "tool.start", "s", "s", "a",
        {"tool_call_id": "call_1", "tool_name": tool_name, "args": args},
    )
    return agent._conn.session_update.await_args.kwargs["update"]


async def _complete(agent, tool_name: str, args: dict, result: str = "{}"):
    await agent._project_tool(
        "tool.complete", "s", "s", "a",
        {"tool_call_id": "call_1", "tool_name": tool_name, "args": args,
         "result": result, "is_error": False},
    )
    return agent._conn.session_update.await_args.kwargs["update"]


@pytest.mark.asyncio
async def test_ask_mode_tool_frame_carries_no_diff_the_approval_card_owns_it(tmp_path):
    target = tmp_path / "notes.txt"
    target.write_text("before\n", encoding="utf-8")
    args = {"path": "notes.txt", "content": "after\n"}
    agent = _agent(tmp_path, "ask")

    start = await _start(agent, "write_file", args)

    assert [item.type for item in start.content] == ["content"]
    assert "Approval prompt shows the diff" in start.content[0].content.text
    proposal = build_edit_proposal("write_file", args, cwd=str(tmp_path), local=True)
    assert proposal is not None and not should_auto_approve_edit(proposal, "ask", str(tmp_path))
    card = build_acp_edit_tool_call(proposal)
    assert [item.type for item in card.content] == ["diff"]
    assert card.content[0].oldText == "before\n" and card.content[0].newText == "after\n"


@pytest.mark.asyncio
async def test_auto_approved_write_puts_the_full_diff_on_the_tool_card_once(tmp_path):
    target = tmp_path / "notes.txt"
    old = "old line\n" * 120
    new = "new line\n" * 130
    target.write_text(old, encoding="utf-8")
    args = {"path": "notes.txt", "content": new}
    agent = _agent(tmp_path, "workspace_session")

    start = await _start(agent, "write_file", args)

    assert [item.type for item in start.content] == ["diff"]
    diff = start.content[0]
    assert diff.path == str(target)
    assert diff.oldText == old and diff.newText == new
    assert len(diff.newText) > 500  # edit diffs never pass through the 500-char scalar cap
    complete = await _complete(agent, "write_file", args, '{"success": true}')
    assert all(item.type != "diff" for item in complete.content)


@pytest.mark.asyncio
async def test_auto_approved_patch_uses_resolved_old_and_new_text(tmp_path):
    target = tmp_path / "notes.txt"
    target.write_text("alpha\nbeta\n", encoding="utf-8")
    args = {"path": "notes.txt", "old_string": "alpha", "new_string": "gamma"}
    agent = _agent(tmp_path, "session")

    start = await _start(agent, "patch", args)

    assert [item.type for item in start.content] == ["diff"]
    diff = start.content[0]
    assert diff.path == str(target)
    assert diff.oldText == "alpha\nbeta\n" and diff.newText == "gamma\nbeta\n"


@pytest.mark.asyncio
async def test_auto_policy_still_leaves_sensitive_path_diff_to_the_approval_card(tmp_path):
    target = tmp_path / ".env"
    target.write_text("TOKEN=old\n", encoding="utf-8")
    args = {"path": ".env", "content": "TOKEN=new\n"}
    agent = _agent(tmp_path, "workspace_session")

    start = await _start(agent, "write_file", args)

    assert [item.type for item in start.content] == ["content"]
    assert "Approval prompt shows the diff" in start.content[0].content.text
