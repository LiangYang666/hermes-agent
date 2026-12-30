"""Native Hermes Goal over ACP: discoverability, state projection and structured controls."""
from unittest.mock import AsyncMock

import pytest

from acp_adapter.events import make_goal_update
from acp_adapter.gateway_server import GatewayACPAgent
from acp_adapter.gateway_session_meta import available_commands_update
from hermes_cli.gateway_client import GatewayClientError


GOAL = {
    "title": "ship the goal bar",
    "status": "active",
    "turns_used": 1,
    "max_turns": 20,
    "contract": {"outcome": "", "verification": "npm test", "constraints": "", "boundaries": "", "stop_when": ""},
    "subgoals": ["works in the composer"],
    "gates": [],
    "created_at": 100.0,
}


def _agent():
    agent = GatewayACPAgent()
    agent._gateway, agent._conn = AsyncMock(), AsyncMock()
    agent._snapshots["s"] = {"execution_generation": 1}
    return agent


def _control(goal=GOAL, revision="rev-1"):
    return {"goal": goal, "loop": None, "heartbeat": None, "revision": revision, "updated_at": 100.0}


@pytest.mark.asyncio
async def test_goal_is_advertised_as_a_command():
    update = available_commands_update()
    commands = {c.name: c for c in update.available_commands}
    assert "goal" in commands
    assert commands["goal"].input is not None
    assert "pause" in commands["goal"].input.model_dump().get("hint", "")


@pytest.mark.asyncio
async def test_goal_snapshot_is_a_state_frame_and_deduplicates_by_revision():
    agent = _agent()
    await agent._project_goal_snapshot("s", "editor-s", _control())
    sent = agent._conn.session_update.await_args.kwargs["update"]
    payload = sent.field_meta["hermes"]
    assert payload["kind"] == "goal"
    assert payload["goal"] == GOAL
    assert payload["revision"] == "rev-1"

    await agent._project_goal_snapshot("s", "editor-s", _control())
    assert agent._conn.session_update.await_count == 1

    await agent._project_goal_snapshot("s", "editor-s", _control(None, "rev-2"))
    assert agent._conn.session_update.await_count == 2
    assert agent._conn.session_update.await_args.kwargs["update"].field_meta["hermes"]["goal"] is None


@pytest.mark.asyncio
async def test_session_control_update_event_reaches_the_editor_as_goal_state():
    agent = _agent()
    await agent._project({
        "session_id": "s", "type": "session.control.update", "seq": 1,
        "payload": {"control": _control()},
    })
    payload = agent._conn.session_update.await_args.kwargs["update"].field_meta["hermes"]
    assert payload["kind"] == "goal"
    assert payload["goal"]["title"] == GOAL["title"]


@pytest.mark.asyncio
async def test_attach_reads_the_goal_snapshot():
    agent = _agent()
    agent._gateway.rpc.return_value = {"control": _control()}
    await agent._project_goal("s", "editor-s")
    agent._gateway.rpc.assert_awaited_once_with("session.control.read", session_id="s")
    assert agent._conn.session_update.await_args.kwargs["update"].field_meta["hermes"]["kind"] == "goal"


@pytest.mark.asyncio
async def test_extension_forwards_goal_actions_to_session_control():
    agent = _agent()
    reply = {"control": _control(), "dispatch": {"type": "exec", "output": "paused"}}
    agent._gateway.rpc.return_value = reply
    got = await agent.ext_method("hermes/session_control", {
        "sessionId": "s", "action": "goal.pause", "args": {},
    })
    assert got == reply
    agent._gateway.rpc.assert_awaited_once_with(
        "session.control", session_id="s", action="goal.pause", args={})


@pytest.mark.asyncio
async def test_goal_resume_sends_the_continuation_with_its_token():
    import asyncio
    agent = _agent()
    agent.prompt = AsyncMock()
    reply = {
        "control": _control(),
        "dispatch": {"type": "send", "message": "Continue toward goal: verify"},
        "goal_resume": "resume-token",
    }
    agent._gateway.rpc.return_value = reply
    got = await agent.ext_method("hermes/session_control", {
        "sessionId": "s", "action": "goal.resume", "args": {},
    })
    await asyncio.sleep(0)
    assert got == reply
    agent._gateway.rpc.assert_awaited_once_with(
        "session.control", session_id="s", action="goal.resume", args={})
    agent.prompt.assert_awaited_once()
    blocks, session_id = agent.prompt.await_args.args
    assert session_id == "s"
    assert blocks[0].text == "Continue toward goal: verify"
    assert agent.prompt.await_args.kwargs == {"goal_resume": "resume-token", "display_kind": "hidden"}


@pytest.mark.asyncio
async def test_extension_refuses_unknown_actions_and_unattached_sessions():
    agent = _agent()
    with pytest.raises(GatewayClientError, match="unsupported goal action"):
        await agent.ext_method("hermes/session_control", {
            "sessionId": "s", "action": "loop.start", "args": {},
        })
    with pytest.raises(GatewayClientError, match="not_found"):
        await agent.ext_method("hermes/session_control", {
            "sessionId": "missing", "action": "goal.pause",
        })
    agent._gateway.rpc.assert_not_awaited()


@pytest.mark.asyncio
async def test_stop_also_pauses_a_goal_that_was_projected():
    agent = _agent()
    agent._goal_present.add("s")
    await agent.cancel("s")
    actions = [c for c in agent._gateway.rpc.await_args_list if c.args[0] == "session.control"]
    assert len(actions) == 1
    assert actions[0].kwargs == {"session_id": "s", "action": "goal.pause", "args": {}}


def test_goal_update_rejects_a_malformed_snapshot():
    assert make_goal_update("not-a-snapshot") is None
