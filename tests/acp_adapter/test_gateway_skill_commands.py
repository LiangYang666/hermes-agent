"""Installed skills are advertised and dispatched over ACP like the Desktop palette's skill group."""
import asyncio
from unittest.mock import AsyncMock

import pytest

from acp_adapter.gateway_server import GatewayACPAgent
from acp_adapter.gateway_session_meta import (
    COMMANDS, available_commands_update, skill_commands_from_catalog)
from acp_adapter.history import _history_replay_updates


def test_skill_catalog_payload_keeps_description_origin_and_usage():
    skills = skill_commands_from_catalog({
        "pairs": [["/research", "Research a topic deeply"], ["/review", "Review a change"]],
        "skills": {
            "/research": {"origin": "local", "usage": 7},
            "/review": {"origin": "bundled", "usage": 2},
            "/broken": {"origin": "hub", "usage": "bad"},
        },
    })
    assert skills["/research"] == {
        "name": "research", "description": "Research a topic deeply", "origin": "local", "usage": 7}
    assert skills["/review"]["origin"] == "bundled"
    assert skills["/broken"] == {
        "name": "broken", "description": "Skill", "origin": "hub", "usage": 0}
    assert skill_commands_from_catalog(None) == {}
    assert skill_commands_from_catalog({"skills": "not-a-map"}) == {}


def test_skills_are_advertised_after_commands_with_hermes_metadata():
    update = available_commands_update({
        "/research": {"name": "research", "description": "Research a topic deeply",
                      "origin": "local", "usage": 7},
        "/help": {"name": "help", "description": "shadowed", "origin": "local", "usage": 99},
    })
    by_name = {c.name: c for c in update.available_commands}
    assert set(COMMANDS) <= set(by_name)
    assert by_name["help"].field_meta is None
    research = by_name["research"]
    assert research.description == "Research a topic deeply"
    assert research.field_meta == {"hermes": {"kind": "skill", "origin": "local", "usage": 7}}
    assert [c.name for c in update.available_commands][-1] == "research"


@pytest.mark.asyncio
async def test_run_slash_routes_an_advertised_skill_through_command_dispatch():
    agent = GatewayACPAgent()
    agent._conn = AsyncMock()
    agent._snapshots["s"] = {}
    agent._skill_commands["s"] = {
        "/research": {"name": "research", "description": "Research", "origin": "local", "usage": 1}}
    calls = []

    async def rpc(method, **params):
        calls.append((method, params))
        return {"type": "skill", "name": "research", "message": "SKILL BODY\nfix it"}

    agent._gateway = AsyncMock()
    agent._gateway.rpc.side_effect = rpc
    answered, text = await agent._run_slash("editor", "s", "/research fix it")
    assert answered is False
    assert text == "SKILL BODY\nfix it"
    assert calls == [("command.dispatch", {"session_id": "s", "name": "research", "arg": "fix it"})]


@pytest.mark.asyncio
async def test_run_slash_passes_stacked_skill_tail_to_command_dispatch():
    agent = GatewayACPAgent()
    agent._conn = AsyncMock()
    agent._snapshots["s"] = {}
    agent._skill_commands["s"] = {
        "/research": {"name": "research", "description": "Research", "origin": "local", "usage": 1}}
    calls = []

    async def rpc(method, **params):
        calls.append((method, params))
        return {"type": "skill", "name": "research",
                "message": "STACKED BODY", "notice": "⚡ Loading 2 stacked skills: research, review"}

    agent._gateway = AsyncMock()
    agent._gateway.rpc.side_effect = rpc
    answered, text = await agent._run_slash("editor", "s", "/research /review fix it")
    assert answered is False
    assert text == "STACKED BODY"
    assert calls == [("command.dispatch", {
        "session_id": "s", "name": "research", "arg": "/review fix it"})]
    shown = agent._conn.session_update.await_args.kwargs["update"].content.text
    assert "Loading 2 stacked skills" in shown


@pytest.mark.asyncio
async def test_after_attach_advertises_the_catalog_skills():
    agent = GatewayACPAgent()
    agent._conn = AsyncMock()
    agent._snapshots["s"] = {}
    gateway = AsyncMock()
    gateway.rpc.return_value = {
        "pairs": [["/research", "Research a topic deeply"]],
        "skills": {"/research": {"origin": "local", "usage": 7}},
    }
    agent._gateway = gateway
    agent._project_usage = AsyncMock()
    agent._project_tool_inventory = AsyncMock()
    agent._project_goal = AsyncMock()
    agent._notify_project_skills = AsyncMock()
    await agent._after_attach("s", "editor", {"cwd": "/tmp"})
    update = agent._conn.session_update.await_args.kwargs["update"]
    research = {c.name: c for c in update.available_commands}["research"]
    assert research.field_meta == {"hermes": {"kind": "skill", "origin": "local", "usage": 7}}
    first = gateway.rpc.await_args_list[0]
    assert first.args == ("commands.catalog",) and first.kwargs == {"session_id": "s"}


@pytest.mark.asyncio
async def test_unadvertised_skill_name_stays_prompt_text():
    agent = GatewayACPAgent()
    agent._snapshots["s"] = {}
    answered, text = await agent._run_slash("editor", "s", "/research fix it")
    assert answered is False
    assert text == "/research fix it"


def test_skill_history_replays_the_invocation_not_the_expanded_body():
    content = (
        '[IMPORTANT: The user has invoked the "research" skill. '
        'The full skill content is loaded below.]\n\nBODY\n\n'
        'The user has provided the following instruction alongside the skill invocation: fix it'
    )
    updates = list(_history_replay_updates([{"role": "user", "content": content}]))
    assert len(updates) == 1
    assert updates[0].content.text == "/research fix it"
