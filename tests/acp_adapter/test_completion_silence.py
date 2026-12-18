"""issue #157: the direct-ACP Studio completion wake must honour the silence contract.

Studio sessions run `hermes acp`, not the gateway turn runner, so the machinery
silence filtering in `gateway/run_turn_persistence.py` never saw these turns.
A machine turn that answers `[SILENT]` (or nothing at all) must emit no chat
message; a human turn keeps the visible fallback.
"""

import json
from unittest.mock import AsyncMock, MagicMock

import acp
import pytest
from acp.schema import PromptResponse, TextContentBlock

from acp_adapter.server import HermesACPAgent
from acp_adapter.session import SessionManager
from gateway.session_surface import surface_note


STUDIO_CONTEXT = json.dumps({"kind": "completion", "sourceSessionId": "worker1", "text": "done"})


@pytest.fixture()
def mock_manager():
    return SessionManager(agent_factory=lambda: MagicMock(name="MockAIAgent"))


@pytest.fixture()
def agent(mock_manager):
    return HermesACPAgent(session_manager=mock_manager)


def _update_kind(update):
    return getattr(update, "session_update", None) or (
        update.get("sessionUpdate") if isinstance(update, dict) else None)


def _update_text(update):
    content = getattr(update, "content", None)
    if content is None and isinstance(update, dict):
        content = update.get("content")
    if isinstance(content, dict):
        return str(content.get("text") or "")
    return str(getattr(content, "text", "") or "")


def _update_of(call):
    if "update" in call.kwargs:
        return call.kwargs["update"]
    return call.args[1] if len(call.args) > 1 else None


def _agent_messages(conn):
    return [
        _update_text(_update_of(call))
        for call in conn.session_update.await_args_list
        if _update_kind(_update_of(call)) == "agent_message_chunk"
    ]


async def _run_turn(agent, mock_manager, result, *, machine):
    resp = await agent.new_session(cwd=".")
    state = mock_manager.get_session(resp.session_id)
    state.agent.model = "test-model"
    state.agent.provider = "openrouter"
    captured = {}

    def _run(**kwargs):
        captured.update(kwargs)
        return result

    state.agent.run_conversation = _run
    conn = MagicMock(spec=acp.Client)
    conn.session_update = AsyncMock()
    agent._conn = conn
    kwargs = {"hermesStudio": {"surface": "studio-completion", "studio_context": STUDIO_CONTEXT}} if machine else {}
    response = await agent.prompt(
        prompt=[TextContentBlock(type="text", text="") if machine else TextContentBlock(type="text", text="hello")],
        session_id=resp.session_id,
        **kwargs,
    )
    assert isinstance(response, PromptResponse)
    return state, captured, conn


@pytest.mark.asyncio
async def test_machine_turn_silent_marker_emits_no_message(agent, mock_manager):
    state, captured, conn = await _run_turn(
        agent, mock_manager, {"final_response": "[SILENT]", "messages": []}, machine=True)
    assert _agent_messages(conn) == []
    assert captured["persist_user_display_kind"] == "internal_notification"
    assert state.agent.stream_delta_callback is None
    assert state.agent.reasoning_callback is None


@pytest.mark.asyncio
async def test_machine_turn_empty_quiet_exit_emits_no_message(agent, mock_manager):
    _, _, conn = await _run_turn(
        agent, mock_manager,
        {"final_response": "", "turn_exit_reason": "notification_no_reply", "messages": []},
        machine=True)
    assert _agent_messages(conn) == []


@pytest.mark.asyncio
async def test_machine_turn_real_reply_is_delivered_without_marker(agent, mock_manager):
    _, _, conn = await _run_turn(
        agent, mock_manager,
        {"final_response": "Check the deploy log.\n[SILENT]", "messages": []},
        machine=True)
    assert _agent_messages(conn) == ["Check the deploy log."]


@pytest.mark.asyncio
async def test_human_turn_silent_marker_stays_visible(agent, mock_manager):
    state, captured, conn = await _run_turn(
        agent, mock_manager, {"final_response": "[SILENT]", "messages": []}, machine=False)
    assert _agent_messages(conn) == ["[SILENT]"]
    assert captured["persist_user_display_kind"] is None
    assert state.agent.stream_delta_callback is not None


def test_completion_surface_note_includes_silence_instruction():
    note = surface_note({"surface": "studio-completion", "studio_context": STUDIO_CONTEXT})
    assert "SYSTEM DELIVERY" in note
    assert "Silence contract" in note
    assert "[SILENT]" in note
