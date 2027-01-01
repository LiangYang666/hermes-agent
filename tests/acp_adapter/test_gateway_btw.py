"""ACP /btw bridge: extension waits for the gateway's btw.complete without a transcript row."""
import asyncio
from unittest.mock import AsyncMock

import pytest

from acp_adapter.gateway_server import GatewayACPAgent
from acp_adapter.gateway_session_meta import available_commands_update
from hermes_cli.gateway_client import GatewayClientError


def _agent():
    agent = GatewayACPAgent()
    agent._gateway, agent._conn = AsyncMock(), AsyncMock()
    agent._snapshots["s"] = {"execution_generation": 1}
    return agent


@pytest.mark.asyncio
async def test_btw_is_advertised_as_a_command():
    commands = {c.name: c for c in available_commands_update().available_commands}
    assert "btw" in commands
    assert commands["btw"].input is not None


@pytest.mark.asyncio
async def test_btw_extension_waits_for_btw_complete():
    agent = _agent()
    agent._gateway.rpc.return_value = {"task_id": "btw_1"}
    pending = asyncio.create_task(agent.ext_method("hermes/btw", {"sessionId": "s", "question": "where are we?"}))
    await asyncio.sleep(0)
    await agent._project({
        "session_id": "s", "type": "btw.complete",
        "payload": {"task_id": "btw_1", "question": "where are we?", "text": "halfway"},
    })
    assert await pending == {"taskId": "btw_1", "text": "halfway"}
    agent._gateway.rpc.assert_awaited_once_with("prompt.btw", session_id="s", text="where are we?")


@pytest.mark.asyncio
async def test_btw_extension_consumes_an_answer_that_landed_before_the_task_id():
    agent = _agent()
    agent._gateway.rpc.return_value = {"task_id": "btw_2"}
    agent._btw_results["btw_2"] = {"task_id": "btw_2", "text": "already done"}
    got = await agent.ext_method("hermes/btw", {"sessionId": "s", "question": "done?"})
    assert got == {"taskId": "btw_2", "text": "already done"}


@pytest.mark.asyncio
async def test_btw_extension_refuses_unknown_session_and_empty_question():
    agent = _agent()
    with pytest.raises(GatewayClientError, match="not_found"):
        await agent.ext_method("hermes/btw", {"sessionId": "missing", "question": "hi"})
    with pytest.raises(GatewayClientError, match="question required"):
        await agent.ext_method("hermes/btw", {"sessionId": "s", "question": "  "})
    agent._gateway.rpc.assert_not_awaited()
