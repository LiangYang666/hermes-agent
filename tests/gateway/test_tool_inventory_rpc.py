"""The tools.schema RPC is a real declared canonical verb: dispatch reaches its handler, the
result validates against the declared contract, and a foreign session is refused. Projection-only
tests cannot catch an undeclared wire verb (the canonical contract suite does, but this pins the
handler path too).
"""
import pytest

from gateway.session_authority import LiveSession
from gateway.session_controls import AuthorityConnection
from persistence.conversation.sessions import NewSession
from tui_gateway.contracts.registry import CANONICAL_METHODS


@pytest.mark.asyncio
async def test_tools_schema_is_declared_and_dispatchable_and_validates_result(owner, monkeypatch):
    assert "tools.schema" in CANONICAL_METHODS
    # ``owner`` is the canonical authority over a fresh profile state.db (tests/gateway/conftest.py).
    # 1.0 has no ``SessionAuthority(db=...)``: the authority reads and writes the persistence handle.
    authority = owner
    authority.runner._resident_agent_for = lambda key: None
    authority.persistence.sessions.create(NewSession(session_id='s', source='test'))
    authority.sessions['s'] = LiveSession(None, 'route')
    viewer = AuthorityConnection(authority, object(), {'user_id': 'human'})

    # Keep the owner-catalog read deterministic and offline: the handler only needs the raw
    # tool definitions to project; policy/agent resolution stays on its real code path.
    import model_tools
    monkeypatch.setattr(model_tools, "get_tool_definitions", lambda **kw: [
        {"type": "function", "function": {"name": "terminal", "description": "Run a command",
                                          "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "mcp__filesystem__read_file", "description": "Read",
                                          "parameters": {"type": "object", "properties": {}}}},
    ])

    reply = await viewer.dispatch({'id': 1, 'method': 'tools.schema', 'params': {'session_id': 's'}})
    assert 'result' in reply, reply
    result = CANONICAL_METHODS['tools.schema'].result.model_validate(reply['result'])
    assert {t.name for t in result.tools} == {"terminal", "mcp__filesystem__read_file"}
    assert next(t for t in result.tools if t.kind == 'mcp').server == 'filesystem'
    assert result.truncated is False

    # Unknown param key is refused by the declared closed key set before the handler runs.
    refused = await viewer.dispatch({'id': 2, 'method': 'tools.schema',
                                     'params': {'session_id': 's', 'bogus': 1}})
    assert refused['error']['data']['reason'] == 'invalid_params'
    # A session the actor does not own is not readable.
    missing = await viewer.dispatch({'id': 3, 'method': 'tools.schema', 'params': {'session_id': 'foreign'}})
    assert 'error' in missing
