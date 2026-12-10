"""The tools.schema RPC is a real declared canonical verb: dispatch reaches its handler, the
result validates against the declared contract, and a foreign session is refused. Projection-only
tests cannot catch an undeclared wire verb (the canonical contract suite does, but this pins the
handler path too).
"""
import asyncio
from types import SimpleNamespace

import pytest

from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_controls import AuthorityConnection
from hermes_state import SessionDB
from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
from tui_gateway.contracts.registry import CANONICAL_METHODS


@pytest.mark.asyncio
async def test_tools_schema_is_declared_and_dispatchable_and_validates_result(tmp_path, monkeypatch):
    assert "tools.schema" in CANONICAL_METHODS
    db = SessionDB(db_path=tmp_path / 'state.db')
    try:
        db.create_session('s', source='test')
        epoch = begin_runtime_epoch(db, instance_id='test')
        runner = SimpleNamespace(_draining=False,
                                 _resident_agent_for=lambda key: None,
                                 session_store=SimpleNamespace(_routing_db=db))
        authority = SessionAuthority(runner, profile_id='test',
                                     instance_id='test', db=db, epoch=epoch)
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
    finally:
        db.close()
