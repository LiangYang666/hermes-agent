"""POST /v1/runs/{id}/steer -- the joining caller's self-declared client label reaches the turn.

An accepted steer joins the running turn for the rest of it: ``turn_client()`` /
``surface_turn_client()`` must read the joining API caller's declared label (both the latched
call site and the live-agent call site), as the WS ``session.steer`` entry already does.
"""
import asyncio
from types import SimpleNamespace

import pytest

from agent.interrupt_control import InterruptControlMixin
from gateway.config import GatewayConfig
from gateway.session import SessionStore
from gateway.session_authority import initialize_session_authority
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.gateway.test_api_unknown_resolution import _AUTH_HEADERS, _adapter, _runs_client

DESKTOP = {'name': 'hermes-desktop', 'version': '2.1.0', 'kind': 'desktop'}
MOBILE = {'name': 'hermes-mobile', 'version': '1.0.0', 'kind': 'mobile'}


class Agent(InterruptControlMixin):
    def __init__(self):
        self._pending_steer = None
        self._interrupt_requested = False

    def interrupt(self, *args, **kwargs):
        self._interrupt_requested = True
        return True


def _surface_client(event, opening):
    """``surface_turn_client()`` as the running turn's worker reads it (opening admiss. stamped)."""
    from gateway.session_context import clear_session_vars, set_session_vars
    from gateway.session_surface import surface_turn_client, surface_turn_scope
    tokens = set_session_vars(platform='api_server', chat_id='api-session', session_key='api-session',
                              session_id='api-session', turn_event=event)
    try:
        with surface_turn_scope({'client': opening} if opening is not None else None):
            return surface_turn_client()
    finally:
        clear_session_vars(tokens)


def _actor_in_turn(event, actor):
    """The actor the running turn's worker reads (``_bound_session_value`` masks it once cleared)."""
    from gateway.session_context import clear_session_vars, get_session_env, set_session_vars
    tokens = set_session_vars(platform='api_server', chat_id='api-session', session_key='api-session',
                              session_id='api-session', actor_id=actor, turn_event=event)
    try:
        return get_session_env('HERMES_SESSION_ACTOR_ID')
    finally:
        clear_session_vars(tokens)


async def _api_turn(tmp_path, monkeypatch, *, adopt_upfront):
    """One API run on ``api-session`` holding its turn until ``env.release`` is set.

    ``adopt_upfront`` adopts the agent before the steer (live-agent call site); False leaves the
    claimed turn without an agent until released so the steer latches (latched call site).
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    db = storage_handle(tmp_path)
    agent = Agent()
    claimed, adopted, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    seen = {"visible": bool(adopt_upfront)}

    async def answer(event):
        from gateway.session_results import execution_result
        authority = runner.session_authority
        sid = next(iter(authority.sessions))
        seen["event"] = event
        seen["generation"] = authority._handle(
            SimpleNamespace(profile_id=authority.profile_id, session_id=sid)).execution_generation
        claimed.set()
        if adopt_upfront:
            await asyncio.to_thread(authority.adopt_agent, sid, seen["generation"], agent)
            adopted.set()
            await asyncio.wait_for(release.wait(), 10)
        else:
            await asyncio.wait_for(release.wait(), 10)
            seen["visible"] = True  # the turn's event joins the running slot as it adopts its agent
            await asyncio.to_thread(authority.adopt_agent, sid, seen["generation"], agent)
        seen["client_in_turn"] = _surface_client(event, DESKTOP)
        seen["drained"] = agent._drain_pending_steer()
        result = {"final_response": "ok", "messages": []}
        execution_result.get()["result"] = result
        return "ok"

    runner = SimpleNamespace(session_store=store, _draining=False, _handle_message=answer,
                             _cached_agent_for=lambda route: None, persistence=db)
    runner._peek_session_state = lambda key: SimpleNamespace(
        turn=SimpleNamespace(running_event=lambda: seen["event"] if seen["visible"] and seen.get("event") else None))
    await initialize_session_authority(runner, profile_id="default", instance_id="api-steer-client")
    adapter = _adapter(runner, db)
    runner._adapter_for_source = lambda source: adapter
    client = _runs_client(adapter)
    await client.start_server()
    started = await client.post("/v1/runs", json={"input": "build it", "session_id": "api-session"},
                                headers=_AUTH_HEADERS)
    assert started.status == 202, await started.text()
    run_id = (await started.json())["run_id"]
    await asyncio.wait_for(claimed.wait(), 5)
    if adopt_upfront:
        await asyncio.wait_for(adopted.wait(), 5)

    async def close():
        release.set()
        for task in list(adapter._active_run_tasks.values()):
            task.cancel()
        await client.close()
        adapter._response_store.close()
        adapter._run_idempotency_store.close()
        db.close()
        store.close_all_db_handles()

    return SimpleNamespace(client=client, authority=runner.session_authority, seen=seen, release=release,
                           run_id=run_id, close=close)


@pytest.mark.asyncio
async def test_latched_api_steer_applies_the_callers_client_label_on_adopt(tmp_path, monkeypatch):
    env = await _api_turn(tmp_path, monkeypatch, adopt_upfront=False)
    try:
        response = await env.client.post(f"/v1/runs/{env.run_id}/steer",
                                         json={"input": "add tests", "client": MOBILE}, headers=_AUTH_HEADERS)
        assert response.status == 200, await response.text()
        assert (await response.json())["accepted"] is True
        env.release.set()
        await asyncio.wait_for(env.authority.sessions["api-session"].task, 5)

        event = env.seen["event"]
        assert env.seen["drained"] == "add tests"
        assert event.turn_origin() is None
        assert event.turn_client() == MOBILE, "the latched steer's client must be recorded on adopt"
        assert env.seen["client_in_turn"] == MOBILE
    finally:
        await env.close()


@pytest.mark.asyncio
async def test_live_agent_api_steer_applies_the_callers_client_label_and_keeps_it_when_unannounced(tmp_path, monkeypatch):
    env = await _api_turn(tmp_path, monkeypatch, adopt_upfront=True)
    try:
        bad = await env.client.post(f"/v1/runs/{env.run_id}/steer",
                                    json={"input": "x", "client": {"name": "Not A Client!"}}, headers=_AUTH_HEADERS)
        assert bad.status == 400, await bad.text()
        assert (await bad.json())["error"]["code"] == "invalid_client"
        assert env.seen["event"].turn_client() is None, "a refused steer must not attribute the turn"

        response = await env.client.post(f"/v1/runs/{env.run_id}/steer",
                                         json={"input": "use the staging db", "client": DESKTOP}, headers=_AUTH_HEADERS)
        assert response.status == 200, await response.text()
        assert (await response.json())["accepted"] is True
        event = env.seen["event"]
        assert event.turn_origin() is None
        assert event.turn_client() == DESKTOP
        assert _surface_client(event, MOBILE) == DESKTOP

        # An unannounced steer (no client label) leaves the recorded turn_client intact, as over WS.
        plain = await env.client.post(f"/v1/runs/{env.run_id}/steer",
                                      json={"input": "and skip the slow suite"}, headers=_AUTH_HEADERS)
        assert plain.status == 200, await plain.text()
        assert event.turn_client() == DESKTOP
        assert _actor_in_turn(event, "api") == "api", "the API steer is the same API principal: actor stays"

        env.release.set()
        await asyncio.wait_for(env.authority.sessions["api-session"].task, 5)
        assert env.seen["drained"] == "use the staging db\nand skip the slow suite"
    finally:
        await env.close()
