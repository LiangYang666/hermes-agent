"""Zed reads its pickers only from ``configOptions`` once an agent sends them, so another surface's mode
or effort change must reach it as ``config_option_update``, not ``current_mode_update`` alone."""
import asyncio
import threading
from unittest.mock import AsyncMock

import pytest

from acp_adapter.gateway_server import GatewayACPAgent
from tests.waiting import async_wait_until as until


@pytest.mark.asyncio
async def test_another_surfaces_mode_and_effort_change_resend_the_config_options(monkeypatch):
    monkeypatch.setattr('acp_adapter.gateway_session_meta.model_state', lambda info: None)
    agent = GatewayACPAgent()
    agent._conn = AsyncMock()
    info = {'edit_approval_policy': 'ask', 'model': 'fixture', 'reasoning_effort': 'medium'}
    await agent._project_mode('s', 's', info)  # the attach's snapshot: its reply shows it
    await agent._project_mode('s', 's', {**info, 'edit_approval_policy': 'session'})
    await agent._project_mode('s', 's', {'reasoning_effort': 'high'})  # a partial session.info
    shown = [{option.category: option.current_value for option in call.kwargs['update'].config_options}
             for call in agent._conn.session_update.await_args_list
             if call.kwargs['update'].session_update == 'config_option_update']
    # This fork adds two options upstream never sends: the session's own context-budget pin
    # (category "other" — ACP has no "context" category, so 0.23's spelling had to go) and, on a
    # gateway that reports one, the service tier. Restored after the 1.0 rebase took upstream's
    # copy of this file, which is why the assertion has to name them.
    assert shown == [{'mode': 'session', 'thought_level': 'medium', 'other': 'auto'},
                     {'mode': 'session', 'thought_level': 'high', 'other': 'auto'}]


@pytest.mark.asyncio
async def test_a_projection_superseded_during_its_catalog_build_never_lands_after_the_newer_one(monkeypatch):
    """The pump's 'ask' projection is still building its model catalog when a snapshot adoption installs
    the newer 'session' policy: the editor's last config_option_update must be the newer one."""
    building, release = threading.Event(), threading.Event()

    def model_state(info):
        if not building.is_set():  # the pump's projection: held until the adoption has sent its own
            building.set()
            release.wait(30)
    monkeypatch.setattr('acp_adapter.gateway_session_meta.model_state', model_state)
    agent = GatewayACPAgent()
    agent._conn = AsyncMock()
    info = {'edit_approval_policy': 'session', 'model': 'fixture', 'reasoning_effort': 'medium'}
    await agent._project_mode('s', 's', info)
    older = asyncio.create_task(agent._project_mode('s', 's', {**info, 'edit_approval_policy': 'ask'}))
    await asyncio.to_thread(building.wait, 30)
    await agent._adopt('s', {'info': info})
    release.set()
    await older
    modes = [{o.category: o.current_value for o in call.kwargs['update'].config_options}['mode']
             for call in agent._conn.session_update.await_args_list
             if call.kwargs['update'].session_update == 'config_option_update']
    assert modes[-1] == 'session', modes


@pytest.mark.asyncio
async def test_an_equal_adoption_during_the_catalog_build_does_not_swallow_the_update(monkeypatch):
    """Another surface switched the mode to Don't Ask; while that event's projection builds its model
    catalog, an adoption with the same settings lands (a typed /model's own refresh, say). The editor
    must still receive one config_option_update showing the new mode."""
    building, release = threading.Event(), threading.Event()

    def model_state(info):
        if not building.is_set():  # the event's projection: held until the adoption has run
            building.set()
            release.wait(30)
    monkeypatch.setattr('acp_adapter.gateway_session_meta.model_state', model_state)
    agent = GatewayACPAgent()
    agent._conn = AsyncMock()
    info = {'edit_approval_policy': 'ask', 'model': 'fixture', 'reasoning_effort': 'medium'}
    await agent._project_mode('s', 's', info)  # the attach's snapshot
    changed = {**info, 'edit_approval_policy': 'session'}
    event = asyncio.create_task(agent._project_mode('s', 's', changed))
    await asyncio.to_thread(building.wait, 30)
    await agent._adopt('s', {'info': dict(changed)})
    release.set()
    await event
    modes = [{o.category: o.current_value for o in call.kwargs['update'].config_options}['mode']
             for call in agent._conn.session_update.await_args_list
             if call.kwargs['update'].session_update == 'config_option_update']
    assert modes == ['session'], modes


@pytest.mark.asyncio
async def test_unchanged_session_info_including_service_tier_does_not_rebuild_config(monkeypatch):
    calls = []

    def model_state(info):
        calls.append(info)
        return None

    async def session_config_options(*args, **kwargs):
        return []

    monkeypatch.setattr('acp_adapter.gateway_session_meta.model_state', model_state)
    monkeypatch.setattr('acp_adapter.gateway_session_meta.session_config_options', session_config_options)
    agent = GatewayACPAgent()
    agent._conn = AsyncMock()
    info = {'edit_approval_policy': 'ask', 'model': 'fixture', 'provider': 'fixture',
            'reasoning_effort': 'medium', 'service_tier': 'normal'}
    agent._configs['s'] = {'model': 'fixture', 'provider': 'fixture', 'reasoning_effort': 'medium',
                           'service_tier': 'normal', 'mode': 'default'}

    await agent._project_mode('s', 's', info)
    assert calls == []
    assert not agent._conn.session_update.await_args_list

    await agent._project_mode('s', 's', {**info, 'service_tier': 'fast'})
    assert len(calls) == 1
    assert agent._configs['s']['service_tier'] == 'fast'
    updates = [call for call in agent._conn.session_update.await_args_list
               if call.kwargs['update'].session_update == 'config_option_update']
    assert len(updates) == 1


@pytest.mark.asyncio
async def test_slow_model_state_projection_does_not_block_the_event_pump(monkeypatch):
    building, release = threading.Event(), threading.Event()

    def model_state(info):
        building.set()
        release.wait(30)
        return None

    async def session_config_options(*args, **kwargs):
        return []

    monkeypatch.setattr('acp_adapter.gateway_session_meta.model_state', model_state)
    monkeypatch.setattr('acp_adapter.gateway_session_meta.session_config_options', session_config_options)
    agent = GatewayACPAgent()
    agent._conn = AsyncMock()
    agent._gateway = AsyncMock(events=asyncio.Queue())
    agent._snapshots['s'] = {'replay_epoch': 'e', 'last_sequence': 0}
    agent._configs['s'] = {'model': 'old', 'provider': 'fixture', 'reasoning_effort': 'low',
                           'service_tier': 'normal', 'mode': 'default'}
    agent._finish_reply = AsyncMock()
    pump = asyncio.create_task(agent._events())

    def frame(kind, payload, *, seq, admission=None):
        return {'method': 'event', 'params': {
            'type': kind, 'session_id': 's', 'payload': payload, 'admission_id': admission,
            'replay_epoch': 'e', 'seq': seq}}

    try:
        queue = agent._gateway.events
        queue.put_nowait(frame('session.info', {
            'edit_approval_policy': 'ask', 'model': 'fixture', 'provider': 'fixture',
            'reasoning_effort': 'medium', 'service_tier': 'normal'}, seq=1))
        queue.put_nowait(frame('message.complete', {'text': 'done', 'outcome': 'completed'},
                               admission='a', seq=2))
        assert await asyncio.to_thread(building.wait, 2), 'model_state projection never started'
        await until(lambda: 'a' in agent._terminals, timeout=2,
                    what='message.complete projected while model_state is blocked')
        assert agent._terminals['a'] == {'text': 'done', 'outcome': 'completed'}
    finally:
        release.set()
        if 's' in agent._configs:
            await until(lambda: not agent._background, timeout=2, what='background projection finished')
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
