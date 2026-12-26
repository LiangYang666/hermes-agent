"""``background.tasks`` actually leaves the gateway at every point it can change.

The shape unit tests in ``test_session_background.py`` cover the payload; these drive the three
wired triggers: a viewer attach (including a reconnect that missed the earlier frame), a settled
turn, and a process watcher whose process just left ``running``.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.session_contract import Submission
from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority


def _row(**overrides):
    return {'id': 'p1', 'command': 'npm run build', 'pid': 42, 'status': 'running',
            'uptimeSeconds': 3, 'notifyOnComplete': True, 'kind': 'process', **overrides}


def _background_frames(frames):
    return [f['params']['payload'] for f in frames if f['params']['type'] == 'background.tasks']


@pytest.mark.asyncio
async def test_attach_publishes_rows_and_a_reconnect_resends_them(tmp_path, monkeypatch):
    from gateway import session_background
    from gateway.session_controls import AuthorityConnection

    db, authority = _authority(tmp_path, monkeypatch)
    rows = [_row()]
    monkeypatch.setattr(session_background, '_rows', lambda route: [dict(row) for row in rows])
    live = authority.sessions['s']
    frames = []
    live.event_stream.observers.add(frames.append)

    with db:
        first = AuthorityConnection(authority, object(), {'user_id': 'human'})
        try:
            snapshot = await first.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}})
            assert snapshot['result']['session_id'] == 's'
        finally:
            await first.close()
        assert _background_frames(frames) == [{'tasks': [_row()]}]

        # A new connection re-attaches after that frame: its viewer never saw it (new transport,
        # no replay cursor), so attach forces the current rows out again even though they match.
        second = AuthorityConnection(authority, object(), {'user_id': 'human'})
        try:
            await second.dispatch({'id': 2, 'method': 'session.resume', 'params': {'session_id': 's'}})
        finally:
            await second.close()
    assert _background_frames(frames) == [{'tasks': [_row()]}, {'tasks': [_row()]}]


@pytest.mark.asyncio
async def test_an_empty_session_attach_does_not_publish_an_empty_frame(tmp_path, monkeypatch):
    from gateway import session_background
    from gateway.session_controls import AuthorityConnection

    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(session_background, '_rows', lambda route: [])
    frames = []
    authority.sessions['s'].event_stream.observers.add(frames.append)
    with db:
        conn = AuthorityConnection(authority, object(), {'user_id': 'human'})
        try:
            await conn.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}})
        finally:
            await conn.close()
    assert _background_frames(frames) == []


@pytest.mark.asyncio
async def test_a_settled_turn_publishes_background_rows_after_its_completion(tmp_path, monkeypatch):
    from gateway import session_background

    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    rows = [_row()]
    monkeypatch.setattr(session_background, '_rows', lambda route: [dict(row) for row in rows])
    live = authority.sessions['s']
    frames = []
    live.event_stream.observers.add(frames.append)

    async def execute(owner, ref, row):
        owner.pending_results[row['admission_id']] = {
            'result': {'final_response': row['request_id'] + ' done', 'completed': True}, 'usage': {}}
        return row['request_id'] + ' done'

    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    with db:
        head = await authority.submit(ACTOR, Submission('head', REF, {'text': 'head'}, 'queue'))
        await asyncio.wait_for(authority._drain(REF), 5)
        types = [f['params']['type'] for f in frames]
        assert types.index('message.complete') < types.index('background.tasks'), types
        assert _background_frames(frames) == [{'tasks': [_row()]}]

        # The next turn changes no registry row: it ends with a completion but no repeated snapshot.
        follower = await authority.submit(ACTOR, Submission('follower', REF, {'text': 'follower'}, 'queue'))
        await asyncio.wait_for(authority._drain(REF), 5)
        assert head.admission_id != follower.admission_id
        assert _background_frames(frames) == [{'tasks': [_row()]}]


@pytest.mark.asyncio
@pytest.mark.parametrize('notify_on_complete', [True, False])
async def test_a_watcher_ending_publishes_the_exited_row_for_its_route(tmp_path, monkeypatch, notify_on_complete):
    """The watcher is the only trigger left when no turn follows a process exit. Ending it must
    publish the updated snapshot (exited row with its code; an explicit ``notifyOnComplete`` flag)."""
    from agent.completion_notices import rendering
    from gateway import session_background
    from gateway.run import GatewayRunner
    from terminal_backends.process_registry import process_registry

    db, authority = _authority(tmp_path, monkeypatch)
    live = authority.sessions['s']
    route = 'agent:main:local:dm:c1'
    live.route = route
    exited_row = _row(status='exited', exitCode=0, uptimeSeconds=30, notifyOnComplete=notify_on_complete)
    rows = [_row(notifyOnComplete=notify_on_complete)]
    monkeypatch.setattr(session_background, '_rows', lambda r: [dict(row) for row in rows])
    frames = []
    live.event_stream.observers.add(frames.append)

    session = SimpleNamespace(id='proc_1', exited=True, exit_code=0, output_buffer='done',
                              owner_task_id='', task_id='')
    ticks = asyncio.Event()
    seen = [0]

    def get(session_id):
        seen[0] += 1
        if seen[0] >= 2:
            ticks.set()
        return session if session_id == session.id else None

    monkeypatch.setattr(process_registry, 'get', get)
    monkeypatch.setattr(process_registry, 'is_completion_consumed', lambda sid: True)
    monkeypatch.setattr(rendering, 'should_surface_notification', lambda _evt: False)
    runner = object.__new__(GatewayRunner)
    runner.session_authority = authority  # active_authority(self) finds the launch authority
    # notify_on_complete=True: notifications mode 'error' with exit 0 sends nothing; False: silent.
    runner._load_background_notifications_mode = lambda: 'error' if notify_on_complete else 'off'
    watcher = {'session_id': session.id, 'check_interval': 0.01, 'platform': 'local', 'chat_id': 'c1',
               'thread_id': '', 'session_key': route, 'notify_on_complete': notify_on_complete}

    with db:
        rows[:] = [exited_row]  # the process finished by the time the watcher's last loop runs
        await asyncio.wait_for(runner._watch_process(watcher), 10)

    assert _background_frames(frames) == [{'tasks': [exited_row]}]
