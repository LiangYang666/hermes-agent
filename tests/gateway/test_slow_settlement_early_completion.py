"""A slow settlement write must not hold a turn's completion frame hostage.

The agent flush already committed the reply rows; what was left was the admission's terminal write
behind a contended/large state.db. ``message.complete`` (which ends the viewer's busy state) must go
out after ``_SETTLEMENT_EARLY_FRAME_S``, while the exact settlement keeps running behind it: the row
still commits, no second frame is published, and receipt/pending readers see the same end meanwhile.
"""
import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from gateway.session_contract import Submission
from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority
from tests.waiting import async_wait_until


def _finish_result_slow(gate_started, gate_release):
    from gateway import session_results

    original = session_results.finish_result

    def slow(*args, **kwargs):
        gate_started.set()
        assert gate_release.wait(10), 'test gate was never released'
        return original(*args, **kwargs)

    return original, slow


@pytest.mark.asyncio
async def test_a_slow_settlement_ends_the_turn_before_its_write_commits(tmp_path, monkeypatch):
    from gateway import session_results
    from gateway import session_settlement_recovery as recovery
    from gateway.session_controls import AuthorityConnection

    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    monkeypatch.setattr(recovery, '_SETTLEMENT_EARLY_FRAME_S', 0.05, raising=False)
    monkeypatch.setattr(recovery, '_SETTLE_RETRY_DELAYS_S', (0.01, 0.01), raising=False)
    started, release = threading.Event(), threading.Event()
    original, slow = _finish_result_slow(started, release)
    monkeypatch.setattr(session_results, 'finish_result', slow)
    calls = []

    async def execute(owner, ref, row):
        calls.append(row['request_id'])
        owner.pending_results[row['admission_id']] = {'result': {
            'final_response': row['request_id'] + ' done', 'completed': True,
            'persisted_turn': {'row_ids': [1, 2], 'user_row_id': 1, 'final_assistant_row_id': 2,
                               'complete': True}}, 'usage': {}}
        return row['request_id'] + ' done'

    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    live = authority.sessions['s']
    frames = []
    live.event_stream.observers.add(frames.append)

    def completions():
        return [f['params']['payload'] for f in frames if f['params']['type'] == 'message.complete']

    with db:
        head = await authority.submit(ACTOR, Submission('head', REF, {'text': 'head'}, 'queue'))
        drain = asyncio.create_task(authority._drain(REF))
        await async_wait_until(lambda: started.is_set(), timeout=5, what='the slow settlement write')
        await async_wait_until(lambda: completions() or drain.done(), timeout=5, what="the early completion")
        shown, = completions()
        assert (shown['admission_id'], shown['text'], shown['status']) == (head.admission_id, 'head done', 'complete')
        assert shown['persisted_turn']['final_assistant_row_id'] == 2
        assert 'storage_warning' not in shown and 'failure_reason' not in shown
        # The frame is early, not a fake commit: the admission row is still started and the FIFO waits.
        assert authority.persistence.admissions.get(admission_id=head.admission_id).status == 'started'
        assert not drain.done(), 'the FIFO must wait for the exact settlement before the next turn'

        # Receipt and pending readers recover the same end while the write is still in flight.
        late = AuthorityConnection(authority, object(), {'user_id': 'human'})
        try:
            receipt = await late.receipt(REF, {'admission_id': head.admission_id, 'include_result': True})
            resumed = await late.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}})
        finally:
            await late.close()
        assert (receipt['status'], receipt['outcome']) == ('terminal', 'completed'), receipt
        assert receipt['result']['final_response'] == 'head done'
        assert head.admission_id not in [p['admission_id'] for p in resumed['result']['pending']]

        follower = await authority.submit(ACTOR, Submission('follower', REF, {'text': 'follower'}, 'queue'))
        assert calls == ['head'], 'the queued successor must not run before the head settles'

        release.set()
        await asyncio.wait_for(drain, 5)
        row = authority.persistence.admissions.get(admission_id=head.admission_id)
        assert (row.status, row.outcome) == ('terminal', 'completed')
        stored = session_results.admission_result(authority.persistence, head.admission_id)
        assert stored['result']['final_response'] == 'head done'
        assert authority.persistence.admissions.get(admission_id=follower.admission_id).status == 'terminal'
        assert head.admission_id not in live.shown, 'the commit clears the shown overlay'
    assert calls == ['head', 'follower'], 'the settlement retry never re-runs inference'
    assert [c['text'] for c in completions()] == ['head done', 'follower done'], 'no duplicate completion frame'


@pytest.mark.asyncio
async def test_after_the_early_frame_storage_errors_wait_for_the_exact_settlement(tmp_path, monkeypatch):
    """A failure after viewers were shown the end (a held writer, transient lock) must keep retrying
    the exact settlement: never the unknown fence, never a second frame, never a lost result."""
    from gateway import session_results
    from gateway import session_settlement_recovery as recovery
    from gateway.session_controls import AuthorityConnection

    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    monkeypatch.setattr(recovery, '_SETTLEMENT_EARLY_FRAME_S', 0.03, raising=False)
    monkeypatch.setattr(recovery, '_SETTLE_RETRY_DELAYS_S', (0.01, 0.01), raising=False)
    monkeypatch.setattr(recovery, '_FULL_DISK_RETRY_S', 0.01, raising=False)
    original = session_results.finish_result
    attempts = []

    def flaky(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            time.sleep(0.08)  # longer than the early-frame wait, then the write fails
            raise OSError('database is locked')
        return original(*args, **kwargs)

    monkeypatch.setattr(session_results, 'finish_result', flaky)

    async def execute(owner, ref, row):
        owner.pending_results[row['admission_id']] = {'result': {
            'final_response': 'done once', 'completed': True,
            'persisted_turn': {'row_ids': [1, 2], 'user_row_id': 1, 'final_assistant_row_id': 2,
                               'complete': True}}, 'usage': {}}
        return 'done once'

    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    frames = []
    authority.sessions['s'].event_stream.observers.add(frames.append)

    def completions():
        return [f['params']['payload'] for f in frames if f['params']['type'] == 'message.complete']

    with db:
        head = await authority.submit(ACTOR, Submission('head', REF, {'text': 'head'}, 'queue'))
        await asyncio.wait_for(authority._drain(REF), 5)
        row = authority.persistence.admissions.get(admission_id=head.admission_id)
        assert (row.status, row.outcome) == ('terminal', 'completed'), 'the shown end must not be fenced unknown'
        stored = session_results.admission_result(authority.persistence, head.admission_id)
        assert stored['result']['final_response'] == 'done once'
        late = AuthorityConnection(authority, object(), {'user_id': 'human'})
        try:
            receipt = await late.receipt(REF, {'admission_id': head.admission_id, 'include_result': True})
        finally:
            await late.close()
        assert (receipt['status'], receipt['outcome']) == ('terminal', 'completed'), receipt
        assert head.admission_id not in authority.sessions['s'].shown
    assert len(attempts) == 2
    assert [(c['admission_id'], c['text'], c['status']) for c in completions()] == [
        (head.admission_id, 'done once', 'complete')], 'exactly one completion frame'
    assert 'failure_reason' not in completions()[0] and 'warning' not in completions()[0]


@pytest.mark.asyncio
async def test_the_early_frame_never_duplicates_a_committed_or_already_shown_turn(tmp_path, monkeypatch):
    """The timer can lose the race to the worker (commit finished first) and is called again after a
    shown end: neither may publish a second frame."""
    from gateway import session_settlement_recovery as recovery

    frames = []
    live = SimpleNamespace(route='route', event_stream=SimpleNamespace(
        lock=threading.RLock(),
        publish=lambda session_id, payload, **kwargs: frames.append((session_id, payload, kwargs))))
    row = {'admission_id': 'a-1', 'request_id': 'r-1'}
    prepared = ({'outcome': 'completed'}, {'result': {'final_response': 'done'}})

    committed = {'prepared': prepared, 'settled': {'outcome': 'completed'}, 'response': 'done'}
    assert recovery._show_completion_before_commit(
        object(), live, REF, row, 'done', 'completed', {}, committed) is False
    already_shown = {'prepared': prepared, 'shown': True}
    assert recovery._show_completion_before_commit(
        object(), live, REF, row, 'done', 'completed', {}, already_shown) is False
    assert frames == []
