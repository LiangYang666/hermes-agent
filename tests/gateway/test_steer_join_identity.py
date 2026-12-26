"""A person's steer/redirect joins the running turn: actor and voice-consult converge with it.

``absorb_turn_input`` (a busy message merged into the turn) already clears the actor when two
senders share a turn and keeps both contracts when text joins a realtime voice consult. A
steer/redirect join does the same through ``person_input_joined``: a joining sender who is not the
owner clears ``user_id``/``user_name`` (so actor-bound approvals fail closed), and a typed steer
into a voice consult mirrors the reply as text. The latched path carries the joiner until adopt.
"""
import dataclasses
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_context import clear_session_vars, get_session_env, set_session_vars
from gateway.session_controls import AuthorityConnection
from gateway.session_state import TurnState
from gateway.session_surface import surface_turn_client, surface_turn_scope
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session

DESKTOP = {'name': 'hermes-desktop', 'version': '2.1.0', 'kind': 'desktop'}
NATIVE = {'provider': 'local', 'user_id': 'uid:501', 'profile_id': 'default', 'instance_id': 'owner',
          'capabilities': ['session:control']}


def _event(sender='uid:501', **kw):
    return MessageEvent(text='opening',
                        source=SessionSource(platform=Platform.LOCAL, chat_id='s', chat_type='dm', user_id=sender),
                        **kw)


def _bind(event):
    """Bind session vars as the running turn's worker does (actor from the event, then read live)."""
    actor = event.user_id if event.user_id is not None else event.source.user_id
    return set_session_vars(platform='local', chat_id='s', session_key='s', session_id='s',
                            actor_id=actor, actor_name=event.user_name or event.source.user_name or '',
                            turn_event=event)


def _authority(tmp_path, event, *, adopted=True, slot=None):
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, 's', 'gui')
    slot = slot if slot is not None else SimpleNamespace(turn=TurnState(event=event))
    runner = SimpleNamespace(_draining=False, _peek_session_state=lambda key: slot if key == 's' else None,
                             _adapter_for_source=lambda source: None)
    authority = SessionAuthority(runner, profile_id='default', instance_id='owner',
                                 epoch=db.runtime.begin_epoch(instance_id='owner'), persistence=db)
    authority.sessions['s'] = LiveSession(SessionSource(platform=Platform.LOCAL, chat_id='s'), 's')
    authority.executing['s'] = 1
    authority.sessions['s'].event_stream.execution = {'execution_generation': 1, 'admission_id': 'a1'}
    if adopted:
        authority.adopted['s'] = (1, SimpleNamespace(steer=lambda text, **kw: True, redirect=lambda text, **kw: True))
    conn = AuthorityConnection(authority, SimpleNamespace(client_identity=DESKTOP), dict(NATIVE), operator=True)
    return db, authority, conn


@pytest.mark.asyncio
@pytest.mark.parametrize('verb', ['steer', 'redirect'])
async def test_same_owner_steer_keeps_actor_and_records_client(tmp_path, verb):
    from gateway.session_busy_controls import correct
    from gateway.session_contract import SessionRef

    event = _event('uid:501')
    rewritten = dataclasses.replace(event, text='rewritten')
    rewritten._rewritten_from = event
    db, _, conn = _authority(tmp_path, event)
    tokens = _bind(rewritten)
    try:
        with db, surface_turn_scope({'client': DESKTOP}):
            assert get_session_env('HERMES_SESSION_ACTOR_ID') == 'uid:501'
            res = await correct(conn, SessionRef('default', 's'),
                                {'session_id': 's', 'text': 'adjust', 'execution_generation': 1}, verb=verb)
            assert res['status'] in ('queued', 'redirected'), res
            assert event.user_id is None and event.user_name is None
            assert get_session_env('HERMES_SESSION_ACTOR_ID') == 'uid:501', 'the owner steering their own turn stays the actor'
            if verb == 'steer':
                assert surface_turn_client() == DESKTOP
    finally:
        clear_session_vars(tokens)
        await conn.close()


@pytest.mark.asyncio
async def test_other_sender_steer_clears_actor_and_mirrors_voice_consult(tmp_path):
    from gateway.session_busy_controls import correct
    from gateway.session_contract import SessionRef

    event = _event('telegram-42', voice_consult=True)
    db, _, conn = _authority(tmp_path, event)
    tokens = _bind(event)
    try:
        with db, surface_turn_scope({'client': None}):
            res = await correct(conn, SessionRef('default', 's'),
                                {'session_id': 's', 'text': 'stop doing that', 'execution_generation': 1}, verb='steer')
            assert res['status'] == 'queued', res
            assert (event.user_id, event.user_name) == ('', ''), 'two senders: the turn has no single actor'
            assert get_session_env('HERMES_SESSION_ACTOR_ID') == ''
            assert event.turn_origin() is None
            assert event.turn_client() == DESKTOP
            assert event.voice_consult and event.voice_text_mirror, 'typed steer joins a voice consult: keep BOTH contracts'
    finally:
        clear_session_vars(tokens)
        await conn.close()


@pytest.mark.asyncio
async def test_latched_steer_carries_joiner_sender_until_adopt(tmp_path):
    from gateway.session_busy_controls import correct
    from gateway.session_contract import SessionRef

    event = _event('telegram-42')
    slot = SimpleNamespace(turn=TurnState(event=None))
    db, authority, conn = _authority(tmp_path, event, adopted=False, slot=slot)
    try:
        with db:
            res = await correct(conn, SessionRef('default', 's'),
                                {'session_id': 's', 'text': 'early', 'execution_generation': 1}, verb='steer')
            assert res['status'] == 'queued', res
            assert 's' in authority.pending_steers
            slot.turn.event = event
            authority.adopt_agent('s', 1, SimpleNamespace(steer=lambda text, **kw: True))
            assert event.turn_client() == DESKTOP
            assert (event.user_id, event.user_name) == ('', ''), 'the latched joiner is the same sender as on the live path'
            assert event.turn_origin() is None
            tokens = _bind(event)
            try:
                assert get_session_env('HERMES_SESSION_ACTOR_ID') == ''
            finally:
                clear_session_vars(tokens)
    finally:
        await conn.close()
