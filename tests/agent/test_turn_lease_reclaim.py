"""The turn lease a killed turn leaves behind: 1.0 reclaims it at ADMISSION.

A turn stamps its lease on entry and deletes it on exit, so a process killed mid-turn (an
editor's SIGTERM of ``hermes acp``, a promote restart) leaves the row behind and every resume
answers ``session_busy`` until the TTL lapses — 841 s in the incident this guards.

0.23 reclaimed through a store verb with explicit evidence (``release_orphan_turn_lease``:
expired / holder-dead / detached / aborted). 1.0 folded the proof into
``coordination.try_acquire_turn_lease`` — a row is taken over only when it expired or its
``pid=`` holder is provably gone, and a holder it cannot probe keeps the row until the TTL.
These cases pin the reclaims that must happen, the keeps that must never be waived, and the
exit hook that deletes an in-flight row a SIGTERM'd turn cannot release itself.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

import psutil
import pytest

import process_identity
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from process_identity import LocalPidNamespace

_OURS, _SIBLING = "111", "222"


@pytest.fixture(autouse=True)
def _pinned_namespace(monkeypatch):
    # The probe must behave identically on every host: pin the local namespace.
    monkeypatch.setattr(process_identity, "_LOCAL_PID_NS", LocalPidNamespace(_OURS, True))


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait(timeout=30)
    assert not psutil.pid_exists(proc.pid), "reaped pid unexpectedly reused"
    return proc.pid


def _holder(pid: int, *, pidns: str = _OURS, turn: str = "t1") -> str:
    return f"pid={pid}:pidns={pidns}:turn={turn}:platform=acp"


def _live() -> str:
    # The probe treats our own pid as alive without probing it.
    return _holder(os.getpid(), turn="live")


def _contender() -> str:
    return _holder(os.getpid(), turn="resume")


def _leased(tmp_path, holder: str, *, ttl: float = 300.0, session: str = "s1"):
    persistence = open_persistence(profile_scope(home=tmp_path))
    persistence.sessions.create(NewSession(session_id=session, source="test"))
    assert persistence.coordination.try_acquire_turn_lease(
        session_id=session, holder=holder, ttl_seconds=ttl) is True
    return persistence


def _expires(persistence, session: str, holder: str):
    return persistence.coordination.turn_lease_expires_at(session_id=session, holder=holder)


# ── admitted: the turn behind the row is gone ──────────────────────────────


def test_expired_lease_is_reclaimed(tmp_path):
    persistence = _leased(tmp_path, _live(), ttl=0.05)
    time.sleep(0.1)
    contender = _contender()
    assert persistence.coordination.try_acquire_turn_lease(
        session_id="s1", holder=contender, ttl_seconds=300) is True
    assert _expires(persistence, "s1", contender) is not None


def test_dead_holder_lease_is_reclaimed_and_a_resume_gets_in(tmp_path):
    """The incident: the ACP child was SIGTERM'd mid-turn, its row outlived it."""
    dead = _holder(_dead_pid())
    persistence = _leased(tmp_path, dead)
    contender = _contender()
    assert persistence.coordination.try_acquire_turn_lease(
        session_id="s1", holder=contender, ttl_seconds=300) is True
    assert _expires(persistence, "s1", dead) is None


# ── kept: the row still names a turn somebody is running ───────────────────


def test_live_holder_is_kept(tmp_path):
    holder = _live()
    persistence = _leased(tmp_path, holder)
    assert persistence.coordination.try_acquire_turn_lease(
        session_id="s1", holder=_contender(), ttl_seconds=300) is False
    assert _expires(persistence, "s1", holder) is not None


def test_unprobeable_namespace_is_kept(tmp_path):
    """A sibling namespace's live turn reads as a dead pid here — never steal it."""
    holder = _holder(_dead_pid(), pidns=_SIBLING)
    persistence = _leased(tmp_path, holder)
    assert persistence.coordination.try_acquire_turn_lease(
        session_id="s1", holder=_contender(), ttl_seconds=300) is False
    assert _expires(persistence, "s1", holder) is not None


def test_an_unheld_row_is_acquired_and_its_own_release_leaves_nothing(tmp_path):
    """No row yet is not a refusal: the first turn of a session takes its lease."""
    from types import SimpleNamespace

    from agent import turn_facade_lease as lease_mod

    persistence = open_persistence(profile_scope(home=tmp_path))
    persistence.sessions.create(NewSession(session_id="s1", source="test"))
    assert _expires(persistence, "s1", _live()) is None
    holder = _holder(os.getpid(), turn="first")
    assert persistence.coordination.try_acquire_turn_lease(
        session_id="s1", holder=holder, ttl_seconds=300) is True
    # Its own release leaves nothing behind for the next turn to wait on.
    lease_mod.DurableTurnLease(SimpleNamespace(), None, "s1", holder,
                               persistence=persistence).release()
    assert _expires(persistence, "s1", holder) is None


# ── the exit path: a SIGTERM'd turn releases its own row ───────────────────


def test_shutdown_hook_releases_the_in_flight_lease(tmp_path):
    """``hermes acp`` killed mid-turn never reaches its own release; the exit hook must."""
    from types import SimpleNamespace

    from agent import turn_facade_lease as lease_mod

    holder = _holder(os.getpid(), turn="killed")
    persistence = _leased(tmp_path, holder)
    lease = lease_mod.DurableTurnLease(SimpleNamespace(), None, "s1", holder,
                                       persistence=persistence)
    lease_mod._LIVE_LEASES.add(lease)

    assert lease_mod.release_live_leases_on_shutdown() == 1
    assert _expires(persistence, "s1", holder) is None
    # Idempotent: the atexit pass after a signal pass finds nothing left to do.
    assert lease_mod.release_live_leases_on_shutdown() == 0


def test_finished_lease_is_not_released_twice(tmp_path):
    from types import SimpleNamespace

    from agent import turn_facade_lease as lease_mod

    holder = _holder(os.getpid(), turn="done")
    persistence = _leased(tmp_path, holder)
    lease = lease_mod.DurableTurnLease(SimpleNamespace(), None, "s1", holder,
                                       persistence=persistence)
    lease_mod._LIVE_LEASES.add(lease)
    lease.release()
    assert holder not in {getattr(item, "holder", None) for item in lease_mod._LIVE_LEASES}
    assert lease_mod.release_live_leases_on_shutdown() == 0
