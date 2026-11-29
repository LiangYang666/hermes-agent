"""An ``unknown`` turn always has a default fate: it settles, nobody waits forever (#123).

A turn lost across an owner restart is fenced ``unknown`` and pauses its session's FIFO, because
historically only the person who sent it knew whether to resend it. That made every caller without
a UI — a CLI `session send`, a cross-session dispatch, a script, a cron/webhook/Kanban delivery —
wait forever: an unknown head blocks `require_idle`, and there was no timeout at all. The operator
decided that sending a message IS the intent to discard the lost turn and resend, so ``unknown`` is
no longer a resting state: it settles automatically, with no dialog and no stall.

Who submits a turn does NOT decide whether it can be settled — CLI delivery and a person typing in
the editor share the same ``uid:<uid>`` principal. What matters is whether the turn produced a
result. Three tiers, all automatic, differing only in copy:

* never ran (no ``gateway.admission.result.v1.<id>`` record): a hard-kill residue with no output —
  settle ``interrupted`` at once, tell the reader it was closed and can be resent;
* ran with a result the current owner holds: commit the captured answer and settle (never replay);
* ran with no live subscriber: settle on the next drain / at boot with a notice that says part of it
  may have run — never throw the result away.

Every path uses the same fenced resolution a person's Discard uses
(``resolve_unknown_session_input``): terminal ``interrupted``, never requeued or replayed, with a
Hermes transcript notice committed in the same transaction. No second recovery store.
"""
from __future__ import annotations

import logging

from hermes_state_keys import CRON_PRINCIPAL_ID

logger = logging.getLogger(__name__)


def is_unattended(row) -> bool:
    """True for an admission no person submitted (cron / automation / webhook / Kanban).

    Kept as the pure principal/payload predicate: it still distinguishes the *copy* of an
    interrupted turn in ``session_settlement_recovery.owner_stop_notice``. It is NO LONGER the gate
    for settling an ``unknown`` turn — #123 settles all of them; this only picks the wording.
    """
    principal = row.get('principal_id') or ''
    if principal == CRON_PRINCIPAL_ID or principal.startswith('automation:'):
        return True
    payload = row.get('payload') or {}
    native = payload.get('native_text_v1') or {}
    # A webhook delivery: the provider already got its 202 and nobody can be asked to resend it.
    # A Kanban card attempt (#134889 KB-8): the dispatcher's marker, committed only by
    # ``SessionAuthority.submit(_kanban_card=...)``; a card row main minted without it still pauses.
    return ('local_automation_v1' in payload or 'kanban_card_v1' in payload
            or 'automation' in native or 'webhook_delivery' in native)


def has_result_record(db, admission_id: str) -> bool:
    """Whether this admission recorded a turn result (state_meta RESULT_PREFIX key).

    The durable, deterministic signal for "did the turn actually run": in the two independent
    samples in #123 it separated cleanly — 458 of 473 gracefully interrupted turns had it, both
    hard-kill residues had none. Used only to pick the transcript copy; settling is unconditional.
    """
    from hermes_state_terminal import RESULT_PREFIX
    with db._read_ctx() as conn:
        return conn.execute('SELECT 1 FROM state_meta WHERE key=?',
                            (RESULT_PREFIX + admission_id,)).fetchone() is not None


def settle_notice(db, row) -> str:
    """The transcript copy for an automatically settled lost turn, by tier.

    Automation deliveries keep the neutral automation wording (nobody can resend). A person's turn
    that never ran says so plainly and offers resend; one that produced a result warns that some
    actions may already have run (the resolution commits that result, never discards it).
    """
    from agent.turn_failure_copy import (
        AUTO_SETTLED_LOST_TURN_NOTICE, AUTOMATION_INTERRUPTED_NOTICE, PARTIAL_FAILED_TURN_NOTICE,
    )
    if is_unattended(row):
        return AUTOMATION_INTERRUPTED_NOTICE
    return PARTIAL_FAILED_TURN_NOTICE if has_result_record(db, row['admission_id']) \
        else AUTO_SETTLED_LOST_TURN_NOTICE


def has_external_retry(row) -> bool:
    """A Kanban card attempt has its own recovery: the dispatcher re-submits the exact payload on
    retry (``run_task``), so a lost turn is meant to keep the FIFO paused for that re-delivery — not
    be settled here. The request_id is minted by ``session_kanban.run_task`` as ``kanban:[...]``
    even for an upgrade-compat admission that predates the marker, so this catches both forms.
    #123 explicitly leaves the cron/automation/webhook/kanban settlement behaviour unchanged;
    this keeps the one Kanban shape that today intentionally pauses."""
    return str(row.get('request_id') or '').startswith('kanban:')


def settle_candidates(rows):
    """Lost turns #123 settles automatically: every unknown that has no *live* external retry
    contract. Two kinds keep their current behaviour:
      * automation / cron / webhook / Kanban-WITH-marker → already auto-settled by ``is_unattended``;
      * a Kanban card WITHOUT a marker (upgrade compat) → keeps pausing for the dispatcher's exact
        payload retry.
    A plain CLI / panel `session send` (`uid:` principal, uuid request_id) has no retry path, so it
    must settle — that is the permanent-stall shape #123 fixes."""
    return [row for row in rows if row['status'] == 'unknown'
            and (is_unattended(row) or not has_external_retry(row))]


def settle_recovered_unattended(db, epoch) -> int:
    """Boot recovery, right after ``recover_session_inputs`` fenced lost turns ``unknown`` and before
    any FIFO is scheduled: settle every lost turn, not just automation ones (#123). Synchronous;
    runs off the owner loop."""
    from gateway.session_ingress_media import release_admission_media
    from gateway.session_results import close_discarded_turn
    from hermes_state_runtime import RuntimeStoreError, _row, resolve_unknown_session_input
    with db._read_ctx() as conn:
        rows = [_row(r) for r in conn.execute(
            "SELECT * FROM session_admissions WHERE status='unknown' ORDER BY seq").fetchall()]
    settled = 0
    for row in settle_candidates(rows):
        assert row is not None  # _row() raises on a missing admission; it never returns None here
        admission_id = row['admission_id'] or ''
        notice = settle_notice(db, row)
        try:
            resolve_unknown_session_input(
                db, epoch=epoch, admission_id=admission_id, generation=row['generation'],
                _terminal_write=lambda conn, lost, notice=notice: close_discarded_turn(db, conn, lost, notice))
        except RuntimeStoreError as exc:
            logger.warning('Lost admission %s left unknown: %s', admission_id, exc.reason)
            continue
        release_admission_media(db, admission_id)
        settled += 1
        logger.info('Lost admission %s on session %s settled interrupted (not replayed)',
                    admission_id, row['target_session_id'])
    return settled


async def settle_unattended_unknown(authority, ref) -> bool:
    """The drain found an ``unknown`` head (fenced in this owner, e.g. a lost managed worker):
    settle it through the owner's resolution — including a person's CLI/panel-dispatched turn (#123).
    True when any settled, so the drain re-reads its FIFO instead of pausing; a captured result this
    owner holds is committed by ``resolve_unknown_as_owner``, never discarded."""
    import asyncio

    from hermes_state_runtime import RuntimeStoreError, list_session_admissions
    rows = await asyncio.to_thread(list_session_admissions, authority.db, session_id=ref.session_id)
    settled = False
    for row in settle_candidates(rows):
        notice = settle_notice(authority.db, row)
        try:
            await authority.resolve_unknown_as_owner(ref, row['admission_id'], row['generation'],
                                                     notice=notice)
        except RuntimeStoreError as exc:
            logger.warning('Lost admission %s left unknown: %s', row['admission_id'], exc.reason)
            continue
        settled = True
    return settled
