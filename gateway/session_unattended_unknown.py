"""An ``unknown`` turn with nobody left to answer it settles automatically (#123).

A turn lost across an owner restart is fenced ``unknown`` and pauses its session's FIFO, because
historically only the person who sent it knew whether to resend it. That made a fire-and-forget
caller — a CLI `session send`, a cross-session dispatch, a script — wait forever: an unknown head
blocks `require_idle`, and there was no timeout at all. The operator decided that sending a message
IS the intent to discard the lost turn and resend, so a turn dispatched with no living observer
settles automatically, with no dialog and no stall.

Who submits a turn does NOT decide whether it can be settled — CLI delivery and a person typing in
the editor share the same ``uid:<uid>`` principal. What matters is whether an observer is still live
to resolve or Discard it. A viewer turn, a local-worker replay, an API/webhook/Bot waiter or a
Kanban dispatcher retry keeps its ``unknown``/pause contract: its waiter is released by ``_pause``
with ``unknown_execution``, never falsely settled here. Only the observerless, fire-and-forget
shape (a classic CLI ``session send``: ``uid:`` + bare uuid request_id, no viewer) joins
automation/cron/webhook in settling automatically. A panel/TUI turn keeps a live Discard viewer
and stays paused.

Both settled shapes use the same fenced resolution a person's Discard uses
(``resolve_unknown_session_input``): terminal ``interrupted``, never requeued or replayed, with a
Hermes transcript notice committed in the same transaction. A captured result this owner holds is
committed, never discarded. No second recovery store.
"""
from __future__ import annotations

import logging
import re

from persistence.authority.vocabulary import CRON_PRINCIPAL_ID

logger = logging.getLogger(__name__)


def is_unattended(row) -> bool:
    """True for an admission no person submitted (cron / automation / webhook / Kanban).

    Kept as the pure principal/payload predicate: it still distinguishes the *copy* of an
    interrupted turn in ``session_settlement_recovery.owner_stop_notice``. It is one of the two
    settlement gates now (see ``settle_candidates``) — the other is the fire-and-forget CLI send.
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


def has_result_record(store, admission_id: str) -> bool:
    """Whether this admission recorded a turn result (state_meta RESULT_PREFIX key).

    The durable, deterministic signal for "did the turn actually run": in the two independent
    samples in #123 it separated cleanly — 458 of 473 gracefully interrupted turns had it, both
    hard-kill residues had none. Used only to pick the transcript copy of a turn already selected
    for settlement; it never decides whether a turn settles.
    """
    from persistence.sqlite.conversation._store.terminal import RESULT_PREFIX

    # *store* is the profile's persistence handle: the state_meta repository is the door, never a
    # raw connection (the handle forwards only the interface's own names).
    return store.state_meta.get(RESULT_PREFIX + admission_id) is not None


def settle_notice(store, row) -> str:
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
    return PARTIAL_FAILED_TURN_NOTICE if has_result_record(store, row['admission_id']) \
        else AUTO_SETTLED_LOST_TURN_NOTICE


def has_external_retry(row) -> bool:
    """A Kanban card attempt has its own recovery: the dispatcher re-submits the exact payload on
    retry (``run_task``), so a lost turn is meant to keep the FIFO paused for that re-delivery — not
    be settled here. The request_id is minted by ``session_kanban.run_task`` as ``kanban:[...]``
    even for an upgrade-compat admission that predates the marker, so this catches both forms.
    #123 explicitly leaves the cron/automation/webhook/kanban settlement behaviour unchanged;
    this keeps the one Kanban shape that today intentionally pauses."""
    return str(row.get('request_id') or '').startswith('kanban:')


def is_cli_panel_send(row) -> bool:
    """A fire-and-forget CLI `session send` with nobody left to answer it: a plain ``uid:``
    principal AND a bare ``uuid4().hex`` request_id — the shape the classic Python CLI mints
    (``submission_id=uuid.uuid4().hex`` in ``hermes_cli/gateway_agent.py``; via
    ``session_controls.py`` ``request_id = submission_id or input_id`` and the control-socket
    actor's ``uid:<uid>`` subject). Bare hex with no route / retry / viewer marker is the
    permanent-stall shape #123 fixes: no Discard viewer, no API poll/re-resolve, no dispatcher
    retry, and — crucially — no process-local ``authority.waiters`` entry (the CLI fan-out
    publishes completion to its viewer; it never parks an HTTP/delivery waiter).

    Why the request_id guard is essential, and why only bare hex:
      * A panel / TUI turn is NOT this shape. It uses ``randomUUID()`` (dashed 36-char), or a
        prefixed channel id, AND it keeps a live viewer subscription (browser with a Discard
        button). That is an observer-backed turn: it must stay ``unknown`` and PAUSE for its
        viewer to resolve/Discard — settling it would steal the viewer's decision. The regex
        deliberately does not match dashed/prefixed ids, so panel turns keep their contract.
      * A native viewer turn / local-worker compression replay also carries a ``uid:`` principal
        (an interactive WebSocket client's ``actor.subject``) but uses a human-readable input_id
        (``started``, ``pressure-7``) — those keep pausing too.
      * A person turn through a channel keeps its own principal (``human`` / ``api`` / ``native`` /
        messaging tuple), never ``uid:``.
    Settling any of these observers' turns would strand their waiters (``authority.waiters`` is
    released only by ``_pause``) or their viewer — exactly the regression this narrow gate avoids.
    """
    return (str(row.get('principal_id') or '').startswith('uid:')
            and not has_external_retry(row)
            and bool(re.fullmatch(r'[0-9a-f]{32}', str(row.get('request_id') or ''))))


def settle_candidates(rows):
    """The only ``unknown`` turns settled automatically on drain / at boot (#123).

    Two shapes, both with NO living observer to resolve or Discard them:
      * automation / cron / webhook / Kanban-WITH-marker → ``is_unattended`` (GW-10, unchanged);
      * a fire-and-forget CLI `session send` → ``uid:`` principal + bare ``uuid4().hex`` request_id,
        no retry/viewer marker (the #123 stall fix). A panel/TUI turn is deliberately NOT here: it
        is viewer-backed (dashed/prefixed id + a live Discard viewer) and keeps pausing.

    Everything else stays ``unknown`` and PAUSES its FIFO: a person turn with a waiter, a viewer
    subscription or a pollable recovery (``human`` / ``api`` / ``native`` / messaging / Kanban
    dispatcher retry). Those keep the existing contract — their observer gets ``unknown_execution``
    via ``_pause`` and can resolve or Discard. This is the narrow reading of "sending IS the intent
    to discard": it applies only when a turn was dispatched with nobody left to answer it."""
    return [row for row in rows if row['status'] == 'unknown'
            and (is_unattended(row) or is_cli_panel_send(row))]


def settle_recovered_unattended(store, epoch) -> int:
    """Boot recovery, right after ``admissions.recover`` fenced lost turns ``unknown`` and before
    any FIFO is scheduled: settle the observerless ones per ``settle_candidates`` — automation and
    fire-and-forget CLI sends, not the panel/person turns whose viewer is still live (#123).
    Synchronous; runs off the owner loop. *store* is the profile's storage interface handle."""
    from gateway.session_authority import admission_row
    from gateway.session_ingress_media import release_admission_media
    from persistence.core.errors import AuthorityRefusal
    rows = [admission_row(record) for record in store.admissions.list_unknown()]
    candidates = settle_candidates(rows)
    settle_ids = {row['admission_id'] for row in candidates}
    for row in rows:
        if row['admission_id'] not in settle_ids:
            logger.warning('Session %s admission %s (profile=%s) remains unknown_execution; queued input is '
                           'blocked, not replayed. Use /discard (Slack: /hermes discard) to acknowledge the '
                           'lost turn, or /reset', row['target_session_id'], row['admission_id'],
                           store.scope.hermes_home_key)
    settled = 0
    for row in candidates:
        admission_id = row['admission_id'] or ''
        notice = settle_notice(store, row)
        try:
            store.admissions.resolve_unknown(epoch=epoch, admission_id=admission_id,
                                             generation=row['generation'], notice=notice)
        except AuthorityRefusal as exc:
            logger.warning('Lost admission %s left unknown: %s', admission_id, exc.reason)
            continue
        release_admission_media(store, admission_id)
        settled += 1
        logger.info('Lost admission %s on session %s settled interrupted (not replayed)',
                    admission_id, row['target_session_id'])
    return settled


async def settle_unattended_unknown(authority, ref) -> bool:
    """The drain found an ``unknown`` head (fenced in this owner, e.g. a lost managed worker):
    settle it through the owner's resolution only if it is observerless per ``settle_candidates``
    — automation or a fire-and-forget CLI send (#123). A viewer-backed panel/person turn returns
    False and the drain pauses instead. True when any settled, so the drain re-reads its FIFO; a
    captured result this owner holds is committed by ``resolve_unknown_as_owner``, never discarded."""
    import asyncio

    from gateway.session_authority import admission_row
    from gateway.session_persistence import authority_persistence
    from persistence.core.errors import AuthorityRefusal
    store = authority_persistence(authority)
    rows = [admission_row(row) for row in await asyncio.to_thread(
        store.admissions.list, session_id=ref.session_id)]
    settled = False
    for row in settle_candidates(rows):
        notice = settle_notice(store, row)
        try:
            await authority.resolve_unknown_as_owner(ref, row['admission_id'], row['generation'],
                                                     notice=notice)
        except AuthorityRefusal as exc:
            logger.warning('Lost admission %s left unknown: %s', row['admission_id'], exc.reason)
            continue
        settled = True
    return settled
