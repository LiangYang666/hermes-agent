"""Issue #180 D: process-wide registry of detached gateway hygiene compaction passes.

The gateway's residual soft-deferral topology differs from the in-process prepared pass: the
holder is a detached hygiene worker running on ANOTHER agent in an executor while the live turn's
agent is fresh (no ``prepared_compaction`` state). It is registered here under the same durable
scope (``prepared_compaction._registry_scope``) and session id, with the planned window of the
history it compresses, so a deferred turn can wait for a compatible holder, reload the committed
transcript without new input, and continue its unsent step exactly once.

Entries are keyed by ``(session_id, scope)`` and removed once consumed (or after a short TTL for
unconsumed completed/failed passes). Nothing here stores transcript content.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from agent.compression_lock_attestation import is_in_place_fenced

logger = logging.getLogger(__name__)

# Completed/failed entries stay briefly so a turn that raced the completion still sees it.
_DONE_TTL_SECONDS = 120.0


@dataclass
class DetachedCompressionPass:
    session_id: str
    scope: str
    window: Any  # prepared_compaction._Window covering the history this pass compresses
    holder: str = ""
    done: threading.Event = field(default_factory=threading.Event)
    cancelled: threading.Event = field(default_factory=threading.Event)
    committed: bool = False
    new_session_id: Optional[str] = None
    finished_at: float = 0.0
    consumed: bool = False


_LOCK = threading.Lock()
_ENTRIES: dict[tuple[str, str], list[DetachedCompressionPass]] = {}


def _sweep_locked(now: float) -> None:
    for key in list(_ENTRIES):
        kept = []
        for entry in _ENTRIES[key]:
            if entry.done.is_set() and not entry.consumed:
                if entry.finished_at and now - entry.finished_at > _DONE_TTL_SECONDS:
                    continue
            kept.append(entry)
        if kept:
            _ENTRIES[key] = kept
        else:
            _ENTRIES.pop(key, None)


def register_detached_compression_pass(
    *,
    session_id: str,
    scope: str,
    window: Any,
    holder: str,
    future: Any,
    committed_probe: Any,
    cancelled_probe: Any = None,
) -> Optional[DetachedCompressionPass]:
    """Register *future* as a detached pass for ``(session_id, scope, window)``.

    ``committed_probe()`` answers whether the worker actually committed an in-place compaction
    (read when the future completes); ``cancelled_probe()`` answers whether the fence cancelled.
    """
    if not session_id or not scope or window is None:
        return None
    entry = DetachedCompressionPass(session_id=session_id, scope=scope, window=window, holder=holder or "")
    key = (session_id, scope)
    with _LOCK:
        _sweep_locked(time.monotonic())
        _ENTRIES.setdefault(key, []).append(entry)
        if future is not None and getattr(future, "done", None) is not None:
            try:
                if future.done():
                    entry.done.set()
            except Exception:
                pass

    def _finish(_future: Any) -> None:
        try:
            failed = False
            try:
                if _future.cancelled():
                    failed = True
                else:
                    failed = _future.exception() is not None
            except Exception:
                failed = True
            committed = False
            if not failed and callable(committed_probe):
                try:
                    committed = bool(committed_probe())
                except Exception:
                    committed = False
            if callable(cancelled_probe):
                try:
                    if cancelled_probe():
                        entry.cancelled.set()
                        committed = False
                except Exception:
                    pass
            if failed:
                entry.cancelled.set()
            entry.committed = committed
            if committed:
                entry.new_session_id = session_id
            entry.finished_at = time.monotonic()
        finally:
            entry.done.set()

    if future is not None:
        try:
            future.add_done_callback(_finish)
        except Exception:
            entry.done.set()
    return entry


def _marker_fenced(entry: DetachedCompressionPass) -> bool:
    return bool(entry.holder) and not is_in_place_fenced(entry.holder)


def find_compatible_detached_pass(
    session_id: str, scope: str, working: list[dict[str, Any]], start: int,
) -> Optional[DetachedCompressionPass]:
    """Newest unconsumed detached entry for this session/scope whose window matches *working*."""
    from agent.prepared_compaction import _mismatch

    now = time.monotonic()
    with _LOCK:
        _sweep_locked(now)
        entries = list(_ENTRIES.get((session_id, scope), ()))
    for entry in reversed(entries):
        if entry.consumed:
            continue
        if entry.done.is_set() and not entry.committed:
            continue
        # The detached pass rewrote the durable transcript in place; its window is a prefix of this
        # turn's history (new rows append at the tail), so compatibility is the prefix identities
        # through compress_end — the turn's own planned head start may differ (it plans with the
        # current turn's rows included) and is not part of the splice.
        if _mismatch(entry.window, working, session_id, entry.window.compress_start) is None:
            return entry
    return None


def consume_detached_pass(entry: DetachedCompressionPass) -> None:
    with _LOCK:
        entry.consumed = True
        key = (entry.session_id, entry.scope)
        entries = _ENTRIES.get(key)
        if entries and entry in entries:
            entries.remove(entry)
            if not entries:
                _ENTRIES.pop(key, None)


def clear_detached_passes_for_tests() -> None:
    with _LOCK:
        _ENTRIES.clear()


def build_detached_window(session_id: str, messages: list[dict[str, Any]], compressor: Any) -> Any:
    """Plan the window of a detached hygiene pass with the hygiene agent's own compressor."""
    planner = getattr(compressor, "_plan_compaction_window", None)
    if not callable(planner):
        return None
    from agent.prepared_compaction import _Window, prefix_identities

    working, _pruned, start, end = planner(list(messages))
    return _Window(session_id, start, end, prefix_identities(working, end))


def holder_has_detached_pass(session_id: str, holder: Any) -> bool:
    """True when *holder* names a live registered detached pass for *session_id*."""
    if not session_id or not holder:
        return False
    now = time.monotonic()
    with _LOCK:
        _sweep_locked(now)
        for (sid, _scope), entries in _ENTRIES.items():
            if sid != session_id:
                continue
            for entry in entries:
                if entry.holder == holder and not entry.consumed:
                    return True
    return False
