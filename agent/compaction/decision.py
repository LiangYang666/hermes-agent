"""Single compaction scheduling decision (issues #168/#178/#182).

Every compaction entrypoint (post-tool, pre-request, dispatch wrapper) asks this module the
same question: may the next request go out with native context management, must it use an
explicit native checkpoint, or does it need the local summarizer? The decision depends on the
current route, model window, the request's output reserve, and the request's token pressure; no
caller keeps its own static threshold gap.

Output-reserve semantics: an explicit cap reserves that many tokens; an uncapped native route
reserves 0 (the server owns compaction and the transport never injects a cap); an uncapped
non-native route keeps the conservative "unknown" verdict in the decision. The send-side
admission gate (``conversation_compression_deadline.configured_output_reserve``) intentionally
keeps the historical uncapped -> 0 rule so the per-turn compaction pause guard still admits
requests that fit the window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

REQUEST_SAFETY_MARGIN = 4_096

METHOD_INLINE_NATIVE = "inline_native"
METHOD_EXPLICIT_CHECKPOINT = "explicit_native_checkpoint"
METHOD_LOCAL_SUMMARY = "local_summary"

REASON_ORDINARY_FITS = "ordinary_fits"
REASON_CHECKPOINT_FITS = "native_checkpoint_fits"
REASON_UNSUPPORTED = "native_unsupported"
REASON_UNKNOWN_RESERVE = "unknown_reserve"
REASON_UNKNOWN_WINDOW = "unknown_window"
REASON_OVER_BUDGET = "native_request_over_budget"


@dataclass(frozen=True, slots=True)
class CompactionDecision:
    method: str
    reason: str
    pressure_tokens: int
    reserve: Optional[int]
    window: Optional[int]


def _positive_int(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _native_payload(agent: Any) -> Optional[list]:
    """The ``context_management`` payload this route would send, or None when native is unavailable."""
    from agent.compaction.native_compaction import (
        native_compaction_context_management,
    )

    if not getattr(agent, "compression_enabled", True):
        return None
    if getattr(agent, "compression_checkpoint_required", False) is True:
        return None
    try:
        from agent.codex_responses_adapter import classify_responses_route

        flags = classify_responses_route(agent)
        return native_compaction_context_management(
            agent, is_codex_backend=flags.is_codex_backend,
            is_xai_responses=flags.is_xai_responses, endpoint=flags.endpoint,
        )
    except Exception:
        return None


def native_inline_available(agent: Any) -> bool:
    return bool(_native_payload(agent))


def explicit_checkpoint_supported(agent: Any) -> bool:
    """Whether an explicit ``compaction_trigger`` checkpoint request can be sent on this route."""
    if getattr(agent, "api_mode", None) != "codex_responses":
        return False
    if not bool(getattr(agent, "_codex_reasoning_replay_enabled", True)):
        return False
    if not _native_payload(agent):
        return False
    try:
        from agent.context_compressor import ContextCompressor

        if not isinstance(getattr(agent, "context_compressor", None), ContextCompressor):
            return False
    except Exception:
        return False
    client = getattr(agent, "client", None)
    responses_api = getattr(client, "responses", None)
    return callable(getattr(responses_api, "create", None))


def configured_output_cap(agent: Any) -> Optional[int]:
    """Explicit output cap configured for this request, or None when uncapped."""
    for source in (getattr(agent, "max_tokens", None),
                   getattr(getattr(agent, "context_compressor", None), "max_tokens", None)):
        value = _positive_int(source)
        if value is not None:
            return value
    return None


def resolve_output_reserve(agent: Any, *, native_route: bool) -> Optional[int]:
    """Tri-state reserve: explicit cap, 0 on an uncapped native route, else None (unknown)."""
    cap = configured_output_cap(agent)
    if cap is not None:
        return cap
    return 0 if native_route else None


def effective_output_reserve(agent: Any, *, native_route: Optional[bool] = None) -> Optional[int]:
    """Output reserve for this request; None means unknown (conservative, non-native uncapped)."""
    if native_route is None:
        native_route = bool(_native_payload(agent))
    return resolve_output_reserve(agent, native_route=bool(native_route))


def model_window(agent: Any) -> Optional[int]:
    return _positive_int(getattr(getattr(agent, "context_compressor", None), "context_length", None))


def request_fits(agent: Any, tokens: int, reserve: Optional[int] = None) -> bool:
    window = model_window(agent)
    if window is None:
        return False
    if reserve is None:
        reserve = effective_output_reserve(agent)
    if reserve is None:
        return False
    return int(tokens) + int(reserve) + REQUEST_SAFETY_MARGIN <= window


def _checkpoint_estimate(messages: list, system_message: Optional[str]) -> int:
    from agent.compaction.bounded import bound_checkpoint_messages
    from agent.model_metadata import estimate_request_tokens_rough

    bounded = bound_checkpoint_messages(list(messages or []))
    return int(estimate_request_tokens_rough(bounded, system_prompt=system_message or ""))


def checkpoint_request_fits(agent: Any, messages: list, system_message: Optional[str] = None) -> bool:
    reserve = effective_output_reserve(agent)
    window = model_window(agent)
    if reserve is None or window is None:
        return False
    return _checkpoint_estimate(messages, system_message) + reserve + REQUEST_SAFETY_MARGIN <= window


def current_pressure(agent: Any, messages: Optional[list], pressure_tokens: Any) -> int:
    if isinstance(pressure_tokens, int) and not isinstance(pressure_tokens, bool) and pressure_tokens > 0:
        return pressure_tokens
    if messages:
        from agent.model_metadata import estimate_request_tokens_rough

        return int(estimate_request_tokens_rough(list(messages)))
    return 0


def decide_compaction(
    agent: Any, *, pressure_tokens: Any, messages: Optional[list] = None,
    trigger: Optional[str] = None, system_message: Optional[str] = None,
    allow_native: bool = True,
) -> CompactionDecision:
    """Decide how the next compaction (if any) should run.

    Precedence: inline native (ordinary request + reserve + margin fits the window) >
    explicit native checkpoint (ordinary request does not fit, but the checkpoint request
    with bounded tool results does) > local summary.
    """
    pressure = current_pressure(agent, messages, pressure_tokens)
    window = model_window(agent)
    native_available = bool(allow_native and _native_payload(agent))
    reserve = resolve_output_reserve(agent, native_route=native_available)
    if not native_available:
        return CompactionDecision(METHOD_LOCAL_SUMMARY, REASON_UNSUPPORTED, pressure, reserve, window)
    if reserve is None:
        # Defensive: a native route with no explicit cap reserves 0 (uncapped), never unknown.
        return CompactionDecision(METHOD_LOCAL_SUMMARY, REASON_UNKNOWN_RESERVE, pressure, reserve, window)
    if window is None:
        return CompactionDecision(METHOD_LOCAL_SUMMARY, REASON_UNKNOWN_WINDOW, pressure, reserve, window)
    if pressure + reserve + REQUEST_SAFETY_MARGIN <= window:
        return CompactionDecision(METHOD_INLINE_NATIVE, REASON_ORDINARY_FITS, pressure, reserve, window)
    if (messages is not None and explicit_checkpoint_supported(agent)
            and checkpoint_request_fits(agent, messages, system_message)):
        return CompactionDecision(
            METHOD_EXPLICIT_CHECKPOINT, REASON_CHECKPOINT_FITS, pressure, reserve, window,
        )
    return CompactionDecision(METHOD_LOCAL_SUMMARY, REASON_OVER_BUDGET, pressure, reserve, window)
