"""Manual ``/compress`` via OpenAI Responses ``compaction_trigger`` on eligible routes.

Automatic compaction on official Codex OAuth already rides ``context_management`` on normal
turns, keeping the full plaintext transcript locally and rebuilding the wire around the
newest ``type == "compaction"`` checkpoint. Manual ``/compress`` preserves that invariant:
send the active history with a terminal ``{"type": "compaction_trigger"}`` item, attach the
stamped opaque checkpoint to the newest assistant row (preserving every plaintext message so
model switches, fallbacks, or disabled replay never lose history), and run inside
``_run_summary_dispatch``'s attempt lifecycle. Any non-cancel failure falls back to the local
summarizer.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Optional

from agent.native_compaction import NATIVE_SAFE_SEND_HEADROOM_TOKENS, native_compaction_context_management
from session_rules.checkpoints import is_compaction_item, is_usable_checkpoint

logger = logging.getLogger(__name__)

NATIVE_COMPACTION_CHECKPOINT_NOTICE = (
    "[Context compacted natively by the Responses API — encrypted compaction checkpoint attached.]"
)


def _checkpoint_payloads(messages: list[dict[str, Any]]) -> set[str]:
    payloads: set[str] = set()
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        items = msg.get("codex_reasoning_items")
        if not isinstance(items, list):
            continue
        for item in items:
            if is_usable_checkpoint(item):
                payloads.add(item["encrypted_content"])
    return payloads


def has_new_native_compaction_checkpoint(
    original_messages: list[dict[str, Any]], compressed: list[dict[str, Any]],
) -> bool:
    """True when ``compressed`` carries a newly attached ``compaction`` checkpoint not already in
    ``original_messages``. Stateless so no side-channel flag on the compressor can leak across
    cancelled, superseded, or store-less attempts."""
    new_payloads = _checkpoint_payloads(compressed)
    return bool(new_payloads) and bool(new_payloads - _checkpoint_payloads(original_messages))


def _resolve_native_manual_route(
    agent: Any, *, force: bool, focus_topic: Optional[str], automatic: bool = False,
) -> Optional[tuple[bool, bool, Any, list]]:
    """Return ``(is_codex_backend, is_xai_responses, endpoint, context_management)`` when manual
    ``/compress`` (or an automatic pressure pass, ``automatic=True``) should try native
    ``compaction_trigger``, else ``None``. An explicit focus topic always stays a local summary."""
    if not (force or automatic) or (focus_topic or "").strip():
        return None
    if getattr(agent, "api_mode", None) != "codex_responses":
        return None
    if not bool(getattr(agent, "_codex_reasoning_replay_enabled", True)):
        return None
    from agent.context_compressor import ContextCompressor

    if not isinstance(getattr(agent, "context_compressor", None), ContextCompressor):
        return None
    client = getattr(agent, "client", None)
    responses_api = getattr(client, "responses", None)
    if not callable(getattr(responses_api, "create", None)):
        return None
    from agent.codex_responses_adapter import classify_responses_route

    is_codex_backend, is_xai_responses, endpoint = classify_responses_route(agent)
    context_management = native_compaction_context_management(
        agent, is_codex_backend=is_codex_backend, is_xai_responses=is_xai_responses, endpoint=endpoint,
    )
    if not context_management:
        return None
    return is_codex_backend, is_xai_responses, endpoint, context_management


def automatic_native_checkpoint_eligible(agent: Any) -> bool:
    """True when this route can serve an explicit ``compaction_trigger`` checkpoint request.

    Subscription-shaped Responses routes qualify without a standalone ``/responses/compact``
    endpoint (the request only needs ``client.responses.create``).
    """
    try:
        return _resolve_native_manual_route(agent, force=True, focus_topic=None, automatic=True) is not None
    except Exception:
        return False


def _route_identity(agent: Any) -> tuple:
    try:
        from agent.route_verdicts import route_visit

        visit = route_visit(agent)
    except Exception:
        visit = getattr(agent, "_route_visit", None)
    return (
        visit, getattr(agent, "api_mode", None), getattr(agent, "provider", None),
        getattr(agent, "base_url", None), getattr(agent, "model", None),
    )


def _request_estimate(resp_kwargs: dict[str, Any]) -> int:
    """Wire estimate of a checkpoint request body (input + tools + instructions)."""
    try:
        from agent.chat_completion_helpers import estimate_request_context_tokens

        keys = ("input", "instructions", "tools", "system", "messages", "toolConfig")
        return max(0, int(estimate_request_context_tokens([resp_kwargs[k] for k in keys if k in resp_kwargs])))
    except Exception:
        return 0


def _checkpoint_fit(agent: Any, resp_kwargs: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """The checkpoint request must itself fit: estimate + reserve + safety margin <= window.

    An unknown reserve is never treated as zero: the caller drops to a local fallback.
    """
    from agent.compaction_policy import resolve_output_reserve

    compressor = getattr(agent, "context_compressor", None)
    window = getattr(compressor, "context_length", None)
    reserve, source = resolve_output_reserve(agent)
    estimate = _request_estimate(resp_kwargs)
    info: dict[str, Any] = {
        "estimate": estimate, "window": window if isinstance(window, int) else None,
        "reserve": reserve, "reserve_source": source,
        "margin": NATIVE_SAFE_SEND_HEADROOM_TOKENS,
    }
    if not (isinstance(window, int) and not isinstance(window, bool) and window > 0):
        info["reason"] = "unknown_window"
        return False, info
    if not (isinstance(reserve, int) and not isinstance(reserve, bool) and reserve > 0):
        info["reason"] = "unknown_reserve"
        return False, info
    total = estimate + reserve + NATIVE_SAFE_SEND_HEADROOM_TOKENS
    info["total"] = total
    fits = total <= window
    if not fits:
        info["reason"] = "too_large"
    return fits, info


_TOOL_RESULT_LIMITS = (4000, 1000, 400, 120)


def bound_tool_results(messages: list[dict[str, Any]], limit: int) -> tuple[list[dict[str, Any]], int, int]:
    """A bounded representation of oversized tool results for the checkpoint request only.

    Tool calls and their results stay paired (only a ``role == "tool"`` body is shortened, its
    ``tool_call_id`` untouched); the elided middle is replaced by an explicit marker stating how
    many characters were omitted and that the full output is preserved in the local transcript
    (so it remains recoverable). Returns ``(messages, trimmed_count, elided_chars)``.
    """
    out: list[dict[str, Any]] = []
    trimmed = elided_chars = 0
    for message in messages:
        if (
            isinstance(message, dict) and message.get("role") == "tool"
            and isinstance(message.get("content"), str) and len(message["content"]) > limit
        ):
            content = message["content"]
            head = max(0, limit // 2)
            tail = max(0, limit - head)
            elided = len(content) - head - tail
            marker = (
                f"\n[... tool result omitted {elided} chars to keep the compaction request within the "
                "context window; the full output stays in the local transcript and is recoverable ...]\n"
            )
            body = content[:head] + marker + (content[-tail:] if tail else "")
            bounded = dict(message)
            bounded["content"] = body
            out.append(bounded)
            trimmed += 1
            elided_chars += max(0, elided)
        else:
            out.append(message)
    return out, trimmed, elided_chars


def _extract_compaction_items(
    final_response: Any, *, issuer_kind: str, issuer_model: Optional[str],
) -> list[dict[str, Any]]:
    """Extract and provenance-stamp ``type == "compaction"`` items from a completed Responses object."""
    status = str(getattr(final_response, "status", "") or "").strip().lower()
    if status != "completed":
        return []
    output = getattr(final_response, "output", None)
    if not isinstance(output, list) or not output:
        return []
    from agent.codex_responses_adapter import _normalize_codex_response

    normalized_msg, _ = _normalize_codex_response(
        final_response, issuer_kind=issuer_kind, issuer_model=issuer_model, recover_leaked_tool_call=False,
    )
    raw_items = getattr(normalized_msg, "codex_reasoning_items", None)
    if not isinstance(raw_items, list):
        return []
    return [item for item in raw_items if is_usable_checkpoint(item)]


def _build_compacted_messages(
    messages: list[dict[str, Any]], compaction_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Preserve plaintext history and attach the new checkpoint to the newest assistant row."""
    from agent.context_compressor import (
        _fresh_compaction_message_copy,
        _last_assistant_index,
        drop_shadowed_checkpoints,
    )

    compacted = [_fresh_compaction_message_copy(m) if isinstance(m, dict) else m for m in messages]
    carrier_idx = _last_assistant_index(compacted)
    if carrier_idx >= 0:
        existing = compacted[carrier_idx].get("codex_reasoning_items")
        kept_non_cp = [
            item for item in (existing if isinstance(existing, list) else [])
            if not is_compaction_item(item)
        ]
        compacted[carrier_idx]["codex_reasoning_items"] = list(compaction_items) + kept_non_cp
    else:
        compacted.append({
            "role": "assistant",
            "content": NATIVE_COMPACTION_CHECKPOINT_NOTICE,
            "codex_reasoning_items": list(compaction_items),
        })
    drop_shadowed_checkpoints(compacted)
    return compacted


def try_native_manual_compaction(
    agent: Any,
    messages: list[dict[str, Any]],
    *,
    system_message: Optional[str],
    force: bool,
    focus_topic: Optional[str],
    check_stale: Optional[Callable[[Any], None]] = None,
    automatic: bool = False,
    outcome: Optional[dict[str, Any]] = None,
) -> Optional[list[dict[str, Any]]]:
    """Attempt compaction via Responses ``compaction_trigger``; returns checkpointed messages or
    ``None`` to fall back to the fallback path.

    ``automatic=True`` is the explicit native checkpoint requested for ordinary pressure: it
    additionally proves the checkpoint request itself fits (estimate + reserve + safety margin,
    unknown reserve never counted as zero), may send a bounded representation of oversized tool
    results, and discards a result when the route/model changed while it was in flight.
    ``outcome`` (if given) receives ``{ok, reason, decision}`` — content-free telemetry.
    """
    decision: dict[str, Any] = {}

    def _note(reason: Optional[str], *, ok: bool = False) -> None:
        if outcome is not None:
            outcome.clear()
            outcome.update({"ok": ok, "reason": reason, "decision": decision})
        try:
            agent._last_native_checkpoint_decision = {**decision, "ok": ok, "reason": reason}
        except Exception:
            pass

    if not messages:
        return None

    # Keep heavy runtime imports lazy so importing conversation_compression never pulls
    # Codex/memory/transport modules into minimal bootstrap/updater environments.
    from agent.auxiliary_client import (
        AuxiliaryExplicitCancellation,
        _close_quietly,
        _CodexStreamGuard,
    )

    guard: Optional[_CodexStreamGuard] = None
    done = threading.Event()
    watcher: Optional[threading.Thread] = None
    try:
        route = _resolve_native_manual_route(
            agent, force=force, focus_topic=focus_topic, automatic=automatic,
        )
        if route is None:
            _note("unsupported")
            return None

        is_codex_backend, is_xai_responses, endpoint, context_management = route
        from agent.codex_responses_adapter import _classify_responses_issuer, _wire_model_identity
        from agent.codex_runtime import _consume_codex_event_stream
        from agent.memory_provider import spawn_context_thread
        from agent.sdk_transform_bypass import bypass_sdk_request_transform
        from agent.transports.codex import ResponsesApiTransport

        sys_prompt = system_message or getattr(agent, "_cached_system_prompt", "") or ""
        prepare_fn = getattr(agent, "_prepare_messages_for_non_vision_model", None)
        transport = agent._get_transport() if callable(getattr(agent, "_get_transport", None)) else ResponsesApiTransport()
        timeout_fn = getattr(agent, "_resolved_api_call_timeout", None)
        timeout = timeout_fn() if callable(timeout_fn) else None
        cache_scope_id = getattr(agent, "_prompt_cache_scope", None) or getattr(agent, "session_id", None)

        def _build_payload(request_messages: list[dict[str, Any]]) -> dict[str, Any]:
            built = transport.build_kwargs(
                model=agent.model,
                messages=request_messages,
                tools=getattr(agent, "tools", None),
                reasoning_config={"enabled": True, "effort": "low"},
                session_id=getattr(agent, "session_id", None),
                cache_scope_id=cache_scope_id,
                base_url=getattr(agent, "base_url", None),
                timeout=timeout,
                provider=getattr(agent, "provider", None),
                is_codex_backend=is_codex_backend,
                is_xai_responses=is_xai_responses,
                replay_encrypted_reasoning=True,
                context_management=context_management,
            )
            built.pop("context_management", None)
            items = list(built.get("input") or [])
            items.append({"type": "compaction_trigger"})
            built["input"] = items
            return built

        api_messages = ([{"role": "system", "content": sys_prompt}] if sys_prompt else []) + list(messages)
        if callable(prepare_fn):
            api_messages = prepare_fn(api_messages)
        resp_kwargs = _build_payload(api_messages)
        route_key = _route_identity(agent) if automatic else None
        if automatic:
            import time as _time

            _fit_started = _time.monotonic()
            fits, fit_info = _checkpoint_fit(agent, resp_kwargs)
            decision.update({k: v for k, v in fit_info.items() if k != "reason"})
            if not fits:
                trimmed_total = elided_total = 0
                for limit in _TOOL_RESULT_LIMITS:
                    bounded, trimmed_n, elided_n = bound_tool_results(messages, limit)
                    if not trimmed_n:
                        break
                    bounded_api = ([{"role": "system", "content": sys_prompt}] if sys_prompt else []) + bounded
                    if callable(prepare_fn):
                        bounded_api = prepare_fn(bounded_api)
                    candidate = _build_payload(bounded_api)
                    fits, fit_info = _checkpoint_fit(agent, candidate)
                    if fits:
                        resp_kwargs = candidate
                        trimmed_total, elided_total = trimmed_n, elided_n
                        decision.update({k: v for k, v in fit_info.items() if k != "reason"})
                        break
                decision["trimmed_tool_results"] = trimmed_total
                decision["elided_chars"] = elided_total
            if not fits:
                decision["wait_ms"] = int((_time.monotonic() - _fit_started) * 1000)
                decision["commit_outcome"] = "not_sent"
                logger.info(
                    "Native checkpoint not sent (%s): estimate=%s reserve=%s(%s) margin=%s window=%s",
                    fit_info.get("reason"), fit_info.get("estimate"), fit_info.get("reserve"),
                    fit_info.get("reserve_source"), fit_info.get("margin"), fit_info.get("window"),
                )
                _note(fit_info.get("reason") or "too_large")
                return None
            _request_started = _time.monotonic()
            decision["wait_ms"] = int((_time.monotonic() - _fit_started) * 1000)

        issuer_kind = _classify_responses_issuer(
            is_xai_responses=is_xai_responses,
            is_codex_backend=is_codex_backend,
            base_url=getattr(agent, "base_url", None),
            endpoint=endpoint,
        )
        issuer_model = _wire_model_identity(resp_kwargs.get("model") or agent.model)
        total_timeout = float(timeout) if isinstance(timeout, (int, float)) and timeout > 0 else None
        # Pass client=None so a timeout closes only this attempt's stream, never agent.client.
        guard = _CodexStreamGuard(None, total_timeout)
        if guard.cancel_requested():
            raise AuxiliaryExplicitCancellation()

        def _watch_cancel() -> None:
            while not done.wait(0.05):
                if guard is not None and guard.cancel_requested():
                    guard.close_attempt_stream("cancelled native manual compaction stream close failed")
                    return

        watcher = spawn_context_thread(_watch_cancel, name="native-manual-compaction-cancel", daemon=True)
        watcher.start()
        guard.start()
        stream_kwargs = bypass_sdk_request_transform({**resp_kwargs, "stream": True})
        event_stream = agent.client.responses.create(**stream_kwargs)
        guard.adopt_stream(event_stream)
        if guard.cancel_requested():
            guard.close_attempt_stream("late cancelled native manual compaction stream close failed")
            raise AuxiliaryExplicitCancellation()
        saw_completed = False

        def _on_event(ev: Any) -> None:
            nonlocal saw_completed
            ev_type = getattr(ev, "type", None) or (ev.get("type") if isinstance(ev, dict) else None)
            if ev_type == "response.completed":
                saw_completed = True
            if guard is not None:
                guard.on_event(ev)

        try:
            if hasattr(event_stream, "output"):
                final_response = event_stream
                saw_completed = True
            else:
                final_response = _consume_codex_event_stream(
                    event_stream, model=str(issuer_model or agent.model), on_event=_on_event,
                )
        finally:
            guard.release_stream(event_stream)
            _close_quietly(event_stream, "native manual compaction stream close failed")
        if guard.cancel_requested():
            raise AuxiliaryExplicitCancellation()
        if not saw_completed:
            logger.warning(
                "Native compaction stream ended before response.completed; falling back to local summarizer",
            )
            if automatic:
                decision["commit_outcome"] = "not_committed"
            _note("timeout" if bool(getattr(guard, "timed_out", None) is not None and guard.timed_out.is_set()) else "empty_checkpoint")
            return None
        compaction_items = _extract_compaction_items(
            final_response, issuer_kind=issuer_kind, issuer_model=issuer_model,
        )
        if not compaction_items:
            logger.warning(
                "Native compaction via compaction_trigger returned no checkpoint item; falling back to local summarizer",
            )
            if automatic:
                decision["commit_outcome"] = "not_committed"
            _note("empty_checkpoint")
            return None
        if automatic and _route_identity(agent) != route_key:
            logger.info("Native checkpoint discarded: route/model changed while the request was in flight")
            decision["commit_outcome"] = "discarded_route_changed"
            _note("route_changed")
            return None

        compacted = _build_compacted_messages(messages, compaction_items)
        compressor = agent.context_compressor
        if callable(check_stale):
            check_stale(compressor)
        compressor._last_compression_made_progress = True
        compressor._last_compress_aborted = False
        compressor._last_compress_refused_would_grow = False
        compressor._last_summary_fallback_used = False
        compressor._last_feasibility_skip = False
        compressor._last_summary_error = None
        compressor.note_native_compaction_checkpoint()
        try:
            agent._last_compression_method = "native_checkpoint"
        except Exception:
            pass
        if automatic:
            decision["commit_outcome"] = "checkpoint_attached"
            decision["wait_ms"] = int((_time.monotonic() - _request_started) * 1000)
        logger.info(
            "Native compaction succeeded via compaction_trigger: %d messages with %d checkpoint item(s)",
            len(compacted), len(compaction_items),
        )
        _note(None, ok=True)
        return compacted
    except AuxiliaryExplicitCancellation:
        raise
    except Exception as exc:
        if guard is not None and guard.cancel_requested():
            raise AuxiliaryExplicitCancellation() from exc
        timed_out = isinstance(exc, TimeoutError) or "timeout" in str(exc).lower() or "timed out" in str(exc).lower()
        if automatic:
            decision["commit_outcome"] = "not_committed"
            if "wait_ms" not in decision and "_request_started" in locals():
                decision["wait_ms"] = int((_time.monotonic() - _request_started) * 1000)
        _note("timeout" if timed_out else "rejected")
        logger.warning(
            "Native compaction via compaction_trigger failed (%s: %s); falling back to local summarizer",
            type(exc).__name__, exc, exc_info=True,
        )
        return None
    finally:
        done.set()
        if guard is not None:
            guard.finish()
        if watcher is not None:
            watcher.join(timeout=0.5)


def wrap_compress_with_native_manual(
    agent: Any,
    compress_fn: Callable[..., Any],
    *,
    system_message: Optional[str],
    force: bool,
    focus_topic: Optional[str],
    check_stale: Optional[Callable[[Any], None]] = None,
) -> Callable[..., Any]:
    """Wrap ``compress_fn`` so an explicit native ``compaction_trigger`` checkpoint runs first inside
    ``_run_summary_dispatch``: for a plain manual ``/compress`` (``force``) and — issue #179 — for
    automatic pressure when ordinary inference is unsafe but a smaller checkpoint request is safe.

    An explicit focused summary (``/compress <topic>``) always stays on the local summarizer.
    """
    if (focus_topic or "").strip():
        return compress_fn

    def _dispatch(msgs: list[dict[str, Any]], **kw: Any) -> Any:
        outcome: dict[str, Any] = {}
        compacted = try_native_manual_compaction(
            agent, msgs, system_message=system_message, force=force, focus_topic=focus_topic,
            check_stale=check_stale, automatic=not force, outcome=outcome,
        )
        if compacted is not None:
            return compacted
        if not force:
            from agent.compaction_status import current

            run = current(agent)
            if run is not None and run.phase == "started" and run.method == "native_checkpoint":
                run.fallback(outcome.get("reason") or "unsupported", method="local_summary")
            try:
                agent._last_compression_method = "local_summary"
            except Exception:
                pass
        return compress_fn(msgs, **kw)

    return _dispatch
