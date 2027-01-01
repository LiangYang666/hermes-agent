"""Resolved reasoning defaults, per-session source and Persistent runtime projection.

This is the gateway-side truth a cockpit reads through ``session.info`` and the ACP config option's
``_meta``. It deliberately separates four things the old handshake conflated:

* the profile/model/route default (inherited value) and its source,
* the one-session override (``/reasoning <level>`` or a picker pick),
* the effective effort the next request will actually use (after route clamping), and
* whether GPT-6.3 Astra Persistent is eligible AND actually active on this turn (never a fallback).
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Optional


def _effort(config: Any) -> str:
    if not isinstance(config, dict):
        return ""
    if config.get("enabled") is False:
        return "none"
    return str(config.get("effort") or "").strip().lower()


def _persistent_fields(
    provider: Any,
    model: Any,
    base_url: Any,
    api_mode: Any,
    effective_effort: str,
    effective_wire: str,
    *,
    agent: Any = None,
    running: bool = False,
    turn_started_at: Any = None,
) -> dict[str, Any]:
    from agent.codex_service_tiers import persistent_budget_for_route
    from agent.reasoning_effort import (
        model_supports_persistent_reasoning, route_supports_persistent_reasoning,
    )
    from hermes_cli.reasoning_persistent import persistent_available

    model_ok = model_supports_persistent_reasoning(model)
    route_ok = bool(provider) and route_supports_persistent_reasoning(provider, model, api_mode, base_url)
    eligible = bool(persistent_available(provider, model, base_url, api_mode)) if (model_ok and route_ok) else False
    selected = effective_effort == "persistent"
    active = eligible and (effective_wire or "").strip().lower() == "persistent" and selected
    fallback = selected and not active
    budget = persistent_budget_for_route(model, provider=provider, base_url=base_url) if eligible else None
    state_obj = getattr(agent, "_codex_persistent_turn_state", None) if agent is not None else None
    recoverable = bool(getattr(state_obj, "budget_known", False)) and not active
    if active:
        state = "running" if running else "active"
    elif fallback:
        state = "fallback"
    elif recoverable:
        state = "stopped"
    elif eligible:
        state = "idle"
    else:
        state = "unavailable"
    deadline_at: float | None = None
    deadline: str | None = None
    if budget and isinstance(budget.get("budget_seconds"), int):
        start = turn_started_at if isinstance(turn_started_at, (int, float)) else (
            getattr(state_obj, "turn_start", None) if state_obj is not None else None
        )
        if isinstance(start, (int, float)):
            deadline_at = float(start) + float(budget["budget_seconds"])
            deadline = datetime.fromtimestamp(deadline_at, UTC).isoformat()
    return {
        "eligible": eligible,
        "modelSupported": bool(model_ok),
        "routeSupported": bool(route_ok),
        "selected": selected,
        "active": active,
        "fallback": fallback,
        "running": bool(active and running),
        "state": state,
        "recoverable": recoverable,
        "canStop": bool(selected and eligible),
        "canResume": bool(eligible and recoverable and not active),
        "budgetSeconds": int(budget["budget_seconds"]) if budget and isinstance(budget.get("budget_seconds"), int) else None,
        "refreshSeconds": int(budget["refresh_interval_seconds"]) if budget and isinstance(budget.get("refresh_interval_seconds"), int) else None,
        "deadlineAt": deadline_at,
        "deadline": deadline,
    }


def session_reasoning_fields(
    info: dict[str, Any],
    *,
    config: Any = None,
    session_override: Any = None,
    agent: Any = None,
    running: bool = False,
) -> dict[str, Any]:
    """Fields merged into ``session.info`` for the reasoning picker's source/default meta."""
    from hermes_constants import resolve_reasoning_config_with_source

    model = str(info.get("model") or "").strip()
    provider = str(info.get("provider") or "").strip()
    base_url = str(info.get("base_url") or "").strip()
    api_mode = str(info.get("api_mode") or "").strip()
    unresolved = not model or not provider
    default_config: Any = None
    if unresolved:
        default_source = "unresolved"
    else:
        default_config, default_source = resolve_reasoning_config_with_source(
            config or {}, model, provider=provider, base_url=base_url, api_mode=api_mode,
        )

    override_effort = ""
    if isinstance(session_override, dict):
        override_effort = _effort(session_override)
    source = "session" if isinstance(session_override, dict) else default_source
    effective_effort = _effort_from_info(info)
    effective_wire = str(info.get("reasoning_effort_wire") or "").strip().lower()
    turn_started_at = info.get("turn_started_at")
    persistent = _persistent_fields(
        provider, model, base_url, api_mode, effective_effort, effective_wire,
        agent=agent, running=running or bool(turn_started_at), turn_started_at=turn_started_at,
    )
    return {
        "reasoning_default": None if unresolved else (_effort(default_config) or None),
        "reasoning_default_source": default_source,
        "reasoning_session_override": override_effort or None,
        "reasoning_source": source,
        "reasoning_unresolved": bool(unresolved),
        "reasoning_effective": effective_effort or None,
        "reasoning_effective_wire": effective_wire or None,
        "persistent": persistent,
    }


def _effort_from_info(info: dict[str, Any]) -> str:
    value = info.get("reasoning_effort")
    if isinstance(value, dict):
        return _effort(value)
    return str(value or "").strip().lower()
