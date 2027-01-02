"""Editor session metadata, projected from the gateway's existing reads.

Every figure comes from a snapshot's
``info`` (``session.info``), ``session.stats``, a ``message.complete`` ``usage`` or ``state.db``.
"""
from __future__ import annotations

from datetime import UTC, datetime
import logging
from pathlib import Path

from acp.schema import (
    AvailableCommand, AvailableCommandsUpdate, SessionConfigOptionSelect, SessionConfigSelectOption,
    SessionInfoUpdate, SessionMode, SessionModeState, SessionModelState, UnstructuredCommandInput, Usage, UsageUpdate,
)

from acp_adapter.modes import (
    DEFAULT_EDIT_APPROVAL_POLICY, DEFAULT_MODE, EDIT_APPROVAL_POLICY_CONFIG_ID, EDIT_APPROVAL_POLICY_TO_MODE, MODES,
)

logger = logging.getLogger(__name__)


# Advertised name -> (description, input hint). ``prompt`` serves each through a gateway verb
# (``acp_adapter/gateway_commands.py``); ``/reset`` is the registry's alias of ``/new``.
COMMANDS: dict[str, tuple[str, str | None]] = {
    "help": ("List available commands", None),
    "model": ("Show current model and provider, or switch models", "model name to switch to"),
    "tools": ("List available tools", None),
    "context": ("Show conversation context usage", None),
    "reset": ("Clear conversation history", None),
    "compress": ("Compress conversation context", None),
    "steer": ("Inject guidance into the currently running agent turn", "guidance for the active turn"),
    "queue": ("Queue a prompt to run after the current turn finishes", "prompt to run next"),
    "usage": ("Show token usage and rate limits", None),
    "status": ("Show session, model, token, and context info", None),
    "refresh": ("Rebuild the system prompt on the next turn from current memory, skills and context files (history is kept)", None),
    "version": ("Show Hermes version", None),
    "title": ("Show or set the session title", "new title"),
    "undo": ("Remove the last N user turns and their replies", "number of turns"),
    "retry": ("Resend the last user message", None),
    "goal": ("Set or control a persistent goal", "objective, or status|pause|resume|clear|add <criterion>"),
    "btw": ("Ask a side question without changing this conversation", "question"),
}


def skill_commands_from_catalog(payload: object) -> dict[str, dict[str, object]]:
    """Installed skill commands from the gateway's ``commands.catalog`` payload.

    The catalog already binds discovery to the calling session's profile and workspace; this keeps
    the same set the Desktop/CLI palette offers. Descriptions live in ``pairs`` while ranking data
    lives under ``skills``. A malformed payload degrades to no skills, never a broken attach.
    """
    if not isinstance(payload, dict):
        return {}
    raw_skills = payload.get("skills")
    if not isinstance(raw_skills, dict) or not raw_skills:
        return {}
    descriptions: dict[str, str] = {}
    pairs = payload.get("pairs")
    if isinstance(pairs, list):
        for row in pairs:
            if isinstance(row, (list, tuple)) and len(row) >= 2:
                key = str(row[0]).strip().lower()
                if key:
                    descriptions[key] = str(row[1] or "Skill")
    skills: dict[str, dict[str, object]] = {}
    for raw_key, raw_meta in raw_skills.items():
        key = str(raw_key).strip().lower()
        if not key.startswith("/"):
            key = f"/{key}"
        slug = key[1:]
        if not slug or "/" in slug:
            continue
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        origin = str(meta.get("origin") or "local")
        usage = meta.get("usage")
        usage = usage if isinstance(usage, int) and not isinstance(usage, bool) and usage >= 0 else 0
        skills[key] = {
            "name": slug,
            "description": descriptions.get(key, "Skill"),
            "origin": origin,
            "usage": usage,
        }
    return skills


def available_commands_update(skills: dict[str, dict[str, object]] | None = None) -> AvailableCommandsUpdate:
    # Skills come after the built-ins and are marked so a client can group them instead of
    # presenting an installed skill as another transport command. Name collisions keep the
    # built-in: skill registration already skips registry names, and the extra guard covers an
    # ACP-only command a skill could otherwise shadow.
    commands = [
        AvailableCommand(name=name, description=description,
                         input=UnstructuredCommandInput(hint=hint) if hint else None)
        for name, (description, hint) in COMMANDS.items()]
    taken = {name.lower() for name in COMMANDS}
    def _usage(meta: dict[str, object]) -> int:
        value = meta.get("usage")
        return -value if type(value) is int else 0

    for key, meta in sorted((skills or {}).items(), key=lambda item: (
            _usage(item[1]), str(item[1].get("name") or item[0]))):
        name = str(meta.get("name") or str(key).lstrip("/"))
        if not name or "/" in name or name.lower() in taken:
            continue
        usage = meta.get("usage")
        commands.append(AvailableCommand(
            name=name,
            description=str(meta.get("description") or "Skill"),
            field_meta={"hermes": {
                "kind": "skill",
                "origin": str(meta.get("origin") or "local"),
                "usage": usage if type(usage) is int else 0,
            }},
        ))
    return AvailableCommandsUpdate(session_update="available_commands_update", available_commands=commands)


def help_text() -> str:
    lines = ["Available commands:", ""]
    lines.extend(f"  /{name:10s}  {description}" for name, (description, _hint) in COMMANDS.items())
    lines.extend(["", "Other Hermes commands run on the gateway, which answers them or says why not.",
                  "Unrecognized /commands are sent to the model as normal messages."])
    return "\n".join(lines)


def current_mode(info: dict) -> str:
    """The mode of the session's edit approval policy (``session.info``); an owner without the field asks."""
    return EDIT_APPROVAL_POLICY_TO_MODE.get(info.get("edit_approval_policy") or DEFAULT_EDIT_APPROVAL_POLICY,
                                            DEFAULT_MODE)


def session_modes(info: dict | None = None) -> SessionModeState:
    return SessionModeState(current_mode_id=current_mode(info or {}), available_modes=[
        SessionMode(id=mode, name=name, description=description) for mode, (_p, name, description) in MODES.items()])


REASONING_CONFIG_ID = "reasoning_effort"
SERVICE_TIER_CONFIG_ID = "service_tier"
CONTEXT_BUDGET_CONFIG_ID = "context_budget"
# The presets a cockpit shows; anything else is still accepted (the operator may type a number), so
# the list is a shortcut, not a closed set.
CONTEXT_BUDGET_PRESETS = (262_144, 524_288, 786_432, 1_048_576)
# Project-local skills' trust decision (``skills.trusted_project_dirs``): the setter of the notice
# ``gateway_server`` pushes. Repo-scoped, so the value round-trips through the gateway.
PROJECT_SKILLS_CONFIG_ID = "project_skills"
SERVICE_TIER_LABELS = {"normal": "Normal", "fast": "Fast", "auto": "Auto", "cold": "Cold", "ultrafast": "Ultrafast"}


def reasoning_choices() -> tuple[str, ...]:
    """The owner's ``reasoning`` levels; ``default`` hands the level back to the profile."""
    from hermes_constants import VALID_REASONING_EFFORTS
    return ("default", "none", *VALID_REASONING_EFFORTS)


def _choice_provider_model(model_id: str | None, default_provider: str | None) -> tuple[str, str]:
    """``(provider, bare model)`` for an ACP picker id, without reading config for custom ids."""
    from agent.reasoning_effort import model_selector_slug
    from hermes_cli.models import parse_model_input
    raw = str(model_id or "").strip()
    try:
        provider, model = parse_model_input(raw, str(default_provider or ""), custom_ids=set())
    except Exception:
        provider, model = str(default_provider or ""), ""
    if not model:
        model = model_selector_slug(raw)
    return str(provider or default_provider or ""), str(model or model_selector_slug(raw))


def _routed_levels(provider: str | None, model: str | None, info: dict) -> tuple[str, ...]:
    """Levels the route advertises for a picker id (model first, provider ladder second)."""
    from agent.reasoning_effort import (
        OPENAI_COMPAT_WIRE_EFFORTS, model_selector_slug, offered_effort_levels,
        route_offered_efforts, route_supported_efforts,
    )
    model_key = model_selector_slug(model)
    levels = offered_effort_levels(provider, model_key, info.get("base_url"), info.get("api_mode"))
    provider_key = (provider or "").strip().lower()
    if provider_key in {"openai", "openai-api", "openai-codex"}:
        supported = route_supported_efforts(provider_key, model_key, info.get("api_mode"), info.get("base_url"))
        return tuple(v for v in levels if v in supported) or supported
    route_levels = route_offered_efforts(provider_key, model_key)
    if route_levels and route_levels != OPENAI_COMPAT_WIRE_EFFORTS:
        return tuple(v for v in levels if v in route_levels) or route_levels
    return tuple(levels)


def _resolve_default_source(info: dict, model_id: str | None, provider: str, model: str) -> tuple[str | None, str]:
    """Profile/model/route inherited effort and its source for one picker choice."""
    from hermes_constants import resolve_reasoning_config_with_source
    raw_snapshot = info.get("reasoning_profile")
    snapshot = raw_snapshot if isinstance(raw_snapshot, dict) else {}
    cfg = {
        "agent": {
            "reasoning_effort": snapshot.get("global", ""),
            "reasoning_overrides": snapshot.get("overrides") if isinstance(snapshot.get("overrides"), dict) else {},
        },
        "model": {
            "provider": provider or snapshot.get("provider", ""),
            "base_url": info.get("base_url") or snapshot.get("baseUrl", ""),
            "api_mode": info.get("api_mode") or snapshot.get("apiMode", ""),
        },
    }
    if not model or not provider:
        return None, "unresolved"
    config, source = resolve_reasoning_config_with_source(
        cfg, model, provider=provider,
        base_url=info.get("base_url") or snapshot.get("baseUrl", ""),
        api_mode=info.get("api_mode") or snapshot.get("apiMode", ""),
        route_defaults=snapshot.get("routeDefaults"),
    )
    effort = None
    if isinstance(config, dict):
        effort = "none" if config.get("enabled") is False else (str(config.get("effort") or "").strip().lower() or None)
    return effort, source


def _persistent_meta(provider: str, model: str, info: dict) -> dict:
    from agent.codex_service_tiers import persistent_budget_for_route
    from agent.reasoning_effort import model_supports_persistent_reasoning, route_supports_persistent_reasoning
    from hermes_cli.reasoning_persistent import persistent_available
    base_url, api_mode = info.get("base_url"), info.get("api_mode")
    model_ok = model_supports_persistent_reasoning(model)
    route_ok = bool(provider) and route_supports_persistent_reasoning(provider, model, api_mode, base_url)
    eligible = bool(model_ok and route_ok and persistent_available(provider, model, base_url, api_mode))
    budget = persistent_budget_for_route(model, provider=provider, base_url=base_url) if eligible else None
    return {
        "eligible": eligible,
        "modelSupported": bool(model_ok),
        "routeSupported": bool(route_ok),
        "state": "idle" if eligible else "unavailable",
        "budgetSeconds": int(budget["budget_seconds"]) if budget and isinstance(budget.get("budget_seconds"), int) else None,
        "refreshSeconds": int(budget["refresh_interval_seconds"]) if budget and isinstance(budget.get("refresh_interval_seconds"), int) else None,
    }


def config_options(models: SessionModelState | None, info: dict, mode_id: str) -> list:
    """Zed renders its composer pickers only from ``configOptions``: the edit mode, the model
    (``set_session_model``'s picker ids) and the reasoning effort (``session.info``'s level).

    The reasoning option carries ``_meta.hermes.reasoning``: the resolved inherited default and its
    source for the current route (plus a per-model catalog for the start page) and the Persistent
    availability/runtime state. The client shows the source and never invents a default.
    """
    def select(config_id, name, category, current, choices, field_meta=None):
        return SessionConfigOptionSelect(id=config_id, name=name, category=category, type="select", current_value=current,
                                         options=[SessionConfigSelectOption(value=v, name=n) for v, n in choices],
                                         field_meta=field_meta)
    options = [select(EDIT_APPROVAL_POLICY_CONFIG_ID, "Edits", "mode", MODES[mode_id][0],
                      [(policy, name) for policy, name, _ in MODES.values()])]
    if models is not None:
        options.append(select("model", "Model", "model", models.current_model_id,
                              [(m.model_id, m.name) for m in models.available_models]))
    # ``session.info`` reports the level in force. ``default`` is the explicit "return to inherited"
    # reset and is always offered so a session override can be lifted without editing config.
    model_id = models.current_model_id if models is not None else info.get("model")
    sel_provider, sel_model = _choice_provider_model(model_id, info.get("provider"))
    levels = _routed_levels(sel_provider, sel_model, info)
    session_override = info.get("reasoning_session_override")
    current = info.get("reasoning_effort") if info.get("reasoning_effort") in levels else "default"
    if session_override in levels:
        current = session_override
    inherited, inherited_source = _resolve_default_source(info, model_id, sel_provider, sel_model)
    same_route = models is None or model_id == models.current_model_id
    source = "session" if (same_route and session_override in levels) else inherited_source
    effective = info.get("reasoning_effort") if same_route else inherited
    unresolved = bool(inherited_source == "unresolved" or not sel_model or not sel_provider)
    persistent = info.get("persistent") if (same_route and isinstance(info.get("persistent"), dict)) else _persistent_meta(
        sel_provider, sel_model, info)
    catalog: dict[str, dict] = {}
    if models is not None:
        for m in models.available_models:
            c_provider, c_model = _choice_provider_model(m.model_id, info.get("provider"))
            c_inherited, c_source = _resolve_default_source(info, m.model_id, c_provider, c_model)
            c_persistent = info.get("persistent") if (
                m.model_id == model_id and isinstance(info.get("persistent"), dict)) else _persistent_meta(
                    c_provider, c_model, info)
            catalog[m.model_id] = {
                "provider": c_provider, "model": c_model,
                "baseUrl": info.get("base_url") or "", "apiMode": info.get("api_mode") or "",
                "options": ["default", *_routed_levels(c_provider, c_model, info)],
                "inherited": c_inherited, "inheritedSource": c_source,
                "unresolved": bool(c_source == "unresolved" or not c_model or not c_provider),
                "persistent": c_persistent,
            }
    meta = {"hermes": {"reasoning": {
        "provider": sel_provider, "model": sel_model,
        "baseUrl": info.get("base_url") or "", "apiMode": info.get("api_mode") or "",
        "inherited": inherited, "inheritedSource": inherited_source,
        "sessionOverride": session_override if same_route else None,
        "effective": effective, "effectiveWire": info.get("reasoning_effort_wire") if same_route else None,
        "source": source, "unresolved": unresolved,
        "persistent": persistent, "models": catalog,
    }}}
    default_label = f"Inherit ({inherited or 'profile default'})" if inherited else "Inherit (profile default)"
    options.append(select(REASONING_CONFIG_ID, "Reasoning effort", "thought_level", current,
                          [("default", default_label), *((v, v) for v in levels)], field_meta=meta))
    # The session's context budget: a ``model.context_length`` pin frozen into THIS session's policy
    # (gateway/session_mutation_policy.py), so a slot's cap never rewrites the profile's own pin.
    # Advertised as a select because ACP has no number field; a value outside the presets still
    # applies — it simply shows up as its own row (the 0.22 fork's free-form behaviour, kept).
    budget = info.get("context_length")
    budget_current = str(budget) if isinstance(budget, int) and budget > 0 else "auto"
    budget_rows = [("auto", "Auto (the model's own window)")]
    budget_rows += [(str(tokens), f"{tokens // 1024}K") for tokens in CONTEXT_BUDGET_PRESETS]
    if budget_current != "auto" and budget_current not in {value for value, _ in budget_rows}:
        budget_rows.append((budget_current, f"{budget_current} (custom)"))
    options.append(select(CONTEXT_BUDGET_CONFIG_ID, "Context budget", "other", budget_current, budget_rows))
    project = project_skills_option(info.get("cwd"))
    if project is not None:
        options.append(project)
    return options


def project_skills_option(cwd) -> "SessionConfigOptionSelect | None":
    """The trust row for the repo this SESSION runs in, or None when it ships no project skills.

    Project-local skills (``<repo>/.agents/skills``, ``.hermes/skills``) used to have ONE outlet —
    the interactive CLI banner — so every non-interactive surface silently skipped them and a
    cockpit showing a playbook-bearing workspace looked like the skills were loaded. This is the
    setter; ``gateway_server`` pushes the notice. Resolved from the SESSION's cwd, never the
    process cwd (they differ for every session but the first).

    The selection semantics live in the gateway (``config.set key='project_skills'``): the agent
    runs there, so that is the process that must drop its cached skills section.
    """
    if not cwd:
        return None
    from agent.skill_utils import find_project_root, is_project_root_ignored, project_skills_state

    try:
        root = find_project_root(Path(cwd))
        if root is None:
            return None
        trusted, count = project_skills_state(root)
    except OSError:
        return None
    if not count:
        return None
    if trusted:
        current, description = "trusted", f"{count} skill(s) from this repo are loaded."
    elif is_project_root_ignored(root):
        current, description = "ignore", f"{count} skill(s) in this repo stay off (you chose 'never ask')."
    else:
        current, description = "ask", (
            f"{count} skill(s) in this repo are NOT loaded. A project skill is instructions the "
            "agent will follow, so enabling one is a security decision — trust is per repo root "
            "and persists (skills.trusted_project_dirs).")
    return SessionConfigOptionSelect(
        id=PROJECT_SKILLS_CONFIG_ID,
        name="Project skills",
        category="context",
        type="select",
        current_value=current,
        description=description,
        options=[SessionConfigSelectOption(value="ask", name="Ask me (not loaded)"),
                 SessionConfigSelectOption(value="trusted", name=f"Trust this repo ({count} skills)"),
                 SessionConfigSelectOption(value="ignore", name="Never ask for this repo")],
        field_meta={"root": str(root), "skillCount": count, "scope": "repo",
                    "note": "Same decision as `hermes skills trust <root>`: written to config.yaml "
                            "and applied to the next turn of every session in this repo."},
    )


async def session_config_options(client, session_id, models, info, mode_id):
    """Project the owner's eligible speed choices alongside the existing ACP pickers."""
    from hermes_cli.gateway_client import GatewayRPCError
    from hermes_cli.models import model_supports_fast_mode
    options = config_options(models, info, mode_id)
    if not model_supports_fast_mode(info.get('model'), provider=info.get('provider'), base_url=info.get('base_url')):
        return options
    try:
        speed = await client.rpc('config.get', session_id=session_id, key='service_tier')
    except GatewayRPCError as exc:
        if str(exc) != 'invalid_params':
            raise
        return options  # Older owners do not serve the speed-choice read.
    choices = speed.get('options') or []
    if choices:
        current = speed['value']
        rows = [SessionConfigSelectOption(value=value, name=SERVICE_TIER_LABELS[value]) for value in choices]
        if current not in choices:
            rows.append(SessionConfigSelectOption(value=current,
                        name=f"{SERVICE_TIER_LABELS.get(current, current)} (unavailable on this route)"))
        options.append(SessionConfigOptionSelect(id=SERVICE_TIER_CONFIG_ID, name='Service tier', category='other',
                                                type='select', current_value=current, options=rows))
    return options


def model_state(info: dict) -> SessionModelState | None:
    """The picker for ``session.info`` from shared inventory, with a current-model fallback. Blocking."""
    from acp_adapter.auth import detect_provider
    from acp_adapter.model_catalog import build_model_state, fallback_model_state
    model = str(info.get("model") or "").strip()
    provider = info.get("provider") or detect_provider() or "openrouter"
    try:
        picker = build_model_state(model, provider, "")
        if picker is not None:
            return picker
    except Exception:
        # Boundary: a broken inventory must not fail session/new; the current model still shows.
        logger.debug("Could not build ACP model state", exc_info=True)
    return fallback_model_state(model, provider)


def provenance_meta(home: Path, acp_session_id: str, session_id: str) -> dict | None:
    """``_meta.hermes.sessionProvenance`` for the editor's id, the logical session's current
    compression tip and its lineage (``acp_adapter/provenance.py``), read from the store of the
    profile in ``home``. Blocking."""
    from acp_adapter.provenance import session_provenance_meta
    from persistence.core.errors import STORE_FAILURES
    from persistence_assembly import open_persistence_reader, profile_scope, store_exists
    scope = profile_scope(home=Path(home))
    if not store_exists(scope):
        return None
    try:
        with open_persistence_reader(scope.profile_dir) as persistence:
            return session_provenance_meta(persistence, acp_session_id, persistence.lineage.tip(session_id))
    except STORE_FAILURES:
        # Best-effort, as main's ``_provenance_meta``: an unreadable store must not fail the attach.
        logger.debug("Could not build ACP session provenance for %s", session_id, exc_info=True)
        return None


# ``stats`` below is the owner's usage dict (``gateway/session_usage.py::usage_stats``): the
# ``session.usage`` event published after every API call and at turn end, or ``session.stats``.

def usage_update(stats: dict) -> UsageUpdate | None:
    """Zed's context indicator: ``size`` the context window, ``used`` its current occupancy."""
    size = stats.get("context_length")
    if type(size) is not int or size <= 0:
        return None
    return UsageUpdate(session_update="usage_update", size=size, used=max(int(stats.get("context_tokens") or 0), 0))


def turn_usage(stats) -> Usage | None:
    """``PromptResponse.usage``: the agent's session counters, the figures main's turn result carried.

    Both cache buckets are forwarded, and an unreported bucket stays ``None``. ``input_tokens`` is
    the FULL prompt (fresh + read + write): ACP's ``Usage.input_tokens`` is what the cockpit divides
    cached reads by for the hit rate, and the cache buckets are a SUBSET of it, not peers beside it.
    The agent's session counters split them — ``input_tokens`` is FRESH (normalize_usage subtracts
    read + write), ``prompt_tokens`` is the full sum — so forward ``prompt_tokens`` here. Sending the
    fresh counter made read/fresh exceed 100% on every cache-heavy turn and pinned the cockpit's hit
    rate at a clamped 100% (issue #71's invariant, broken by the 0.23 gateway path). Fall back to
    ``input_tokens`` only for counters that predate the split. A zero would be a measured value
    nobody measured.
    """
    if not isinstance(stats, dict):
        return None
    prompt_total = stats.get("prompt_tokens")
    # Only a genuine positive int is the full prompt. A float from a version-skewed producer, or
    # True (isinstance(True, int) is True!), must not be mistaken for a real prompt total — accept
    # a numeric value via int() only when it is a plain int/bool-safe conversion, else fall back.
    if isinstance(prompt_total, bool) or not isinstance(prompt_total, (int, float)) or prompt_total <= 0:
        prompt_total = stats.get("input_tokens") or 0
    return Usage(input_tokens=int(prompt_total), output_tokens=int(stats.get("output_tokens") or 0),
                 total_tokens=int(stats.get("total_tokens") or 0),
                 thought_tokens=stats.get("reasoning_tokens") or None,
                 cached_read_tokens=stats.get("cache_read_tokens") or None,
                 cached_write_tokens=stats.get("cache_write_tokens") or None)


def title_update(title: str) -> SessionInfoUpdate:
    # ``sessions`` has no ``updated_at``; "now" is right since this fires when the title changed.
    return SessionInfoUpdate(session_update="session_info_update", title=title,
                             updated_at=datetime.now(UTC).isoformat())
