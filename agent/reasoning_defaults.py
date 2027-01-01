"""Profile-scoped, route-scoped per-model reasoning defaults with explicit source.

The profile's ``agent.reasoning_overrides`` remains the hand-authored, model-only override map.
A model default saved from a cockpit is a route decision: the same model id on another provider or
endpoint may have a different default, and a long-context picker alias must keep the value saved on
the base model. Those defaults live beside the profile's config in
``reasoning-model-defaults.json``::

    {"version": 1, "defaults": [
        {"provider": "openai-codex", "model": "gpt-6.3-astra",
         "api_mode": "codex_responses", "base_url": "https://chatgpt.com/backend-api/codex",
         "effort": "high"}
    ]}

Lookup is exact on the canonical model family (the ``-900k`` alias resolves to its base model),
the normalized provider, the normalized endpoint and the api mode when a route part is known.
A missing endpoint on the session is never allowed to match an entry that names one: falling
through to the profile default is safer than applying a default from a route we could not prove.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

DEFAULTS_FILENAME = "reasoning-model-defaults.json"
DEFAULTS_VERSION = 1
_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}


def defaults_path(home: Optional[str | Path] = None) -> Path:
    if home is None or str(home).strip() == "":
        from hermes_constants import get_hermes_home
        home = get_hermes_home()
    return Path(home) / DEFAULTS_FILENAME


def _canonical_model(model: Any) -> str:
    raw = str(model or "").strip().lower()
    slug = raw.rsplit("/", 1)[-1]
    if ":" in slug:
        try:
            from agent.reasoning_effort import model_selector_slug
            slug = model_selector_slug(slug)
        except Exception:
            pass
    # The long-context picker alias is the same model on the same route; a default saved on either
    # spelling is inherited by both. Other model suffixes are kept as distinct models.
    return slug.removesuffix("-900k")


def _normalize_provider(provider: Any) -> str:
    raw = str(provider or "").strip()
    if not raw:
        return ""
    try:
        from hermes_cli.models import normalize_provider
        return str(normalize_provider(raw) or raw).strip().lower()
    except Exception:
        return raw.lower()


def _normalize_base_url(url: Any) -> str:
    raw = str(url or "").strip().lower()
    if not raw:
        return ""
    return raw.rstrip("/")


def _entry(value: Any) -> Optional[dict[str, Any]]:
    if not isinstance(value, dict):
        return None
    model = _canonical_model(value.get("model"))
    effort = str(value.get("effort") or "").strip().lower()
    if not model or not effort:
        return None
    provider = _normalize_provider(value.get("provider"))
    api_mode = str(value.get("api_mode") or "").strip().lower()
    base_url = _normalize_base_url(value.get("base_url"))
    return {
        "provider": provider,
        "model": model,
        "api_mode": api_mode,
        "base_url": base_url,
        "effort": effort,
    }


def _read_entries(path: Path) -> list[dict[str, Any]]:
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return []
    key = str(path)
    cached = _CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        # An unreadable or half-written defaults file is treated as "no saved defaults", never as
        # a reason to break a chat, a picker or a request.
        return []
    rows = raw.get("defaults") if isinstance(raw, dict) else None
    entries = [e for e in (_entry(v) for v in rows) if e] if isinstance(rows, list) else []
    _CACHE[key] = (mtime, entries)
    return entries


def load_route_defaults(home: Optional[str | Path] = None) -> list[dict[str, Any]]:
    """Validated defaults for the current profile home (empty when the file is absent/unreadable)."""
    return _read_entries(defaults_path(home))


def route_default_entries(
    home: Optional[str | Path] = None,
    *,
    entries: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    if entries is not None:
        return [e for e in (_entry(v) for v in entries) if e]
    return load_route_defaults(home)


def lookup_route_default(
    model: Any,
    *,
    provider: Any = None,
    base_url: Any = None,
    api_mode: Any = None,
    home: Optional[str | Path] = None,
    entries: Optional[list[dict[str, Any]]] = None,
) -> Optional[dict[str, Any]]:
    """First default entry matching this canonical model and effective route, or None."""
    wanted_model = _canonical_model(model)
    if not wanted_model:
        return None
    wanted_provider = _normalize_provider(provider)
    wanted_url = _normalize_base_url(base_url)
    wanted_mode = str(api_mode or "").strip().lower()
    for entry in route_default_entries(home, entries=entries):
        if entry["model"] != wanted_model:
            continue
        if entry["provider"] and entry["provider"] != wanted_provider:
            continue
        if entry["api_mode"] and wanted_mode and entry["api_mode"] != wanted_mode:
            continue
        if entry["base_url"]:
            if not wanted_url or entry["base_url"] != wanted_url:
                continue
        return entry
    return None


def profile_reasoning_snapshot(cfg: Any, home: Optional[str | Path] = None) -> dict[str, Any]:
    """Serializable profile reasoning inputs for ACP capability meta (no credentials/other fields)."""
    cfg = cfg if isinstance(cfg, dict) else {}
    raw_agent, raw_model = cfg.get("agent"), cfg.get("model")
    agent = raw_agent if isinstance(raw_agent, dict) else {}
    model_cfg = raw_model if isinstance(raw_model, dict) else {}
    raw_overrides = agent.get("reasoning_overrides")
    overrides = raw_overrides if isinstance(raw_overrides, dict) else {}
    return {
        "global": agent.get("reasoning_effort", ""),
        "overrides": overrides,
        "routeDefaults": load_route_defaults(home),
        "provider": model_cfg.get("provider", ""),
        "baseUrl": model_cfg.get("base_url", ""),
        "apiMode": model_cfg.get("api_mode", ""),
    }


def write_route_defaults(entries: list[dict[str, Any]], home: Optional[str | Path] = None) -> Path:
    """Persist validated entries atomically (used by tests/tools; the cockpit writes the same file)."""
    path = defaults_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    valid = [e for e in (_entry(v) for v in entries) if e]
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"version": DEFAULTS_VERSION, "defaults": valid}, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)
    _CACHE.pop(str(path), None)
    return path
