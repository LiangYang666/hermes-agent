"""ACP session rows: editor cwd translation/comparison and the fields ``session/list`` shows."""
from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, UTC
from typing import Any

from hermes_constants import translate_cwd_for_wsl_backend, windows_path_to_wsl

logger = logging.getLogger(__name__)


def _translate_acp_cwd(cwd: str) -> str:
    """Translate Windows ACP cwd values (``E:\\Projects``, ``\\\\wsl.localhost\\``) to POSIX form
    when Hermes runs in WSL so agents, tools, and persisted sessions agree; no-op elsewhere."""
    return translate_cwd_for_wsl_backend(str(cwd))


def _decode_config_model(
    raw_model: str | None, *, config_provider: str | None = None,
    user_providers: dict | None = None, custom_providers: list | None = None,
) -> tuple[str, str | None]:
    """Split a qualified config default (``xiaomi:mimo-v2.6-flash``) into (model, provider).

    ``model.default`` is written by hand, by ``hermes config set``, and by Agentus. The qualified
    ``provider:model`` form is legal — it is exactly what ``-m`` and ``/model`` accept and what
    ``parse_model_input`` decodes — but this resolver used to hand the whole string to the
    configured ``model.provider`` as a model id, so the session came up as
    ``deepseek:xiaomi:mimo-v2.6-flash`` and every turn 400'd on the upstream's model whitelist
    (#102). Same owner as the CLI/TUI/oneshot startup paths, so a default that names its own
    provider wins over a stale ``model.provider`` here too.

    Returns the input untouched when there is nothing to decode (plain ids, aggregator-native
    slugs, unknown prefixes).
    """
    raw = (raw_model or "").strip()
    if not raw:
        return raw_model or "", config_provider
    try:
        from hermes_cli.model_switch import resolve_startup_model_route

        route = resolve_startup_model_route(
            raw, current_provider=str(config_provider or ""),
            user_providers=user_providers or None, custom_providers=custom_providers or None)
    except Exception:
        logger.debug("ACP: config model %r left undecoded", raw, exc_info=True)
        return raw, config_provider
    if route is None or not route.model:
        return raw, config_provider
    if route.provider and config_provider and route.provider != str(config_provider):
        # Both halves are explicit and disagree. Honour the prefix (as every other startup path
        # does) but say so loudly — the alternative is the silent 400 this decode exists to stop.
        logger.warning(
            "ACP: model.default %r names provider %r while model.provider is %r — routing to %r",
            raw, route.provider, config_provider, route.provider)
    return route.model, (route.provider or config_provider)


def _normalize_cwd_for_compare(cwd: str | None) -> str:
    expanded = os.path.expanduser(str(cwd or ".").strip() or ".")

    # Windows drive paths -> WSL mount form so history filters match across hosts.
    translated = windows_path_to_wsl(expanded)
    if translated is not None:
        expanded = translated
    elif re.match(r"^/mnt/[A-Za-z]/", expanded):
        expanded = f"/mnt/{expanded[5].lower()}/{expanded[7:]}"

    # realpath resolves symlink aliases (macOS ``/var`` vs ``/private/var``, ``/tmp`` vs
    # ``/private/tmp``) that otherwise drop a workspace's own sessions; it is lexical
    # for missing paths (e.g. WSL-translated drives).
    try:
        # Resolve symlink aliases so equivalent spellings of the same directory compare equal — macOS
        # reports editor workspaces as ``/var/...`` while sessions get stored under ``/private/var/...``
        # (and ``/tmp`` vs ``/private/tmp``), which made ACP history filters silently drop a workspace's own
        # sessions. WSL-translated Windows drives — keep the previous normpath behavior. Ported from
        # PrimeIntellect-ai/prime-agent#628.
        return os.path.realpath(expanded)
    except OSError:
        return os.path.normpath(expanded)


def _build_session_title(title: Any, preview: Any, cwd: str | None) -> str:
    leaf = os.path.basename(str(cwd or "").rstrip("/\\"))
    return str(title or "").strip() or str(preview or "").strip() or leaf or "New thread"


def _format_updated_at(value: Any) -> str | None:
    if value is None or (isinstance(value, str) and value.strip()):
        return value
    try:
        return datetime.fromtimestamp(float(value), tz=UTC).isoformat()
    except Exception:
        return None


def _updated_at_sort_key(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    raw = str(value).strip() if value is not None else ""
    if not raw:
        return float("-inf")
    for parse in (lambda s: datetime.fromisoformat(s).timestamp(), float):
        try:
            return parse(raw)
        except Exception:
            continue
    return float("-inf")


def _parse_model_config(mc: Any) -> dict:
    """Decode a persisted model_config JSON blob; ``{}`` when absent/invalid/non-dict."""
    try:
        meta = json.loads(mc) if mc else None
    except (json.JSONDecodeError, TypeError):
        meta = None
    return meta if isinstance(meta, dict) else {}


def _session_info(sid: str, cwd: str, model: Any, history_len: int, title: Any, preview: Any,
                  updated_at: Any) -> dict[str, Any]:
    return {"session_id": sid, "cwd": cwd, "model": model, "history_len": history_len,
            "title": _build_session_title(title, preview, cwd), "updated_at": _format_updated_at(updated_at)}
