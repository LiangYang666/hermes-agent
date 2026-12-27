"""Decode a profile's ``model.default`` before gateway turns resolve their route.

``model.default`` may legally carry the qualified ``provider:model`` form (the same syntax
``-m`` and ``/model`` accept).  The startup paths (CLI/TUI/oneshot/ACP) decode it with
``resolve_startup_model_route``; when the in-process ACP adapter was removed the gateway's
profile-default path lost that step, so a poisoned pair such as ``default: openai-codex:model``
beside ``provider: custom:entry`` sent the whole qualified string to the custom endpoint.

This module is the one owner for the gateway read side: resolve the prefix, keep the prefix
(trust-the-prefix), warn with both keys when they disagree, and hand callers a bare model id
plus the provider that actually serves it.  The input snapshot is never mutated.
"""
from __future__ import annotations

import logging

logger = logging.getLogger("gateway.run")

# Endpoint-bound keys that belong to the provider being replaced.  A decoded prefix owns the
# route; carrying the old endpoint's URL/wire mode beside it would send the new provider's model
# to the old host (the exact 400 this decode exists to stop).
_REPLACED_PROVIDER_KEYS = ("base_url", "api_mode")


def decode_model_default(raw_model, config_provider="", *, config=None, warn=True):
    """Return ``(model, provider)`` for a config default, decoding a qualified prefix.

    ``model.default`` wins over a stale/contradictory ``model.provider`` (trust-the-prefix, same
    rule as every other startup path).  When both name a provider and they disagree, log one
    WARNING naming both keys — never route silently.
    """
    raw = str(raw_model or "").strip()
    provider = str(config_provider or "").strip()
    if not raw:
        return raw, provider
    from hermes_cli.model_switch import resolve_startup_model_route

    config = config if isinstance(config, dict) else {}
    try:
        route = resolve_startup_model_route(
            raw,
            current_provider=provider,
            user_providers=config.get("providers"),
            custom_providers=config.get("custom_providers"),
            alias_config=config,
        )
    except Exception:
        logger.debug("Gateway: model.default %r left undecoded", raw, exc_info=True)
        return raw, provider
    if route is None or not route.model:
        return raw, provider
    if route.provider and provider and route.provider.strip().lower() != provider.strip().lower():
        if warn:
            logger.warning(
                "model.default %r names provider %r while model.provider is %r — routing to %r",
                raw, route.provider, provider, route.provider,
            )
    return route.model, (route.provider or provider)


def normalize_model_block(config, *, warn=True):
    """Return ``(config, model, provider)`` with a decoded ``model:`` block.

    A plain id or an aggregator-native slug is returned untouched.  A qualified default becomes
    its bare model id and its prefix provider; when the prefix replaces a different configured
    provider, that provider's ``base_url``/``api_mode`` are removed from the normalized copy so
    the new route cannot inherit the old endpoint.  No input dict is modified.
    """
    if not isinstance(config, dict):
        return config, "", ""
    model_cfg = config.get("model")
    if isinstance(model_cfg, str):
        block, raw, provider = {"default": model_cfg}, model_cfg, ""
    elif isinstance(model_cfg, dict):
        block = dict(model_cfg)
        raw = block.get("default") or block.get("model") or ""
        provider = block.get("provider") or ""
    else:
        return config, "", ""
    if not str(raw).strip():
        return config, "", provider
    model, resolved_provider = decode_model_default(raw, provider, config=config, warn=warn)
    new_block = dict(block)
    changed = False
    if model and model != str(raw).strip():
        new_block["default"] = model
        if "model" in new_block and not block.get("default"):
            new_block["model"] = model
        changed = True
    if resolved_provider and str(resolved_provider) != str(provider or ""):
        new_block["provider"] = resolved_provider
        for key in _REPLACED_PROVIDER_KEYS:
            new_block.pop(key, None)
        changed = True
    if not changed:
        return config, model, (resolved_provider or provider)
    return {**config, "model": new_block}, model, (resolved_provider or provider)
