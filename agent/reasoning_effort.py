"""Canonical reasoning-effort vocabulary and wire clamping.

Hermes' internal effort ladder (``VALID_REASONING_EFFORTS`` plus ``none``) is wider than any
single provider wire accepts; hand-rolled per-transport maps leaked new levels (``ultra``) to
wires that 400 and inverted the ladder (unknown → weak default). Single source of truth:
:data:`EFFORT_LADDER` (low→high), :func:`clamp_effort` (verbatim if supported, else the
nearest WEAKER level; only when nothing weaker exists the weakest supported), and named
wire-vocabulary constants so call sites declare data. Rules: wire shape stays local, only the
vocabulary math lives here; unset stays unset (never invent an effort); when a provider
rejects a level fix its declared set, never a predicate.
"""

from __future__ import annotations

import logging
import re
from typing import Any, NamedTuple, Optional, Sequence

#: Matches ``k3`` as a delimited token (``k3``, ``k3-256k``, ``kimi-k3-cot``), never K2-era names (``kimi-k2.6``).
# From #76427 by @ruizanthony.
_KIMI_K3_SLUG_RE = re.compile(r"(?:^|[^a-z0-9])k3(?:[^a-z0-9]|$)")

# Canonical low→high ordering for nearest-level clamping. Includes "none" so an explicit
# disable can be clamped when a provider publishes it as a level. ``ultra`` (the Codex product
# tier) and ``persistent`` (long-running GPT-6.3 Astra mode) are Hermes-internal: no standard
# fixed-effort wire set accepts them verbatim, so every declared fixed-effort set stops at ``max``.
EFFORT_LADDER: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra", "persistent")

#: Widest OpenAI-compatible wire vocabulary (OpenRouter, Nous Portal).
OPENAI_COMPAT_WIRE_EFFORTS: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

#: OpenAI/Codex Responses per model generation (live-verified): ``minimal`` is rejected by
#: both (clamps to low); ``max`` is gpt-5.6 / gpt-6-tier only (legacy = 5.5 and older).
CODEX_GPT56_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "high", "xhigh", "max")
CODEX_LEGACY_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "high", "xhigh")
# GPT-6 Astra is account-gated and its Responses API accepts no disable/minimal
# wire level; callers normalize those requests to ``low`` at the transport boundary.
CODEX_ASTRA_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
ASTRA_MODEL_IDS: frozenset[str] = frozenset({"gpt-6-astra", "gpt-6-astra-900k"})
GPT62_MODEL_IDS: frozenset[str] = frozenset({"gpt-6.2-astra", "gpt-6.2-sol"})
GPT63_ASTRA_MODEL_IDS: frozenset[str] = frozenset({"gpt-6.3-astra"})
#: GPT-6 Sol/Terra/Luna (the 5.6 successors; ``-pro``/``-900k``/dated snapshots share the prefix).
GPT6_TIER_PREFIXES: tuple[str, ...] = ("gpt-6-sol", "gpt-6-luna")
#: GPT-6.1 Sol takes Astra's ``low..max`` ladder (``none`` 400s, live 2026-09-29) without Astra's
#: account gating, so it stays in the static catalogs.
NO_DISABLE_TIER_PREFIXES: tuple[str, ...] = ("gpt-6.1-sol",)
DAYBREAK_MODEL_IDS: frozenset[str] = frozenset(
    {"gpt-daybreak-blue-latest", "gpt-daybreak-blue-latest-900k"}
)

#: xAI Responses — Grok 4.6+ accepts xhigh; older Grok tops out at high.
XAI_GROK46_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh")
XAI_LEGACY_EFFORTS: tuple[str, ...] = ("low", "medium", "high")

#: Actual Computer relays (SGLang/vLLM).
ACTUAL_RELAY_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "high", "max")

#: Moonshot/Kimi K3 (server default high) vs K2-era models. K3 quirks: ``high`` is K3's
#: positional middle AND server default, so ``medium`` rounds to it rather than down to
#: ``low``; ``xhigh`` rounds up to ``max`` (K3's top tier).
KIMI_K3_EFFORTS: tuple[str, ...] = ("low", "high", "max")
KIMI_K2_EFFORTS: tuple[str, ...] = ("low", "medium", "high")
KIMI_K3_OVERRIDES: dict[str, str] = {"medium": "high", "xhigh": "max"}

#: OpenCode "Ox Alpha" (x-preview-f-free): thinking cannot be disabled and the wire accepts
#: exactly low/high/max (medium/none/xhigh 400); xhigh rounds up.
OX_ALPHA_EFFORTS: tuple[str, ...] = ("low", "high", "max")
OX_ALPHA_OVERRIDES: dict[str, str] = {"xhigh": "max"}

#: Tencent TokenHub / Nebius Token Factory / Upstage Solar: plain three-level knobs.
TOKENHUB_EFFORTS: tuple[str, ...] = ("low", "medium", "high")
NEBIUS_EFFORTS: tuple[str, ...] = ("low", "medium", "high")
SOLAR_EFFORTS: tuple[str, ...] = ("low", "medium", "high")

#: GLM-5.2 native knob: exactly ``high`` (its minimum thinking level) and ``max``; GLM-5.3
#: widens it to a graded scale (live-verified, monotonic). ``xhigh`` requests the top tier.
GLM52_EFFORTS: tuple[str, ...] = ("high", "max")
GLM52_OVERRIDES: dict[str, str] = {"xhigh": "max"}
# : GLM-5.3 widens the knob to a graded low/medium/high/max scale — verified : live on
# api.z.ai/api/coding/paas/v4 (issue #91789, 2026-08-21): every : level accepted with monotonic
# reasoning-token scaling (low=4, medium=11, : high=98, max=125 on the probe prompt).
GLM53_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "max")
GLM53_OVERRIDES: dict[str, str] = {"xhigh": "max"}

#: DeepSeek V4 OpenAI-compat endpoint; ``xhigh`` requests the top tier.
DEEPSEEK_V4_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "max")
DEEPSEEK_V4_OVERRIDES: dict[str, str] = {"xhigh": "max"}

#: Qwen 3.8 family on DashScope (千问/百炼 docs, checked 2026-10-06): thinking is ON by default and
#: ``reasoning_effort`` takes exactly ``low``/``medium``/``xhigh`` — ``high`` and ``max`` are
#: documented aliases of ``xhigh``, and ``minimal`` maps onto ``low``. Thinking is switched off
#: with ``extra_body.enable_thinking=false``, so ``none`` IS a level on this route (it is the
#: toggle), which is why the advertised ladder carries it. Never set ``thinking_budget`` alongside:
#: the docs reject the combination outright.
QWEN38_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "xhigh")
QWEN38_OVERRIDES: dict[str, str] = {"minimal": "low", "high": "xhigh", "max": "xhigh"}

#: Qwen 3.7 / 3.6 / 3.5 hybrids on DashScope: hybrid thinking (``enable_thinking`` switches it on
#: and off), but the GRADED knob ships with 3.8 only. Live-verified 2026-10-07 on the token-plan
#: endpoint: ``reasoning_effort: low`` reasons like no knob at all (qwen3.7-max 60 vs 61 reasoning
#: tokens, qwen3.6-flash 599 vs 576) while ``max`` is an HTTP 400 ("'reasoning_effort' must be one
#: of: 'none', 'minimal', 'low', 'medium', 'high', 'xhigh'"). Advertising 3.8's tiers here is the
#: very "the setting does nothing" bug this vocabulary exists to prevent, so the ladder is ``none``
#: (the off switch) plus one "on" level — which the profile deliberately never puts on the wire.
QWEN_TOGGLE_ONLY_EFFORTS: tuple[str, ...] = ("none", "medium")

#: 阿里云直供 GLM on DashScope. Host-scoped on purpose: the vendor's own API publishes narrower
#: sets for the same ids (``GLM52_EFFORTS``), so neither constant may stand in for the other.
#: glm-5.2/5.1/5 document the full OpenAI ladder (live: 300 reasoning tokens at ``low`` vs 398 at
#: ``max``); glm-5.3 takes exactly low/high/max and ALWAYS thinks — ``enable_thinking: false`` is
#: an HTTP 400 ("The value of the enable_thinking parameter is restricted to True", live-verified
#: 2026-10-07).
DASHSCOPE_GLM_EFFORTS: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
DASHSCOPE_GLM53_EFFORTS: tuple[str, ...] = ("low", "high", "max")

#: Levels a wire takes when it also owns the thinking toggle (DeepSeek V4, Qwen 3.8 on DashScope):
#: ``none`` is not an effort, it is ``thinking: disabled`` — but a picker has to offer it as one
#: level or the operator cannot turn thinking off at all.
DEEPSEEK_ROUTE_EFFORTS: tuple[str, ...] = ("none",) + DEEPSEEK_V4_EFFORTS

#: Xiaomi MiMo (``api.xiaomimimo.com``). Probe 2026-11-11 against ``mimo-v2.6-flash``: the wire
#: takes exactly ``none``/``low``/``medium``/``high`` and answers ``minimal`` with HTTP 400
#: ("reasoning_effort must be one of 'none', 'low', 'medium' or 'high'"). ``none`` really is the
#: off switch (2 completion tokens, no reasoning preamble), and an ``extra_body.thinking`` toggle
#: works beside it. Thinking defaults ON when nothing is sent, which is why an ignored toggle reads
#: as "the effort setting does nothing" (#100).
MIMO_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "high")

#: Provider profile names (and their documented aliases) → the levels their wire really accepts.
#: Anything absent keeps the widest OpenAI-compatible vocabulary above: a route we have not
#: verified must not have choices taken away from it, and it clamps again downstream anyway.
_ROUTE_EFFORTS: dict[str, tuple[str, ...]] = {
    "deepseek": DEEPSEEK_ROUTE_EFFORTS,
    "deep-seek": DEEPSEEK_ROUTE_EFFORTS,
    "deepseek-chat": DEEPSEEK_ROUTE_EFFORTS,
    "xiaomi": MIMO_EFFORTS,
    "mimo": MIMO_EFFORTS,
    "xiaomi-mimo": MIMO_EFFORTS,
    "alibaba": QWEN38_EFFORTS,
    "alibaba-cn": QWEN38_EFFORTS,
    "alibaba-cloud": QWEN38_EFFORTS,
    "alibaba-cloud-cn": QWEN38_EFFORTS,
    "alibaba-token-plan": QWEN38_EFFORTS,
    "alibaba-token-plan-cn": QWEN38_EFFORTS,
    "alibaba-coding-plan": QWEN38_EFFORTS,
    "alibaba-coding-plan-cn": QWEN38_EFFORTS,
    "dashscope": QWEN38_EFFORTS,
    "dashscope-cn": QWEN38_EFFORTS,
    "qwen-dashscope": QWEN38_EFFORTS,
    "aliyun": QWEN38_EFFORTS,
}

#: DashScope-hosted routes. The host itself decides nothing about thinking (one endpoint fronts
#: Qwen, DeepSeek, GLM and Kimi with different knobs), but it DOES own which GLM ladder applies —
#: the vendor's own API publishes a narrower one for the same ids — so the host-scoped table below
#: is consulted only for these routes, and vendor-prefixed ids (``qwen/qwen3.8-flash``) are
#: recognised as the family they name.
_DASHSCOPE_ROUTES: frozenset[str] = frozenset({
    "alibaba", "alibaba-cn", "alibaba-cloud", "alibaba-cloud-cn",
    "alibaba-token-plan", "alibaba-token-plan-cn",
    "alibaba-coding-plan", "alibaba-coding-plan-cn",
    "dashscope", "dashscope-cn", "qwen-dashscope", "aliyun",
})

#: Model ids whose OWN wire is narrower than their host's, so the ladder follows the model rather
#: than the host (a DashScope endpoint serves Qwen, DeepSeek and GLM with different ladders).
#: Longest prefix first: ``qwen3.8`` is the only Qwen generation with the graded knob, so it must
#: resolve before the ``qwen3`` catch-all.
_MODEL_ROUTE_EFFORTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("deepseek-v4", DEEPSEEK_ROUTE_EFFORTS),
    ("qwen3.8", QWEN38_EFFORTS),
    ("qwen-3.8", QWEN38_EFFORTS),
    ("qwen3", QWEN_TOGGLE_ONLY_EFFORTS),
    ("qwen-3", QWEN_TOGGLE_ONLY_EFFORTS),
)

#: DashScope-supplied families whose ladder the HOST decides: the same ``glm-5.3`` id takes
#: low/high/max from 阿里云直供 and a different set from the vendor's API, so only a DashScope route
#: may resolve through here. Ordered longest-prefix-first for the same reason as above.
_DASHSCOPE_MODEL_EFFORTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("glm-5.3", DASHSCOPE_GLM53_EFFORTS),
    ("glm-5", DASHSCOPE_GLM_EFFORTS),
)


def route_offered_efforts(provider: Optional[str], model: Optional[str]) -> tuple[str, ...]:
    """The effort levels to OFFER for one (provider, model) route — what a picker should show.

    Distinct from :func:`route_supported_efforts`, which is the ENTRY clamp and stays deliberately
    wide (the CLI/TUI already accept ``xhigh`` on routes that map it with their own overrides; a
    narrower entry clamp would reject choices those surfaces have always taken). This one is for
    advertising: a cockpit renders exactly these, so a level we offer but the wire folds away is
    the bug the operator reports as "the setting does nothing".

    Model first: the same DashScope host serves Qwen (``low``/``medium``/``xhigh`` on 3.8, toggle
    only before it), DeepSeek (``low``..``max``) and GLM (``low``/``high``/``max`` on 5.3, which
    cannot be switched off at all), so the model id — not the host — decides the ladder. Then the
    provider profile name (plus its aliases), then the widest vocabulary, so an unverified route
    never loses choices.
    """
    p = (provider or "").strip().lower()
    raw_model = (model or "").strip().lower()
    m = model_selector_slug(raw_model) if ":" in raw_model else raw_model
    on_dashscope = p in _DASHSCOPE_ROUTES
    # DashScope serves vendor-prefixed ids (``qwen/qwen3.8-flash``); off that host the full id is
    # the only thing we can key on, so the prefix is stripped for DashScope routes alone.
    key = m.rsplit("/", 1)[-1] if (on_dashscope and "/" in m) else m
    if key:
        for prefix, levels in _MODEL_ROUTE_EFFORTS:
            if key.startswith(prefix):
                return levels
    if on_dashscope and key:
        for prefix, levels in _DASHSCOPE_MODEL_EFFORTS:
            if key.startswith(prefix):
                return levels
    return _ROUTE_EFFORTS.get(p, OPENAI_COMPAT_WIRE_EFFORTS)

#: Ollama Cloud /v1/chat/completions: rejects ``minimal`` with HTTP 400.
OLLAMA_CLOUD_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "high", "max")
OLLAMA_CLOUD_OVERRIDES: dict[str, str] = {"xhigh": "max"}

#: Meta Model API (Muse): rejects ``none``.
META_AI_EFFORTS: tuple[str, ...] = ("minimal", "low", "medium", "high", "xhigh")

#: Gemini 4 (``gemini-4-argon``) ``thinkingLevel``: thinking cannot be disabled, ``minimal`` and
#: ``thinkingBudget`` 400 (live on Vertex global, 2026-10-13).
GEMINI4_THINKING_LEVELS: tuple[str, ...] = ("low", "medium", "high")
#: Gemini 4+ models that accept the ``xhigh`` level (Argon and Carbon answer 400 to it), on AI Studio and Vertex.
GEMINI4_XHIGH_MODELS: tuple[str, ...] = ("gemini-4-hydrogen", "gemini-4-neon", "gemini-helium", "gemini-4-helium")


def gemini_top_thinking_level(model: Optional[str], reasoning_config: object, thinking_config: dict) -> dict:
    """``thinking_config`` with ``xhigh`` for the efforts above ``high`` on the models that take it (the shared
    Gemini 4+ mapping stops at ``high``). The gemini and vertex profiles both apply it before shaping the wire."""
    name = bare_gemini_model_id(model).lower()
    effort = str(reasoning_config.get("effort") or "").strip().lower() if isinstance(reasoning_config, dict) else ""
    above_high = effort in EFFORT_LADDER and EFFORT_LADDER.index(effort) >= EFFORT_LADDER.index("xhigh")
    if name.startswith(GEMINI4_XHIGH_MODELS) and above_high and thinking_config.get("thinkingLevel") == "high":
        return {**thinking_config, "thinkingLevel": "xhigh"}
    return thinking_config


def bare_gemini_model_id(model: Optional[str]) -> str:
    """Strip Gemini's own provider prefix from an aggregator-style model id. The native Gemini client puts
    this id in the request URL, so thinking rules keyed on the model must see the same one. Import-light
    (no HTTP stack), for provider plugins that load before the app's HTTP client."""
    name = (model or "").strip()
    for prefix in ("google/", "gemini/"):
        if name.lower().startswith(prefix):
            return name[len(prefix):].strip() or name
    return name


def gemini_thinking_config(model: Optional[str], reasoning_config: object) -> Optional[dict]:
    """Native Gemini ``thinkingConfig`` (camelCase) for a Hermes reasoning config, or ``None`` when the model
    takes no such field or no reasoning config is set. Published for provider plugins on the native Gemini
    wire: the shared effort mapping plus the ``xhigh`` lift, keyed on :func:`bare_gemini_model_id` (the id
    the native client sends); the caller picks the request format."""
    from agent.gemini_model_family import build_gemini_thinking_config

    bare = bare_gemini_model_id(model)
    raw = build_gemini_thinking_config(bare, reasoning_config if isinstance(reasoning_config, dict) else None)
    return gemini_top_thinking_level(bare, reasoning_config, raw) if raw else None


def model_selector_slug(model: Optional[str]) -> str:
    """Canonical model slug from a bare id, a ``vendor/model`` id or an ACP picker id.

    ACP model pickers identify a choice as ``<provider>:<model>`` (``openai-codex:gpt-6.3-astra``);
    callers that pass ``models.current_model_id`` into capability resolution used to get a different
    answer than for the bare model. Strip the colon prefix only when its left side is a known
    provider/alias — the same rule ``hermes_cli.models.parse_model_input`` uses — so ids such as
    ``anthropic/claude-3.5-sonnet:beta`` keep their model suffix. Import-light and lazy: this module
    is imported by ``hermes_cli.models`` itself.
    """
    raw = (model or "").strip().lower()
    slug = raw.rsplit("/", 1)[-1]
    if ":" in slug:
        prefix, rest = slug.split(":", 1)
        if prefix and rest:
            try:
                from hermes_cli.models import _KNOWN_PROVIDER_NAMES
                known = _KNOWN_PROVIDER_NAMES
            except Exception:  # pragma: no cover - only a partial import during bootstrap
                known = {"openai", "openai-api", "openai-codex", "openrouter", "anthropic", "google", "xai", "deepseek"}
            if prefix in known:
                slug = rest.strip().rsplit("/", 1)[-1]
    return slug


def is_astra_model(model: Optional[str]) -> bool:
    """``gpt-6-astra`` or its Hermes-side ``-900k`` picker alias, with or without a ``vendor/`` prefix.
    The single home for the slug set: picker gating, effort vocabulary and the request sanitizer all
    key off it, so a new Astra alias is one edit."""
    return model_selector_slug(model) in ASTRA_MODEL_IDS


def is_gpt62_model(model: Optional[str]) -> bool:
    """A GPT-6.2 wire slug or its Hermes-side ``-900k`` picker alias, with or without ``vendor/``.
    Request-contract checks key off this; pricing keys off the wire slugs in ``GPT62_MODEL_IDS``."""
    return model_selector_slug(model).removesuffix("-900k") in GPT62_MODEL_IDS


def is_gpt63_astra_model(model: Optional[str]) -> bool:
    """``gpt-6.3-astra`` or its Hermes-side ``-900k`` picker alias, with or without ``vendor/``."""
    return model_selector_slug(model).removesuffix("-900k") in GPT63_ASTRA_MODEL_IDS


def model_supports_persistent_reasoning(model: Optional[str]) -> bool:
    """Whether ``model`` supports OpenAI/Codex Persistent reasoning mode."""
    return is_gpt63_astra_model(model)


_PUBLIC_OPENAI_RESPONSES_HOSTS: frozenset[str] = frozenset({
    "api.openai.com", "us.api.openai.com", "eu.api.openai.com",
})


def route_supports_persistent_reasoning(
    provider: Optional[str], model: Optional[str], api_mode: Optional[str] = None,
    base_url: Optional[str] = None,
) -> bool:
    """Whether ``(provider, model, api_mode, base_url)`` accepts Persistent reasoning mode
    (GPT-6.3 Astra on official OpenAI Responses API or Codex OAuth / app-server routes)."""
    if not model_supports_persistent_reasoning(model):
        return False
    mode = (api_mode or "").strip().lower()
    if mode and mode not in {"codex_responses", "codex_app_server", "auto", "hermes", "default"}:
        return False
    from agent.codex_headers import is_official_codex_base_url
    from utils import base_url_hostname

    prov = (provider or "").strip().lower()
    url = str(base_url or "").strip()
    host = base_url_hostname(url).lower() if url else ""
    if prov == "openai-codex":
        return not url or is_official_codex_base_url(url)
    if prov in {"openai", "openai-api"}:
        return not url or host in _PUBLIC_OPENAI_RESPONSES_HOSTS
    if not prov or prov == "custom":
        return bool(url) and (is_official_codex_base_url(url) or host in _PUBLIC_OPENAI_RESPONSES_HOSTS)
    return False


def codex_supported_efforts(model: Optional[str]) -> tuple[str, ...]:
    """Supported effort set for an OpenAI/Codex Responses model."""
    bare = model_selector_slug(model)
    if (
        is_astra_model(model)
        or is_gpt62_model(model)
        or is_gpt63_astra_model(model)
        or bare.startswith(NO_DISABLE_TIER_PREFIXES)
    ):
        return CODEX_ASTRA_EFFORTS
    return (
        CODEX_GPT56_EFFORTS
        if "gpt-5.6" in bare or bare.startswith(GPT6_TIER_PREFIXES) or bare in DAYBREAK_MODEL_IDS
        else CODEX_LEGACY_EFFORTS
    )


def kimi_supported_efforts(model: Optional[str]) -> tuple[str, ...]:
    """Supported effort set for a Moonshot/Kimi slug (bare ``k3``, ``k3-256k``, ``kimi-k3*`` → K3).

    K3 is served as the bare slug ``k3``, plan variants like ``k3-256k``, and the ``kimi-k3*`` aliases; its
    documented set is low/high/max. Everything earlier speaks low/medium/high. Boundary-matched so K2-era
    names (``kimi-k2.6``) never match (detection regex from #76427 by @ruizanthony).
    """
    m = (model or "").strip().lower().split("/")[-1]
    return KIMI_K3_EFFORTS if _KIMI_K3_SLUG_RE.search(m) else KIMI_K2_EFFORTS


def clamp_effort(
    effort: Optional[str], supported: Optional[Sequence[str]], overrides: Optional[dict[str, str]] = None,
) -> Optional[str]:
    """Clamp a requested reasoning effort onto a wire's supported levels.

    ``overrides`` (a declared vendor mapping, e.g. Kimi K3 ``medium → high``) is consulted
    first. Otherwise the request passes through unchanged when it is supported, when the
    supported set is unknown/empty, or when it isn't a recognized ladder level (custom
    providers may use bespoke names). Else the **nearest weaker** supported level is returned
    so a clamp never escalates cost; when nothing weaker exists, the weakest supported level
    (the provider's floor is the closest honest match). Monotonic: a stronger request never
    resolves weaker than a weaker request would.
    """
    requested = str(effort or "").strip().lower()
    if not requested or not supported:
        return effort
    supported_norm = [lvl for lvl in (str(s).strip().lower() for s in supported) if lvl in EFFORT_LADDER]
    if not supported_norm or requested in supported_norm:
        return effort
    if overrides and overrides.get(requested) in supported_norm:
        return overrides[requested]
    if requested not in EFFORT_LADDER:
        return effort
    # "none" disables reasoning — never a degradation target for an enabled ask
    # (clamping "minimal" to "none" would silently switch thinking off).
    candidates = [level for level in supported_norm if level != "none"]
    if not candidates:
        return effort
    requested_idx = EFFORT_LADDER.index(requested)
    below = [level for level in candidates if EFFORT_LADDER.index(level) < requested_idx]
    return max(below, key=EFFORT_LADDER.index) if below else min(candidates, key=EFFORT_LADDER.index)


def _normalize_declared_efforts(raw: Any) -> tuple[str, ...]:
    """Declared levels normalized onto the canonical ladder: lowercase, deduped, order kept.

    Entries outside the wire vocabulary (:data:`OPENAI_COMPAT_WIRE_EFFORTS`) are ignored: a typo, or
    Hermes-internal ``ultra``, must never become a wire level.
    """
    if not isinstance(raw, (list, tuple)):
        return ()
    seen: set[str] = set()
    levels: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        level = item.strip().lower()
        if level in OPENAI_COMPAT_WIRE_EFFORTS and level not in seen:
            seen.add(level)
            levels.append(level)
    return tuple(levels)


def _declared_model_efforts(entry: dict[str, Any], model: str) -> tuple[str, ...]:
    """``models.<model>.reasoning_efforts`` of one normalized provider entry, or ``()``."""
    models = entry.get("models")
    if not isinstance(models, dict):
        return ()
    model_cfg = models.get(model)
    if not isinstance(model_cfg, dict):
        target = model.strip().lower()
        model_cfg = next(
            (cfg for key, cfg in models.items()
             if str(key).strip().lower() == target and isinstance(cfg, dict)),
            None,
        )
    if not isinstance(model_cfg, dict):
        return ()
    return _normalize_declared_efforts(model_cfg.get("reasoning_efforts"))


def effort_declaring_entries(
    provider: Optional[str], base_url: Optional[str], config: Optional[dict[str, Any]] = None,
    compatible: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """The route's provider entries that declare ``reasoning_efforts`` for any model.

    The part of :func:`declared_reasoning_efforts` that does not depend on the model, for a caller
    that asks about many models of one route. *compatible*: ``get_compatible_custom_providers`` of
    the same config, when the caller also asks about many routes.
    """
    from hermes_cli.config import get_compatible_custom_providers, load_config_readonly

    cfg = config if config is not None else load_config_readonly()
    entries = compatible if compatible is not None else get_compatible_custom_providers(cfg)
    if base_url:
        from hermes_cli.config_providers import _entries_for_route

        entries = list(_entries_for_route(base_url, entries, cfg))
    elif provider and provider.strip().lower() != "custom":
        from hermes_cli.providers import custom_provider_aliases

        wanted = custom_provider_aliases(provider, "")
        entries = [
            e for e in entries
            if custom_provider_aliases(str(e.get("name") or ""), str(e.get("provider_key") or "")) & wanted
        ]
    return [
        e for e in entries
        if isinstance(e, dict) and isinstance(models := e.get("models"), dict)
        and any(isinstance(m, dict) and m.get("reasoning_efforts") for m in models.values())
    ]


def declared_reasoning_efforts(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    config: Optional[dict[str, Any]] = None,
    entries: Optional[list[dict[str, Any]]] = None,
) -> tuple[str, ...]:
    """User-declared per-model effort vocabulary from config.yaml, or ``()`` when unset.

    Mirrors ``agent.image_routing._supports_vision_override``: the live route (``base_url``)
    wins, else the named route (``provider``), then ``providers.<name>.models.<model>`` and the
    legacy ``custom_providers[].models.<model>`` are one normalized list. An explicit
    ``reasoning_efforts: [...]`` is the only source here; absent/unreadable config stays ``()``
    so every caller keeps its current behavior. ``config`` is a caller's already-loaded snapshot
    (the picker payload reads config once for every model), ``entries`` its
    :func:`effort_declaring_entries` of this route.
    """
    model = str(model or "").strip()
    if not model:
        return ()
    try:
        for entry in entries if entries is not None else effort_declaring_entries(provider, base_url, config):
            levels = _declared_model_efforts(entry, model)
            if levels:
                return levels
    except Exception:  # an unreadable config must never break a request or a menu
        logging.getLogger(__name__).debug("reasoning_efforts lookup failed for %s", model, exc_info=True)
        return ()
    return ()


def declared_route_efforts(
    provider: Optional[str], model: Optional[str], base_url: Optional[str] = None,
    config: Optional[dict[str, Any]] = None, entries: Optional[list[dict[str, Any]]] = None,
) -> tuple[str, ...]:
    """The user's per-model ``reasoning_efforts`` as a wire set, or ``()`` when undeclared.

    ``none`` is the Thinking-off switch, not a template level: the server handles it before the
    template sees an effort, so a declaration that omits it still lets the user turn thinking off.
    """
    declared = declared_reasoning_efforts(provider, model, base_url, config, entries)
    return declared if not declared or "none" in declared else ("none", *declared)


def explicit_route_efforts(
    provider: Optional[str], model: Optional[str], base_url: Optional[str] = None,
    config: Optional[dict[str, Any]] = None, entries: Optional[list[dict[str, Any]]] = None,
) -> tuple[str, ...]:
    """The levels a route's model EXPLICITLY declares: the user's per-model ``reasoning_efforts``,
    else the managed local catalog's chat-template list; ``()`` when neither names any (the route
    then takes the generic vocabulary). The entry clamp and the Desktop/``/reasoning`` level menus
    read this one answer, so a menu never offers a level the wire would remap."""
    declared = declared_route_efforts(provider, model, base_url, config, entries)
    if declared:
        return declared
    from hermes_cli.local_runtime.capabilities import managed_reasoning_efforts
    local = managed_reasoning_efforts(provider or "", base_url or "", model or "")
    # llama-server turns thinking off for ``none`` itself, so a chat template never sees that level.
    return ("none", *local) if local else ()


def offered_effort_levels(
    provider: Optional[str], model: Optional[str], base_url: Optional[str] = None,
    api_mode: Optional[str] = None,
) -> tuple[str, ...]:
    """Levels ``/reasoning`` offers for the route: ``none`` plus the model's explicitly declared
    levels (:func:`explicit_route_efforts`), else ``none`` plus the full ladder."""
    from hermes_constants import VALID_REASONING_EFFORTS
    try:
        explicit = explicit_route_efforts(provider, model, base_url)
    except Exception:  # a menu must never break on a catalog read
        logging.getLogger(__name__).debug("explicit efforts lookup failed for %s", model, exc_info=True)
        explicit = ()
    from hermes_cli.reasoning_persistent import filter_persistent
    levels = (lv for lv in VALID_REASONING_EFFORTS if not explicit or lv in explicit)
    return ("none", *filter_persistent(levels, provider, model, base_url, api_mode))


def route_supported_efforts(
    provider: Optional[str], model: Optional[str], api_mode: Optional[str] = None,
    base_url: Optional[str] = None,
) -> tuple[str, ...]:
    """Levels the (provider, model) route's ENTRY clamp accepts: a user-declared per-model
    ``reasoning_efforts`` list, else the Codex/OpenAI Responses set per model generation, the
    levels a managed local model's chat template accepts, else the widest OpenAI-compatible
    vocabulary (narrower providers clamp again downstream, never upward). On the Codex app-server
    runtime ``ultra`` is codex's own harness mode, accepted wherever the model's ladder reaches
    ``max`` (codex runs it at ``max``; a model without ``max`` rejects it), so it is sent verbatim
    there."""
    if (provider or "").strip().lower() == "openai-codex":
        supported = codex_supported_efforts(model)
        extras: tuple[str, ...] = ()
        if api_mode == "codex_app_server" and "max" in supported:
            extras += ("ultra",)
        if route_supports_persistent_reasoning(provider, model, api_mode, base_url):
            extras += ("persistent",)
        return (*supported, *extras) if extras else supported
    explicit = explicit_route_efforts(provider, model, base_url)
    if explicit:
        return explicit
    if route_supports_persistent_reasoning(provider, model, api_mode, base_url):
        return (*codex_supported_efforts(model), "persistent")
    return OPENAI_COMPAT_WIRE_EFFORTS


def chat_endpoint_efforts(model: Optional[str], base_url: Optional[str]) -> tuple[str, ...]:
    """Levels an OpenAI-compatible chat request to ``base_url`` may carry for ``model``. The endpoint
    decides, whatever provider name the route carries: the managed local server answers with the
    levels the model's chat template accepts, every other endpoint with the OpenAI-compatible set."""
    return route_supported_efforts("custom", model, "chat_completions", base_url)


def route_effort_overrides(
    provider: Optional[str], model: Optional[str], base_url: Optional[str] = None,
) -> Optional[dict[str, str]]:
    """The route's own answer for a level it lacks, consulted before the nearest weaker level: a
    managed local model whose catalog entry names one. None for every other route."""
    from hermes_cli.local_runtime.capabilities import managed_reasoning_effort_overrides
    return managed_reasoning_effort_overrides(provider or "", base_url or "", model or "")


def route_effort(
    effort: Optional[str], provider: Optional[str], model: Optional[str], api_mode: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Optional[str]:
    """The level the (provider, model) route is sent for a requested one."""
    return clamp_effort(effort, route_supported_efforts(provider, model, api_mode, base_url),
                        route_effort_overrides(provider, model, base_url))


# The accepted-level list llama-server's chat-template check names ('reasoning_effort "medium" is
# not supported by the chat template, supported levels: low, high, xhigh', #164122): the levels the
# template renders distinctly. Closed-set enum wordings ("must be one of") keep the route default.
_REJECTION_LEVEL_LIST_RE = re.compile(r"\bsupported levels?\s*:\s*([\w ,-]+)")  # never "unsupported levels:"
# vLLM's structured form: the error body carries ``"supported": ["none", "low", ...]`` (#165192). Only a
# quoted key (escaped when the body is nested in a message string): prose such as "values not
# supported: ['max']" names the REFUSED levels.
_REJECTION_SUPPORTED_FIELD_RE = re.compile(r"""\\?['"]supported\\?['"]\s*:\s*\[([^\]]*)\]""")


def rejection_listed_efforts(error_msg: str) -> tuple[str, ...]:
    """Ladder levels a reasoning-level rejection lists as accepted (message order); empty if none."""
    text = (error_msg or "").lower()
    match = _REJECTION_LEVEL_LIST_RE.search(text) or _REJECTION_SUPPORTED_FIELD_RE.search(text)
    words = re.findall(r"[\w-]+", match.group(1)) if match else ()  # whole tokens: no "low" from "low-latency"
    return tuple(dict.fromkeys(w for w in words if w in EFFORT_LADDER))


def clamp_config_to_levels(cfg: Optional[dict], levels: Optional[Sequence[str]]) -> Optional[dict]:
    """``cfg`` with an enabled effort clamped onto the levels a route said it accepts (unchanged when
    no levels are known, the config is a disable, or the effort is already accepted)."""
    effort = requested_effort(cfg)
    if cfg is None or not effort or effort == "none":
        return cfg
    clamped = clamp_effort(effort, levels)
    return cfg if clamped == effort else {**cfg, "effort": clamped}


def effort_display_label(
    effort: Optional[str], provider: Optional[str] = None, model: Optional[str] = None,
    api_mode: Optional[str] = None, base_url: Optional[str] = None,
) -> str:
    """Picker / ``/reasoning`` status label for a ladder level: the level itself when the route sends
    it verbatim, else ``"<level> (sends <clamped> on this route)"`` so a Hermes-internal step such as
    ``ultra`` (#61634) is never presented as a distinct wire level the route does not have."""
    requested = str(effort or "").strip().lower()
    clamped = route_effort(requested, provider, model, api_mode, base_url)
    if requested == "persistent" and clamped != requested:
        return persistent_status_label(_ordinary_effort_sent(provider, model, api_mode, base_url))
    return requested if not requested or clamped == requested else f"{requested} (sends {clamped} on this route)"


def persistent_status_label(wire: Optional[str]) -> str:
    """How a status line names a chat's Persistent selection when *wire* is the level its route is sent."""
    return "persistent" if wire == "persistent" else f"persistent (sends {wire or 'the default effort'} on this route)"


def _ordinary_effort_sent(
    provider: Optional[str], model: Optional[str], api_mode: Optional[str] = None, base_url: Optional[str] = None,
) -> str:
    """What a route that does not offer ``persistent`` is sent for a chat that selected it: the chat's
    ordinary effort (:func:`hermes_cli.reasoning_persistent.ordinary_reasoning_config`) as the route
    takes it, ``none`` with thinking off. When that effort is unset (the profile names none, or names
    ``persistent`` itself): the provider profile's default, else ``medium`` on a Responses route, which
    is what such a request carries for an unset effort; ``""`` only where the route's own default is not
    known here (the Codex app-server runtime, a chat-completions provider). Never the route's strongest
    level."""
    from agent.codex_persistent_turn import ordinary_reasoning
    ordinary = ordinary_reasoning(model)
    if isinstance(ordinary, dict) and ordinary.get("enabled") is False:
        return "none"
    level = requested_effort(ordinary) or _profile_default_effort(provider, model)
    mode = (api_mode or "").strip().lower()
    if not level and (mode == "codex_responses" or (
            mode in {"", "auto", "hermes", "default"} and (provider or "").strip().lower() == "openai-codex")):
        level = "medium"  # ``transports.codex._resolve_reasoning`` for an unset effort
    return str(route_effort(level, provider, model, api_mode, base_url) or "") if level else ""


def session_effort_wire(
    effort: Optional[str], provider: Optional[str], model: Optional[str], api_mode: Optional[str] = None,
    base_url: Optional[str] = None,
) -> str:
    """``session.info.reasoning_effort_wire``: the level the route sends for the session's effort.
    An unset effort is the provider profile's default (``unset_reasoning_default``; custom: medium);
    it reports only a real clamp of that default (a model declaring only low/high sends ``low``), so
    the pill never claims Medium for it. Unset and verbatim stays ``""``, and Thinking off sends none."""
    if effort == "none":
        return ""
    if effort == "persistent" and route_effort(effort, provider, model, api_mode, base_url) != effort:
        return _ordinary_effort_sent(provider, model, api_mode, base_url)
    if effort:
        return str(route_effort(effort, provider, model, api_mode, base_url) or "")
    default = _profile_default_effort(provider, model)
    sent = route_effort(default, provider, model, api_mode, base_url) if default else None
    return sent if sent and sent != default else ""


def _profile_default_effort(provider: Optional[str], model: Optional[str]) -> Optional[str]:
    """The effort the provider profile sends for an unset one, or None when it sends none."""
    try:
        from providers import get_provider_profile
        profile = get_provider_profile(str(provider or ""))
        default = profile.default_reasoning_config(model) if profile is not None else None
    except Exception:  # session info must never break on a profile read
        logging.getLogger(__name__).debug("default effort lookup failed for %s", provider, exc_info=True)
        return None
    return requested_effort(default)


def requested_effort(reasoning_config: Optional[dict]) -> Optional[str]:
    """The user's explicit effort, or None (absent/malformed config, no effort, or reasoning
    disabled) — callers then omit the wire field."""
    if not isinstance(reasoning_config, dict) or reasoning_config.get("enabled") is False:
        return None
    return str(reasoning_config.get("effort") or "").strip().lower() or None


_OFF_REASONING_TOKENS = frozenset({"none", "false", "disabled", "off", "no", "0"})


def explicit_off_reasoning(reasoning_config: Optional[dict]) -> bool:
    """True when a reasoning config asks for thinking OFF, in any spelling Hermes accepts.

    ``enabled`` is the toggle, but operators write the off state in more than one shape: the
    folded form of ``auxiliary.<task>.reasoning_effort: none`` is ``{"enabled": False}``, while a
    hand-written ``extra_body.reasoning.effort: none`` carries no toggle at all, and YAML/JSON
    configs produce ``"false"``/``"off"`` strings. To a route whose profile defaults thinking ON
    (DashScope's ``enable_thinking``, DeepSeek's ``thinking``) those all mean the same thing, and
    reading only the boolean spelling ships the contradiction: an explicit-off config beside an
    explicit-on wire field, with the ON one winning (#52).
    """
    if not isinstance(reasoning_config, dict):
        return False
    if "enabled" in reasoning_config:
        value = reasoning_config.get("enabled")
        if isinstance(value, str):
            if value.strip().lower() not in _OFF_REASONING_TOKENS:
                return False          # an explicitly truthy toggle ("true") wins over any effort
            return True
        if value is not False and value != 0:
            return False
        return True
    for key in ("effort", "level", "thinking_effort"):
        value = reasoning_config.get(key)
        if isinstance(value, str) and value.strip().lower() in _OFF_REASONING_TOKENS:
            return True
    return False


def thinking_off_wire_overrides(extra_body: dict) -> dict:
    """Wire fields that must flip to OFF, for thinking controls already in ``extra_body``.

    The merge seam needs this when the caller/task said "thinking off" but the profile had been
    projected from a config that said nothing: the profile then emitted its route DEFAULT, and for
    DashScope (``enable_thinking``) and DeepSeek (``thinking``) that default is ON — the request
    shipped the operator's off beside the route's on, and the route obeys the on (#52).

    Only keys already on the wire are rewritten, so this can never invent a control the endpoint
    would reject; ``preserve_thinking`` is dropped because it only means something while thinking
    is on. Values already off pass through untouched.
    """
    overrides: dict[str, Any] = {}
    for key, value in (extra_body or {}).items():
        lower = str(key).strip().lower()
        if lower == "enable_thinking":
            if value is not False:
                overrides[key] = False
        elif lower == "thinking" and isinstance(value, dict):
            if str(value.get("type") or "").strip().lower() != "disabled":
                overrides[key] = {**value, "type": "disabled"}
        elif lower == "reasoning" and isinstance(value, dict):
            if value.get("enabled") is not False:
                overrides[key] = {**value, "enabled": False}
    if overrides:
        for key in list((extra_body or {})):
            if str(key).strip().lower() in {"preserve_thinking", "clear_thinking"}:
                overrides[key] = None          # removed by the caller
    return overrides


def tokenhub_effort(requested: Optional[str]) -> str:
    """TokenHub's top-level ``reasoning_effort``: ``high`` when no level was chosen, else the
    request clamped to low/medium/high. Shared by the tencent-tokenhub profile and the host-based
    branch base_url-only agents take; callers handle thinking-off themselves."""
    return "high" if requested is None else (clamp_effort(requested, TOKENHUB_EFFORTS) or "high")


def generic_nested_reasoning(reasoning_config: Optional[dict]) -> dict:
    """The OpenAI-compatible ``extra_body`` fallback for a route whose profile declares no
    reasoning shape: ``{}`` with no config, ``{"reasoning": {"enabled": False}}`` when disabled,
    else ``{"reasoning": {"enabled": True, "effort": <effort or medium>}}``. Used by auxiliary
    calls, and by a profile hook that wants that fallback (``handles_reasoning`` skips it for any
    profile overriding ``build_api_kwargs_extras``)."""
    if not reasoning_config or not isinstance(reasoning_config, dict):
        return {}
    if reasoning_config.get("enabled") is False:
        return {"reasoning": {"enabled": False}}
    return {"reasoning": {"enabled": True, "effort": reasoning_config.get("effort") or "medium"}}


def clamp_reasoning_config(
    reasoning_config: Optional[dict], supported: Sequence[str] = OPENAI_COMPAT_WIRE_EFFORTS,
    overrides: Optional[dict[str, str]] = None,
) -> Optional[dict]:
    """Return ``reasoning_config`` with its ``effort`` clamped onto ``supported`` (non-dicts and
    configs without an effort pass through untouched), ``overrides`` first as in ``clamp_effort``.

    The entry clamp for an OpenAI-compatible chat-completions request builder: Hermes-internal
    ``ultra`` never reaches a wire (#89503 main transport, #112010 aux/MoA), while provider
    profiles with narrower vocabularies clamp again downstream. Unset stays unset.
    """
    if not isinstance(reasoning_config, dict):
        return reasoning_config
    effort = str(reasoning_config.get("effort") or "").strip().lower()
    clamped = clamp_effort(effort, supported, overrides) if effort else effort
    return {**reasoning_config, "effort": clamped} if clamped != effort else reasoning_config


def clamp_chat_reasoning(reasoning_config: Optional[dict], model: Optional[str], base_url: Optional[str]) -> Optional[dict]:
    """``reasoning_config`` as an OpenAI-compatible chat request to ``base_url`` may carry it for
    ``model``: the entry clamp of the main transport and of auxiliary calls."""
    return clamp_reasoning_config(reasoning_config, chat_endpoint_efforts(model, base_url),
                                  route_effort_overrides("custom", model, base_url))


def thinking_toggle_extras(
    reasoning_config: Optional[dict],
    efforts: Sequence[str],
    overrides: Optional[dict[str, str]] = None,
    *,
    always_emit_toggle: bool = False,
) -> tuple[dict, dict]:
    """Translate a reasoning config onto the Moonshot/DeepSeek chat_completions wire:
    ``extra_body.thinking`` toggle and top-level ``reasoning_effort``.

    Moonshot 400s when both are sent, so by default the effort (when it lands in
    ``efforts``) replaces the toggle. DeepSeek instead requires the toggle on every
    request (an omitted toggle defaults thinking on and then demands
    ``reasoning_content`` echoes), hence ``always_emit_toggle``. A requested effort of
    ``none`` is not a level on these wires; it falls back to the plain toggle.
    """
    if isinstance(reasoning_config, dict) and reasoning_config.get("enabled") is False:
        return {"thinking": {"type": "disabled"}}, {}
    effort = requested_effort(reasoning_config)
    clamped = clamp_effort(None if effort == "none" else effort, efforts, overrides)
    if clamped in efforts:
        return ({"thinking": {"type": "enabled"}} if always_emit_toggle else {}), {"reasoning_effort": clamped}
    return {"thinking": {"type": "enabled"}}, {}


# DashScope documents ``preserve_thinking`` (Qwen3.6+ and the Kimi K2.6/K2.7 it hosts) and a
# top-level ``clear_thinking`` (its GLM-5.x) as the switches that make the server KEEP replayed
# prior-turn ``reasoning_content``; without them the replay is accepted and dropped.
# https://www.alibabacloud.com/help/en/model-studio/deep-thinking
_DASHSCOPE_PRESERVE_MODELS = ("qwen3.6", "qwen3.7", "qwen3.8", "kimi-k2.6", "kimi-k2.7")


def dashscope_preserve_thinking_extras(model: Optional[str]) -> dict:
    """``extra_body`` keys that keep replayed reasoning on a DashScope-hosted model, else ``{}``."""
    m = (model or "").strip().lower()
    if any(token in m for token in _DASHSCOPE_PRESERVE_MODELS):
        return {"preserve_thinking": True}
    if m.startswith("glm-5"):
        return {"clear_thinking": False}
    return {}


class _DashScopeThinking(NamedTuple):
    """What one DashScope-served family's thinking wire accepts."""

    efforts: Optional[tuple[str, ...]]  # None → the toggle IS the contract (Qwen 3.7/3.6/3.5)
    overrides: Optional[dict[str, str]] = None
    thinking_only: bool = False  # no off switch: ``enable_thinking: false`` is an HTTP 400


#: Model prefix → thinking contract, longest prefix first. One DashScope OpenAI-compatible endpoint
#: fronts several vendors whose knobs genuinely differ, so this is keyed by MODEL (``qwen3.8``
#: ahead of the ``qwen3`` catch-all, ``glm-5.3`` ahead of ``glm-5``). A family absent here gets NO
#: parameter at all: an unwarranted ``enable_thinking: false`` 400s on the thinking-only ids we have
#: not enumerated, and inventing an effort a family does not read is the silent no-op (an operator
#: picking a level that changes nothing) this module exists to prevent. Families deliberately left
#: out because their contract differs by SUPPLIER, not just by name — 阿里直供 kimi-k3 documents
#: low/high/max while 月之暗面直供 kimi-k3 documents ``max`` alone, MiniMax uses
#: ``thinking: adaptive|disabled`` instead of these two parameters, and Stepfun defaults to OFF —
#: get no parameter at all rather than a guess that could 400.
_DASHSCOPE_THINKING: tuple[tuple[str, _DashScopeThinking], ...] = (
    ("deepseek-v4", _DashScopeThinking(DEEPSEEK_V4_EFFORTS, DEEPSEEK_V4_OVERRIDES)),
    ("qwen3.8", _DashScopeThinking(QWEN38_EFFORTS, QWEN38_OVERRIDES)),
    ("qwen-3.8", _DashScopeThinking(QWEN38_EFFORTS, QWEN38_OVERRIDES)),
    ("qwen3", _DashScopeThinking(None)),
    ("qwen-3", _DashScopeThinking(None)),
    ("glm-5.3", _DashScopeThinking(DASHSCOPE_GLM53_EFFORTS, thinking_only=True)),
    ("glm-5", _DashScopeThinking(DASHSCOPE_GLM_EFFORTS)),
)


def dashscope_model_thinking(model: Optional[str]) -> Optional[_DashScopeThinking]:
    """Thinking contract for a DashScope-served model id, or None for a family we have not verified."""
    m = (model or "").strip().lower()
    if "/" in m:  # vendor-prefixed ids (``qwen/qwen3.8-flash``)
        m = m.rsplit("/", 1)[-1]
    for prefix, spec in _DASHSCOPE_THINKING:
        if m.startswith(prefix):
            return spec
    return None


def dashscope_thinking_extras(reasoning_config: Optional[dict], model: Optional[str]) -> dict[str, Any]:
    """Translate a reasoning config onto DashScope's ``extra_body`` thinking parameters.

    The knob translation (``_dashscope_thinking_wire``) is the fork's; on top of it upstream's
    ``preserve_thinking`` switch is merged in, because the server silently DROPS replayed
    prior-turn ``reasoning_content`` without it. The two are orthogonal: the knob says how hard to
    think this turn, the switch says whether the earlier turns' thinking is readable at all.
    Upstream owns the model list, so the merge can never add the parameter to a family upstream
    has not verified.

    Two deviations from upstream, both deliberate:

    * when THIS turn explicitly turns thinking off we do not ask the server to preserve historical
      thinking — the request would contradict itself, and upstream never exercises the combination
      (its profile emits no ``enable_thinking`` at all);
    * we carry ONLY ``preserve_thinking``, never upstream's sibling ``clear_thinking: false``,
      which is already the server's documented default on the GLM family (``false`` = retain), so
      sending it changes nothing — while its support list (glm-5.2/5.1/5/4.7) excludes glm-5.3,
      which upstream's ``glm-5`` prefix matches anyway. An inert key is not worth a
      rejected-parameter risk.
    """
    extras = _dashscope_thinking_wire(reasoning_config, model)
    preserve = dashscope_preserve_thinking_extras(model)
    if extras.get("enable_thinking") is not False and preserve.get("preserve_thinking"):
        extras["preserve_thinking"] = True
    return extras


def _dashscope_thinking_wire(reasoning_config: Optional[dict], model: Optional[str]) -> dict[str, Any]:
    """The fork's per-family knob translation for DashScope's ``extra_body``.

    ``enable_thinking`` is the only real off switch and ``reasoning_effort`` carries the grade,
    clamped onto what the family's wire takes; ``thinking_budget`` is mutually exclusive with
    ``reasoning_effort`` and is never emitted. Two per-family rules live here:

    * a toggle-only family (Qwen 3.7/3.6/3.5) never sees an effort — its wire has none — so the
      picker's "on" level resolves to a bare ``enable_thinking: true``;
    * a thinking-only family (glm-5.3) never sees ``false`` (HTTP 400). An "off" ask lands on its
      lightest level, the closest honest match: live, glm-5.3 at ``low`` returns zero reasoning
      tokens.

    Shared by every DashScope profile (``alibaba``, its token-plan/coding-plan tiers), which is why
    it lives here next to the ladders it clamps onto rather than in one of them.
    """
    spec = dashscope_model_thinking(model)
    if spec is None:
        return {}
    disabled = isinstance(reasoning_config, dict) and reasoning_config.get("enabled") is False
    ask = requested_effort(reasoning_config)
    extras: dict[str, Any] = {"enable_thinking": True}
    if spec.thinking_only:
        efforts = spec.efforts or ()
        if disabled or ask == "none":
            ask = "low"
        clamped = clamp_effort(ask, efforts, spec.overrides)
        if clamped in efforts:
            extras["reasoning_effort"] = clamped
        return extras
    if disabled:
        return {"enable_thinking": False}
    if spec.efforts is None:  # toggle-only family: the picked "on" level rides nothing
        return extras
    clamped = clamp_effort(None if ask == "none" else ask, spec.efforts, spec.overrides)
    if clamped in spec.efforts and clamped != "none":
        extras["reasoning_effort"] = clamped
    return extras


def ox_alpha_reasoning_extras(reasoning_config: Optional[dict], model: Optional[str]) -> tuple[dict, dict]:
    """Ox Alpha (``x-preview-f-free``) ``reasoning_effort`` translation for the
    opencode-zen profile (low/high/max only; anything else 400s)."""
    if (model or "").strip().rsplit("/", 1)[-1].lower() != "x-preview-f-free":
        return {}, {}
    effort = requested_effort(reasoning_config)
    clamped = clamp_effort(None if effort == "none" else effort, OX_ALPHA_EFFORTS, OX_ALPHA_OVERRIDES)
    return ({}, {"reasoning_effort": clamped}) if clamped in OX_ALPHA_EFFORTS else ({}, {})
