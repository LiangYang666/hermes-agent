"""Issue #190: reasoning effort must align by model, provider and route, with an explicit source."""
import json

from agent.reasoning_effort import (
    is_gpt63_astra_model, model_selector_slug, offered_effort_levels,
    route_supports_persistent_reasoning,
)
from agent.reasoning_defaults import load_route_defaults, lookup_route_default
from hermes_constants import resolve_reasoning_config_with_source


def _write(tmp_path, rows):
    from agent.reasoning_defaults import DEFAULTS_FILENAME
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / DEFAULTS_FILENAME).write_text(json.dumps({"version": 1, "defaults": rows}))
    return tmp_path


def test_picker_ids_normalize_before_model_capability_lookup():
    assert model_selector_slug("openai-codex:gpt-6.3-astra") == "gpt-6.3-astra"
    assert model_selector_slug("openai-codex:gpt-6.3-astra-900k") == "gpt-6.3-astra-900k"
    assert is_gpt63_astra_model("openai-codex:gpt-6.3-astra")
    assert route_supports_persistent_reasoning(
        "openai-codex", "openai-codex:gpt-6.3-astra", "codex_responses", None)
    # A prefixed picker id reaches the same model capability list as its bare spelling.
    assert offered_effort_levels("openai-codex", "openai-codex:gpt-6.3-astra",
                                 None, "codex_responses") == offered_effort_levels(
        "openai-codex", "gpt-6.3-astra", None, "codex_responses")


def test_saved_default_is_route_and_model_family_scoped(tmp_path):
    home = _write(tmp_path, [{
        "provider": "openai-codex", "model": "gpt-6.3-astra",
        "api_mode": "codex_responses", "base_url": "https://chatgpt.com/backend-api/codex",
        "effort": "high",
    }])
    assert load_route_defaults(home) == [{
        "provider": "openai-codex", "model": "gpt-6.3-astra",
        "api_mode": "codex_responses", "base_url": "https://chatgpt.com/backend-api/codex/".rstrip("/"),
        "effort": "high",
    }]
    cfg = {"agent": {"reasoning_effort": "medium"}, "model": {"provider": "openai-codex"}}
    # The long-context picker alias resolves to the same base-model default on the same route.
    config, source = resolve_reasoning_config_with_source(
        cfg, "gpt-6.3-astra-900k", provider="openai-codex", home=home,
        base_url="https://chatgpt.com/backend-api/codex", api_mode="codex_responses")
    assert config and config.get("effort") == "high" and source == "model-default"
    # Same model on another endpoint/provider does not borrow that route's default.
    config, source = resolve_reasoning_config_with_source(
        cfg, "gpt-6.3-astra", provider="openai-codex", home=home,
        base_url="https://api.openai.com/v1", api_mode="responses")
    assert config and config.get("effort") == "medium" and source == "profile"
    # Unknown endpoint fails closed rather than applying a default for a route we cannot prove.
    assert lookup_route_default("gpt-6.3-astra", provider="openai-codex", base_url="",
                                api_mode="codex_responses", home=home) is None


def test_precedence_is_override_then_model_default_then_profile(tmp_path):
    home = _write(tmp_path, [{
        "provider": "openai-codex", "model": "gpt-6.3-astra",
        "effort": "high",
    }])
    cfg = {
        "agent": {"reasoning_effort": "low", "reasoning_overrides": {"gpt-6.3-astra": "minimal"}},
        "model": {"provider": "openai-codex"},
    }
    config, source = resolve_reasoning_config_with_source(
        cfg, "openai-codex:gpt-6.3-astra", provider="openai-codex", home=home)
    assert config and config.get("effort") == "minimal" and source == "override"
    cfg["agent"].pop("reasoning_overrides")
    config, source = resolve_reasoning_config_with_source(
        cfg, "openai-codex:gpt-6.3-astra", provider="openai-codex", home=home)
    assert config and config.get("effort") == "high" and source == "model-default"
    assert resolve_reasoning_config_with_source(
        {"agent": {}, "model": {"provider": "openai-codex"}}, "gpt-6.3-astra",
        provider="openai-codex", home=_write(tmp_path / "empty", []),
    ) == (None, "unset")


def test_config_options_projects_source_and_gates_persistent(monkeypatch):
    from acp_adapter.gateway_session_meta import config_options
    from acp_adapter.modes import DEFAULT_MODE
    import hermes_cli.reasoning_persistent as rp
    import agent.codex_service_tiers as cst

    monkeypatch.setattr(cst, "persistent_budget_for_route", lambda *a, **k: None)
    info = {
        "model": "gpt-6.3-astra", "provider": "openai-codex", "reasoning_effort": "high",
        "reasoning_profile": {
            "global": "medium", "overrides": {},
            "routeDefaults": [{
                "provider": "openai-codex", "model": "gpt-6.3-astra",
                "api_mode": "", "base_url": "", "effort": "high",
            }],
        },
    }
    monkeypatch.setattr(rp, "persistent_available", lambda *a, **k: False)
    option = next(o for o in config_options(None, info, DEFAULT_MODE) if o.category == "thought_level")
    meta = option.field_meta["hermes"]["reasoning"]
    assert meta["inherited"] == "high" and meta["inheritedSource"] == "model-default"
    assert meta["provider"] == "openai-codex" and meta["model"] == "gpt-6.3-astra"
    assert meta["persistent"]["eligible"] is False
    assert "persistent" not in [c.value for c in option.options]

    monkeypatch.setattr(rp, "persistent_available", lambda *a, **k: True)
    option = next(o for o in config_options(None, info, DEFAULT_MODE) if o.category == "thought_level")
    meta = option.field_meta["hermes"]["reasoning"]
    assert meta["persistent"]["eligible"] is True
    assert "persistent" in [c.value for c in option.options]
