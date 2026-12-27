"""Unit tests for the DeepSeek provider profile's thinking-mode wiring.

DeepSeek V4 expects every request to carry an explicit ``extra_body.thinking``
parameter.  Omitting it makes the server default to thinking-mode ON, which
then enforces the ``reasoning_content``-must-be-echoed-back contract on
subsequent turns and breaks the conversation with HTTP 400 (#15700, #17212,
#17825).

These tests pin the profile's wire-shape contract so DeepSeek requests stay
correctly shaped without going live.
"""

from __future__ import annotations

import pytest


@pytest.fixture
def deepseek_profile():
    """Resolve the registered DeepSeek profile.

    Going through ``providers.get_provider_profile`` keeps the test honest —
    if someone later replaces the registered class with a plain
    ``ProviderProfile``, every assertion below collapses.
    """
    # ``model_tools`` triggers plugin discovery on import, which is what
    # registers the DeepSeek profile in the global provider registry.
    import model_tools
    import providers

    profile = providers.get_provider_profile("deepseek")
    assert profile is not None, "deepseek provider profile must be registered"
    return profile


class TestDeepSeekThinkingWireShape:
    """``build_api_kwargs_extras`` produces DeepSeek's exact wire format."""

    @pytest.mark.parametrize("effort", ["low", "medium", "high"])
    def test_standard_efforts_pass_through(self, deepseek_profile, effort):
        _, top_level = deepseek_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": effort},
            model="deepseek-v4-pro",
        )
        assert top_level == {"reasoning_effort": effort}

    @pytest.mark.parametrize("effort", ["xhigh", "max", "  Max  "])
    def test_xhigh_and_max_normalize_to_max(self, deepseek_profile, effort):
        _, top_level = deepseek_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": effort},
            model="deepseek-v4-pro",
        )
        assert top_level == {"reasoning_effort": "max"}

    @pytest.mark.parametrize(
        "reasoning_config",
        [
            {"effort": "none"},
            {"effort": "false"},
            {"effort": "disabled"},
            {"effort": "NONE"},
            {"enabled": True, "effort": "none"},
        ],
    )
    def test_effort_none_without_enabled_false_sends_disabled(
        self, deepseek_profile, reasoning_config
    ):
        """UI/CLI ``none`` can arrive as ``{effort: "none"}`` without ``enabled: False``.

        ``_session_info`` / ``_cfg_get_reasoning`` already report that as Off, but
        the plugin used to fall through to ``thinking: enabled`` (#107238).
        """
        extra_body, top_level = deepseek_profile.build_api_kwargs_extras(
            reasoning_config=reasoning_config,
            model="deepseek-v4.1-flash-expires-on-0910",
        )
        assert extra_body == {"thinking": {"type": "disabled"}}
        assert top_level == {}

    def test_disabled_ignores_effort_field(self, deepseek_profile):
        """Effort silently dropped when thinking is off."""
        _, top_level = deepseek_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False, "effort": "high"},
            model="deepseek-v4-pro",
        )
        assert top_level == {}

    def test_unknown_effort_omits_top_level(self, deepseek_profile):
        """Garbage effort → omit reasoning_effort so DeepSeek applies its default."""
        _, top_level = deepseek_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "garbage"},
            model="deepseek-v4-pro",
        )
        assert top_level == {}

    def test_empty_effort_omits_top_level(self, deepseek_profile):
        _, top_level = deepseek_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": ""},
            model="deepseek-v4-pro",
        )
        assert top_level == {}


class TestDeepSeekModelGating:
    """V4 family gets thinking; V3 / unknown stay untouched."""

    @pytest.mark.parametrize(
        "model",
        [
            "deepseek-v4-pro",
            "deepseek-v4-flash",
            "deepseek-v4-future-variant",
            "DEEPSEEK-V4-PRO",  # case-insensitive
            # Version-less canonical ids (2026-09 Flash refresh) carry the
            # same thinking-mode contract but no v<N> marker.
            "deepseek-flash",
            "DEEPSEEK-FLASH",  # case-insensitive
        ],
    )
    def test_thinking_capable_models_emit_thinking(self, deepseek_profile, model):
        extra_body, _ = deepseek_profile.build_api_kwargs_extras(
            reasoning_config=None, model=model
        )
        assert extra_body == {"thinking": {"type": "enabled"}}

    @pytest.mark.parametrize(
        "model",
        [
            "deepseek-v3-0324",      # explicit V3
            "deepseek-v3.1",         # V3 minor revisions
            "",                       # bare/unknown
            None,                     # missing
            "deepseek-unknown",      # unrecognized
        ],
    )
    def test_non_thinking_models_emit_nothing(self, deepseek_profile, model):
        extra_body, top_level = deepseek_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "high"}, model=model
        )
        assert extra_body == {}
        assert top_level == {}


class TestDeepSeekFullKwargsIntegration:
    """End-to-end: the transport's full kwargs match DeepSeek's live wire format.

    The live test harness in ``tests/agent/test_deepseek_v4_thinking_live.py``
    sends ``{"reasoning_effort": "high", "extra_body": {"thinking": {"type":
    "enabled"}}}``.  Confirm the transport produces that exact shape when wired
    through the registered DeepSeek profile.
    """

    def test_full_kwargs_match_live_wire_shape(self, deepseek_profile):
        from agent.transports.chat_completions import ChatCompletionsTransport

        kwargs = ChatCompletionsTransport().build_kwargs(
            model="deepseek-v4-pro",
            messages=[{"role": "user", "content": "ping"}],
            tools=None,
            provider_profile=deepseek_profile,
            reasoning_config={"enabled": True, "effort": "high"},
            base_url="https://api.deepseek.com/v1",
            provider_name="deepseek",
        )
        assert kwargs["model"] == "deepseek-v4-pro"
        assert kwargs["reasoning_effort"] == "high"
        assert kwargs["extra_body"] == {"thinking": {"type": "enabled"}}

    def test_unset_full_kwargs_still_enable_thinking(self, deepseek_profile):
        """CONTROL: rc=None on V4 must keep thinking=enabled (echo-trap / #106648)."""
        from agent.transports.chat_completions import ChatCompletionsTransport

        kwargs = ChatCompletionsTransport().build_kwargs(
            model="deepseek-v4.1-flash-expires-on-0910",
            messages=[{"role": "user", "content": "ping"}],
            tools=None,
            provider_profile=deepseek_profile,
            reasoning_config=None,
            base_url="https://api.deepseek.com/v1",
            provider_name="deepseek",
        )
        assert kwargs["extra_body"] == {"thinking": {"type": "enabled"}}
        assert "reasoning_effort" not in kwargs

    def test_cli_parse_none_full_kwargs_disable_thinking(self, deepseek_profile):
        """``--reasoning none`` / ``parse_reasoning_effort('none')`` → disabled on the wire."""
        from agent.transports.chat_completions import ChatCompletionsTransport
        from hermes_constants import parse_reasoning_effort

        kwargs = ChatCompletionsTransport().build_kwargs(
            model="deepseek-v4-pro",
            messages=[{"role": "user", "content": "ping"}],
            tools=None,
            provider_profile=deepseek_profile,
            reasoning_config=parse_reasoning_effort("none"),
            base_url="https://api.deepseek.com/v1",
            provider_name="deepseek",
        )
        assert kwargs["extra_body"] == {"thinking": {"type": "disabled"}}
        assert "reasoning_effort" not in kwargs


class TestDeepSeekAccountUsage:
    """``fetch_account_usage`` surfaces the prepaid balance for /usage and Studio."""

    def _patch_runtime(self, monkeypatch, *, api_key="key", base_url="https://api.deepseek.com/v1"):
        monkeypatch.setattr(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            lambda **kwargs: {"api_key": api_key, "base_url": base_url},
        )

    def _patch_client(self, monkeypatch, payload, calls=None):
        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return payload

        class FakeClient:
            def __init__(self, timeout=None):
                self.timeout = timeout

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def get(self, url, headers=None):
                if calls is not None:
                    calls.append({"url": url, "headers": headers})
                return FakeResponse()

        monkeypatch.setattr("httpx.Client", FakeClient)

    def test_balance_comes_from_api_root_with_bearer_token(self, deepseek_profile, monkeypatch):
        assert deepseek_profile.account_usage_policy() == {"fetch_mode": "explicit"}
        calls = []
        self._patch_runtime(monkeypatch)
        self._patch_client(monkeypatch, {
            "is_available": True,
            "balance_infos": [{
                "currency": "CNY", "total_balance": "33.12",
                "granted_balance": "0.00", "topped_up_balance": "33.12",
            }],
        }, calls)

        snapshot = deepseek_profile.fetch_account_usage()

        assert calls == [{
            "url": "https://api.deepseek.com/user/balance",
            "headers": {"Authorization": "Bearer key", "Accept": "application/json"},
        }]
        assert snapshot is not None
        assert snapshot.provider == "deepseek" and snapshot.source == "balance_api"
        assert snapshot.windows == ()
        assert snapshot.balance == {"available": True, "entries": [{
            "currency": "CNY", "total_balance": "33.12",
            "granted_balance": "0.00", "topped_up_balance": "33.12",
        }]}
        assert snapshot.details == ("Balance: CNY 33.12 (granted 0.00, topped up 33.12)",)

    def test_missing_credential_skips_the_request(self, deepseek_profile, monkeypatch):
        self._patch_runtime(monkeypatch, api_key="")
        monkeypatch.setattr("httpx.Client", lambda *a, **k: pytest.fail("no HTTP without a key"))
        assert deepseek_profile.fetch_account_usage() is None

    def test_callable_key_is_not_resolved_by_the_profile_hook(self, deepseek_profile):
        assert deepseek_profile.fetch_account_usage(api_key=lambda: "key") is None

    @pytest.mark.parametrize("base_url, expected", [
        ("https://api.deepseek.com/v1", "https://api.deepseek.com/user/balance"),
        ("https://api.deepseek.com/v1/", "https://api.deepseek.com/user/balance"),
        ("https://api.deepseek.com/anthropic", "https://api.deepseek.com/user/balance"),
        ("https://api.deepseek.com/anthropic/v1", "https://api.deepseek.com/user/balance"),
        ("https://api.deepseek.com", "https://api.deepseek.com/user/balance"),
        ("https://proxy.example.test/v1", "https://proxy.example.test/user/balance"),
        (None, "https://api.deepseek.com/user/balance"),
    ])
    def test_balance_url_normalizes_runtime_base(self, base_url, expected):
        from plugins.model_providers.deepseek import _balance_url

        assert _balance_url(base_url) == expected

    def test_unavailable_account_keeps_balance_and_flags_it(self, deepseek_profile, monkeypatch):
        self._patch_runtime(monkeypatch)
        self._patch_client(monkeypatch, {
            "is_available": False,
            "balance_infos": [{
                "currency": "USD", "total_balance": "0.00",
                "granted_balance": "0.00", "topped_up_balance": "0.00",
            }],
        })

        snapshot = deepseek_profile.fetch_account_usage()

        assert snapshot is not None
        assert snapshot.balance == {"available": False, "entries": [{
            "currency": "USD", "total_balance": "0.00",
            "granted_balance": "0.00", "topped_up_balance": "0.00",
        }]}
        assert snapshot.details[-1] == "Balance is not available for API calls"

    def test_malformed_balance_entries_are_skipped(self, deepseek_profile, monkeypatch):
        self._patch_runtime(monkeypatch)
        self._patch_client(monkeypatch, {
            "is_available": True,
            "balance_infos": [
                "not-a-dict",
                {"currency": ""},
                {"currency": "CNY", "total_balance": "1.00"},
            ],
        })

        snapshot = deepseek_profile.fetch_account_usage()

        assert snapshot is not None
        assert snapshot.balance == {"available": True, "entries": [{
            "currency": "CNY", "total_balance": "1.00",
            "granted_balance": "0", "topped_up_balance": "0",
        }]}


class TestDeepSeekAuxModel:
    """DeepSeek aux model is set on the profile so users stop seeing the
    bogus 'No auxiliary LLM provider configured' warning (#26924).

    Pinned at the profile layer rather than the legacy
    `_API_KEY_PROVIDER_AUX_MODELS_FALLBACK` dict — new providers are
    expected to set `default_aux_model` on `ProviderProfile`, and the
    fallback dict only exists for providers that predate the profiles
    system.
    """


    def test_fallback_models_are_current_ids(self, deepseek_profile):
        from hermes_cli.model_normalize import _normalize_for_deepseek
        # Every advertised id must survive normalization unchanged (no retired alias in the picker).
        assert all(_normalize_for_deepseek(m) == m for m in deepseek_profile.fallback_models)

    def test_consumer_api_matches_profile_aux_model(self, deepseek_profile):
        from agent.auxiliary_client import _get_aux_model_for_provider
        assert deepseek_profile.default_aux_model
        assert _get_aux_model_for_provider("deepseek") == deepseek_profile.default_aux_model
