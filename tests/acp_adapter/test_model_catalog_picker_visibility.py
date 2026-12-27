"""ACP model-picker visibility for authenticated providers in a quota cooldown (#172).

The CLI/GUI pickers pass ``for_picker=True`` so a rate-limited but still-signed-in
provider does not disappear; the ACP catalog (Studio's selector) must do the same.
"""

from unittest.mock import patch

from acp_adapter.model_catalog import build_model_state


def test_acp_picker_requests_for_picker_visibility():
    seen = {}

    def build_models_payload(*args, **kwargs):
        seen.update(kwargs)
        return {"providers": [{"slug": "openai-codex", "models": ["gpt-6.2-sol"]}]}

    with patch("hermes_cli.inventory.build_models_payload", side_effect=build_models_payload), patch(
        "acp_adapter.model_catalog._named_custom_provider_catalogs", return_value=[]
    ):
        picker = build_model_state("gpt-6.2-sol", "openai-codex", "")

    assert seen["for_picker"] is True
    assert seen["non_blocking_catalogs"] is True
    assert picker is not None
    assert picker.current_model_id == "openai-codex:gpt-6.2-sol"
    assert [item.model_id for item in picker.available_models] == ["openai-codex:gpt-6.2-sol"]


def test_acp_picker_uses_non_blocking_catalogs_and_keeps_current_fallback():
    from acp_adapter.gateway_session_meta import model_state
    from unittest.mock import patch

    def build_models_payload(*args, **kwargs):
        assert kwargs["non_blocking_catalogs"] is True
        return {"providers": []}  # cold cache: no provider catalogs yet

    with patch("hermes_cli.inventory.build_models_payload", side_effect=build_models_payload), patch(
        "acp_adapter.model_catalog._named_custom_provider_catalogs", return_value=[]
    ):
        picker = model_state({"model": "fixture-model", "provider": "openai"})

    assert picker is not None
    assert picker.current_model_id == "openai:fixture-model"
    assert [item.model_id for item in picker.available_models] == ["openai:fixture-model"]
