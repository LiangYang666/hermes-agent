"""The ACP toolset must expose `clarify` now that the adapter renders elicitation cards."""


def test_hermes_acp_includes_clarify():
    from tools.toolsets import resolve_toolset

    tools = resolve_toolset("hermes-acp")
    assert "clarify" in tools, "ACP sessions can only call clarify when the toolset exposes it"
