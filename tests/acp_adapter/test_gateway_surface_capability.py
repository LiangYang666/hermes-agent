"""The gateway ACP initialize must declare the hermesStudio.surfaceV1 capability Studio gates on.

Studio's ACP client reads ``agentCapabilities._meta.hermesStudio.surfaceV1`` from the initialize
response before sending surface-bearing prompts (dispatch / completion notes / live-call turns).
Without it Studio fails the prompt with SURFACE_UNSUPPORTED before the turn even starts.
"""
import pytest


@pytest.mark.asyncio
async def test_initialize_declares_hermes_studio_surface_v1_on_the_wire():
    from acp_adapter.gateway_server import GatewayACPAgent

    response = await GatewayACPAgent().initialize()
    caps = response.agent_capabilities
    assert caps is not None
    assert caps.field_meta == {"hermesStudio": {"surfaceV1": True}}
    # Studio reads the serialized ACP wire shape, not the typed model attribute.
    wire = response.model_dump(by_alias=True, exclude_none=True)
    wire_caps = wire.get("agentCapabilities") or wire.get("agent_capabilities")
    assert wire_caps["_meta"]["hermesStudio"]["surfaceV1"] is True
    # Existing capabilities remain advertised alongside it.
    assert wire_caps["promptCapabilities"]["image"] is True
    assert "resume" in wire_caps["sessionCapabilities"]
