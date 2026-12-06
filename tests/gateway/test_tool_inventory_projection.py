"""Tool inventory projection — the schema payload the ACP adapter pushes at attach.

The cockpit's "recently used tools" preview opens a tool's parameter shape on click. That shape
only exists in the owner's tool catalog; this projection is the wire contract between the owner RPC
and the ACP ``_meta.hermes.tool_inventory`` frame. Two invariants worth a test: MCP tools carry their
server (so the preview can show provenance), and the full input schema survives (so the detail view
is real, not a placeholder).
"""
import pytest

from gateway.tool_inventory_projection import build_tool_inventory, MAX_DESCRIPTION, MAX_TOOLS


def _def(name, description="desc", parameters=None):
    return {"type": "function", "function": {"name": name, "description": description,
                                              "parameters": parameters if parameters is not None else {"type": "object"}}}


def test_full_input_schema_and_mcp_server_survive():
    rows = build_tool_inventory([
        _def("mcp__filesystem__read_file", "Read a file", {"type": "object", "properties": {"path": {"type": "string"}}}),
        _def("terminal_tool", "Run a shell command", {"type": "object", "properties": {"cmd": {"type": "string"}}}),
    ])
    by_name = {r["name"]: r for r in rows}
    mcp = by_name["mcp__filesystem__read_file"]
    assert mcp["kind"] == "mcp" and mcp["server"] == "filesystem"
    assert mcp["inputSchema"]["properties"]["path"]["type"] == "string"
    builtin = by_name["terminal_tool"]
    assert builtin["kind"] == "builtin" and "server" not in builtin
    assert builtin["inputSchema"]["properties"]["cmd"]["type"] == "string"


def test_descriptions_are_bounded_but_schemas_are_whole():
    long = "word " * 300
    rows = build_tool_inventory([_def("tool_long", long, {"type": "object", "properties": {"x": {"type": "number"}}})])
    assert len(rows[0]["description"]) <= MAX_DESCRIPTION + 4
    assert rows[0]["inputSchema"]["properties"]["x"]["type"] == "number"


def test_catalog_is_capped_and_sorted_and_skips_nameless():
    rows = build_tool_inventory([_def(f"tool_{i:03d}") for i in range(MAX_TOOLS + 10)] + [_def("")])
    assert len(rows) == MAX_TOOLS
    assert [r["name"] for r in rows] == sorted(r["name"] for r in rows)


def test_make_tool_inventory_update_uses_meta_door_not_transcript():
    from acp_adapter.events import make_tool_inventory_update
    tools = [{"name": "terminal_tool", "kind": "builtin", "description": "d", "inputSchema": {}}]
    update = make_tool_inventory_update(tools)
    wire = update.model_dump(by_alias=True)
    assert wire["_meta"]["hermes"]["kind"] == "tool_inventory"
    assert wire["_meta"]["hermes"]["tools"] == tools
    # The carrier is an empty thought — nothing lands in the transcript.
    assert wire.get("content", {}).get("text", "") == ""
    assert make_tool_inventory_update("not-a-list") is None
