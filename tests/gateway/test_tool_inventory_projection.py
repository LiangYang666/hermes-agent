"""Tool inventory projection — the schema payload the ACP adapter pushes at attach.

The cockpit's "recently used tools" preview opens a tool's parameter shape on click. That shape
only exists in the owner's tool catalog; this projection is the wire contract between the owner RPC
and the ACP ``_meta.hermes.tool_inventory`` frame. Invariants worth pinning: MCP tools carry their
server (provenance), the full input schema survives (the detail view is real), and the frame is
BOUNDED with an honest ``truncated`` marker (a huge MCP catalog cannot blow the ACP budget while
silently claiming a complete list).
"""
import pytest

from gateway.tool_inventory_projection import (
    build_tool_inventory, MAX_DESCRIPTION, MAX_FRAME_BYTES, MAX_TOOLS,
)


def _def(name, description="desc", parameters=None):
    return {"type": "function", "function": {"name": name, "description": description,
                                              "parameters": parameters if parameters is not None else {"type": "object"}}}


def test_full_input_schema_and_mcp_server_survive():
    inv = build_tool_inventory([
        _def("mcp__filesystem__read_file", "Read a file", {"type": "object", "properties": {"path": {"type": "string"}}}),
        _def("terminal_tool", "Run a shell command", {"type": "object", "properties": {"cmd": {"type": "string"}}}),
    ])
    rows = inv["tools"]
    by_name = {r["name"]: r for r in rows}
    mcp = by_name["mcp__filesystem__read_file"]
    assert mcp["kind"] == "mcp" and mcp["server"] == "filesystem"
    assert mcp["inputSchema"]["properties"]["path"]["type"] == "string"
    builtin = by_name["terminal_tool"]
    assert builtin["kind"] == "builtin" and "server" not in builtin
    assert builtin["inputSchema"]["properties"]["cmd"]["type"] == "string"
    assert inv["truncated"] is False


def test_descriptions_are_bounded_but_schemas_are_whole():
    long = "word " * 300
    inv = build_tool_inventory([_def("tool_long", long, {"type": "object", "properties": {"x": {"type": "number"}}})])
    row = inv["tools"][0]
    assert len(row["description"]) <= MAX_DESCRIPTION + 4
    assert row["inputSchema"]["properties"]["x"]["type"] == "number"


def test_catalog_is_capped_sorted_and_marks_truncation():
    inv = build_tool_inventory([_def(f"tool_{i:03d}") for i in range(MAX_TOOLS + 10)] + [_def("")])
    assert len(inv["tools"]) == MAX_TOOLS
    assert [r["name"] for r in inv["tools"]] == sorted(r["name"] for r in inv["tools"])
    assert inv["truncated"] is True


def test_frame_byte_budget_marks_truncation():
    # Each schema is ~3.5 KB; 200 of them would be ~700 KB, past the cap. The projector must stop
    # before the budget and say so, instead of emitting a frame the gateway client could reject.
    big = {"type": "object", "properties": {f"p{i}": {"type": "string", "description": "x" * 40} for i in range(60)}}
    inv = build_tool_inventory([_def(f"tool_{i:03d}", parameters=big) for i in range(MAX_TOOLS)])
    import json
    encoded = json.dumps(inv, ensure_ascii=False).encode("utf-8")
    assert len(encoded) <= MAX_FRAME_BYTES
    assert inv["truncated"] is True
    assert 0 < len(inv["tools"]) < MAX_TOOLS


def test_mcp_server_with_double_underscore_and_boolean_schema():
    inv = build_tool_inventory([
        _def("mcp__my__server__tool", parameters=True),   # server name contains `__`, bool schema
        _def("mcp____tool", parameters=False),            # empty server component -> builtin
    ])
    rows = {r["name"]: r for r in inv["tools"]}
    assert rows["mcp__my__server__tool"]["server"] == "my__server"
    assert rows["mcp__my__server__tool"]["inputSchema"] is True
    assert "server" not in rows["mcp____tool"]
    assert rows["mcp____tool"]["inputSchema"] is False


def test_make_tool_inventory_update_uses_meta_door_not_transcript():
    from acp_adapter.events import make_tool_inventory_update
    tools = [{"name": "terminal_tool", "kind": "builtin", "description": "d", "inputSchema": {}}]
    update = make_tool_inventory_update({"tools": tools, "truncated": True})
    wire = update.model_dump(by_alias=True)
    assert wire["_meta"]["hermes"]["kind"] == "tool_inventory"
    assert wire["_meta"]["hermes"]["tools"] == tools
    assert wire["_meta"]["hermes"]["truncated"] is True
    # The carrier is an empty thought — nothing lands in the transcript.
    assert wire.get("content", {}).get("text", "") == ""
    assert make_tool_inventory_update("not-a-list") is None
    older = make_tool_inventory_update(tools)
    assert older is not None
    assert older.model_dump(by_alias=True)["_meta"]["hermes"]["tools"] == tools
