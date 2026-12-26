"""Project the owner's tool catalog into a bounded inventory for the cockpit's usage preview.

Pure data shaping (no IO, no owner state) so a unit test can pin the wire shape. The owner resolves
``model_tools.get_tool_definitions()`` — the same catalog ``/tools`` uses — and this turns each
``{function: {name, description, parameters}}`` row into a client-safe record. ``parameters`` is the
tool's JSON input schema. MCP tools follow ``mcp__<server>__<tool>`` so their ``server`` is recovered
from the name; built-in tools report ``kind='builtin'`` with no server.

Caps keep the ACP frame bounded: a workspace with many MCP servers can blow past an ACP message
budget, so both the tool count and the SERIALIZED byte size are capped, and the wire carries
``truncated: true`` when anything was dropped (the preview must not claim a complete list).
"""
from __future__ import annotations

import json
from typing import Any

MAX_TOOLS = 200
MAX_DESCRIPTION = 600
MAX_FRAME_BYTES = 512 * 1024  # matches acp_adapter/content.py's ACP resource cap
_MCP_PREFIX = "mcp__"


def _short_description(desc: Any) -> str:
    text = str(desc or "").strip()
    if len(text) <= MAX_DESCRIPTION:
        return text
    cut = text[:MAX_DESCRIPTION]
    # Prefer a sentence/word boundary so the truncation does not end mid-token.
    for sep in (". ", "。", " "):
        idx = cut.rfind(sep)
        if idx >= MAX_DESCRIPTION // 2:
            return cut[: idx + len(sep)].rstrip()
    return cut.rstrip() + "…"


def _server_of(name: str) -> str | None:
    if not name.startswith(_MCP_PREFIX):
        return None
    rest = name[len(_MCP_PREFIX):]
    # MCP names are mcp__<server>__<tool>; the separator is a DOUBLE underscore. Split from the
    # RIGHT so a server whose sanitized name contains a single underscore still resolves whole.
    parts = rest.split("__")
    if len(parts) < 2:
        return None
    return "__".join(parts[:-1]) or None


def build_tool_inventory(tool_defs: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Return ``{"tools": [...], "truncated": bool}`` sorted by name.

    Descriptions are truncated at a word boundary; schemas are kept whole because the schema IS
    what the preview opens to show — until the serialized frame would exceed ``MAX_FRAME_BYTES``,
    at which point later tools are dropped and ``truncated`` is set.
    """
    rows: list[dict[str, Any]] = []
    truncated = False
    source = sorted(tool_defs or [], key=lambda item: str((item.get("function") or {}).get("name", "")))
    for tool in source:
        fn = tool.get("function") or {}
        name = str(fn.get("name") or "")
        if not name:
            continue
        if len(rows) >= MAX_TOOLS:
            truncated = True
            break
        server = _server_of(name)
        schema = fn.get("parameters")
        row = {
            "name": name,
            "kind": "mcp" if server else "builtin",
            **({"server": server} if server else {}),
            "description": _short_description(fn.get("description")),
            # A JSON-Schema boolean (True/False) is legal 2020-12 — keep it rather than faking {}.
            "inputSchema": schema if isinstance(schema, (dict, bool)) else {},
        }
        rows.append(row)
        # Bound the WHOLE envelope, marker included, not just the rows.
        if len(json.dumps({"tools": rows, "truncated": True}, ensure_ascii=False).encode("utf-8")) > MAX_FRAME_BYTES:
            rows.pop()
            truncated = True
            break
    return {"tools": rows, "truncated": truncated}
