"""Project the owner's tool catalog into a compact inventory for the cockpit's usage preview.

Pure data shaping (no IO, no owner state) so a unit test can pin the wire shape. The owner resolves
``model_tools.get_tool_definitions()`` — the same catalog `/tools` uses — and this turns each
``{function: {name, description, parameters}}`` row into a client-safe record. ``parameters`` is the
tool's JSON input schema. MCP tools follow ``mcp__<server>__<tool>`` so their ``server`` is recovered
from the name; built-in tools report ``kind='builtin'`` with no server.

Caps keep the ACP frame bounded: a few dozen tools with full schemas is normal, but a workspace with
many MCP servers can exceed a sane frame. Descriptions are truncated at a sentence boundary; schemas
are kept whole because the schema IS what the preview opens to show.
"""
from __future__ import annotations

from typing import Any

MAX_TOOLS = 200
MAX_DESCRIPTION = 600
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
    return rest.split("__", 1)[0] or None


def build_tool_inventory(tool_defs: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Return ``[{name, kind, server?, description, inputSchema}, ...]`` sorted by name."""
    rows: list[dict[str, Any]] = []
    for tool in sorted(tool_defs or [], key=lambda item: str((item.get("function") or {}).get("name", ""))):
        fn = tool.get("function") or {}
        name = str(fn.get("name") or "")
        if not name:
            continue
        server = _server_of(name)
        schema = fn.get("parameters")
        rows.append({
            "name": name,
            "kind": "mcp" if server else "builtin",
            **({"server": server} if server else {}),
            "description": _short_description(fn.get("description")),
            "inputSchema": schema if isinstance(schema, dict) else {},
        })
        if len(rows) >= MAX_TOOLS:
            break
    return rows
