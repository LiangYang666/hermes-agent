"""Bounded representations for large tool results inside native compaction requests (#180 A).

When a native ``compaction`` checkpoint already covers older history, the next ordinary
request must not replay the bulk the checkpoint replaced. The plaintext transcript stays
lossless; only the wire/tool-result view carries a bounded HEAD/TAIL representation with a
recoverable spillover archive pointer (the v1.1.2 ``tools/results.py`` spillover convention
under ``$HERMES_HOME/cache/spillover``).
"""

from __future__ import annotations

from typing import Any, Optional

# Above this many characters a tool result is represented as HEAD + omission notice + TAIL
# instead of the full body when building a checkpoint-covered request.
BOUNDED_TOOL_RESULT_MAX_CHARS = 8_000
_HEAD_CHARS = 2_000
_TAIL_CHARS = 2_000


def bound_tool_result_content(
    content: str, *, tool_name: str = "tool", tool_call_id: str = "tool_result",
    max_chars: int = BOUNDED_TOOL_RESULT_MAX_CHARS,
) -> str:
    """Return *content* unchanged when it is small, else a bounded HEAD/TAIL view whose
    omitted middle is stated as omitted/recoverable with a spillover archive path."""
    if not isinstance(content, str) or len(content) <= max_chars:
        return content
    total = len(content)
    head = content[:_HEAD_CHARS]
    tail = content[-_TAIL_CHARS:]
    omitted = max(0, total - len(head) - len(tail))
    path: Optional[str] = None
    try:
        from tools.results import _content_named, _safe_result_filename, _write_to_spillover

        filename = _content_named(_safe_result_filename(tool_call_id), content)
        path = _write_to_spillover(content, filename)
    except Exception:
        path = None
    where = path or "archive unavailable"
    notice = (
        f"\n\n... [tool result truncated for native checkpoint request: {omitted:,} chars "
        f"omitted out of {total:,} total; full output saved to {where}; recoverable with "
        f"read_file (offset/limit)] ...\n\n"
    )
    return f"{head}{notice}{tail}"


def bound_checkpoint_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy *messages*, bounding oversized tool result content for a checkpoint request."""
    out: list[dict[str, Any]] = []
    for message in messages or []:
        if not isinstance(message, dict):
            out.append(message)
            continue
        if message.get("role") != "tool":
            out.append(message)
            continue
        content = message.get("content")
        if isinstance(content, str) and len(content) > BOUNDED_TOOL_RESULT_MAX_CHARS:
            bounded = dict(message)
            bounded["content"] = bound_tool_result_content(
                content, tool_name=str(message.get("tool_name") or "tool"),
                tool_call_id=str(message.get("tool_call_id") or "tool_result"),
            )
            out.append(bounded)
        else:
            out.append(message)
    return out
