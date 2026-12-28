"""Failing-before reproductions for issue #178 (unified compaction scheduling) on v1.1.2.

Acceptance shape from #178 §5.1: replay one unchanged, demonstrably safe turn continuously
through the post-tool check and the pre-request check, without resetting state; with native
compaction present on the final request and an explicitly safe budget, assert **zero synchronous
summaries before send**. Re-evaluate when the route actually changes (model switch), and keep
synchronous recovery when native is unavailable/rejected.

The decision points are driven directly (``compress_after_tool_results`` then
``run_preflight_compression``) with a recording ``_compress_context``; no provider I/O.
"""

from __future__ import annotations

from tests.agent.test_compaction_112_168 import (
    ESTIMATE,
    _messages,
    _native_route_agent,
    _post_tool,
    _preflight,
)


def test_continuous_tool_batch_through_both_checks_has_zero_sync_summaries():
    agent = _native_route_agent()
    messages = _messages()

    verdict = _post_tool(agent, messages)
    gate = _preflight(agent, verdict.messages, pressure=ESTIMATE)

    assert agent._compress_context.call_count == 0, (
        "one unchanged safe request was blocked by a synchronous local summary between tool "
        f"return and dispatch (post-tool + pre-request checks): calls="
        f"{agent._compress_context.call_count}"
    )
    assert gate.action == "fallthrough"


def test_route_change_reassesses_and_recovers_locally():
    """A model/route change to a non-native route must be re-evaluated at the next check and
    take the conservative local path (no stale native verdict reused)."""
    agent = _native_route_agent()
    messages = _messages()
    _post_tool(agent, messages)
    assert agent._compress_context.call_count == 0

    # Same turn, different route: native context management is gone.
    agent.model = "claude-opus-5-5"
    agent.provider = "anthropic"
    agent.base_url = "https://api.anthropic.com"
    _preflight(agent, messages, pressure=ESTIMATE)
    assert agent._compress_context.call_count == 1, (
        "after the route changed to a non-native model the next check must not keep relying "
        "on the old native verdict"
    )


def test_native_rejected_route_falls_back_to_synchronous_recovery():
    agent = _native_route_agent()
    agent._native_compaction_rejected = True
    _post_tool(agent, _messages())
    assert agent._compress_context.call_count == 1, (
        "a rejected native route must keep the synchronous local recovery path"
    )
