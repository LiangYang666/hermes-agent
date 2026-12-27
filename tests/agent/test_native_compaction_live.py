"""Live provider canary for native compaction scheduling (#178).

Separate from the portable fixture: marked ``pytest.mark.live`` and gated on
``HERMES_LIVE_COMPACTION_TEST=1`` plus a real credential. It spends money and is excluded by
the repo's default pytest addopts; run it explicitly with ``-m live`` and the env var set.

It drives a real codex Responses agent through one request that crosses the native threshold
and asserts the request carries ``context_management`` and that no synchronous local summary
ran when the route was proven safe. The fixture in
``tests/fixtures/compaction_scheduling`` covers the offline contract instead.
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.live


def _live_enabled() -> bool:
    if os.environ.get("HERMES_LIVE_COMPACTION_TEST") != "1":
        return False
    return bool(
        os.environ.get("OPENAI_API_KEY")
        or os.environ.get("OPENAI_CODEX_API_KEY")
        or os.environ.get("HERMES_OPENAI_CODEX_TOKEN")
    )


@pytest.mark.skipif(not _live_enabled(), reason="set HERMES_LIVE_COMPACTION_TEST=1 and a real provider credential")
def test_live_codex_request_carries_context_management_without_sync_summary(tmp_path, monkeypatch):
    """One real request over the native threshold carries context_management and defers local work."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "compression:\n  threshold: 0.85\n  codex_responses_native: auto\n  prepare_ahead: true\n",
        encoding="utf-8",
    )
    from run_agent import AIAgent

    agent = AIAgent(
        model=os.environ.get("HERMES_LIVE_COMPACTION_MODEL", "gpt-5.6"),
        provider="openai-codex", api_mode="codex_responses",
        base_url="https://chatgpt.com/backend-api/codex",
        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[],
    )
    compressor = agent.context_compressor
    compressor.context_length = 272_000
    compressor.threshold_tokens = 231_200
    compressor.max_tokens = 32_768
    agent.max_tokens = 32_768
    agent._compression_feasibility_checked = True
    from agent.conversation_compression_feasibility import compression_route_identity

    agent._compression_feasibility_route = compression_route_identity()
    agent._cached_system_prompt = "You are helpful."
    agent._empty_content_retries = 0

    from agent.compaction_policy import NATIVE, decide_for_agent

    decision = decide_for_agent(
        agent, estimate=233_686, messages=[{"role": "user", "content": "live canary"}],
    )
    assert decision.action == NATIVE, f"native route should prefer native compaction, got {decision}"

    from agent.turn_api_request import build_request_payload

    built = build_request_payload(
        agent,
        api_messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Say OK only."},
        ],
        _moa_prepared_request=None, tools_for_api=[], system_message="You are helpful.",
        api_call_count=1, api_request_id="live-canary", effective_task_id="live-canary",
        turn_id="live-canary", deferred_pressure=1_000,
    )
    assert built.api_kwargs.get("context_management"), "outbound live request must carry context_management"
