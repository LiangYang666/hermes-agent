"""Issue #180 D: a real gateway turn waits for the detached hygiene worker, reloads its committed
transcript and continues the unsent model step once, with every side effect counted separately.

This goes through the real ``GatewayRunner._handle_message`` path: real pre-agent setup, real
``_hmwa_run_session_hygiene`` (turn-hold -> ``DetachedHygiene`` job + registry publication), real
agent turn loop on a fresh agent (no in-process prepared pass), real persistence (Persistence
handle), real settlement/delivery through the runner. Only the provider and tool boundaries are
mocked: the hygiene agent is a real AIAgent whose real ``_compress_context`` /
``_plan_compaction_window`` run end to end against the real store, with the summary LLM call
blocked/returned at the provider boundary.
"""
from __future__ import annotations

import asyncio
import threading
import time
import types
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import GatewayConfig, PlatformConfig
from gateway.platforms.base import MessageEvent, SendResult
from gateway.session import Platform, SessionEntry, SessionSource
from persistence_assembly import open_persistence, profile_scope

_SESSION_KEY = "agent:main:telegram:dm:12345"
_SESSION_ID = "sess-detached-180"
_WINDOW = 8000
_RESERVE = 16


def _history(rows: int = 12, chars: int = 2450) -> list[dict]:
    out = []
    for i in range(rows // 2):
        out.append({"role": "user", "content": f"old-u{i} " + ("u" * chars), "message_uid": f"u{i}"})
        out.append({"role": "assistant", "content": f"old-a{i} " + ("a" * chars), "message_uid": f"a{i}"})
    return out


class _CaptureAdapter:
    def __init__(self):
        self.sent: list[dict] = []

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append({"chat_id": chat_id, "content": content})
        return SendResult(success=True, message_id="x")

    async def get_chat_info(self, chat_id: str):
        return {"id": chat_id}

    async def disconnect(self) -> None:
        return None

    async def emit_warning(self, chat_id, message, metadata=None, logical_platform=None):
        self.sent.append({"chat_id": chat_id, "content": str(message), "warning": True})


def _make_event():
    return MessageEvent(
        text="hello",
        source=SessionSource(
            platform=Platform.TELEGRAM, chat_id="12345", chat_type="dm", user_id="12345",
        ),
        message_id="1",
    )


def _write_config(home):
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "model:\n"
        "  default: anthropic/claude-sonnet-4.6\n"
        "compression:\n"
        "  enabled: true\n"
        "  prepare_ahead: false\n"
        "  hygiene_timeout_seconds: 0.2\n"
        "  hygiene_total_ceiling_seconds: 600\n"
        "  hygiene_failure_cooldown_seconds: 0\n",
        encoding="utf-8",
    )


def _install_fakes(monkeypatch, gateway_run, tmp_path):
    fake_dotenv = types.ModuleType("dotenv")
    fake_dotenv.load_dotenv = lambda *args, **kwargs: None
    monkeypatch.setitem(types.sys.modules if hasattr(types, "sys") else __import__("sys").modules, "dotenv", fake_dotenv)
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path / "hermes_home")
    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"})


def _build_runner(gateway_run, adapter):
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="fake-token")})
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._voice_mode = {}
    runner.hooks = SimpleNamespace(emit=AsyncMock(), loaded_hooks=False)
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = SessionEntry(
        session_key=_SESSION_KEY, session_id=_SESSION_ID, created_at=datetime.now(),
        updated_at=datetime.now(), platform=Platform.TELEGRAM, chat_type="dm",
        last_prompt_tokens=0,
    )
    runner.session_store.has_any_sessions.return_value = True
    runner.session_store.rewrite_transcript = MagicMock()
    runner.session_store.append_to_transcript = MagicMock()
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._session_db = SimpleNamespace(_db=MagicMock())
    runner._is_user_authorized = lambda _source: True
    runner._set_session_env = lambda _context: None
    return runner


def _make_hygiene_agent(store, release: threading.Event, events: dict):
    """The real detached hygiene AIAgent (real ``_compress_context`` / ``_plan_compaction_window``).

    Only the provider boundary is mocked: the summary LLM call blocks on *release* and then returns
    the summary text. The commit, locking/fence, and window planning are production code.
    """
    from tests.agent.test_413_compression import _mock_response, _new_test_agent

    agent = _new_test_agent()
    agent.session_id = _SESSION_ID
    agent.persistence = store
    agent._session_db = store
    agent._end_session_on_close = False
    agent._compression_feasibility_checked = True
    agent.save_trajectories = False
    agent.shutdown_memory_provider = MagicMock()
    agent.close = MagicMock(side_effect=lambda: events["closed"].set())
    cc = agent.context_compressor
    cc.context_length = _WINDOW
    cc.threshold_tokens = 6800
    cc.max_tokens = _RESERVE
    cc.protect_first_n = 1
    cc.protect_last_n = 1
    cc._session_id = _SESSION_ID
    cc._persistence = store
    cc._session_db = store
    result_holder = {"compactions": 0}

    def _summary_llm(**kwargs):
        events["worker_started"].set()
        if not release.wait(20):
            events["cancelled"].set()
            raise RuntimeError("hygiene summary released-cancelled")
        result_holder["compactions"] += 1
        return _mock_response(content="DETACHED-COMPACTED-SUMMARY", finish_reason="stop")

    return agent, result_holder, _summary_llm


def _install_real_turn_agent(monkeypatch, store, counters, turn_agents):
    """The gateway's _run_agent: a real AIAgent.run_conversation turn on a FRESH agent."""
    from tests.agent.test_413_compression import _mock_response, _new_test_agent

    tc = SimpleNamespace(id="tc-d", type="function", function=SimpleNamespace(name="web_search", arguments='{"query":"big"}'))
    responses = [
        _mock_response(content="", finish_reason="stop", tool_calls=[tc]),
        _mock_response(content="Done after continuation", finish_reason="stop"),
    ]

    def _provider(**kwargs):
        counters["dispatch"] += 1
        return responses.pop(0) if responses else _mock_response(content="extra", finish_reason="stop")

    def _tool(name, arguments, *a, **k):
        counters["tool_side_effects"] += 1
        return "HEAD-D " + ("y" * 40000) + " TAIL-D"

    async def _run_agent(**kwargs):
        agent = _new_test_agent()
        turn_agents.append(agent)
        agent.session_id = _SESSION_ID
        agent.persistence = store
        agent._session_db = store
        agent._empty_content_retries = 0
        agent.deferred_continuation_max_seconds = 8.0
        cc = agent.context_compressor
        cc.context_length = _WINDOW
        cc.threshold_tokens = 7000
        cc.max_tokens = _RESERVE
        cc.protect_first_n = 1
        cc.protect_last_n = 1
        agent.max_tokens = _RESERVE
        cc._session_id = _SESSION_ID
        cc._persistence = store
        cc._session_db = store
        cc.bind_session_state(store, _SESSION_ID)
        agent.client.chat.completions.create.side_effect = _provider
        real_compress = agent._compress_context

        def _count_compress(*a, **k):
            counters["turn_compress_calls"] += 1
            return real_compress(*a, **k)

        agent._compress_context = _count_compress
        # Fresh agent: no in-process prepared pass state can be accumulated here.
        assert not getattr(agent.context_compressor.prepared_compaction, "has_running_pass", lambda: False)()
        with (
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = await asyncio.to_thread(
                agent.run_conversation, kwargs["message"], conversation_history=kwargs["history"],
            )
        counters["agent_runs"] += 1
        return result

    monkeypatch.setattr("tools.calls.handle_function_call", _tool)
    return _run_agent


@pytest.mark.asyncio
async def test_detached_hygiene_commit_continues_real_gateway_turn_once(monkeypatch, tmp_path):
    import sys

    home = tmp_path / "hermes_home"
    _write_config(home)
    monkeypatch.setenv("HERMES_HOME", str(home))
    gateway_run = __import__("gateway.run", fromlist=["GatewayRunner"])
    _install_fakes(monkeypatch, gateway_run, tmp_path)

    store = open_persistence(profile_scope(home=home))
    try:
        prior = _history()
        runner = _build_runner(gateway_run, _CaptureAdapter())
        runner.session_store.load_transcript.return_value = [dict(m) for m in prior]
        monkeypatch.setattr(gateway_run.GatewayRunner, "persistence", store)

        from agent.model_metadata import estimate_messages_tokens_rough
        from tests.agent.test_413_compression import _make_tool_defs

        # Tool boundary only: the test's compressor refresh must see the same tiny web_search toolset
        # the agents were constructed with (never the full default tool catalog).
        monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda *a, **k: _make_tool_defs("web_search"))
        monkeypatch.setattr("tools.schemas.check_toolset_requirements", lambda *a, **k: {})

        counters = {"dispatch": 0, "tool_side_effects": 0, "agent_runs": 0, "turn_compress_calls": 0}
        turn_agents: list = []
        monkeypatch.setattr(
            gateway_run.GatewayRunner, "_run_agent",
            lambda self, **kw: _install_real_turn_agent(monkeypatch, store, counters, turn_agents)(**kw),
        )
        # Gateway runtime/resolution boundaries: fixed model, same context window; authorization open.
        monkeypatch.setattr(
            gateway_run.GatewayRunner, "_resolve_session_agent_runtime",
            lambda self, **kw: ("anthropic/claude-sonnet-4.6", {
                "api_key": "***", "api_mode": "chat_completions",
                "provider": "openrouter", "base_url": "https://example.invalid",
            }),
        )

        async def _ctx_len(*a, **k):
            return _WINDOW

        monkeypatch.setattr("agent.model_metadata.get_model_context_length_async", _ctx_len)
        monkeypatch.setattr("agent.model_metadata.get_model_context_length", lambda *a, **k: _WINDOW)

        from gateway.run_turn_hygiene import GatewayTurnHygieneMixin

        orig_defaults = GatewayTurnHygieneMixin._hygiene_default_settings

        def _defaults(self):
            hs = orig_defaults(self)
            hs.max_turn_hold_seconds = 5.0
            return hs

        monkeypatch.setattr(GatewayTurnHygieneMixin, "_hygiene_default_settings", _defaults)

        runner._session_has_compression_in_flight = AsyncMock(return_value=False)

        async def _read_lock(key):
            from gateway.run_compression_hold import CompressionLockRead

            holder = store.coordination.get_compression_lock_holder(session_id=_SESSION_ID)
            if isinstance(holder, str) and holder:
                return CompressionLockRead(True, holder)
            return CompressionLockRead(False)

        runner._read_compression_lock = _read_lock

        release = threading.Event()
        events = {n: threading.Event() for n in ("worker_started", "committed", "done", "closed", "cancelled")}
        hyg_agent, hyg_out, hyg_summary_llm = _make_hygiene_agent(store, release, events)

        # Provider boundary only: the summary LLM call blocks on `release` then returns the summary.
        monkeypatch.setattr("agent.context_compressor.call_llm", hyg_summary_llm)

        async def _build_hyg_agent(self, _model, _runtime, session_entry):
            return hyg_agent, store

        monkeypatch.setattr(GatewayTurnHygieneMixin, "_hmwa_hygiene_build_agent", _build_hyg_agent)

        # Seed the durable prior transcript exactly as the live session had it.
        from agent.detached_compression import clear_detached_passes_for_tests

        clear_detached_passes_for_tests()
        from tests.agent.test_413_compression import _new_test_agent

        seeder = _new_test_agent()
        seeder.session_id = _SESSION_ID
        seeder.persistence = store
        seeder._session_db = store
        seed_ts = time.time() - 60
        with patch.object(seeder, "_save_trajectory"), patch.object(seeder, "_cleanup_task_resources"):
            seeded = [{**m, "timestamp": seed_ts + i} for i, m in enumerate(prior)]
            seeder._persist_session(seeded, [])
        import copy

        stamped_prior = [
            {**m.as_openai_message()}
            for m in store.messages.read_conversation(_SESSION_ID)
        ]
        assert estimate_messages_tokens_rough(stamped_prior) >= int(_WINDOW * 0.85)
        assert estimate_messages_tokens_rough(stamped_prior) < int(_WINDOW * 0.95) - 40
        runner.session_store.load_transcript.return_value = copy.deepcopy(stamped_prior)

        # Deterministic ordering: release the blocked summary worker only once the live turn has
        # actually entered the bounded detached-pass wait (no wall-clock sleep).
        turn_waiting = threading.Event()
        import agent.deferred_continuation as dc_mod

        real_wait_detached = dc_mod._wait_for_detached_pass

        def _observed_wait_detached(agent, session_id, compressor, working, start, outcome):
            turn_waiting.set()
            return real_wait_detached(agent, session_id, compressor, working, start, outcome)

        monkeypatch.setattr(dc_mod, "_wait_for_detached_pass", _observed_wait_detached)

        async def _release_later():
            await asyncio.to_thread(turn_waiting.wait, 15.0)
            release.set()

        releaser = asyncio.create_task(_release_later())
        try:
            result = await asyncio.wait_for(runner._handle_message(_make_event()), timeout=20)
        finally:
            releaser.cancel()
            release.set()
            await asyncio.to_thread(events["closed"].wait, 5.0)
            await asyncio.sleep(0)
        assert result == "Done after continuation", "the real gateway turn settled with the continued final response"
        await asyncio.sleep(0.05)
        assert turn_waiting.is_set(), "the live turn must have reached the detached-pass wait"

        # Counts, separately: one worker + one commit, one initial dispatch + one continuation,
        # one tool side effect, no second checkpoint on the turn agent, one adoption of the commit.
        assert events["worker_started"].is_set()
        assert hyg_out["compactions"] == 1
        counters["worker_commits"] = int(bool(store.messages.latest_active_summary(_SESSION_ID)))
        assert counters["worker_commits"] == 1, "the real hygiene commit landed one summary row"
        assert counters["dispatch"] == 2, "one initial model call + exactly one automatic continuation"
        assert counters["tool_side_effects"] == 1
        assert counters["turn_compress_calls"] == 0, "no second checkpoint/summary hidden in the turn"
        assert counters["agent_runs"] == 1
        assert len(turn_agents) == 1
        rows = [m.as_openai_message() for m in store.messages.read_conversation(_SESSION_ID)]
        assert sum(1 for r in rows if "DETACHED-COMPACTED-SUMMARY" in str(r.get("content"))) == 1
        assert sum(1 for r in rows if r["role"] == "user" and r.get("content") == "hello") == 1
        assert sum(1 for r in rows if r["role"] == "tool") == 1
        assert sum(1 for r in rows if r["role"] == "assistant" and r.get("content") == "Done after continuation") == 1
        # The committed transcript is what the continuation was built from.
        assert not any("old-a2" in str(r.get("content")) for r in rows), "summarized middle rows were compacted"
        # Real gateway settlement: the response that left `_handle_message` is the continued one,
        # and the durable transcript/persistence were settled by the gateway runner in this same turn.
        assert result == "Done after continuation"
        assert not any("failed" in str(s.get("content", "")).lower() and "context" in str(s.get("content", "")).lower()
                       for s in runner.adapters[Platform.TELEGRAM].sent)
    finally:
        release.set() if "release" in locals() else None
        store.close()
