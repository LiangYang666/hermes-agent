"""Tests for the gateway /refresh slash command (prompt-refresh request surface).

Mirrors tests/agent/test_session_prompt_refresh.py's store semantics at the gateway and ACP
seams: the command only records the epoch request in the serving profile's store; the rebuild
itself is the per-turn probe in agent/prompt_refresh.py.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import gateway.run as gateway_run
from agent.i18n import t
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from hermes_cli.commands import resolve_command


def _make_event(text: str, chat_id: str = "555000111") -> MessageEvent:
    source = SessionSource(
        platform=Platform.TELEGRAM,
        user_id=f"user-{chat_id}",
        chat_id=chat_id,
        user_name="tester",
        chat_type="dm",
    )
    return MessageEvent(text=text, source=source)


class _FakeSessions:
    def __init__(self, db: "_FakeDB") -> None:
        self._db = db

    def resolve_id(self, prefix: str):
        if prefix.startswith("a"):
            return "sess-a1"
        if prefix.startswith("r"):
            return "sess-root"
        return None

    def get(self, session_id: str):
        return SimpleNamespace(system_prompt="p") if self._db.stored_prompt else None

    def request_prompt_refresh(self, session_id):
        self._db.requests.append(session_id)
        return len(self._db.requests)

    def count_with_stored_prompt(self) -> int:
        return 7 if self._db.stored_prompt else 0


class _FakeLineage:
    def tip(self, session_id: str):
        if session_id == "sess-root":
            return "sess-tip"
        return None


class _FakeDB:
    def __init__(self, stored_prompt: bool = True) -> None:
        self.requests: list[str | None] = []
        self.stored_prompt = stored_prompt
        self.sessions = _FakeSessions(self)
        self.lineage = _FakeLineage()


def _make_runner(fake_db: _FakeDB, stored_session: str = "sess-conv-1") -> Any:
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.session_store = None
    runner.config = None

    async def get_or_create_session(source):
        return SimpleNamespace(session_id=stored_session)

    runner._async_session_store = SimpleNamespace(_store=None, get_or_create_session=get_or_create_session)
    runner._open_session_db_for_active_scope = lambda: fake_db
    return runner


class TestRegistryAndAcpSurface:
    @pytest.mark.parametrize(
        ("field", "expected"),
        [("gateway_only", True), ("busy_policy", "reject"), ("busy_handler", "refresh")],
    )
    def test_refresh_registered_gateway_only_and_busy_rejected(self, field, expected):
        cmd = resolve_command("refresh")
        assert cmd is not None, "/refresh must be a known command"
        assert getattr(cmd, field) == expected

    def test_refresh_prompts_is_an_alias_of_refresh(self):
        cmd = resolve_command("refresh-prompts")
        assert cmd is not None and cmd.name == "refresh"

    def test_refresh_composed_onto_runner(self):
        assert hasattr(gateway_run.GatewayRunner, "_handle_refresh_command")

    def test_every_refresh_form_is_mid_run_rejected_with_the_busy_text(self):
        runner = object.__new__(gateway_run.GatewayRunner)
        assert runner._busy_slash_route(resolve_command("refresh")) == ("reject", None)
        assert t("gateway.busy.slash_rejected", command="refresh") == (
            "⏳ Agent is running — `/refresh` can't run mid-turn. Wait for the current response or "
            "`/stop` first."
        )

    def test_refresh_is_advertised_over_acp(self):
        from acp_adapter.gateway_session_meta import COMMANDS, available_commands_update, help_text

        assert "refresh" in COMMANDS
        names = {c.name for c in available_commands_update().available_commands}
        assert "refresh" in names
        assert "/refresh" in help_text()

    def test_acp_recognizes_refresh_and_its_cli_alias(self):
        from acp_adapter.gateway_server import _slash_command

        assert _slash_command("/refresh") == "refresh"
        assert _slash_command("/refresh-prompts") == "refresh"

    @pytest.mark.asyncio
    async def test_acp_forwards_refresh_to_slash_exec_without_starting_a_turn(self):
        from acp_adapter.gateway_commands import run_command

        calls = []

        class _Client:
            async def rpc(self, method, **params):
                calls.append((method, params))
                return {"type": "exec", "output": "✓ Refresh queued — receipt"}

        agent = SimpleNamespace(_client=self._client_for(_Client()))
        reply, prompt = await run_command(agent, "sid-1", "refresh", "")
        assert prompt is None
        assert "Refresh queued" in reply
        assert calls == [("slash.exec", {"session_id": "sid-1", "command": "/refresh"})]

    @staticmethod
    def _client_for(client):
        async def _client():
            return client

        return _client


class TestTargetedScopes:
    @pytest.mark.asyncio
    async def test_bare_refresh_names_the_commanding_session(self):
        db = _FakeDB()
        runner = _make_runner(db)
        reply = await runner._handle_refresh_command(_make_event("/refresh"))
        assert db.requests == ["sess-conv-1"]
        low = reply.lower()
        assert "refresh queued" in low
        assert "next turn" in low and "history" in low and "prompt-cache miss" in low

    @pytest.mark.asyncio
    async def test_explicit_session_id_is_used_for_desktop_bare_form(self):
        db = _FakeDB()
        runner = _make_runner(db, stored_session="wrong-session")
        await runner._handle_refresh_command(_make_event("/refresh"), session_id="acp-sess-9")
        assert db.requests == ["acp-sess-9"]

    @pytest.mark.asyncio
    async def test_prefix_redirects_compression_tip_and_respects_the_tip(self):
        db = _FakeDB()
        runner = _make_runner(db)
        reply = await runner._handle_refresh_command(_make_event("/refresh root-2026"))
        assert db.requests == ["sess-tip"]
        assert "refresh queued" in reply.lower()

        db = _FakeDB()
        runner = _make_runner(db)
        await runner._handle_refresh_command(_make_event("/refresh atip-1"))
        assert db.requests == ["sess-a1"]

    @pytest.mark.asyncio
    async def test_unknown_prefix_is_rejected(self):
        db = _FakeDB()
        runner = _make_runner(db)
        reply = await runner._handle_refresh_command(_make_event("/refresh nope-99"))
        assert db.requests == []
        assert "nope-99" in reply

    @pytest.mark.asyncio
    async def test_cold_session_without_stored_conversation_gets_a_clear_reply(self):
        db = _FakeDB(stored_prompt=False)
        runner = _make_runner(db)
        reply = await runner._handle_refresh_command(_make_event("/refresh"))
        assert db.requests == []
        assert "no stored conversation" in reply.lower()


class TestProfileWideScope:
    @pytest.mark.asyncio
    async def test_bare_refresh_never_reaches_the_profile_wide_scope(self):
        db = _FakeDB()
        bombed = []

        def never_all():
            bombed.append("count_with_stored_prompt")
            raise AssertionError("bare /refresh touched the /refresh all scope")

        db.sessions.count_with_stored_prompt = never_all
        runner = _make_runner(db)

        async def never_confirm(**kwargs):
            bombed.append("confirm")
            raise AssertionError("bare /refresh reached the destructive-slash confirm")

        runner._maybe_confirm_destructive_slash = never_confirm
        reply = await runner._handle_refresh_command(_make_event("/refresh"))
        assert bombed == []
        assert db.requests == ["sess-conv-1"]
        assert "refresh queued" in reply.lower()

    @pytest.mark.asyncio
    async def test_all_goes_through_destructive_confirmation(self):
        db = _FakeDB()
        runner = _make_runner(db)
        seen = {}

        async def fake_confirm(*, event, command, title, detail, execute):
            seen.update(command=command, title=title, count_in_detail="7" in detail)
            return await execute()

        runner._maybe_confirm_destructive_slash = fake_confirm
        reply = await runner._handle_refresh_command(_make_event("/refresh all"))
        assert seen == {"command": "refresh", "title": "/refresh all", "count_in_detail": True}
        assert db.requests == [None]
        assert "7 session(s)" in reply


class TestGatewayCommandPolicy:
    def test_local_session_policy_for_refresh(self):
        from gateway.session_commands import REFUSAL_HINTS, command_verdict

        assert command_verdict("refresh", "") == "control"
        assert command_verdict("refresh", "root-123") == "control"
        assert command_verdict("refresh", "all") == "refused"
        assert command_verdict("refresh", "--all") == "refused"
        assert "hermes sessions refresh-prompts" in REFUSAL_HINTS["refresh all"]


class TestRealStoreEpochConsumption:
    @pytest.mark.asyncio
    async def test_handler_records_epoch_that_the_next_turn_probe_consumes(self, tmp_path):
        from tests.fixtures.storage_seed import seed_session
        from tests.gateway.fixtures.storage_handles import storage_handle

        home = tmp_path / "home"
        home.mkdir()
        store = storage_handle(home)
        seed_session(store, "sess-real-1", "whatsapp")

        db = store
        runner = _make_runner(db)
        reply = await runner._handle_refresh_command(_make_event("/refresh"), session_id="sess-real-1")
        assert "refresh queued" in reply.lower()
        epoch = store.sessions.prompt_refresh_epoch("sess-real-1")
        assert epoch >= 1

        from agent.prompt_refresh import stored_prompt_refresh_epoch

        class _Agent:
            session_id = "sess-real-1"
            _session_db = store
            persistence = store

        agent = _Agent()
        row = {"model_config": store.sessions.get("sess-real-1").model_config}
        assert stored_prompt_refresh_epoch(agent, row) == epoch
        # Consumed once stamped: a later probe with the applied epoch no longer fires.
        store.sessions.patch_model_config("sess-real-1", {"prompt_refresh_epoch": epoch})
        agent2 = _Agent()
        row2 = {"model_config": store.sessions.get("sess-real-1").model_config}
        assert stored_prompt_refresh_epoch(agent2, row2) == 0
