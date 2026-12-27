"""Background Codex quota recovery probe (#172).

A quota-cooling Codex subscription can reopen early (plan upgrade / redeemed reset /
OpenAI-side reset) while no request arrives to trigger the selection-path probe.
The gateway housekeeping timer runs :func:`probe_cooling_codex_quota`, which must
lift the persisted cooldown so the provider returns without manual refresh.
"""

from __future__ import annotations

import base64
import json
import time

import pytest

import hermes_cli.auth as auth_mod
from agent.codex_quota_watch import probe_cooling_codex_quota


def _jwt(claims: dict) -> str:
    def part(payload: dict) -> str:
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    return f"{part({'alg': 'none'})}.{part(claims)}.sig"


def _cooling_store(now: float) -> dict:
    token = _jwt({
        "exp": now + 3600,
        "https://api.openai.com/auth": {"chatgpt_account_id": "acct-plan-upgrade"},
    })
    return {
        "version": 1,
        "providers": {},
        "credential_pool": {
            "openai-codex": [{
                "id": "cred-quota",
                "label": "quota-frozen",
                "auth_type": "oauth",
                "priority": 0,
                "source": "manual:device_code",
                "access_token": token,
                "refresh_token": "rf-quota",
                "last_status": "exhausted",
                "last_status_at": now,
                "last_error_code": 429,
                "last_error_reason": "usage_limit_reached",
                "last_error_message": "The usage limit has been reached",
                "last_error_reset_at": now + 7 * 24 * 3600,
            }],
        },
    }


@pytest.fixture(autouse=True)
def _clean_probe_cache():
    auth_mod._codex_quota_probe_cache.clear()
    yield
    auth_mod._codex_quota_probe_cache.clear()


def _write_home(tmp_path, store: dict):
    home = tmp_path / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "auth.json").write_text(json.dumps(store), encoding="utf-8")
    return home


def test_background_probe_lifts_reopened_codex_cooldown_without_a_request(tmp_path, monkeypatch):
    now = time.time()
    home = _write_home(tmp_path, _cooling_store(now))
    monkeypatch.setenv("HERMES_HOME", str(home))
    calls = []

    def restored(token, **kwargs):
        calls.append(token)
        return True  # plan upgrade / reset redeemed: upstream quota is back

    monkeypatch.setattr(auth_mod, "_probe_codex_quota_restored", restored)

    assert probe_cooling_codex_quota() is True

    assert len(calls) == 1
    row = json.loads((home / "auth.json").read_text(encoding="utf-8"))["credential_pool"]["openai-codex"][0]
    assert row["last_status"] == "ok"
    assert row.get("last_error_code") is None
    from agent.credential_pool import load_pool

    pool = load_pool("openai-codex")
    assert pool.select() is not None


def test_background_probe_keeps_cooldown_when_upstream_still_exhausted(tmp_path, monkeypatch):
    now = time.time()
    home = _write_home(tmp_path, _cooling_store(now))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(auth_mod, "_probe_codex_quota_restored", lambda token, **kwargs: False)

    assert probe_cooling_codex_quota() is False

    row = json.loads((home / "auth.json").read_text(encoding="utf-8"))["credential_pool"]["openai-codex"][0]
    assert row["last_status"] == "exhausted"
    assert row["last_error_code"] == 429
