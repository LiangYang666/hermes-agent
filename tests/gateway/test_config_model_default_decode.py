"""Gateway read side decodes a qualified ``model.default`` beside a contradictory provider.

Regression for the profile-default path that lost its decode when the in-process ACP adapter
was removed: ``model.default: openai-codex:gpt-6.3-astra`` with ``model.provider: custom:entry``
and the old custom endpoint must route to openai-codex with the bare model id — and warn with
both keys — instead of sending the qualified string to the old endpoint (HTTP 400).
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.model_default_decode import decode_model_default, normalize_model_block


POISON = {
    'model': {
        'default': 'openai-codex:gpt-6.3-astra',
        'provider': 'custom:entry',
        'base_url': 'http://127.0.0.1:1/v1',
        'api_mode': 'chat_completions',
    },
    'providers': {'entry': {'base_url': 'http://127.0.0.1:1/v1'}},
}


def test_normalize_decodes_prefixed_default_and_drops_old_endpoint():
    config, model, provider = normalize_model_block(POISON)
    assert (model, provider) == ('gpt-6.3-astra', 'openai-codex')
    assert config['model'] == {'default': 'gpt-6.3-astra', 'provider': 'openai-codex'}
    # the input snapshot is never mutated
    assert POISON['model']['default'] == 'openai-codex:gpt-6.3-astra'


@pytest.mark.parametrize(('raw', 'provider'), [
    ('gpt-6.3-astra', 'openai-codex'),
    ('deepseek-v4-pro', 'deepseek'),
    ('anthropic/claude-opus-4.6', 'openrouter'),
])
def test_plain_and_aggregator_slugs_pass_through(raw, provider):
    config = {'model': {'default': raw, 'provider': provider}}
    normalized, model, out_provider = normalize_model_block(config)
    assert normalized is config
    assert (model, out_provider) == (raw, provider)


def test_decode_warns_naming_both_keys(caplog):
    with caplog.at_level(logging.WARNING, logger='gateway.run'):
        assert decode_model_default(
            'openai-codex:gpt-6.3-astra', 'custom:entry', config=POISON) == ('gpt-6.3-astra', 'openai-codex')
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any('model.default' in m and 'model.provider' in m
               and 'openai-codex' in m and 'custom:entry' in m for m in messages), messages


def test_gateway_model_resolution_returns_the_bare_id(caplog):
    from gateway import run
    with caplog.at_level(logging.WARNING, logger='gateway.run'):
        assert run._resolve_gateway_model(POISON) == 'gpt-6.3-astra'
    assert any('model.provider' in r.getMessage() for r in caplog.records)


def test_policy_effective_and_profile_target_are_decoded():
    from gateway.session_policy import build_policy, profile_target
    policy = build_policy({'source': 'cli', 'cwd': '/tmp'}, POISON)
    frozen = policy.config()
    assert frozen['model']['default'] == 'gpt-6.3-astra'
    assert frozen['model']['provider'] == 'openai-codex'
    assert 'base_url' not in frozen['model'] and 'api_mode' not in frozen['model']
    assert profile_target(frozen) == ('gpt-6.3-astra', 'openai-codex')


def test_route_runtime_requests_the_prefix_provider_with_the_bare_model(monkeypatch):
    from gateway.session_policy import build_policy
    from gateway.session_worker_construct import route_runtime
    from hermes_cli import runtime_provider

    policy = build_policy({'source': 'cli', 'cwd': '/tmp'}, POISON)
    seen = {}

    def fake_resolve(*args, **kwargs):
        seen['requested'] = kwargs.get('requested')
        seen['target_model'] = kwargs.get('target_model')
        seen['frozen'] = runtime_provider._get_model_config()
        return {'provider': 'openai-codex', 'base_url': 'https://chatgpt.com/backend-api/codex',
                'api_key': 'oauth-token', 'api_mode': 'codex_responses'}, None

    monkeypatch.setattr(runtime_provider, 'resolve_runtime_with_fallback', fake_resolve)
    monkeypatch.setattr(runtime_provider, '_resolve_codex_runtime', lambda *a, **k: None, raising=False)
    monkeypatch.setattr('hermes_cli.runtime_provider_custom._resolve_named_custom_runtime',
                        lambda **kwargs: None)
    frozen, model = policy.effective()
    runtime, fallback = route_runtime(policy, frozen, model, None, fallback=True)
    assert fallback is None
    assert runtime['provider'] == 'openai-codex'
    assert seen['requested'] == 'openai-codex'
    assert seen['target_model'] == 'gpt-6.3-astra'
    assert seen['frozen']['provider'] == 'openai-codex'
    assert 'base_url' not in seen['frozen']


def test_resolve_runtime_agent_kwargs_uses_decoded_provider(monkeypatch):
    from gateway import run
    from hermes_cli import runtime_provider
    seen = {}

    def fake_walker(config, **kwargs):
        seen['config'] = config
        seen['requested'] = kwargs.get('requested')
        seen['target_model'] = kwargs.get('target_model')
        return {'provider': 'openai-codex', 'base_url': 'https://chatgpt.com/backend-api/codex',
                'api_key': 'oauth-token', 'api_mode': 'codex_responses'}, None

    monkeypatch.setattr(run, '_load_gateway_config', lambda: dict(POISON))
    monkeypatch.setattr(runtime_provider, 'resolve_runtime_with_fallback', fake_walker)
    kwargs = run._resolve_runtime_agent_kwargs()
    assert kwargs['provider'] == 'openai-codex'
    assert seen['requested'] == 'openai-codex'
    assert seen['target_model'] == 'gpt-6.3-astra'
    assert seen['config']['model'] == {'default': 'gpt-6.3-astra', 'provider': 'openai-codex'}


def test_new_process_reloads_a_consistent_cross_provider_default(tmp_path):
    """Restart leg: a fresh interpreter reading config.yaml routes the bare id to openai-codex."""
    home = tmp_path / '.hermes'
    home.mkdir()
    (home / 'config.yaml').write_text(
        "model:\n  default: gpt-6.3-astra\n  provider: openai-codex\n", encoding='utf-8')
    script = (
        "import os\n"
        "from gateway import run\n"
        "from gateway.session_policy import present_sections\n"
        "from pathlib import Path\n"
        "run._hermes_home = Path(os.environ['HERMES_HOME'])\n"
        "cfg = run._load_gateway_config()\n"
        "print('MODEL=' + run._resolve_gateway_model())\n"
        "print('PROVIDER=' + str((present_sections(cfg).get('model') or {}).get('provider')))\n"
    )
    env = {**os.environ, 'HERMES_HOME': str(home),
           'PYTHONPATH': str(Path(__file__).resolve().parents[2])}
    probe = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, env=env, timeout=120)
    assert probe.returncode == 0, probe.stderr
    assert 'MODEL=gpt-6.3-astra' in probe.stdout
    assert 'PROVIDER=openai-codex' in probe.stdout
