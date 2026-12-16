"""`config.set key="project_skills"` — the cockpit's trust card, answered through the owner.

The agent lives in the gateway process, so that is where the decision has to land: it writes the
profile's own config.yaml (atomic replace, the same file `hermes skills trust` maintains) and drops
the cached skills section, otherwise the next turn would still build its prompt from the old answer.
The repo comes from the SESSION's policy cwd — a cockpit session is usually in a repo of its own.

Regression for #145: the last two tests here drive the REAL owner writer. The fixture below mocks it
with a contract-honouring shim, so an `_edit` that returns a scalar fails loudly instead of being
smoothed over — the shipped bug was exactly that, and every test in this file was green while the
cockpit's trust switch crashed on every click.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest
import hermes_yaml as yaml

from gateway import session_tui_config
from persistence.core.errors import AuthorityRefusal


def _repo(tmp_path):
    root = tmp_path / "checkout"
    (root / ".git").mkdir(parents=True)
    for name in ("deploy", "triage"):
        d = root / ".agents" / "skills" / name
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: d\n---\n\nbody\n")
    return root


@pytest.fixture
def wired(monkeypatch, tmp_path):
    repo = _repo(tmp_path)
    cfg = {}
    cleared = []
    monkeypatch.setattr(session_tui_config, "_write_profile_config",
                        lambda connection, edit: edit(cfg)[0])
    monkeypatch.setattr("agent.prompt_builder.clear_skills_system_prompt_cache",
                        lambda **kwargs: cleared.append(kwargs))
    policy = SimpleNamespace(cwd=str(repo))
    return repo, cfg, cleared, policy


def test_trusting_the_sessions_repo_writes_the_profile_and_drops_the_cache(wired):
    repo, cfg, cleared, policy = wired
    result = session_tui_config._set_project_skills(None, policy, "trusted")
    assert result == {"key": "project_skills", "value": "trusted", "root": str(repo), "changed": True}
    assert cfg["skills"]["trusted_project_dirs"] == [str(repo)]
    assert cleared, "the next turn would otherwise reuse the prompt built without these skills"


def test_a_repeat_answer_says_nothing_changed_and_keeps_the_cache(wired):
    repo, cfg, cleared, policy = wired
    session_tui_config._set_project_skills(None, policy, "trusted")
    cleared.clear()
    assert session_tui_config._set_project_skills(None, policy, "trusted")["changed"] is False
    assert cleared == []


def test_never_ask_records_the_answer_and_untrusts(wired):
    repo, cfg, _cleared, policy = wired
    session_tui_config._set_project_skills(None, policy, "trusted")
    session_tui_config._set_project_skills(None, policy, "ignore")
    assert cfg["skills"]["trusted_project_dirs"] == []
    assert cfg["skills"]["project_skills_ignored"] == [str(repo)]


def test_a_profile_level_call_has_no_repo_to_answer_for(wired):
    """Without a session there is no cwd, so there is no honest answer: refuse, never the gateway's
    own cwd (that would trust whatever directory the daemon happens to run in)."""
    _repo, cfg, _cleared, _policy = wired
    with pytest.raises(AuthorityRefusal):
        session_tui_config._set_project_skills(None, None, "trusted")
    assert cfg == {}


def test_an_unknown_value_is_refused(wired):
    _repo, cfg, _cleared, policy = wired
    with pytest.raises(AuthorityRefusal):
        session_tui_config._set_project_skills(None, policy, "sure")
    assert cfg == {}


def _owner_home(tmp_path, monkeypatch, *, managed=None):
    """A throwaway profile home for the REAL owner writer. Returns (home, connection).

    `managed` is the managed-scope config.yaml TEXT, not a path: a non-None value points
    HERMES_MANAGED_DIR at a fresh directory holding exactly that text."""
    from hermes_cli import managed_scope
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("skills: {}\n")
    if managed is not None:
        managed_dir = tmp_path / "managed"
        managed_dir.mkdir()
        (managed_dir / "config.yaml").write_text(managed)
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed_dir))
        managed_scope.invalidate_managed_cache()
    monkeypatch.setattr("agent.prompt_builder.clear_skills_system_prompt_cache", lambda **kwargs: None)
    return home, SimpleNamespace(authority=SimpleNamespace(profile_id=str(home)))


def test_the_real_owner_writer_lands_the_decision_on_disk(tmp_path, monkeypatch):
    """#145: the contract is `edit(raw) -> (result, written leaves)`. Driving the real writer is what
    proves the trust switch persists at all — it used to unpack a bool and crash on every click, so
    the configuration never reached disk while the UI reported the answer."""
    repo = _repo(tmp_path)
    home, connection = _owner_home(tmp_path, monkeypatch)
    result = session_tui_config._set_project_skills(
        connection, SimpleNamespace(cwd=str(repo)), "trusted")
    assert result == {"key": "project_skills", "value": "trusted", "root": str(repo), "changed": True}
    written = yaml.safe_load((home / "config.yaml").read_text()) or {}
    assert written["skills"]["trusted_project_dirs"] == [str(repo)]


def test_a_managed_pinned_leaf_refuses_the_whole_edit_and_writes_nothing(tmp_path, monkeypatch):
    """The reported leaves are exactly what the managed-scope check intersects, so pinning one has to
    refuse the edit before anything is written. A scalar return made that check unreachable, not
    merely wrong: the crash happened upstream of it."""
    from hermes_cli import managed_scope
    repo = _repo(tmp_path)
    home, connection = _owner_home(tmp_path, monkeypatch,
                                   managed="skills:\n  trusted_project_dirs: [pinned]\n")
    before = (home / "config.yaml").read_text()
    try:
        with pytest.raises(AuthorityRefusal) as refused:
            session_tui_config._set_project_skills(
                connection, SimpleNamespace(cwd=str(repo)), "trusted")
        assert (refused.value.reason, refused.value.field) == (
            "permission_denied", "skills.trusted_project_dirs")
        assert (home / "config.yaml").read_text() == before
    finally:
        managed_scope.invalidate_managed_cache()
