"""Gateway housekeeping schedules the quota-cooling Codex recovery probe (#172)."""

import gateway.run as gateway_run
from agent import codex_quota_watch


class _Ticks:
    """Stop event that lets the housekeeping loop run exactly ``n`` ticks without sleeping."""

    def __init__(self, n: int):
        self.n, self.left = 0, n

    def is_set(self):
        return self.n >= self.left

    def wait(self, timeout=None):
        self.n += 1
        return True


def test_gateway_housekeeping_runs_codex_quota_probe(monkeypatch):
    calls = []
    monkeypatch.setattr(
        codex_quota_watch, "probe_cooling_codex_quota",
        lambda: calls.append(True) or False,
    )

    gateway_run._start_gateway_housekeeping(_Ticks(5), interval=0)  # ty: ignore[invalid-argument-type]

    assert calls == [True]
