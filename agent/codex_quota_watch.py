"""Background recovery probe for quota-cooling ``openai-codex`` pool entries (#172).

The early-reopen probe on the credential-selection path can only run when a request
needs a credential. A Codex subscription that hit its usage limit is benched and the
provider can disappear from pickers, so no request arrives and the probe never runs --
even after a plan upgrade / redeemed reset / OpenAI-side reset reopened the quota.
The gateway housekeeping thread calls :func:`probe_cooling_codex_quota` on a timer,
which probes cooling Codex rows without depending on request traffic.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def probe_cooling_codex_quota() -> bool:
    """One background pass: lift any reopened Codex quota cooldowns.

    Reuses the pool's existing ``lift_reopened_cooldowns`` (which runs the same
    ``_codex_quota_restored_upstream`` probe and 5-minute per-token throttle as
    selection), so a restored subscription becomes selectable without a request
    having to arrive first. Best-effort: any failure leaves cooldowns untouched.
    """
    try:
        from agent.credential_pool import load_pool

        pool = load_pool("openai-codex")
        if pool is None or not pool.has_credentials():
            return False
        return bool(pool.lift_reopened_cooldowns())
    except Exception:
        logger.debug("Codex quota background probe failed", exc_info=True)
        return False
