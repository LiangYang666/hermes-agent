"""DeepSeek provider profile.

V4 defaults to thinking ON when ``extra_body.thinking`` is unset, and then
requires ``reasoning_content`` to be echoed back on later turns (HTTP 400 after
the first tool call otherwise). This profile sets ``thinking`` explicitly and
maps effort onto DeepSeek's ``reasoning_effort``; V3 models are left untouched.
Retired ``deepseek-chat``/``deepseek-reasoner`` IDs are remapped in
``hermes_cli.model_normalize`` before reaching here.
"""

from datetime import UTC, datetime
from typing import Any

from agent.reasoning_effort import DEEPSEEK_V4_EFFORTS, DEEPSEEK_V4_OVERRIDES, thinking_toggle_extras
from providers import register_provider
from providers.base import ProviderProfile


# Version-less canonical ids for thinking-capable DeepSeek models. The 2026-09 Flash
# refresh dropped the ``v<N>`` marker from the public id: ``GET /v1/models`` reports
# ``deepseek-flash`` and the API accepts it directly, so the generation check in
# ``build_api_kwargs_extras`` cannot recognise it.
_THINKING_CAPABLE_IDS: frozenset[str] = frozenset({"deepseek-flash"})


def _balance_url(base_url: str | None) -> str:
    """DeepSeek's account balance lives at the API root, not under /v1 (or /anthropic)."""
    root = (base_url or "https://api.deepseek.com").strip().rstrip("/")
    changed = True
    while changed:
        changed = False
        for suffix in ("/v1", "/beta", "/anthropic"):
            if root.endswith(suffix):
                root = root[: -len(suffix)].rstrip("/")
                changed = True
                break
    return f"{root}/user/balance"


class DeepSeekProfile(ProviderProfile):
    """DeepSeek — extra_body.thinking + top-level reasoning_effort."""

    def account_usage_policy(self):
        # The hidden balance endpoint is read only when a caller explicitly asks for usage
        # (`hermes usage --provider deepseek`, Studio's account-usage endpoint). It reports no
        # plan windows, so automatic catalog reads / picker gauges must leave DeepSeek untouched
        # rather than showing a forever-pending chip.
        return {"fetch_mode": "explicit"}

    def fetch_account_usage(self, *, base_url: str | None = None, api_key: str | None = None):
        """Prepaid balance for /usage via ``GET /user/balance`` (DeepSeek has no plan windows)."""
        import httpx

        from agent.account_usage import AccountUsageSnapshot
        from hermes_cli.runtime_provider import resolve_runtime_provider

        if api_key is not None and not isinstance(api_key, str):
            return None
        runtime = resolve_runtime_provider(requested=self.name, explicit_base_url=base_url, explicit_api_key=api_key)
        token = runtime.get("api_key")
        token = token.strip() if isinstance(token, str) else ""
        if not token:
            return None
        with httpx.Client(timeout=10.0) as client:
            response = client.get(
                _balance_url(runtime.get("base_url") or base_url),
                headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            )
            response.raise_for_status()
        payload = response.json() or {}
        entries: list[dict[str, str]] = []
        for raw in payload.get("balance_infos") or []:
            if not isinstance(raw, dict):
                continue
            currency = str(raw.get("currency") or "").strip()
            if not currency:
                continue
            entries.append({
                "currency": currency,
                "total_balance": str(raw.get("total_balance") or "0"),
                "granted_balance": str(raw.get("granted_balance") or "0"),
                "topped_up_balance": str(raw.get("topped_up_balance") or "0"),
            })
        available = bool(payload.get("is_available"))
        balance = {"available": available, "entries": entries}
        details = [
            f"Balance: {entry['currency']} {entry['total_balance']} "
            f"(granted {entry['granted_balance']}, topped up {entry['topped_up_balance']})"
            for entry in entries
        ]
        if not available and details:
            details.append("Balance is not available for API calls")
        return AccountUsageSnapshot(
            provider=self.name,
            source="balance_api",
            fetched_at=datetime.now(UTC),
            title="DeepSeek balance",
            details=tuple(details),
            balance=balance,
        )

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, model: str | None = None, **context
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        m = (model or "").strip().lower()
        # v4+ only; v3 excluded. Version-less canonicals (``deepseek-flash``) carry the
        # same thinking-mode contract but no ``v<N>`` prefix, so consult the id set too —
        # missing them makes Hermes omit ``thinking``, so the server defaults to on and
        # the user's thinking toggle / effort setting is silently ignored.
        versioned_v4_plus = m.startswith("deepseek-v") and not m.startswith("deepseek-v3")
        if not versioned_v4_plus and m not in _THINKING_CAPABLE_IDS:
            return {}, {}
        # Always set thinking explicitly (default enabled, matching the API default)
        # to avoid the reasoning_content echo trap on subsequent turns.
        extras, top_level = thinking_toggle_extras(
            reasoning_config, DEEPSEEK_V4_EFFORTS, DEEPSEEK_V4_OVERRIDES, always_emit_toggle=True
        )
        # ``{effort: "none"|"false"|"disabled"}`` is also an explicit disable:
        # UI/session surfaces report Off from the effort field even when
        # ``enabled`` is missing or still True (#107238).
        rc = reasoning_config
        effort = (rc.get("effort") or "").strip().lower() if isinstance(rc, dict) else ""
        if rc is not None and effort in {"none", "false", "disabled"}:
            return {"thinking": {"type": "disabled"}}, {}
        return extras, top_level


deepseek = DeepSeekProfile(
    name="deepseek", aliases=("deepseek-chat", "deep-seek"), env_vars=("DEEPSEEK_API_KEY",), display_name="DeepSeek",
    description="DeepSeek — native DeepSeek API", signup_url="https://platform.deepseek.com/",
    fallback_models=("deepseek-v4-pro", "deepseek-flash"), base_url="https://api.deepseek.com/v1",
    default_aux_model="deepseek-flash",
    # Native API implements only ``json_object`` (https://api-docs.deepseek.com/guides/json_mode);
    # ``json_schema`` is a guaranteed HTTP 400 "This response_format type is unavailable now".
    unsupported_response_formats=("json_schema",),
)

register_provider(deepseek)
