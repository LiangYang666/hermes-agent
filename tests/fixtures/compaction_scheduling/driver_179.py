#!/usr/bin/env python3
"""Portable fixture for GitHub issue hermes-studio #179 (compaction recovery + structured status).

Extends the #178 fixture with the boundary sweeps from the issue: window 272000, 4096 safety
margin, payload wire estimates 266878 and 234693, positive output reserves swept on both sides
of the native-send boundary (1026 / 33211) plus an unknown reserve. Every case is asserted on
the CAPTURED request: the payload produced by the real ``build_request_payload`` and, when the
policy requires it, the real forced preflight pass through ``run_preflight_gate`` with a
recording ``compaction_trigger`` transport (subscription-shaped Responses ``responses.create``,
no standalone ``/responses/compact`` endpoint).

Also records the pre-send precedence (deferred marker + unsafe request) and the gateway
settlement classification of a soft deferral, so ``--expect fixed`` and ``--expect baseline``
differ on real behaviour.

Usage:
  PYTHONPATH=$PWD <python> tests/fixtures/compaction_scheduling/driver_179.py --expect fixed
  PYTHONPATH=$PWD <python> tests/fixtures/compaction_scheduling/driver_179.py --expect baseline

No network, no private traces, no Studio installation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

sys.path.insert(0, str(HERE))
import driver as base  # noqa: E402

SCENARIO_PATH = HERE / "scenario_179.json"
STATUS_KEYS = [
    "id", "phase", "method", "fallbackReason", "elapsedMs", "adopted", "retained", "retryable",
]


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _messages_for(agent, pad: int) -> list[dict]:
    return [
        {"role": "system", "content": base.SYSTEM_MESSAGE},
        {"role": "user", "content": "Start the work. " + ("p" * 400)},
        {"role": "assistant", "content": "y" * pad},
        {"role": "user", "content": "Continue with the large task."},
    ]


def _set_pad_factory(messages: list[dict]):
    stripped = [m for m in messages if m["role"] != "system"]

    def _build(pad: int) -> list[dict]:
        return [{"role": "system", "content": base.SYSTEM_MESSAGE}] + stripped

    def _set(pad: int) -> None:
        for m in messages:
            if m["role"] == "assistant" and not m.get("tool_calls"):
                m["content"] = "y" * pad

    return _build, _set


def _config_text(scenario: dict) -> str:
    """The isolated ``HERMES_HOME`` config every case runs under.

    Compression is enabled explicitly and ``prepare_ahead`` is on: the boundary sweep asserts the
    background branch (`b_plus_1` expects one prepared pass), so the fixture must not depend on
    whatever the ambient ``~/.hermes`` config (or pytest's isolated home) happens to say.
    """
    return (
        "compression:\n"
        "  enabled: true\n"
        f"  threshold: {scenario['local_threshold_ratio']}\n"
        "  codex_responses_native: auto\n"
        "  prepare_ahead: true\n"
    )


def _calibrate(agent, messages: list[dict], target: int) -> int:
    build_messages, set_pad = _set_pad_factory(messages)

    def _wire(pad: int) -> int:
        stripped = build_messages(pad)
        return base._wire_estimate(agent, stripped)

    wire = _wire(0)
    pad = max(0, (target - wire) * 4)
    for _ in range(40):
        set_pad(pad)
        wire = _wire(pad)
        if wire == target:
            break
        delta = (target - wire) * 4
        if delta == 0:
            delta = 1 if target > wire else -1
        pad = max(0, pad + delta)
        if abs(target - wire) <= 1:
            for adj in range(-8, 9):
                candidate = max(0, pad + adj)
                set_pad(candidate)
                if _wire(candidate) == target:
                    pad = candidate
                    break
            break
    set_pad(pad)
    return _wire(pad)


def _run_case(scenario: dict, estimate: int, reserve: int | None, label: str) -> dict[str, object]:
    from agent.turn_preflight_gate import run_preflight_gate
    from agent.turn_api_request import RequestCompactionNeeded, build_request_payload

    config_text = _config_text(scenario)
    # Oversized tool batch: the ordinary request carries the full result, the checkpoint request
    # may send a bounded representation of it (call/result pairing kept).
    tool_body = "TOOLHEAD " + ("t" * 600_000) + " TOOLTAIL"
    messages = [
        {"role": "system", "content": base.SYSTEM_MESSAGE},
        {"role": "user", "content": "Start the work. " + ("p" * 400)},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "tool_name": "read_file", "content": tool_body},
        {"role": "assistant", "content": "y" * 2000},
        {"role": "user", "content": "Continue with the large task."},
    ]
    events = {"checkpoint_requests": 0, "sync_summaries": 0, "background_summaries": 0,
              "sync_compressions": 0}
    gate_events = {"checkpoint_requests": 0, "sync_summaries": 0}

    def recording_summary(turns, focus_topic=None, memory_context="", bypass_cooldown=False):
        key = "background_summaries" if __import__("threading").current_thread().name == "compaction-prepare" else "sync_summaries"
        events[key] += 1
        gate_events[key] = gate_events.get(key, 0) + 1
        return compressor._with_summary_prefix(
            f"Recorded summary of {len(turns)} turns for the #179 fixture."
        )

    def recording_checkpoint(**kwargs):
        events["checkpoint_requests"] += 1
        gate_events["checkpoint_requests"] += 1
        body = kwargs.get("extra_body") or kwargs
        items = body.get("input") or []
        if not items or items[-1] != {"type": "compaction_trigger"}:
            raise AssertionError("checkpoint request did not end with compaction_trigger")
        return SimpleNamespace(
            status="completed",
            output=[SimpleNamespace(type="compaction", id="fixture-cmp", encrypted_content="fixture-enc")],
        )

    real_compress_context = None  # bound after the agent is built inside the isolated home

    def recording_compress_context(*args, **kwargs):
        events["sync_compressions"] += 1
        return real_compress_context(*args, **kwargs)

    fake_client = SimpleNamespace(
        responses=SimpleNamespace(create=recording_checkpoint),
        close=lambda *a, **k: None,
    )

    def _go() -> dict[str, object]:
        out: dict[str, object] = {}
        # Calibrate AFTER the temp HERMES_HOME is in place (config affects thresholds).
        with patch.object(agent, "client", fake_client):
                aligned = _calibrate(agent, messages, estimate)
                out["wire_error"] = aligned - estimate
                api_messages = [{"role": "system", "content": base.SYSTEM_MESSAGE}] + messages

                def _payload() -> dict:
                    return agent._build_api_kwargs(api_messages, tools_for_api=[])

                from contextlib import nullcontext

                from agent.compaction_policy import decide_for_agent, payload_wire_estimate

                caps_ctx = (
                    patch("agent.models_dev.get_model_capabilities", lambda *a, **k: None)
                    if reserve is None else nullcontext()
                )
                with caps_ctx:
                    decision = decide_for_agent(agent, messages=api_messages, payload=_payload())
                    out["decision"] = decision.action
                    out["reason"] = decision.reason

                    required = False
                    try:
                        built = build_request_payload(
                            agent, api_messages=api_messages, _moa_prepared_request=None,
                            tools_for_api=[], system_message=base.SYSTEM_MESSAGE,
                            api_call_count=1, api_request_id="fixture-179",
                            effective_task_id="fixture-179", turn_id="fixture-turn",
                            deferred_pressure=estimate,
                        )
                        out["build_outcome"] = "sent"
                        out["sent_wire_estimate"] = payload_wire_estimate(built.api_kwargs)
                        out["sent_has_context_management"] = bool(built.api_kwargs.get("context_management"))
                    except RequestCompactionNeeded as exc:
                        required = True
                        out["build_outcome"] = "compaction_required"
                        out["escalation_reason"] = exc.decision.reason
                    out["forced_preflight"] = required

                    if required:
                        # The turn loop's response to RequestCompactionNeeded: one forced preflight pass.
                        agent._force_preflight_compaction = True
                        gate = run_preflight_gate(
                            agent, request_pressure_tokens=estimate, _moa_prepared_request=None,
                            pending_moa_prepared_request=None, messages=messages,
                            system_message=base.SYSTEM_MESSAGE, user_message="Continue with the large task.",
                            active_system_prompt=base.SYSTEM_MESSAGE, conversation_history=None,
                            api_call_count=1, compression_attempts=0, max_compression_attempts=3,
                            effective_task_id="fixture-179", final_response=None, failed=False,
                            _turn_exit_reason=None, _compression_timeout_exhausted=False,
                            _preflight_compression_blocked=False, _provider_overflow_recovery_pending=False,
                            _last_preflight_pressure=None,
                        )
                        out["gate_action"] = gate.action
                        attempts = int(gate.compression_attempts)
                        out["gate_compression_attempts"] = attempts
                        decision_meta = getattr(agent, "_last_native_checkpoint_decision", None) or {}
                        out["checkpoint_decision_ok"] = decision_meta.get("ok")
                        out["checkpoint_decision_reason"] = decision_meta.get("reason")
                        out["checkpoint_decision_estimate"] = decision_meta.get("estimate")
                        out["checkpoint_decision_total"] = decision_meta.get("total")
                        has_checkpoint = any(
                            item.get("type") == "compaction"
                            for m in gate.messages
                            for item in (m.get("codex_reasoning_items") or [])
                        )
                        out["continuation_has_checkpoint"] = has_checkpoint
                        out["continuation_sent"] = True
                        out["continuation_summary_present"] = any(
                            "Recorded summary" in str(m.get("content", "")) for m in gate.messages
                        )
                    else:
                        out["checkpoint_decision_ok"] = None
                        out["checkpoint_decision_reason"] = None
                        out["checkpoint_decision_estimate"] = None
                        out["checkpoint_decision_total"] = None
                        out["gate_action"] = None
                        out["gate_compression_attempts"] = 0
                        out["continuation_has_checkpoint"] = False
                        out["continuation_sent"] = False
                        out["continuation_summary_present"] = False
                out["checkpoint_requests"] = events["checkpoint_requests"]
                out["sync_summaries"] = events["sync_summaries"]
                out["background_summaries"] = events["background_summaries"]
        return out

    with base._hermes_home(config_text):
        # Build the agent INSIDE the isolated home: prepared-compaction state, the compressor
        # config and thresholds all come from this config, never from the ambient HERMES_HOME
        # (under pytest that home has compression disabled and the background branch would
        # silently disappear — review finding B1).
        agent, compressor = base._build_agent(scenario)
        agent.max_tokens = reserve
        compressor.max_tokens = reserve
        compressor.last_prompt_tokens = 0
        compressor._generate_summary = recording_summary
        real_compress_context = agent._compress_context
        agent._compress_context = recording_compress_context
        result = _go()
        # The prepared summary runs on a background thread: wait for it deterministically instead
        # of reading the counter while the pass may not have run yet.
        state = getattr(compressor, "prepared_compaction", None)
        if state is not None:
            from tests.waiting import wait_until

            wait_until(
                lambda: state._pending is None and not state.has_running_pass(),
                what="background prepared-compaction pass to finish",
            )
            out_background = events["background_summaries"]
            result["background_summaries"] = out_background
    result["reserve"] = reserve
    result["label"] = label
    return result


def _status_checks() -> dict[str, object]:
    from agent.compaction_status import begin
    from gateway.config import Platform
    from gateway.run import _prepare_gateway_status_message
    from acp_adapter.events import make_status_update

    events: list[dict] = []

    class _Agent:
        session_id = "status-fixture"

        def _emit_status_kind(self, kind, message, *, origin, extra=None):
            events.append({"kind": kind, "message": message, "origin": origin, **(extra or {})})

    run = begin(_Agent(), method="native_checkpoint", emit=False)
    started = run.started()
    completed = run.completed()
    update = make_status_update("compacted", "Context compaction complete", None, None, completed)
    wire = update.model_dump(by_alias=True)["_meta"]["hermes"]
    legacy = make_status_update("compacting", "Compacting context").model_dump(by_alias=True)["_meta"]["hermes"]
    return {
        "status_fields_exact": list(started) == STATUS_KEYS and list(wire["compaction"]) == STATUS_KEYS,
        "status_kind_compaction": wire["statusKind"] == "compaction",
        "status_only_completed_adopted": (
            started["adopted"] is False and completed["adopted"] is True
            and all(e["compaction"]["adopted"] is False for e in events if e["compaction"]["phase"] != "completed")
        ),
        "status_legacy_frame_has_no_compaction": "compaction" not in legacy and legacy["statusKind"] == "compacting",
        "status_same_id_within_run": {e["compaction"]["id"] for e in events} == {run.id},
        "status_no_percentage": all("%" not in e["message"] for e in events),
        "status_prepared_text_kind_unchanged": _prepare_gateway_status_message(
            Platform.LOCAL, "compaction", "Context compaction started.", "dm",
        ) == "Context compaction started.",
    }


def _precedence_checks() -> dict[str, object]:
    from agent.compression_lock_attestation import (
        DeferredSession, attest_in_place_fenced, deferred_session, lease_bound, withdraw,
    )
    from agent.turn_api_request import RequestCompactionNeeded, RequestDeferred, build_request_payload
    from tests.agent.test_413_compression import _new_test_agent

    agent = _new_test_agent()
    agent._empty_content_retries = 0
    agent.session_id = "test-deferred"
    agent.context_compressor.context_length = 100_000
    agent.context_compressor.threshold_tokens = 50_000
    agent.max_tokens = 40_000
    big = [{"role": "user", "content": "x" * 240_000}]
    # The rescue order applies to an IN-PROCESS attested holder (the policy can still run a
    # forced pass); an unattested holder is a peer process's lock and goes straight to defer
    # (issue #179 review m5, covered by tests/agent/test_issue_179_compaction_recovery.py).
    holder = "holder-inproc-1"
    attest_in_place_fenced(holder, lease_bound(60))
    marker = DeferredSession("test-deferred", holder, lambda: True)
    token = deferred_session.set(marker)
    try:
        try:
            build_request_payload(
                agent, api_messages=big, _moa_prepared_request=None, tools_for_api=[],
                system_message="sys", api_call_count=1, api_request_id="r1",
                effective_task_id="t1", turn_id="turn-1", deferred_pressure=0,
            )
            outcome = "sent"
        except RequestCompactionNeeded:
            outcome = "compaction_required"
        except RequestDeferred:
            outcome = "deferred"
    finally:
        deferred_session.reset(token)
        withdraw(holder)
    return {"deferral_guard_rescue_outcome": outcome}


def _settlement_checks() -> dict[str, object]:
    from agent.conversation_loop import _compression_deferred_result
    from gateway.session_results import prepare_result

    events: list[dict] = []

    class _Compressor:
        threshold_tokens = 231_200
        context_length = 272_000
        max_tokens = 32_768

    agent = SimpleNamespace(
        context_compressor=_Compressor(), session_id="sid-settle",
        _compression_skipped_due_to_lock="holder", _flush_status_buffer=lambda: None,
        _emit_status_kind=lambda kind, message, *, origin, extra=None: events.append(extra),
        iteration_budget=SimpleNamespace(refund=lambda: None),
        _api_call_count=1,
    )
    result = _compression_deferred_result(agent, [{"role": "user", "content": "follow-up"}], 0)
    outcome, stored = prepare_result(
        {"payload": {"text": "follow-up"}}, result["final_response"], "completed",
        {"result": result, "usage": {}},
    )
    phases = [e["compaction"]["phase"] for e in events]
    return {
        "soft_deferral_result_failed_flag": result.get("failed"),
        "soft_deferral_result_has_error": "error" in result,
        "soft_deferral_settled_outcome": outcome,
        "soft_deferral_retained": result.get("retained"),
        "soft_deferral_retryable": result.get("retryable"),
        "soft_deferral_status_phases": phases,
    }


def run_scenario() -> dict:
    scenario = _load_json(SCENARIO_PATH)
    observations: dict[str, object] = {}
    for case_index, case in enumerate(scenario["sweep"]):
        for entry in case["reserves"]:
            label = entry["label"]
            prefix = f"c{case_index}_{label}"
            result = _run_case(scenario, int(case["estimate"]), entry["tokens"], label)
            observations[f"{prefix}_decision"] = result["decision"]
            observations[f"{prefix}_reason"] = result["reason"]
            observations[f"{prefix}_build_outcome"] = result["build_outcome"]
            observations[f"{prefix}_forced_preflight"] = result["forced_preflight"]
            observations[f"{prefix}_checkpoint_requests"] = result["checkpoint_requests"]
            observations[f"{prefix}_sync_summaries"] = result["sync_summaries"]
            observations[f"{prefix}_background_summaries"] = result["background_summaries"]
            observations[f"{prefix}_continuation_has_checkpoint"] = result["continuation_has_checkpoint"]
            observations[f"{prefix}_continuation_summary_present"] = result["continuation_summary_present"]
            observations[f"{prefix}_wire_error"] = result["wire_error"]
            observations[f"{prefix}_gate_action"] = result["gate_action"]
            observations[f"{prefix}_checkpoint_decision_reason"] = result["checkpoint_decision_reason"]
            observations[f"{prefix}_checkpoint_decision_ok"] = result["checkpoint_decision_ok"]
    observations.update(_status_checks())
    observations.update(_precedence_checks())
    observations.update(_settlement_checks())
    return {"observations": observations}


def _matches(expected, actual) -> bool:
    if expected == "any":
        return True
    if isinstance(expected, list):
        return actual == expected
    return actual == expected


def _run(expect: str) -> int:
    expectations = _load_json(HERE / f"expectations_179.{expect}.json")
    result = run_scenario()
    observations = result["observations"]
    checks = {key: value for key, value in expectations.items() if key not in {"expect", "description"}}
    passed = failed = 0
    print(json.dumps({"event": "scenario", "expect": expect, "issue": 179}, sort_keys=True))
    for name, expected in checks.items():
        actual = observations.get(name)
        ok = _matches(expected, actual)
        passed += int(ok)
        failed += int(not ok)
        print(json.dumps({
            "check": name, "expected": expected, "actual": actual, "pass": ok,
        }, sort_keys=True))
    print(json.dumps({
        "event": "summary", "expect": expect, "passed": passed, "failed": failed,
        "ok": failed == 0,
    }, sort_keys=True))
    return 0 if failed == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect", choices=("fixed", "baseline"), required=True)
    args = parser.parse_args(argv)
    return _run(args.expect)


if __name__ == "__main__":
    raise SystemExit(main())
