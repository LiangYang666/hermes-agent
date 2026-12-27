#!/usr/bin/env python3
"""Portable fixture for GitHub issue hermes-studio #178 (compaction scheduling).

Drives the REAL production functions on one synthetic codex Responses agent and a
recording summary transport (the summary model call is the only network call replaced):

  * ``ContextCompressor`` threshold math / native threshold resolution;
  * ``agent.turn_preflight.compress_after_tool_results`` (post-tool check);
  * ``agent.turn_preflight_gate.run_preflight_gate`` -> ``run_preflight_compression``
    (the pre-dispatch check);
  * ``agent.turn_api_request.build_request_payload`` with the real Responses transport
    kwargs (final pre-send check), captured without sending.

Usage:
  PYTHONPATH=$PWD <python> tests/fixtures/compaction_scheduling/driver.py --expect fixed
  PYTHONPATH=$PWD <python> tests/fixtures/compaction_scheduling/driver.py --expect baseline

Prints one JSON object per check and a final summary; exits non-zero when any expectation
is not met. No network, no private traces, no Studio installation.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCENARIO_PATH = HERE / "scenario.json"
SYSTEM_MESSAGE = "You are helpful."
TOOL_NAME = "read_file"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _have_policy() -> bool:
    try:
        import agent.compaction_policy  # noqa: F401
    except Exception:
        return False
    return True


def _decision_name(agent, **kwargs) -> object:
    """Policy decision for reporting; None when the checkout predates the policy module."""
    try:
        from agent.compaction_policy import decide_for_agent
    except Exception:
        return None
    try:
        return decide_for_agent(agent, **kwargs).action
    except Exception:
        return "error"


def _wire_estimate(agent, api_messages: list[dict]) -> int:
    """Payload input estimate using the real planned kwargs + Responses transport preflight."""
    from agent.chat_completion_helpers import estimate_request_context_tokens
    from agent.codex_responses_adapter import drops_replay_item_ids
    from agent.prompt_cache_lifecycle.miss import sent_body
    from agent.turn_api_request import _INPUT_KEYS

    api_kwargs = agent._build_api_kwargs(api_messages, tools_for_api=[])
    if agent.api_mode == "codex_responses":
        api_kwargs = agent._get_transport().preflight_kwargs(
            api_kwargs, allow_stream=False,
            drop_replay_item_ids=drops_replay_item_ids(agent.base_url),
            sanitize_harmony_tokens=agent._is_codex_backend(),
        )
    body = sent_body(api_kwargs)
    return max(0, int(estimate_request_context_tokens([body[k] for k in _INPUT_KEYS if k in body])))


def _calibrate_pad(agent, build_messages, target_wire: int, set_pad) -> int:
    """Adjust one padding message's length until the real payload wire estimate hits target."""
    wire = _wire_estimate(agent, build_messages(0))
    pad = max(0, (target_wire - wire) * 4)
    for _ in range(32):
        set_pad(pad)
        wire = _wire_estimate(agent, build_messages(pad))
        if wire == target_wire:
            break
        delta = (target_wire - wire) * 4
        if delta == 0:
            delta = 1 if target_wire > wire else -1
        pad = max(0, pad + delta)
        if abs(target_wire - wire) <= 1:
            # Within one token: scan the neighbouring characters for an exact hit.
            for adj in range(-8, 9):
                candidate = max(0, pad + adj)
                set_pad(candidate)
                if _wire_estimate(agent, build_messages(candidate)) == target_wire:
                    pad = candidate
                    set_pad(pad)
                    return pad
            break
    set_pad(pad)
    return pad


def _calibrate_tool_length(total_fn, target: int) -> int:
    """Find a tool-result content length whose anchored context tokens equal *target*."""
    lo, hi = 0, 1
    while total_fn(hi) < target and hi < 4_000_000:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if total_fn(mid) < target:
            lo = mid + 1
        else:
            hi = mid
    for n in range(max(0, lo - 4), lo + 5):
        if total_fn(n) == target:
            return n
    return lo


@contextlib.contextmanager
def _hermes_home(config_text: str):
    previous = os.environ.get("HERMES_HOME")
    home = tempfile.mkdtemp(prefix="hermes-compaction-fixture-")
    Path(home, "config.yaml").write_text(config_text, encoding="utf-8")
    os.environ["HERMES_HOME"] = home
    try:
        yield Path(home)
    finally:
        if previous is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = previous


def _build_agent(scenario: dict):
    from run_agent import AIAgent

    agent = AIAgent(
        model=scenario["model"], provider=scenario["provider"], api_mode=scenario["api_mode"],
        base_url=scenario["base_url"], api_key="fixture-key", quiet_mode=True,
        skip_context_files=True, skip_memory=True, enabled_toolsets=[],
    )
    compressor = agent.context_compressor
    # Scenario numbers: 85% of 272000 = 231200 local trigger, native = local - 8192 = 223008.
    compressor.context_length = int(scenario["window"])
    compressor.threshold_tokens = int(scenario["local_trigger_tokens"])
    compressor.max_tokens = int(scenario["reserve_tokens"])
    agent.max_tokens = int(scenario["reserve_tokens"])
    agent._cached_system_prompt = SYSTEM_MESSAGE
    agent._use_prompt_caching = False
    agent.save_trajectories = False
    # Feasibility was already verified by an earlier request on this live route; skip the
    # aux probe (the only other outbound network call this fixture could make).
    from agent.conversation_compression_feasibility import compression_route_identity

    agent._compression_feasibility_checked = True
    agent._compression_feasibility_route = compression_route_identity()
    # Loop-state field the request builder reads (normally initialized by the turn loop).
    agent._empty_content_retries = 0
    return agent, compressor


def run_scenario(scenario: dict | None = None) -> dict:
    """Drive post-tool -> pre-dispatch -> captured outbound request on one agent state."""
    scenario = scenario or _load_json(SCENARIO_PATH)
    config_text = (
        "compression:\n"
        f"  threshold: {scenario['local_threshold_ratio']}\n"
        "  codex_responses_native: auto\n"
        "  prepare_ahead: true\n"
    )
    with _hermes_home(config_text):
        from agent.turn_preflight import compress_after_tool_results
        from agent.turn_preflight_gate import run_preflight_gate
        from agent.turn_api_request import build_request_payload
        from agent.usage_anchor import anchored_context_tokens, capture_usage_anchor

        agent, compressor = _build_agent(scenario)
        window = int(scenario["window"])
        prior_prompt = int(scenario["prior_prompt_tokens"])
        target_after_tools = int(scenario["post_batch_estimate"])

        # --- synthetic prior history whose real wire estimate is the prior prompt --------
        prior = [
            {"role": "user", "content": "x" * 1000},
            {"role": "assistant", "content": "y" * 1000},
        ]

        def _prior_messages(pad: int):
            return [{"role": "system", "content": SYSTEM_MESSAGE},
                    {"role": "user", "content": prior[0]["content"]},
                    {"role": "assistant", "content": "y" * pad}]

        def _set_prior_pad(pad: int) -> None:
            prior[1]["content"] = "y" * pad

        _calibrate_pad(agent, _prior_messages, prior_prompt, _set_prior_pad)
        prior_wire = _wire_estimate(agent, [{"role": "system", "content": SYSTEM_MESSAGE}] + prior)

        anchor = capture_usage_anchor(prior_prompt, 0, prior)
        anchor["prompt_only"] = True
        agent._usage_anchor = anchor
        compressor.last_prompt_tokens = prior_prompt
        agent._request_pressure_anchored = True

        # --- tool batch: assistant tool_calls + one tool result --------------------------
        messages = prior + [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": TOOL_NAME, "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "call_1", "tool_name": TOOL_NAME, "content": ""},
        ]

        def _anchored(n: int) -> int:
            messages[-1]["content"] = "z" * n
            value = anchored_context_tokens(messages, anchor)
            return int(value) if value is not None else 0

        tool_len = _calibrate_tool_length(_anchored, target_after_tools)
        messages[-1]["content"] = "z" * tool_len
        anchored_after_tools = int(anchored_context_tokens(messages, anchor))
        wire_after_tools = _wire_estimate(
            agent, [{"role": "system", "content": SYSTEM_MESSAGE}] + messages,
        )

        # --- recording summary transport (replaces only the summary model network call) --
        events = {"sync_summaries": 0, "background_summaries": 0, "sync_compressions": 0,
                  "summary_threads": []}

        def recording_summary_transport(turns, focus_topic=None, memory_context="", bypass_cooldown=False):
            worker = threading.current_thread().name == "compaction-prepare"
            key = "background_summaries" if worker else "sync_summaries"
            events[key] += 1
            events["summary_threads"].append(threading.current_thread().name)
            return compressor._with_summary_prefix(
                f"Recorded summary of {len(turns)} turns for the compaction fixture."
            )

        compressor._generate_summary = recording_summary_transport

        # Observe synchronous compaction passes (delegating, never replacing) so the fixture
        # counts a blocking pass even when no auxiliary summary model is reachable.
        real_compress_context = agent._compress_context

        def recording_compress_context(*args, **kwargs):
            events["sync_compressions"] += 1
            return real_compress_context(*args, **kwargs)

        agent._compress_context = recording_compress_context

        # --- 1) post-tool check ----------------------------------------------------------
        post_tool = compress_after_tool_results(
            agent, messages=messages, system_message=SYSTEM_MESSAGE, user_message="continue",
            active_system_prompt=SYSTEM_MESSAGE, conversation_history=None,
            compression_attempts=0, max_compression_attempts=3,
            effective_task_id="fixture", final_response=None, turn_exit_reason=None,
            current_turn_user_idx=0,
        )
        after_post_tool = dict(events)
        post_tool_messages = list(post_tool.messages)
        post_tool_decision = (
            _decision_name(agent, estimate=anchored_after_tools, messages=post_tool_messages)
            if _have_policy() else None
        )

        # --- 2) pre-dispatch gate (run_preflight_gate -> run_preflight_compression) -------
        pre_gate = run_preflight_gate(
            agent, request_pressure_tokens=anchored_after_tools,
            _moa_prepared_request=None, pending_moa_prepared_request=None,
            messages=post_tool_messages, system_message=SYSTEM_MESSAGE, user_message="continue",
            active_system_prompt=SYSTEM_MESSAGE, conversation_history=None,
            api_call_count=1, compression_attempts=int(post_tool.compression_attempts),
            max_compression_attempts=3, effective_task_id="fixture", final_response=None,
            failed=False, _turn_exit_reason=None, _compression_timeout_exhausted=False,
            _preflight_compression_blocked=False, _provider_overflow_recovery_pending=False,
            _last_preflight_pressure=None,
        )
        after_pre_dispatch = dict(events)
        pre_dispatch_messages = list(pre_gate.messages)
        pre_dispatch_decision = (
            _decision_name(agent, estimate=anchored_after_tools, messages=pre_dispatch_messages)
            if _have_policy() else None
        )

        # --- 3) captured outbound request through the REAL payload builder ---------------
        api_messages = [{"role": "system", "content": SYSTEM_MESSAGE}] + pre_dispatch_messages
        built = build_request_payload(
            agent, api_messages=api_messages, _moa_prepared_request=None, tools_for_api=[],
            system_message=SYSTEM_MESSAGE, api_call_count=1, api_request_id="fixture-request",
            effective_task_id="fixture", turn_id="fixture-turn",
            deferred_pressure=anchored_after_tools,
        )
        api_kwargs = built.api_kwargs
        from agent.compaction_policy import payload_wire_estimate

        payload_wire = payload_wire_estimate(api_kwargs)
        outbound_cm = bool(api_kwargs.get("context_management"))
        presend_decision = (
            _decision_name(agent, messages=api_messages, payload=api_kwargs)
            if _have_policy() else None
        )

        # Compute the threshold values the real code resolves for this agent.
        from agent.native_compaction import resolve_compact_threshold

        computed_local = int(getattr(compressor, "threshold_tokens", 0) or 0)
        computed_native = int(resolve_compact_threshold(
            getattr(agent, "codex_responses_compact_threshold", None), computed_local,
        ))

        return {
            "scenario": {
                "window": window, "prior_prompt_tokens": prior_prompt,
                "post_batch_estimate": target_after_tools,
                "prior_wire_estimate": prior_wire, "anchored_after_tools": anchored_after_tools,
                "wire_after_tools": wire_after_tools,
                "computed_local_threshold": computed_local,
                "computed_native_threshold": computed_native,
                "reserve_tokens": int(scenario["reserve_tokens"]),
            },
            "observations": {
                "post_tool_sync_summaries": after_post_tool["sync_compressions"],
                "pre_dispatch_sync_summaries": (
                    after_pre_dispatch["sync_compressions"] - after_post_tool["sync_compressions"]
                ),
                "sync_summaries_before_send": after_pre_dispatch["sync_compressions"],
                "sync_summary_model_calls": after_pre_dispatch["sync_summaries"],
                "background_summaries": after_pre_dispatch["background_summaries"],
                "post_tool_decision": post_tool_decision,
                "pre_dispatch_decision": pre_dispatch_decision,
                "presend_decision": presend_decision,
                "computed_local_threshold": computed_local,
                "computed_native_threshold": computed_native,
                "outbound_context_management": outbound_cm,
                "payload_wire_estimate": payload_wire,
                "outbound_compaction_threshold": (
                    api_kwargs["context_management"][0].get("compact_threshold")
                    if isinstance(api_kwargs.get("context_management"), list)
                    and api_kwargs["context_management"]
                    and isinstance(api_kwargs["context_management"][0], dict)
                    else None
                ),
            },
        }


def _matches(expected, actual) -> bool:
    if expected == "any":
        return True
    if isinstance(expected, dict):
        ok = True
        if "gte" in expected:
            ok = ok and isinstance(actual, (int, float)) and actual >= expected["gte"]
        if "lte" in expected:
            ok = ok and isinstance(actual, (int, float)) and actual <= expected["lte"]
        if "ne" in expected:
            ok = ok and actual != expected["ne"]
        return ok
    return actual == expected


def _run(expect: str) -> int:
    expectations = _load_json(HERE / f"expectations.{expect}.json")
    result = run_scenario()
    observations = result["observations"]
    # Threshold checks come from the scenario values; everything else from observations.
    checks = {key: value for key, value in expectations.items() if key not in {"expect", "description"}}
    checks.setdefault("computed_local_threshold", _load_json(SCENARIO_PATH)["local_trigger_tokens"])
    checks.setdefault("computed_native_threshold", _load_json(SCENARIO_PATH)["native_threshold_tokens"])

    print(json.dumps({"event": "scenario", "expect": expect, **result["scenario"]}, sort_keys=True))
    passed = failed = 0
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
