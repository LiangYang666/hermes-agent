# Compaction scheduling fixture (issue hermes-studio #178)

Portable, offline reproduction of the "native at post-tool, synchronous at pre-dispatch"
compaction-scheduling gap. It drives the real production functions on one synthetic
`codex_responses` agent and replaces only the summary model network call with a recording
stub; the outbound request is built through `build_request_payload` and captured without
sending. No network, no private traces, no Studio installation.

## Files

| File | Purpose |
|---|---|
| `scenario.json` | Issue numbers: window 272000, prior provider prompt 176505, post-batch anchored estimate 233686, local trigger 231200 (85%), native threshold 223008 (local − 8192), explicit safe reserve 32768. |
| `expectations.fixed.json` | Expected behaviour after #178: post-tool native, pre-dispatch native, final pre-send native, 0 synchronous summaries before send, `context_management` present on the outbound Responses payload. |
| `expectations.baseline.json` | Upstream Hermes v1.1.1 / `main@95e707d1` before #178: a synchronous local summary can run right after tools (≥ 1 sync summary before send). |
| `driver.py` | Builds the agent/messages, runs `compress_after_tool_results` → `run_preflight_gate` (`run_preflight_compression`) → `build_request_payload`, prints one JSON line per check and a final summary; exit code non-zero on any failed expectation. |

## Run — fixed behaviour (this branch)

```bash
cd /path/to/hermes-agent-111-usage
PYTHONPATH=$PWD /Users/liang/Project/hermes-agent/.venv/bin/python \
  tests/fixtures/compaction_scheduling/driver.py --expect fixed
```

Expected final line (7 checks):

```json
{"event": "summary", "expect": "fixed", "passed": 7, "failed": 0, "ok": true}
```

The fixture calibrates its synthetic history so the real payload wire estimate is exactly
176505 before the tool batch and the anchored estimate after the tool batch is exactly
233686 (payload wire estimate 233664, still inside `233686 + 32768 + 4096 <= 272000`).

## Run — upstream baseline (before #178)

On an upstream checkout at v1.1.1 or `main@95e707d1` (where this fixture's `agent/compaction_policy.py`
does not exist yet):

```bash
cd /path/to/upstream-hermes-agent
PYTHONPATH=$PWD /path/to/python \
  tests/fixtures/compaction_scheduling/driver.py --expect baseline
```

Expected final line (6 checks: 4 observations + 2 threshold values):

```json
{"event": "summary", "expect": "baseline", "passed": 6, "failed": 0, "ok": true}
```

On this fixed branch `--expect baseline` intentionally fails the two sync-summary checks
(exit code 1), which proves the behaviour changed.

## What the driver actually runs

1. `Agent` construction through `run_agent.AIAgent` with `compression.threshold: 0.85` and
   `compression.codex_responses_native: auto`; the compressor's window/threshold are pinned to
   the scenario (272000 / 231200) and the output reserve is explicitly 32768.
2. `agent.turn_preflight.compress_after_tool_results` with the real usage anchor
   (176505) plus the appended tool batch → anchored 233686.
3. `agent.turn_preflight_gate.run_preflight_gate` → `run_preflight_compression` at 233686.
4. `agent.turn_api_request.build_request_payload` with `deferred_pressure` on the real
   Responses transport kwargs; the payload is inspected, not sent.

Instrumentation (does not change behaviour):
- `compressor._generate_summary` is replaced with a recording stub (the summary model call is
  the only network call replaced).
- `agent._compress_context` is wrapped by a delegating counter, so synchronous compaction
  attempts are counted even when no auxiliary summary provider is configured.
- `agent._compression_feasibility_checked` is set because a live session already passed the
  one-time auxiliary probe; this keeps the fixture offline.

If a sync summary is attempted by a broken build, the summary stub still returns text; no
real credentials are read or sent.

## Live provider check (separate; never part of this fixture)

`tests/agent/test_native_compaction_live.py` is marked `pytest.mark.live` and env-gated on
`HERMES_LIVE_COMPACTION_TEST=1` plus a real provider credential. It is excluded by the repo's
default `addopts` (`-m 'not integration and not live'`) and must be run explicitly; this
fixture never runs it and never needs a credential.


## Issue hermes-studio #179 — recovery + structured status fixture

`driver_179.py` extends this directory for issue #179 (built on the same scenario numbers):
window 272000, safety margin 4096, output reserves swept on both sides of the native-send
boundary for payload wire estimates **266878** (boundary 1026) and **234693** (boundary 33211),
plus an **unknown** reserve. Every case is checked against the *captured* request:

- `build_request_payload` → sent payload (`sent`), or `RequestCompactionNeeded`;
- for over-window cases the real `run_preflight_gate` → `run_preflight_compression` with a
  recording `agent.client.responses.create` (subscription-shaped `compaction_trigger`, no
  standalone `/responses/compact`), plus the checkpointed continuation messages;
- the pre-send precedence case (deferred marker + unsafe request) and the gateway
  settlement (`gateway.session_results.prepare_result`) of a soft deferral;
- the structured status wire (`_meta.hermes.statusKind == "compaction"` and the exact
  `_meta.hermes.compaction` object; legacy frames unchanged).

| File | Purpose |
|---|---|
| `scenario_179.json` | Sweep definition: estimates, boundaries, reserve labels (`b_minus_1`, `b`, `b_plus_1`, `over`, `unknown`). |
| `expectations_179.fixed.json` | After #179: native at/below the boundary, background just over it, over-window → **1** `compaction_trigger` request + **0** blocking local summaries + checkpointed continuation, unknown reserve → **0** checkpoint requests (`unknown_reserve` fallback), soft deferral settles non-failed with `["waiting", "cancelled"]` phases, structured status fields exact (134 checks). |
| `expectations_179.baseline.json` | Pre-#179 behaviour: soft defer, `error` on the deferred result, settled `failed`, 0 checkpoint requests, no structured status. On this fixed branch all 10 baseline checks fail (exit 1), proving the changed behaviour. |
| `driver_179.py` | Runs the sweep + precedence + settlement + status checks, one JSON line per check, non-zero exit on failure. |

Run it from any directory, with or without a personal `~/.hermes/config.yaml`: every case builds
its agent **inside** a temporary `HERMES_HOME` whose config enables compression with
`prepare_ahead: true` (the boundary sweep asserts the background branch), and the background
prepared pass is awaited deterministically before `background_summaries` is read. An ambient
config with compression disabled or prepared passes off therefore cannot change the result.

```bash
cd /path/to/hermes-agent-111-compaction
PYTHONPATH=$PWD /Users/liang/Project/hermes-agent/.venv/bin/python \
  tests/fixtures/compaction_scheduling/driver_179.py --expect fixed
# final line: {"event": "summary", "expect": "fixed", "failed": 0, "ok": true, "passed": 134}

PYTHONPATH=$PWD /Users/liang/Project/hermes-agent/.venv/bin/python \
  tests/fixtures/compaction_scheduling/driver_179.py --expect baseline
# exit 1: 0 passed, 10 failed (the pre-fix expectations no longer hold)
```
