from acp_adapter.elicitation import build_clarify_elicitation


def test_clarify_elicitation_carries_gateway_deadline():
    request = build_clarify_elicitation(
        "session-1",
        {"question": "Pick one", "choices": ["A", "B"], "timeout_s": 45},
    )

    assert request["_meta"] == {"hermes": {"timeoutS": 45}}


def test_clarify_elicitation_omits_deadline_when_not_limited():
    request = build_clarify_elicitation(
        "session-1",
        {"question": "Pick one", "choices": ["A", "B"]},
    )

    assert "_meta" not in request


def test_clarify_elicitation_accepts_explicit_deadline():
    request = build_clarify_elicitation(
        "session-1",
        {"question": "Pick one", "choices": ["A"]},
        timeout_s=600,
    )

    assert request["_meta"] == {"hermes": {"timeoutS": 600}}
