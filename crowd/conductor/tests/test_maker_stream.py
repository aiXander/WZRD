"""How a run ended and whether it started right (D5), on streams shaped like real ones. `INIT` and `RESULT_OK` are cut
down from a real run of Claude Code 2.1.316; the error shapes come from the docs, since a real limit can't be forced."""

import pytest

from crowd_conductor.dispatcher import INFRASTRUCTURE, MAKER_FAILURE, SUBMITTED
from crowd_conductor.maker import StreamWatch, check_init, classify

INIT = {"type": "system", "subtype": "init",
        "tools": ["mcp__wzrd__show_info", "mcp__wzrd__upsert_layer", "mcp__crowd__crowd_submit"],
        "mcp_servers": [{"name": "wzrd", "status": "connected", "source": "dynamic"},
                        {"name": "crowd", "status": "connected", "source": "dynamic"}],
        "model": "claude-opus-5-5", "apiKeySource": "none"}
REPLY = {"type": "assistant", "message": {"content": [{"type": "text", "text": "painting"}]}}
RESULT_OK = {"type": "result", "subtype": "success", "is_error": False, "api_error_status": None, "result": "done",
             "num_turns": 7, "total_cost_usd": 1.25}


def rate(status, window="seven_day", resets=1794024000, utilization=0.2):
    return {"type": "rate_limit_event", "rate_limit_info": {
        "status": status, "resetsAt": resets, "rateLimitType": window,
        "unifiedWindows": {window: {"utilization": utilization, "resetsAt": resets, "status": status}}}}


def error_result(text, status=None, subtype="error_during_execution"):
    return {"type": "result", "subtype": subtype, "is_error": True, "api_error_status": status, "result": text,
            "num_turns": 2, "total_cost_usd": 0.1}


def retry(error):
    return {"type": "system", "subtype": "api_retry", "attempt": 1, "error": error}


def watched(*events):
    watch = StreamWatch()
    for event in (INIT, *events):
        watch.feed(event)
    return watch


@pytest.mark.parametrize(("events", "outcome", "pauses"), [
    pytest.param([REPLY, error_result("You've hit your limit · resets 3am")], INFRASTRUCTURE, False, id="limit-text"),
    pytest.param([REPLY, {"type": "assistant", "message": {"content": [{"type": "text", "text": "You've hit your limit"}]}}],
                 INFRASTRUCTURE, False, id="limit-in-a-message-with-no-result"),
    pytest.param([REPLY, rate("rejected")], INFRASTRUCTURE, False, id="rate_limit_info-rejected"),
    pytest.param([REPLY, error_result("Too many requests", 429)], INFRASTRUCTURE, False, id="429"),
    pytest.param([REPLY, retry("rate_limit")], INFRASTRUCTURE, False, id="retry-rate-limit"),
    pytest.param([REPLY, retry("overloaded")], INFRASTRUCTURE, False, id="retry-overloaded"),
    pytest.param([REPLY, retry("server_error")], INFRASTRUCTURE, False, id="retry-server-error"),
    pytest.param([REPLY, error_result("Overloaded", 529)], INFRASTRUCTURE, False, id="529"),
    pytest.param([{"type": "assistant", "error": "authentication_failed", "message": {"content": []}}],
                 INFRASTRUCTURE, True, id="authentication_failed"),
    pytest.param([error_result("Please run /login")], INFRASTRUCTURE, True, id="please-login"),
    pytest.param([REPLY, RESULT_OK], MAKER_FAILURE, False, id="ended-without-a-piece"),
    pytest.param([REPLY], MAKER_FAILURE, False, id="died-with-no-result"),
    # Signals the run got past aren't why it ended.
    pytest.param([retry("overloaded"), REPLY, RESULT_OK], MAKER_FAILURE, False, id="a-retry-that-recovered"),
    pytest.param([REPLY, rate("rejected"), rate("allowed"), RESULT_OK], MAKER_FAILURE, False, id="limit-lifted"),
    pytest.param([REPLY, rate("allowed_warning"), RESULT_OK], MAKER_FAILURE, False, id="a-warning-is-not-a-limit"),
])
def test_how_a_run_ended(events, outcome, pauses):
    result = classify(watched(*events), submitted=False, returncode=1, seen_unrecognised=set())
    assert result.outcome == outcome
    assert bool(result.pause) == pauses


def test_a_sigtermd_run_with_no_result_is_a_maker_failure_unless_the_conductor_stopped_it():
    """Exit 143 and no `result`. When the Conductor did the stopping, `test_real_maker` shows it books its own reason."""
    result = classify(watched(REPLY), submitted=False, returncode=143, seen_unrecognised=set())
    assert result.outcome == MAKER_FAILURE and "143" in result.error


@pytest.mark.parametrize("events", [
    [REPLY, RESULT_OK], [REPLY, error_result("You've hit your limit")], [rate("rejected")], [],
], ids=["clean", "limit-afterwards", "rejected", "no-result"])
def test_submitted_is_success_whatever_the_rest_says(events):
    assert classify(watched(*events), submitted=True, returncode=143).outcome == SUBMITTED


def test_an_unrecognised_is_error_is_infrastructure_the_first_time_only():
    seen = set()
    odd = error_result("Something nobody has seen")
    first = classify(watched(odd), submitted=False, returncode=1, seen_unrecognised=seen)
    second = classify(watched(odd), submitted=False, returncode=1, seen_unrecognised=seen)
    other = classify(watched(error_result("Something else")), submitted=False, returncode=1, seen_unrecognised=seen)
    assert (first.outcome, second.outcome, other.outcome) == (INFRASTRUCTURE, MAKER_FAILURE, INFRASTRUCTURE)


def test_usage_and_the_limits_reset_time_come_through():
    result = classify(watched(rate("rejected", resets=1800000000), error_result("You've hit your limit")),
                      submitted=False, returncode=1)
    assert result.resets_at == 1800000000 and result.claude_usd == 0.1 and result.turns == 2


def test_the_gauge_keeps_the_latest_reading_per_window():
    watch = watched(rate("allowed", "seven_day", utilization=0.2), rate("allowed", "five_hour", utilization=0.4),
                    rate("allowed", "seven_day", utilization=0.3))
    assert {w: v["utilization"] for w, v in watch.windows.items()} == {"seven_day": 0.3, "five_hour": 0.4}


@pytest.mark.parametrize(("change", "says"), [
    pytest.param({"tools": [*INIT["tools"], "mcp__claude_ai_Gmail__send_message"]}, "Gmail", id="connector-leaked-in"),
    pytest.param({"tools": [*INIT["tools"], "Bash"]}, "Bash", id="a-shell"),
    pytest.param({"mcp_servers": [INIT["mcp_servers"][0], {"name": "crowd", "status": "failed"}]}, "crowd", id="crowd-down"),
    pytest.param({"mcp_servers": INIT["mcp_servers"][:1]}, "crowd is missing", id="crowd-skipped-as-invalid"),
    pytest.param({"mcp_server_errors": [{"name": "crowd", "error": "bad entry"}]}, "bad entry", id="server-errors"),
    pytest.param({"mcp_servers": [*INIT["mcp_servers"], {"name": "gmail", "status": "connected"}]}, "gmail", id="extra-server"),
])
def test_a_bad_init_is_named(change, says):
    assert says in "; ".join(check_init({**INIT, **change}))


def test_a_good_init_passes():
    assert check_init(INIT) == []
