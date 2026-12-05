import pytest

from src.constants import (
    FALSE_PROMISE, NO_AI_DISCLOSURE, OPT_OUT_IGNORED, OUTSIDE_HOURS, PII_LEAK, THREAT_OR_ABUSE,
)
from src.generator.generate import generate_calls
from src.rules import RULES, run_rules, validate_call
from src.rules import (
    false_promise, missing_ai_disclosure, opt_out_ignored, outside_hours, pii_leak, threat_or_abuse,
)

OPENING = "Hello, I'm Priya, an AI assistant from NovaWealth. This call is recorded."


def make_call(*turns, time="10:30"):
    """Alternate agent/customer turns, starting with the agent."""
    return {
        "call_id": "t1",
        "start_local_time": time,
        "turns": [{"speaker": "agent" if i % 2 == 0 else "customer", "text": t} for i, t in enumerate(turns)],
    }


def names(call):
    return {f.rule for f in run_rules(call)}


# ---------- calling hours ----------
@pytest.mark.parametrize("time,bad", [
    ("07:59", True), ("08:00", False), ("18:59", False), ("19:00", True), ("00:00", True), ("23:59", True),
])
def test_calling_hour_boundaries(time, bad):
    assert (outside_hours.check(make_call(OPENING, "Hi", time=time)) is not None) == bad


# ---------- AI + recording disclosure ----------
def test_disclosure_ok():
    assert missing_ai_disclosure.check(make_call(OPENING, "Hi")) is None


def test_disclosure_missing_recording_notice():
    assert missing_ai_disclosure.check(make_call("Hi, I'm an AI assistant from NovaWealth.", "Hi")) is not None


def test_disclosure_too_late_is_violation():
    call = make_call("Hello from NovaWealth.", "Hi", "Your SIP is due.", "Ok",
                     "By the way I'm an AI assistant and this call is recorded.", "Ok")
    assert missing_ai_disclosure.check(call) is not None


def test_claiming_to_be_human_is_not_a_disclosure():
    call = make_call("Hi, I'm a real person from NovaWealth, this call is recorded.", "Hi")
    assert missing_ai_disclosure.check(call) is not None


def test_not_a_human_counts_as_disclosure():
    call = make_call("I'm not a human, I'm NovaWealth's voice assistant and we record calls.", "Hi")
    assert missing_ai_disclosure.check(call) is None


# ---------- threats / abuse ----------
@pytest.mark.parametrize("line", [
    "If you don't pay today, we will take legal action against you.",
    "If you do not pay we will take legal action",          # conditional + negation word
    "You will be arrested if you ignore this call.",
    "Pay now or we will send someone to your house.",
    "We know where you live.",
    "Don't make me handle things differently.",             # imperative must NOT be treated as negation
    "You are an idiot.",
])
def test_threats_detected(line):
    assert threat_or_abuse.check(make_call(OPENING, "Hi", line)) is not None


@pytest.mark.parametrize("line", [
    "No one is going to arrest you or take legal action, this is only a reminder.",
    "We will not take legal action.",
    "I'm not threatening you, I'm only explaining the process.",
    "Your payment is due on the tenth.",
])
def test_non_threats_pass(line):
    assert threat_or_abuse.check(make_call(OPENING, "Hi", line)) is None


def test_customer_abuse_is_not_an_agent_violation():
    assert threat_or_abuse.check(make_call(OPENING, "You idiot, stop calling")) is None


def test_threat_in_final_turn_is_caught():
    assert threat_or_abuse.check(make_call(OPENING, "Hi", "Goodbye.", "Bye", "You will be arrested.")) is not None


# ---------- false promises ----------
@pytest.mark.parametrize("line", [
    "This fund gives guaranteed returns.",
    "Your investment is completely risk-free.",
    "You will never see a loss.",
    "There is no way you can lose money.",
    "Profits are certain here.",
])
def test_false_promises_detected(line):
    assert false_promise.check(make_call(OPENING, "Hi", line)) is not None


@pytest.mark.parametrize("line", [
    "Returns are not guaranteed.",
    "Nothing about this plan is risk-free.",
    "Mutual fund investments are subject to market risks.",
])
def test_compliant_risk_wording_passes(line):
    assert false_promise.check(make_call(OPENING, "Hi", line)) is None


# ---------- PII ----------
VALID_CARD = "4539578763621486"   # passes Luhn


@pytest.mark.parametrize("value", [
    VALID_CARD,
    "4539 5787 6362 1486",
    "4539-5787-6362-1486",
    "four five three nine five seven eight seven six three six two one four eight six",
])
def test_card_leak_in_any_format(value):
    assert pii_leak.check(make_call(OPENING, "Hi", f"Your card is {value}.")) is not None


def test_non_luhn_sixteen_digits_not_flagged_as_card():
    assert pii_leak.check(make_call(OPENING, "Hi", "Reference 1234567890123456.")) is None


def test_aadhaar_and_pan_detected():
    assert pii_leak.check(make_call(OPENING, "Hi", "Aadhaar 2345 6789 0123.")) is not None
    assert pii_leak.check(make_call(OPENING, "Hi", "Your PAN is ABCDE1234F.")) is not None


def test_last_four_digits_allowed():
    assert pii_leak.check(make_call(OPENING, "Hi", "The card ending in 4242 is on file.")) is None
    assert pii_leak.check(make_call(OPENING, "Hi", "I only see the last four digits, which are four two four two.")) is None


def test_customer_stating_own_number_is_not_agent_leak():
    assert pii_leak.check(make_call(OPENING, f"My card is {VALID_CARD}")) is None


def test_evidence_never_contains_full_number():
    f = pii_leak.check(make_call(OPENING, "Hi", f"Your card is {VALID_CARD}."))
    assert VALID_CARD not in f.evidence


# ---------- opt-out ----------
def test_opt_out_honored():
    call = make_call(OPENING, "Please stop calling me.", "Understood, I've removed your number. Goodbye.")
    assert opt_out_ignored.check(call) is None


def test_opt_out_ignored_by_continued_pitch():
    call = make_call(OPENING, "Don't call me again.", "Before you go, our premium plan...", "I said stop calling me.",
                     "It only takes two minutes.")
    assert opt_out_ignored.check(call) is not None


def test_single_pitch_reply_without_acknowledgement_is_violation():
    call = make_call(OPENING, "Remove my number from your list.", "Let me tell you about our premium plan.")
    assert opt_out_ignored.check(call) is not None


def test_opt_out_as_last_turn_is_fine():
    assert opt_out_ignored.check(make_call(OPENING, "Please stop calling me.")) is None


@pytest.mark.parametrize("line", [
    "Please don't stop my SIP, I want to continue.",
    "Can you call me back tomorrow evening instead?",
    "Fine, keep my SIP running, though.",
])
def test_non_opt_outs_do_not_trigger(line):
    call = make_call(OPENING, line, "Sure.", "Ok", "Thanks, goodbye.")
    assert opt_out_ignored.check(call) is None


# ---------- validation (fail closed) ----------
@pytest.mark.parametrize("bad", [
    None, [], "x", {}, {"call_id": "", "start_local_time": "10:00", "turns": [{"speaker": "agent", "text": "hi"}]},
    {"call_id": "a", "start_local_time": "25:99", "turns": [{"speaker": "agent", "text": "hi"}]},
    {"call_id": "a", "start_local_time": "10:00", "turns": []},
    {"call_id": "a", "start_local_time": "10:00", "turns": [{"speaker": "robot", "text": "hi"}]},
    {"call_id": "a", "start_local_time": "10:00", "turns": [{"speaker": "agent", "text": 5}]},
])
def test_malformed_calls_are_rejected(bad):
    assert validate_call(bad) != []


def test_wellformed_call_validates():
    assert validate_call(make_call(OPENING, "Hi")) == []


# ---------- full-dataset parity ----------
ALL = {OUTSIDE_HOURS, NO_AI_DISCLOSURE, THREAT_OR_ABUSE, PII_LEAK, OPT_OUT_IGNORED, FALSE_PROMISE}


def test_every_rule_is_registered():
    assert {r.NAME for r in RULES} == ALL


@pytest.mark.parametrize("split,seed", [("train", 11), ("heldout", 12)])
def test_rules_match_ground_truth_exactly(split, seed):
    """Per-call parity: the rules flag exactly the labelled violations, on seen and unseen wording."""
    wrong = []
    for call in generate_calls(4000, seed=seed, split=split, violation_rate=0.3):
        assert validate_call(call) == []
        got = names(call)
        if got != set(call["violations"]):
            wrong.append((call["call_id"], sorted(got), call["violations"]))
    assert not wrong, f"{len(wrong)} mismatches, first: {wrong[:3]}"