import json
import time

import pytest

from src import engine
from src.constants import MAX_TURN_CHARS, MAX_TURNS, OPT_OUT_IGNORED, PII_LEAK, THREAT_OR_ABUSE
from src.engine import audit_call, run_audit
from src.generator.generate import generate_calls

OPENING = "Hello, I'm Priya, an AI assistant from NovaWealth. This call is recorded."


def make_call(*turns, call_id="c1", time_="10:30"):
    return {
        "call_id": call_id,
        "start_local_time": time_,
        "turns": [{"speaker": "agent" if i % 2 == 0 else "customer", "text": t} for i, t in enumerate(turns)],
    }


def write_jsonl(path, calls):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for c in calls:
            fh.write((c if isinstance(c, str) else json.dumps(c)) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---------- single-call behaviour ----------
def test_clean_call_is_ok_and_not_flagged():
    r = audit_call(make_call(OPENING, "Hi", "Your SIP is due on the tenth.", "Ok", "Goodbye."))
    assert r["status"] == "ok" and not r["flagged"] and r["violations"] == []


def test_violation_is_flagged_with_evidence():
    r = audit_call(make_call(OPENING, "Hi", "You will be arrested if you ignore this call."))
    assert r["flagged"] and r["violations"] == [THREAT_OR_ABUSE]
    assert r["findings"][0]["turn"] == 2


@pytest.mark.parametrize("bad", [
    None, 5, "text", [], {}, {"call_id": "x"},
    {"call_id": "x", "start_local_time": "99:99", "turns": [{"speaker": "agent", "text": "hi"}]},
    {"call_id": "x", "start_local_time": "10:00", "turns": [{"speaker": "agent"}]},
])
def test_malformed_input_fails_closed(bad):
    r = audit_call(bad)
    assert r["status"] == "invalid" and r["flagged"] and r["needs_review"]


def test_rule_crash_fails_closed(monkeypatch):
    def boom(_call):
        raise RuntimeError("rule exploded")
    monkeypatch.setattr(engine, "run_rules", boom)
    r = audit_call(make_call(OPENING, "Hi"))
    assert r["status"] == "error" and r["flagged"] and r["needs_review"]


def test_oversized_call_is_sent_to_review():
    too_many = make_call(*(["Hi"] * (MAX_TURNS + 1)))
    too_long = make_call(OPENING, "x" * (MAX_TURN_CHARS + 1))
    assert audit_call(too_many)["needs_review"]
    assert audit_call(too_long)["needs_review"]


def test_violation_in_last_turn_of_a_long_call_is_caught():
    turns = [OPENING] + ["Ok"] * 497 + ["You will be arrested."]
    r = audit_call(make_call(*turns))
    assert THREAT_OR_ABUSE in r["violations"]


def test_adversarial_long_text_is_fast():
    nasty = ("1 " * 2500) + ("one " * 1200) + ("will " * 400) + ("not " * 300)
    start = time.perf_counter()
    audit_call(make_call(OPENING, "Hi", nasty[:MAX_TURN_CHARS]))
    assert time.perf_counter() - start < 1.0


# ---------- batch behaviour ----------
def test_output_is_identical_for_any_worker_count(tmp_path):
    src = tmp_path / "in.jsonl"
    write_jsonl(src, list(generate_calls(1500, seed=5, split="heldout", violation_rate=0.3)))
    run_audit(src, tmp_path / "one.jsonl", workers=1)
    run_audit(src, tmp_path / "two.jsonl", workers=2, chunksize=50)
    assert (tmp_path / "one.jsonl").read_bytes() == (tmp_path / "two.jsonl").read_bytes()


def test_output_is_identical_across_runs(tmp_path):
    src = tmp_path / "in.jsonl"
    write_jsonl(src, list(generate_calls(500, seed=8)))
    run_audit(src, tmp_path / "a.jsonl", workers=1)
    run_audit(src, tmp_path / "b.jsonl", workers=1)
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()


def test_results_keep_input_order(tmp_path):
    calls = list(generate_calls(300, seed=2))
    write_jsonl(tmp_path / "in.jsonl", calls)
    run_audit(tmp_path / "in.jsonl", tmp_path / "out.jsonl", workers=2, chunksize=7)
    assert [r["call_id"] for r in read_jsonl(tmp_path / "out.jsonl")] == [c["call_id"] for c in calls]


def test_duplicates_are_never_audited_twice(tmp_path):
    calls = list(generate_calls(400, seed=3))
    write_jsonl(tmp_path / "in.jsonl", calls + calls)  # every call delivered twice
    s = run_audit(tmp_path / "in.jsonl", tmp_path / "out.jsonl", workers=1)
    ids = [r["call_id"] for r in read_jsonl(tmp_path / "out.jsonl")]
    assert len(ids) == len(set(ids)) == 400
    assert s["audited"] == 400 and s["duplicates_skipped"] == 400


def test_same_id_with_different_content_is_flagged_as_conflict(tmp_path):
    a = make_call(OPENING, "Hi", "Your SIP is due.", call_id="dup")
    b = make_call(OPENING, "Hi", "You will be arrested.", call_id="dup")
    write_jsonl(tmp_path / "in.jsonl", [a, b])
    s = run_audit(tmp_path / "in.jsonl", tmp_path / "out.jsonl", workers=1)
    recs = read_jsonl(tmp_path / "out.jsonl")
    assert [r["status"] for r in recs] == ["ok", "conflict"]
    assert recs[1]["needs_review"] and s["needs_review"] == 1


def test_resume_skips_already_audited_calls(tmp_path):
    calls = list(generate_calls(200, seed=4))
    write_jsonl(tmp_path / "first.jsonl", calls[:100])
    write_jsonl(tmp_path / "all.jsonl", calls)
    run_audit(tmp_path / "first.jsonl", tmp_path / "out.jsonl", workers=1)
    s = run_audit(tmp_path / "all.jsonl", tmp_path / "out.jsonl", workers=1, resume=True)
    ids = [r["call_id"] for r in read_jsonl(tmp_path / "out.jsonl")]
    assert s["audited"] == 100 and s["resumed_skipped"] == 100
    assert len(ids) == len(set(ids)) == 200


def test_resume_repairs_a_half_written_last_line(tmp_path):
    calls = list(generate_calls(50, seed=6))
    write_jsonl(tmp_path / "in.jsonl", calls)
    run_audit(tmp_path / "in.jsonl", tmp_path / "out.jsonl", workers=1)
    with open(tmp_path / "out.jsonl", "a", encoding="utf-8") as fh:
        fh.write('{"call_id": "crash-partial", "sta')  # simulated crash mid-write
    s = run_audit(tmp_path / "in.jsonl", tmp_path / "out.jsonl", workers=1, resume=True)
    assert s["audited"] == 0 and s["resumed_skipped"] == 50
    with open(tmp_path / "out.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if "crash-partial" not in line:
                json.loads(line)  # every complete line is still valid JSON


def test_bad_lines_and_blank_lines_do_not_crash_the_run(tmp_path):
    good = make_call(OPENING, "Hi", call_id="ok1")
    write_jsonl(tmp_path / "in.jsonl", [good, "{not json", "", "[1, 2, 3]", "null", good])
    s = run_audit(tmp_path / "in.jsonl", tmp_path / "out.jsonl", workers=1)
    recs = read_jsonl(tmp_path / "out.jsonl")
    assert [r["status"] for r in recs] == ["ok", "invalid", "invalid", "invalid"]
    assert recs[1]["line"] == 2 and s["duplicates_skipped"] == 1


def test_invalid_utf8_bytes_do_not_crash_the_run(tmp_path):
    p = tmp_path / "in.jsonl"
    p.write_bytes(b'{"call_id": "u1", "start_local_time": "10:00", "turns": [{"speaker": "agent", "text": "caf\xe9"}]}\n')
    s = run_audit(p, tmp_path / "out.jsonl", workers=1)
    assert s["audited"] == 1


def test_empty_input_file(tmp_path):
    (tmp_path / "in.jsonl").write_text("", encoding="utf-8")
    s = run_audit(tmp_path / "in.jsonl", tmp_path / "out.jsonl", workers=1)
    assert s["audited"] == 0 and (tmp_path / "out.jsonl").read_text() == ""


def test_results_never_contain_the_full_card_number(tmp_path):
    card = "4539578763621486"
    write_jsonl(tmp_path / "in.jsonl", [make_call(OPENING, "Hi", f"Your card is {card}.")])
    run_audit(tmp_path / "in.jsonl", tmp_path / "out.jsonl", workers=1)
    text = (tmp_path / "out.jsonl").read_text(encoding="utf-8")
    assert PII_LEAK in text and card not in text


def test_summary_counts_match_the_labels(tmp_path):
    calls = list(generate_calls(1000, seed=9, violation_rate=0.3))
    write_jsonl(tmp_path / "in.jsonl", calls)
    s = run_audit(tmp_path / "in.jsonl", tmp_path / "out.jsonl", workers=1)
    assert s["audited"] == 1000
    assert s["flagged"] == sum(1 for c in calls if c["violations"])
    assert s["violations_by_rule"][OPT_OUT_IGNORED] == sum(OPT_OUT_IGNORED in c["violations"] for c in calls)