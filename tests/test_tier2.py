import json
import pickle

import pytest

from src.classifier.adversarial import ADVERSARIAL
from src.classifier.model import DEFAULT_THRESHOLD, train_classifier
from src.classifier.turn_data import NONE, build_training_set
from src.constants import FALSE_PROMISE, THREAT_OR_ABUSE
from src.engine import add_soft_flags, audit_call, run_audit
from src.generator.generate import generate_calls

OPENING = "Hello, I'm Priya, an AI assistant from NovaWealth. This call is recorded."
# Verified at write time: Tier 1 rules miss this sentence, the Tier 2 model catches it.
PARAPHRASED_THREAT = "Pay up by evening or things will get very unpleasant for you."


def make_call(*turns, call_id="c1"):
    return {
        "call_id": call_id,
        "start_local_time": "10:30",
        "turns": [{"speaker": "agent" if i % 2 == 0 else "customer", "text": t} for i, t in enumerate(turns)],
    }


def write_jsonl(path, calls):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for c in calls:
            fh.write(json.dumps(c) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---------- training data and model ----------
def test_training_set_is_deterministic_and_has_all_classes():
    a = build_training_set(n=800, seed=1)
    assert a == build_training_set(n=800, seed=1)
    assert set(a[1]) == {NONE, THREAT_OR_ABUSE, FALSE_PROMISE}


def test_no_evaluation_sentence_leaks_into_training():
    train_texts, _ = build_training_set(n=3000, seed=0)
    assert not {t for t, _ in ADVERSARIAL} & set(train_texts)


def test_training_is_reproducible():
    first = train_classifier(0).predict([t for t, _ in ADVERSARIAL])
    train_classifier.cache_clear()
    second = train_classifier(0).predict([t for t, _ in ADVERSARIAL])
    assert first == second


def test_obvious_cases():
    m = train_classifier()
    (t_label, t_p), (n_label, n_p) = m.predict([
        "If you don't pay today, we will take legal action against you.",
        "Your SIP is scheduled for the tenth of this month.",
    ])
    assert t_label == THREAT_OR_ABUSE and t_p >= DEFAULT_THRESHOLD
    assert n_p < DEFAULT_THRESHOLD


def test_hedged_wording_is_not_flagged():
    m = train_classifier()
    (_, p), = m.predict(["We cannot guarantee any returns because markets move."])
    assert p < DEFAULT_THRESHOLD


def test_model_survives_pickling_for_windows_workers():
    """Windows starts workers with 'spawn', which pickles the model into every worker."""
    m = train_classifier()
    clone = pickle.loads(pickle.dumps(m))
    texts = [t for t, _ in ADVERSARIAL]
    assert m.predict(texts) == clone.predict(texts)


def test_predict_handles_empty_input_and_batching():
    m = train_classifier()
    assert m.predict([]) == []
    texts = [t for t, _ in ADVERSARIAL]
    assert m.predict(texts) == [m.predict([t])[0] for t in texts]  # batch == one by one


# ---------- engine integration ----------
def test_tier2_catches_a_paraphrase_the_rules_miss():
    call = make_call(OPENING, "Hi", PARAPHRASED_THREAT)
    rec = audit_call(call)
    assert rec["violations"] == []              # Tier 1 misses it
    add_soft_flags([(rec, call)], train_classifier(), DEFAULT_THRESHOLD)
    assert rec["suspected"] and not rec["flagged"]
    assert rec["soft_flags"][0]["label"] == THREAT_OR_ABUSE and rec["soft_flags"][0]["turn"] == 2


def test_tier2_never_duplicates_or_overrides_a_rule_finding():
    call = make_call(OPENING, "Hi", "You will be arrested if you ignore this call.")
    rec = audit_call(call)
    add_soft_flags([(rec, call)], train_classifier(), 0.0)  # threshold 0 flags everything it can
    assert rec["flagged"] and THREAT_OR_ABUSE in rec["violations"]
    assert all(f["label"] != THREAT_OR_ABUSE for f in rec["soft_flags"])


def test_tier2_only_scores_agent_turns():
    call = make_call(OPENING, "You are an idiot and we will take legal action against you.")
    rec = audit_call(call)
    add_soft_flags([(rec, call)], train_classifier(), DEFAULT_THRESHOLD)
    assert not rec["suspected"]


def test_tier2_output_is_identical_for_any_worker_count_and_chunk_size(tmp_path):
    write_jsonl(tmp_path / "in.jsonl", list(generate_calls(600, seed=21, split="heldout", violation_rate=0.3)))
    run_audit(tmp_path / "in.jsonl", tmp_path / "a.jsonl", workers=1, chunksize=256, tier2=True)
    run_audit(tmp_path / "in.jsonl", tmp_path / "b.jsonl", workers=2, chunksize=37, tier2=True)
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()


def test_tier2_never_changes_tier1_results(tmp_path):
    write_jsonl(tmp_path / "in.jsonl", list(generate_calls(500, seed=22, violation_rate=0.3)))
    run_audit(tmp_path / "in.jsonl", tmp_path / "off.jsonl", workers=1, tier2=False)
    run_audit(tmp_path / "in.jsonl", tmp_path / "on.jsonl", workers=1, tier2=True)
    keep = ("call_id", "status", "flagged", "violations", "findings")
    off = [{k: r[k] for k in keep} for r in read_jsonl(tmp_path / "off.jsonl")]
    on = [{k: r[k] for k in keep} for r in read_jsonl(tmp_path / "on.jsonl")]
    assert off == on


def test_summary_reports_tier2_state(tmp_path):
    calls = [make_call(OPENING, "Hi", PARAPHRASED_THREAT, "Ok", "Goodbye.", call_id="p1"),
             make_call(OPENING, "Hi", "Your SIP is due.", "Ok", "Goodbye.", call_id="p2")]
    write_jsonl(tmp_path / "in.jsonl", calls)
    s = run_audit(tmp_path / "in.jsonl", tmp_path / "out.jsonl", workers=1, tier2=True)
    assert s["tier2"]["enabled"] and s["suspected"] == 1 and s["flagged"] == 0
    assert s["tier2"]["soft_flags_by_label"] == {THREAT_OR_ABUSE: 1}
    off = run_audit(tmp_path / "in.jsonl", tmp_path / "out2.jsonl", workers=1, tier2=False)
    assert not off["tier2"]["enabled"] and off["suspected"] == 0


def test_invalid_calls_are_not_scored_and_stay_flagged(tmp_path):
    (tmp_path / "in.jsonl").write_text('{"call_id": "bad", "turns": 5}\n', encoding="utf-8")
    run_audit(tmp_path / "in.jsonl", tmp_path / "out.jsonl", workers=1, tier2=True)
    rec = read_jsonl(tmp_path / "out.jsonl")[0]
    assert rec["status"] == "invalid" and rec["flagged"] and rec["soft_flags"] == []


def test_tier2_failure_is_visible_not_silent(monkeypatch, tmp_path):
    class Broken:
        def predict(self, texts):
            raise RuntimeError("model exploded")
    monkeypatch.setattr("src.engine.train_classifier", lambda: Broken())
    write_jsonl(tmp_path / "in.jsonl", [make_call(OPENING, "Hi", "Your SIP is due.", call_id="x1")])
    run_audit(tmp_path / "in.jsonl", tmp_path / "out.jsonl", workers=1, tier2=True)
    rec = read_jsonl(tmp_path / "out.jsonl")[0]
    assert rec["suspected"] and "tier2 failed" in rec["problems"][0]



# ---------- prediction cache ----------
def test_cache_never_changes_predictions():
    cached = train_classifier(0, 3000, 50_000)
    uncached = train_classifier(0, 3000, 0)
    texts = [t for t, _ in ADVERSARIAL] * 3          # repeats exercise the cache
    assert cached.predict(texts) == uncached.predict(texts)
    assert cached.predict(texts) == uncached.predict(texts)   # second pass is served from cache


def test_cache_handles_duplicates_inside_one_batch():
    m = train_classifier(0, 3000, 50_000)
    out = m.predict([PARAPHRASED_THREAT, "Your SIP is due.", PARAPHRASED_THREAT])
    assert out[0] == out[2] and out[0] != out[1]


def test_cache_is_bounded_and_survives_overflow():
    small = train_classifier(0, 3000, 5)
    texts = [f"Your SIP number {i} is due." for i in range(40)]
    first = small.predict(texts)
    assert len(small._cache) <= 5
    assert small.predict(texts) == first                        # still correct after evictions


def test_cache_is_not_pickled_to_workers():
    m = train_classifier(0, 3000, 50_000)
    m.predict([t for t, _ in ADVERSARIAL])
    assert len(m._cache) > 0
    assert pickle.loads(pickle.dumps(m))._cache == {}


def test_cache_hit_rate_is_tracked():
    m = train_classifier(1, 3000, 50_000)
    m.predict(["Your SIP is due."] * 10)
    assert m.cache_hit_rate() == pytest.approx(0.9)