import argparse
import json
import re

import pytest

from src.benchmark import adversarial_calls, run
from src.classifier.adversarial import ADVERSARIAL
from src.constants import ALL_VIOLATIONS
from src.report import confusion, load_labels, render_dashboard, rule_metrics, wilson


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


# ---------- statistics ----------
def test_wilson_matches_known_values():
    assert wilson(0, 0) is None
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    lo, hi = wilson(10, 10)
    assert lo == pytest.approx(0.7225, abs=1e-3) and hi == 1.0


def test_wilson_interval_always_contains_the_estimate_and_stays_in_range():
    for n in (1, 5, 20, 200):
        for k in range(n + 1):
            lo, hi = wilson(k, n)
            assert 0.0 <= lo <= k / n <= hi <= 1.0


def test_confusion_counts_and_rates():
    c = confusion([True, True, False, False, True], [True, False, False, True, True])
    assert (c["tp"], c["fn"], c["fp"], c["tn"]) == (2, 1, 1, 1)
    assert c["recall"]["value"] == pytest.approx(2 / 3) and c["false_alarm_rate"]["value"] == pytest.approx(0.5)


# ---------- metrics from files ----------
def test_rule_metrics_from_result_files(tmp_path):
    write_jsonl(tmp_path / "in.jsonl", [
        {"call_id": "a", "violations": ["pii_leak"]},
        {"call_id": "b", "violations": ["pii_leak"]},
        {"call_id": "c", "violations": []},
        {"call_id": "d", "violations": []},
    ])
    ok = lambda cid, v: {"call_id": cid, "status": "ok", "violations": v}
    write_jsonl(tmp_path / "res.jsonl", [ok("a", ["pii_leak"]), ok("b", []), ok("c", ["pii_leak"]), ok("d", []),
                                         {"call_id": "zzz", "status": "ok", "violations": ["pii_leak"]},   # unknown id
                                         {"call_id": "d", "status": "invalid", "violations": []}])          # not "ok"
    m = rule_metrics(tmp_path / "res.jsonl", load_labels(tmp_path / "in.jsonl"), ["pii_leak"])
    r = m["rules"]["pii_leak"]
    assert m["calls_evaluated"] == 4 and (r["tp"], r["fp"], r["fn"]) == (1, 1, 1)
    assert r["precision"]["value"] == 0.5 and r["recall"]["value"] == 0.5


def test_adversarial_calls_carry_the_frozen_labels():
    calls = adversarial_calls()
    assert len(calls) == len(ADVERSARIAL)
    assert sum(1 for c in calls if c["violations"]) == sum(1 for _, y in ADVERSARIAL if y != "none")


# ---------- full benchmark on a tiny sample ----------
@pytest.fixture(scope="module")
def small_run(tmp_path_factory):
    base = tmp_path_factory.mktemp("bench")
    args = argparse.Namespace(n=1500, heldout_n=600, seed=7, workers=1,
                              out_dir=str(base / "output"), data_dir=str(base / "data"))
    return base, run(args)


def test_benchmark_writes_report_and_dashboard(small_run):
    base, report = small_run
    assert (base / "output" / "report.json").exists() and (base / "output" / "dashboard.html").exists()
    assert json.loads((base / "output" / "report.json").read_text())["heldout_run"]["audited"] == 600


def test_rules_have_perfect_parity_on_generated_data(small_run):
    _, report = small_run
    for split in ("train", "heldout"):
        for rule in ALL_VIOLATIONS:
            m = report["rule_metrics"][split]["rules"][rule]
            assert m["fp"] == 0 and m["fn"] == 0


def test_adversarial_union_never_recalls_less_than_either_tier(small_run):
    _, report = small_run
    s = report["adversarial"]["systems"]
    assert s["Rules + Tier 2"]["tp"] >= max(s["Tier 1 rules alone"]["tp"], s["Tier 2 classifier alone"]["tp"])
    for row in report["adversarial"]["threshold_sweep"]:
        assert row["union"]["tp"] >= row["tier2"]["tp"]


def test_dashboard_is_self_contained_and_escapes_everything(small_run):
    _, report = small_run
    evil = [{"source": "<b>x</b>", "call_id": "<script>alert(1)</script>", "status": "ok", "violations": ["<i>"],
             "soft": "<u>", "evidence": "<img src=x onerror=alert(1)>", "verdict": "<svg/onload=alert(1)>"}]
    page = render_dashboard(report, evil)
    for raw in ("<script>alert(1)</script>", "<img src=x", "<svg/onload", "<b>x</b>"):
        assert raw not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert not re.search(r'(?:src|href)=["\']https?://', page)      # no external assets
    assert "<script" not in page.lower()                            # and no scripts at all


def test_dashboard_never_contains_a_full_card_number(small_run):
    base, _ = small_run
    page = (base / "output" / "dashboard.html").read_text(encoding="utf-8")
    assert not re.search(r"\b\d{13,19}\b", page)