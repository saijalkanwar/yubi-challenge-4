"""One command, end to end: generate data, audit it, evaluate it, write the report and dashboard.

    python -m src.benchmark                 # sample run, designed to finish well inside 3 minutes
    python -m src.benchmark --n 100000      # full-scale run (100k calls, the problem's daily volume)
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy
import sklearn

from src.classifier.adversarial import ADVERSARIAL
from src.classifier.model import DEFAULT_THRESHOLD, train_classifier
from src.constants import ALL_VIOLATIONS
from src.engine import audit_call, run_audit
from src.generator.generate import generate_calls
from src.judge.judge import MockJudge
from src.judge.run import judge_suspected
from src.report import confusion, load_labels, render_dashboard, rule_metrics

OPENING = "Hello, I'm Priya, an AI assistant from NovaWealth. This call is being recorded."
SWEEP = (0.3, 0.4, 0.5, 0.6, 0.7)

ASSUMPTIONS = [
    "All calls are synthetic. Labels come from the generator, so numbers describe this data, not real speech.",
    "The held-out set uses unseen wording, but the same author wrote the rules and the templates; treat 100% "
    "rule scores there as a correctness check, not as real-world accuracy.",
    "The adversarial set (36 sentences) was written independently of the rules and the training data and is "
    "never used for training or tuning; with 20 violating examples the confidence intervals are wide.",
    "Rules flag a call when any agent turn matches; Tier 2 only adds suspicion for categories the rules did not flag.",
    "The Tier 3 judge here is the offline mock (it never clears a call); the LLM judge is optional and was not "
    "exercised in this run.",
    "Tier 2 results are cached by exact turn text; scripted agents repeat lines, so the cached throughput is "
    "optimistic for free-form speech. The uncached figure is reported next to it.",
    "Throughput depends on the machine; workers and CPU count are listed under Environment.",
]


def write_calls(path, calls):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for c in calls:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")


def adversarial_calls():
    calls = []
    for i, (text, label) in enumerate(ADVERSARIAL):
        turns = [OPENING, "Yes.", text, "Okay.", "Thank you. Goodbye."]
        calls.append({
            "call_id": f"adv{i:03d}", "split": "adversarial", "start_local_time": "11:00",
            "turns": [{"speaker": "agent" if k % 2 == 0 else "customer", "text": t} for k, t in enumerate(turns)],
            "violations": [] if label == "none" else [label],
        })
    return calls


def adversarial_eval(model):
    gold = [label != "none" for _, label in ADVERSARIAL]
    rules = []
    for i, (text, _) in enumerate(ADVERSARIAL):
        call = {"call_id": f"x{i}", "start_local_time": "11:00",
                "turns": [{"speaker": "agent", "text": OPENING}, {"speaker": "agent", "text": text}]}
        rules.append(bool(audit_call(call)["violations"]))
    scores = [p for _, p in model.predict([t for t, _ in ADVERSARIAL])]

    def systems_at(thr):
        clf = [s >= thr for s in scores]
        return {"tier2": confusion(clf, gold), "union": confusion([a or b for a, b in zip(rules, clf)], gold)}

    base = systems_at(DEFAULT_THRESHOLD)
    return {
        "n_positive": sum(gold), "n_negative": len(gold) - sum(gold), "threshold": DEFAULT_THRESHOLD,
        "systems": {"Tier 1 rules alone": confusion(rules, gold), "Tier 2 classifier alone": base["tier2"],
                    "Rules + Tier 2": base["union"]},
        "threshold_sweep": [{"threshold": t, **systems_at(t)} for t in SWEEP],
    }


def tier2_microbenchmark(turns):
    out = {"turns": len(turns)}
    for name, cache in (("uncached", 0), ("cached", 50_000)):
        model = train_classifier(0, 3000, cache)
        start = time.perf_counter()
        model.predict(turns)
        dt = max(time.perf_counter() - start, 1e-9)
        out[f"{name}_turns_per_second"] = len(turns) / dt
        if cache:
            out["cache_hit_rate"] = model.cache_hit_rate()
    return out


def queue_rows(results_path, source, judgments, limit):
    rows = []
    with open(results_path, encoding="utf-8") as fh:
        for raw in fh:
            rec = json.loads(raw)
            if not (rec["flagged"] or rec["suspected"]):
                continue
            ev = rec["findings"][0]["evidence"] if rec["findings"] else (rec["problems"][0] if rec.get("problems") else "")
            soft = ", ".join(f"{f['label']} @ {f['score']}" for f in rec["soft_flags"])
            j = judgments.get(rec["call_id"])
            rows.append({"source": source, "call_id": rec["call_id"] or "?", "status": rec["status"],
                         "violations": rec["violations"], "soft": soft, "evidence": ev,
                         "verdict": j["verdict"] if j else ""})
            if len(rows) >= limit:
                break
    return rows


def run(args):
    out_dir, data_dir = Path(args.out_dir), Path(args.data_dir)
    workers = args.workers or min(os.cpu_count() or 1, 4)
    t_all = time.perf_counter()

    train_path, held_path, adv_path = (data_dir / f for f in ("calls_train.jsonl", "calls_heldout.jsonl", "calls_adversarial.jsonl"))
    write_calls(train_path, generate_calls(args.n, seed=args.seed, split="train"))
    write_calls(held_path, generate_calls(args.heldout_n, seed=args.seed + 1000, split="heldout"))
    write_calls(adv_path, adversarial_calls())
    print(f"[1/5] generated {args.n:,} train-wording, {args.heldout_n:,} held-out and {len(ADVERSARIAL)} adversarial calls")

    runs = {
        "Training wording, Tier 1 only": run_audit(train_path, out_dir / "train_tier1.jsonl", workers=workers, tier2=False),
        "Training wording, Tier 1 + Tier 2": run_audit(train_path, out_dir / "train_results.jsonl", workers=workers, tier2=True),
    }
    held = run_audit(held_path, out_dir / "heldout_results.jsonl", workers=workers, tier2=True)
    runs["Held-out wording, Tier 1 + Tier 2"] = held
    print(f"[2/5] audited with {workers} worker(s): "
          f"{runs['Training wording, Tier 1 + Tier 2']['throughput_calls_per_second']:,.0f} calls/s with Tier 2")

    adv = run_audit(adv_path, out_dir / "adversarial_results.jsonl", workers=1, tier2=True)
    judge_summary = judge_suspected(adv_path, out_dir / "adversarial_results.jsonl", out_dir / "judgments.jsonl", MockJudge())
    judgments = {r["call_id"]: r for r in map(json.loads, open(out_dir / "judgments.jsonl", encoding="utf-8"))}
    print(f"[3/5] adversarial set: {adv['flagged']} hard-flagged, {adv['suspected']} suspected, "
          f"{judge_summary['judged']} judged")

    metrics = {
        "train": rule_metrics(out_dir / "train_results.jsonl", load_labels(train_path), ALL_VIOLATIONS),
        "heldout": rule_metrics(out_dir / "heldout_results.jsonl", load_labels(held_path), ALL_VIOLATIONS),
    }
    model = train_classifier()
    turns = [t["text"] for c in generate_calls(min(args.n, 3000), seed=args.seed, split="train")
             for t in c["turns"] if t["speaker"] == "agent"]
    report = {
        "environment": {
            "python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "workers": workers, "numpy": numpy.__version__, "scikit-learn": sklearn.__version__,
            "seed": args.seed, "train_calls": args.n, "heldout_calls": args.heldout_n,
            "violation_rate": 0.15, "tier2_threshold": DEFAULT_THRESHOLD,
        },
        "heldout_run": held,
        "rule_metrics": metrics,
        "adversarial": adversarial_eval(model),
        "performance": {"runs": runs, "tier2_model": tier2_microbenchmark(turns)},
        "judge": judge_summary,
        "assumptions": ASSUMPTIONS,
    }
    print("[4/5] metrics computed")

    queue = (queue_rows(out_dir / "adversarial_results.jsonl", "adversarial", judgments, 40)
             + queue_rows(out_dir / "heldout_results.jsonl", "held-out", {}, 15))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (out_dir / "dashboard.html").write_text(render_dashboard(report, queue), encoding="utf-8")
    elapsed = time.perf_counter() - t_all
    print(f"[5/5] wrote {out_dir / 'report.json'} and {out_dir / 'dashboard.html'} in {elapsed:.1f}s total")
    return report


def print_summary(report):
    print("\nTier 1 rules, held-out wording (precision / recall):")
    for rule, m in report["rule_metrics"]["heldout"]["rules"].items():
        p, r = m["precision"]["value"], m["recall"]["value"]
        print(f"  {rule:24s} P={'n/a' if p is None else f'{p:.3f}'}  R={'n/a' if r is None else f'{r:.3f}'}  (positives: {m['support']})")
    adv = report["adversarial"]
    print(f"\nAdversarial paraphrases ({adv['n_positive']} violating / {adv['n_negative']} compliant):")
    for name, s in adv["systems"].items():
        print(f"  {name:24s} recall {s['recall']['value']:.0%}   false alarms {s['fp']}/{s['fp'] + s['tn']}")
    print("\nOpen output/dashboard.html in a browser for the full report.")


def main(argv=None):
    p = argparse.ArgumentParser(description="Audit benchmark and dashboard")
    p.add_argument("--n", type=int, default=20_000, help="training-wording calls (use 100000 for full scale)")
    p.add_argument("--heldout-n", type=int, default=5_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--out-dir", default="output")
    p.add_argument("--data-dir", default="data")
    args = p.parse_args(argv)
    print_summary(run(args))


if __name__ == "__main__":
    main()