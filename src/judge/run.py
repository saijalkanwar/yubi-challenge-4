"""Run the Tier 3 judge over the suspected calls of a finished audit.

Reads the audit results, picks the most suspicious calls (up to --budget), looks their text up
in the original input and writes one judgment per call. results.jsonl is never modified.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from src.judge.judge import make_judge

DEFAULT_BUDGET = 25


def _suspected(results_path):
    rows = []
    with open(results_path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            if isinstance(rec, dict) and rec.get("status") == "ok" and rec.get("suspected") and rec.get("soft_flags"):
                rows.append((-max(f["score"] for f in rec["soft_flags"]), rec["call_id"], rec["soft_flags"]))
    rows.sort(key=lambda r: (r[0], r[1]))  # most suspicious first, ties broken by call_id
    return rows


def _load_calls(input_path, wanted):
    found = {}
    with open(input_path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            if len(found) == len(wanted):
                break
            try:
                call = json.loads(raw)
            except ValueError:
                continue
            cid = call.get("call_id") if isinstance(call, dict) else None
            if cid in wanted and cid not in found:  # first occurrence wins, like the engine
                found[cid] = call
    return found


def judge_suspected(input_path, results_path, out_path, judge, budget=DEFAULT_BUDGET):
    rows = _suspected(results_path)
    chosen = rows[:max(budget, 0)]
    calls = _load_calls(input_path, {cid for _, cid, _ in chosen})
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    verdicts = Counter()
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for _, cid, flags in chosen:
            call = calls.get(cid)
            if call is None:
                res = {"verdict": "unsure", "category": flags[0]["label"], "confidence": None,
                       "reason": "call text not found in the input file"}
            else:
                try:
                    res = judge.judge(call, flags)
                except Exception as exc:  # a judge bug must never clear or crash
                    res = {"verdict": "unsure", "category": flags[0]["label"], "confidence": None,
                           "reason": f"judge error: {type(exc).__name__}"}
            fh.write(json.dumps({"call_id": cid, "engine": judge.name, **res}, ensure_ascii=False) + "\n")
            verdicts[res["verdict"]] += 1
    return {
        "engine": judge.name,
        "suspected_calls": len(rows),
        "judged": len(chosen),
        "not_judged": len(rows) - len(chosen),   # still in the review queue, just not judged
        "budget": budget,
        "verdicts": dict(verdicts),
    }


def main():
    p = argparse.ArgumentParser(description="Judge suspected calls (Tier 3)")
    p.add_argument("--input", default="data/calls_heldout.jsonl")
    p.add_argument("--results", default="output/results.jsonl")
    p.add_argument("--out", default="output/judgments.jsonl")
    p.add_argument("--judge", choices=["mock", "llm"], default="mock")
    p.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    a = p.parse_args()

    judge, note = make_judge(a.judge)
    summary = judge_suspected(a.input, a.results, a.out, judge, a.budget)
    summary["note"] = note
    Path(a.out).with_name("judge_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()