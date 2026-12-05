"""Audit engine: validate, run the Tier 1 rules, fan out over a worker pool.

Guarantees (each one is covered by tests/test_engine.py):
  * a call is never audited twice: exact duplicates are skipped and counted, and
    --resume skips call_ids that already have an "ok" result on disk
  * malformed, oversized, conflicting or crashing input is flagged for review, never marked safe
  * a single writer (the parent process) owns the output file, so no interleaved writes
  * output order and content do not depend on the worker count
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from collections import Counter
from pathlib import Path

from src.constants import ALL_VIOLATIONS
from src.rules import run_rules, validate_call

OK, INVALID, ERROR, CONFLICT = "ok", "invalid", "error", "conflict"


def _review_record(call_id, status, problems):
    """Fail-closed record: flagged and sent to a human, never counted as safe."""
    return {
        "call_id": call_id if isinstance(call_id, str) else None,
        "status": status,
        "flagged": True,
        "needs_review": True,
        "violations": [],
        "findings": [],
        "problems": problems,
    }


def audit_call(call) -> dict:
    """Audit one parsed call and return a JSON-serialisable result."""
    call_id = call.get("call_id") if isinstance(call, dict) else None
    try:
        problems = validate_call(call)
        if problems:
            return _review_record(call_id, INVALID, problems)
        findings = run_rules(call)
    except Exception as exc:  # a crashing validator or rule must never turn into "safe"
        return _review_record(call_id, ERROR, [f"{type(exc).__name__}: {exc}"])
    violations = sorted({f.rule for f in findings})
    return {
        "call_id": call["call_id"],
        "status": OK,
        "flagged": bool(violations),
        "needs_review": False,
        "violations": violations,
        "findings": [{"rule": f.rule, "turn": f.turn_index, "evidence": f.evidence} for f in findings],
    }


def _task(item):
    """Runs inside a worker process. Returns (result, seconds spent on this call)."""
    line_no, kind, payload = item
    t0 = time.perf_counter()
    if kind == "call":
        rec = audit_call(payload)
    elif kind == "bad":
        rec = _review_record(None, INVALID, [payload])
    else:  # conflict
        rec = _review_record(payload, CONFLICT, ["call_id seen earlier with different content"])
    rec["line"] = line_no
    return rec, time.perf_counter() - t0


def _read_items(path, seen, stats, done_keys):
    """Stream the input file, deduplicating by call_id. Runs in the parent process only."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line_no, raw in enumerate(fh, 1):
            raw = raw.strip()
            if not raw:
                continue
            stats["input_lines"] += 1
            try:
                call = json.loads(raw)
            except ValueError as exc:
                yield (line_no, "bad", f"unparseable JSON: {exc}")
                continue
            cid = call.get("call_id") if isinstance(call, dict) else None
            if isinstance(cid, str) and cid.strip():
                if cid in done_keys:
                    stats["resumed_skipped"] += 1
                    continue
                digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()
                prev = seen.get(cid)
                if prev is not None:
                    if prev == digest:
                        stats["duplicates_skipped"] += 1
                    else:
                        yield (line_no, "conflict", cid)
                    continue
                seen[cid] = digest
            yield (line_no, "call", call)


def _load_done_keys(path: Path) -> set:
    done = set()
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            try:
                rec = json.loads(raw)
            except ValueError:
                continue  # a half-written last line from a crash is simply ignored
            if isinstance(rec, dict) and rec.get("status") == OK and isinstance(rec.get("call_id"), str):
                done.add(rec["call_id"])
    return done


def _pct(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    return sorted_vals[min(len(sorted_vals) - 1, int(round(p / 100 * (len(sorted_vals) - 1))))]


def run_audit(input_path, output_path, workers=None, resume=False, chunksize=256) -> dict:
    workers = workers or min(os.cpu_count() or 1, 8)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    appending = bool(resume and out.exists())
    done_keys = _load_done_keys(out) if appending else set()

    stats = Counter()
    seen = {}
    by_rule = Counter()
    by_status = Counter()
    latencies = []
    items = _read_items(input_path, seen, stats, done_keys)

    start = time.perf_counter()
    with out.open("a" if appending else "w", encoding="utf-8", newline="\n") as fh:
        if appending and out.stat().st_size > 0:
            with out.open("rb") as probe:
                probe.seek(-1, os.SEEK_END)
                if probe.read(1) != b"\n":
                    fh.write("\n")  # repair a half-written last line instead of gluing onto it
        if workers == 1:
            results = map(_task, items)
            pool = None
        else:
            pool = mp.Pool(workers)
            results = pool.imap(_task, items, chunksize)  # ordered, so output is deterministic
        try:
            for rec, seconds in results:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                by_status[rec["status"]] += 1
                by_rule.update(rec["violations"])
                latencies.append(seconds)
                stats["audited"] += 1
                if rec["flagged"]:
                    stats["flagged"] += 1
        finally:
            if pool is not None:
                pool.terminate()
                pool.join()
    elapsed = time.perf_counter() - start

    lat_us = sorted(int(s * 1e6) for s in latencies)
    summary = {
        "input_lines": stats["input_lines"],
        "audited": stats["audited"],
        "duplicates_skipped": stats["duplicates_skipped"],
        "resumed_skipped": stats["resumed_skipped"],
        "flagged": stats["flagged"],
        "needs_review": by_status[INVALID] + by_status[ERROR] + by_status[CONFLICT],
        "status_counts": dict(by_status),
        "violations_by_rule": {name: by_rule[name] for name in ALL_VIOLATIONS},
        "workers": workers,
        "elapsed_seconds": round(elapsed, 3),
        "throughput_calls_per_second": round(stats["audited"] / elapsed, 1) if elapsed > 0 else 0.0,
        "per_call_latency_us": {"p50": _pct(lat_us, 50), "p95": _pct(lat_us, 95), "p99": _pct(lat_us, 99)},
    }
    return summary


def main():
    p = argparse.ArgumentParser(description="Audit voice-agent call transcripts")
    p.add_argument("--input", default="data/calls_heldout.jsonl")
    p.add_argument("--out", default="output/results.jsonl")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--resume", action="store_true", help="skip call_ids already audited in --out")
    a = p.parse_args()

    summary = run_audit(a.input, a.out, workers=a.workers, resume=a.resume)
    summary_path = Path(a.out).parent / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()