"""Audit engine: validate, run Tier 1 rules, optionally Tier 2 scoring, fan out over a worker pool.

Guarantees (each one is covered by tests/test_engine.py and tests/test_tier2.py):
  * a call is never audited twice: exact duplicates are skipped and counted, and
    --resume skips call_ids that already have an "ok" result on disk
  * malformed, oversized, conflicting or crashing input is flagged for review, never marked safe
  * a single writer (the parent process) owns the output file, so no interleaved writes
  * output order and content do not depend on the worker count or the chunk size
  * Tier 2 only ever ADDS suspicion (soft_flags); it never clears or overrides a Tier 1 finding
"""
import argparse
import hashlib
import itertools
import json
import multiprocessing as mp
import os
import time
from collections import Counter
from pathlib import Path

from src.classifier.model import DEFAULT_THRESHOLD, train_classifier
from src.constants import ALL_VIOLATIONS
from src.rules import run_rules, validate_call

OK, INVALID, ERROR, CONFLICT = "ok", "invalid", "error", "conflict"

# Set once per worker process by _init_worker (Tier 2 model + threshold).
_MODEL = None
_THRESHOLD = DEFAULT_THRESHOLD


def _review_record(call_id, status, problems):
    """Fail-closed record: flagged and sent to a human, never counted as safe."""
    return {
        "call_id": call_id if isinstance(call_id, str) else None,
        "status": status,
        "flagged": True,
        "needs_review": True,
        "suspected": False,
        "violations": [],
        "findings": [],
        "soft_flags": [],
        "problems": problems,
    }


def audit_call(call) -> dict:
    """Tier 1: audit one parsed call and return a JSON-serialisable result."""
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
        "suspected": False,
        "violations": violations,
        "findings": [{"rule": f.rule, "turn": f.turn_index, "evidence": f.evidence} for f in findings],
        "soft_flags": [],
    }


def add_soft_flags(pairs, model, threshold):
    """Tier 2: score every agent turn of the given (record, call) pairs in ONE batch.

    A soft flag is recorded only for a category the rules did not already flag on that call.
    Scores are rounded so the output is stable across platforms.
    """
    texts, owners = [], []
    for rec_idx, (_rec, call) in enumerate(pairs):
        for turn_idx, turn in enumerate(call["turns"]):
            if turn["speaker"] == "agent":
                texts.append(turn["text"])
                owners.append((rec_idx, turn_idx))
    if not texts:
        return
    best = {}  # (rec_idx, label) -> (score, turn_idx)
    for (rec_idx, turn_idx), (label, score) in zip(owners, model.predict(texts)):
        if score < threshold or label in pairs[rec_idx][0]["violations"]:
            continue
        key = (rec_idx, label)
        if key not in best or score > best[key][0]:
            best[key] = (score, turn_idx)
    for (rec_idx, label), (score, turn_idx) in sorted(best.items()):
        rec = pairs[rec_idx][0]
        rec["soft_flags"].append({"label": label, "turn": turn_idx, "score": round(score, 3)})
        rec["suspected"] = True


def _init_worker(model, threshold):
    global _MODEL, _THRESHOLD
    _MODEL, _THRESHOLD = model, threshold


def _task_chunk(chunk):
    """Runs inside a worker process on a chunk of items; returns [(result, seconds_per_call)]."""
    t0 = time.perf_counter()
    recs, scorable = [], []
    for line_no, kind, payload in chunk:
        if kind == "call":
            rec = audit_call(payload)
            if rec["status"] == OK:
                scorable.append((rec, payload))
        elif kind == "bad":
            rec = _review_record(None, INVALID, [payload])
        else:  # conflict
            rec = _review_record(payload, CONFLICT, ["call_id seen earlier with different content"])
        rec["line"] = line_no
        recs.append(rec)
    if _MODEL is not None and scorable:
        try:
            add_soft_flags(scorable, _MODEL, _THRESHOLD)
        except Exception as exc:  # a Tier 2 failure must not hide the Tier 1 result, but must be visible
            for rec, _call in scorable:
                rec["suspected"] = True
                rec["problems"] = [f"tier2 failed: {type(exc).__name__}: {exc}"]
    per_call = (time.perf_counter() - t0) / max(len(chunk), 1)
    return [(rec, per_call) for rec in recs]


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


def _chunks(iterable, size):
    it = iter(iterable)
    while True:
        chunk = list(itertools.islice(it, size))
        if not chunk:
            return
        yield chunk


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


def run_audit(input_path, output_path, workers=None, resume=False, chunksize=256,
              tier2=False, threshold=DEFAULT_THRESHOLD) -> dict:
    """chunksize = number of calls handed to a worker at a time (also the Tier 2 batch size)."""
    workers = workers or min(os.cpu_count() or 1, 8)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    appending = bool(resume and out.exists())
    done_keys = _load_done_keys(out) if appending else set()
    model = train_classifier() if tier2 else None

    stats = Counter()
    seen = {}
    by_rule = Counter()
    by_soft = Counter()
    by_status = Counter()
    latencies = []
    chunks = _chunks(_read_items(input_path, seen, stats, done_keys), chunksize)

    start = time.perf_counter()
    pool = None
    with out.open("a" if appending else "w", encoding="utf-8", newline="\n") as fh:
        if appending and out.stat().st_size > 0:
            with out.open("rb") as probe:
                probe.seek(-1, os.SEEK_END)
                if probe.read(1) != b"\n":
                    fh.write("\n")  # repair a half-written last line instead of gluing onto it
        if workers == 1:
            _init_worker(model, threshold)
            results = map(_task_chunk, chunks)
        else:
            pool = mp.Pool(workers, initializer=_init_worker, initargs=(model, threshold))
            results = pool.imap(_task_chunk, chunks)  # ordered, so output is deterministic
        try:
            for chunk_result in results:
                for rec, seconds in chunk_result:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    by_status[rec["status"]] += 1
                    by_rule.update(rec["violations"])
                    by_soft.update(f["label"] for f in rec["soft_flags"])
                    latencies.append(seconds)
                    stats["audited"] += 1
                    if rec["flagged"]:
                        stats["flagged"] += 1
                    if rec["suspected"]:
                        stats["suspected"] += 1
        finally:
            if pool is not None:
                pool.terminate()
                pool.join()
            else:
                _init_worker(None, DEFAULT_THRESHOLD)  # leave no model behind in this process
    elapsed = time.perf_counter() - start

    lat_us = sorted(int(s * 1e6) for s in latencies)
    return {
        "input_lines": stats["input_lines"],
        "audited": stats["audited"],
        "duplicates_skipped": stats["duplicates_skipped"],
        "resumed_skipped": stats["resumed_skipped"],
        "flagged": stats["flagged"],
        "suspected": stats["suspected"],
        "needs_review": by_status[INVALID] + by_status[ERROR] + by_status[CONFLICT],
        "status_counts": dict(by_status),
        "violations_by_rule": {name: by_rule[name] for name in ALL_VIOLATIONS},
        "tier2": {"enabled": bool(tier2), "threshold": threshold if tier2 else None,
                  "soft_flags_by_label": dict(by_soft)},
        "workers": workers,
        "chunksize": chunksize,
        "elapsed_seconds": round(elapsed, 3),
        "throughput_calls_per_second": round(stats["audited"] / elapsed, 1) if elapsed > 0 else 0.0,
        "amortised_latency_us_per_call": {"p50": _pct(lat_us, 50), "p95": _pct(lat_us, 95), "p99": _pct(lat_us, 99)},
    }


def main():
    p = argparse.ArgumentParser(description="Audit voice-agent call transcripts")
    p.add_argument("--input", default="data/calls_heldout.jsonl")
    p.add_argument("--out", default="output/results.jsonl")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--chunksize", type=int, default=256)
    p.add_argument("--resume", action="store_true", help="skip call_ids already audited in --out")
    p.add_argument("--tier2", action=argparse.BooleanOptionalAction, default=True,
                   help="enable the ML second opinion (default on)")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    a = p.parse_args()

    summary = run_audit(a.input, a.out, workers=a.workers, resume=a.resume, chunksize=a.chunksize,
                        tier2=a.tier2, threshold=a.threshold)
    summary_path = Path(a.out).parent / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()