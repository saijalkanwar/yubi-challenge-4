"""Evaluation metrics (with Wilson confidence intervals) and the static HTML dashboard."""
import html
import json
import math


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a proportion k/n; None when n == 0."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def ratio(k, n):
    return None if n == 0 else k / n


def _metric(k, n):
    ci = wilson(k, n)
    return {"value": ratio(k, n), "ci": list(ci) if ci else None, "k": k, "n": n}


def load_labels(input_path):
    """call_id -> set of labelled violations (first occurrence wins, like the engine)."""
    labels = {}
    with open(input_path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            try:
                call = json.loads(raw)
            except ValueError:
                continue
            cid = call.get("call_id") if isinstance(call, dict) else None
            if isinstance(cid, str) and cid not in labels:
                labels[cid] = set(call.get("violations", []))
    return labels


def rule_metrics(results_path, labels, rules):
    """Per-rule confusion counts, precision, recall and F1 with 95% Wilson intervals."""
    tp = dict.fromkeys(rules, 0)
    fp = dict.fromkeys(rules, 0)
    fn = dict.fromkeys(rules, 0)
    evaluated = 0
    with open(results_path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            if rec.get("status") != "ok" or rec.get("call_id") not in labels:
                continue
            evaluated += 1
            pred, gold = set(rec["violations"]), labels[rec["call_id"]]
            for r in rules:
                tp[r] += r in pred and r in gold
                fp[r] += r in pred and r not in gold
                fn[r] += r not in pred and r in gold
    out = {}
    for r in rules:
        p, rc = ratio(tp[r], tp[r] + fp[r]), ratio(tp[r], tp[r] + fn[r])
        out[r] = {
            "tp": tp[r], "fp": fp[r], "fn": fn[r], "support": tp[r] + fn[r],
            "precision": _metric(tp[r], tp[r] + fp[r]), "recall": _metric(tp[r], tp[r] + fn[r]),
            "f1": None if p is None or rc is None or p + rc == 0 else 2 * p * rc / (p + rc),
        }
    return {"calls_evaluated": evaluated, "rules": out}


def confusion(flags, gold):
    """flags/gold: parallel lists of bools -> dict of recall and false-alarm rate with intervals."""
    tp = sum(f and g for f, g in zip(flags, gold))
    fn = sum((not f) and g for f, g in zip(flags, gold))
    fp = sum(f and (not g) for f, g in zip(flags, gold))
    tn = sum((not f) and (not g) for f, g in zip(flags, gold))
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "recall": _metric(tp, tp + fn), "false_alarm_rate": _metric(fp, fp + tn)}


# ---------------------------------------------------------------- dashboard
def _pct(x):
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _with_ci(m):
    if m is None or m["value"] is None:
        return "n/a"
    lo, hi = m["ci"]
    return f"{m['value'] * 100:.1f}% <span class='ci'>({lo * 100:.0f}-{hi * 100:.0f}%)</span>"


def _e(x):
    return html.escape(str(x), quote=True)


def _table(headers, rows, raw_cols=()):
    head = "".join(f"<th>{_e(h)}</th>" for h in headers)
    body = ""
    for row in rows:
        cells = "".join(f"<td>{c if i in raw_cols else _e(c)}</td>" for i, c in enumerate(row))
        body += f"<tr>{cells}</tr>"
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def render_dashboard(report, queue_rows):
    """Self-contained HTML (no external assets). Every dynamic value is HTML-escaped."""
    env = report["environment"]
    hs = report["heldout_run"]
    cards = [("Calls audited", f"{hs['audited']:,}"), ("Hard-flagged (Tier 1)", f"{hs['flagged']:,}"),
             ("Suspected (Tier 2)", f"{hs['suspected']:,}"), ("Sent to review (malformed etc.)", f"{hs['needs_review']:,}")]
    cards_html = "".join(f"<div class='card'><div class='k'>{_e(v)}</div><div class='l'>{_e(l)}</div></div>"
                         for l, v in cards)

    def rule_rows(block):
        return [[r, m["support"], m["tp"], m["fp"], m["fn"],
                 _with_ci(m["precision"]), _with_ci(m["recall"])] for r, m in block["rules"].items()]

    hdr = ["Rule", "Positives", "TP", "FP", "FN", "Precision (95% CI)", "Recall (95% CI)"]
    rules_html = ""
    for title, key in (("Held-out wording (unseen templates)", "heldout"), ("Training-wording sample", "train")):
        block = report["rule_metrics"][key]
        rules_html += (f"<h3>{_e(title)} - {block['calls_evaluated']:,} calls</h3>"
                       + _table(hdr, rule_rows(block), raw_cols=(5, 6)))

    adv = report["adversarial"]
    adv_rows = [[name, s["tp"], s["fn"], s["fp"], s["tn"], _with_ci(s["recall"]), _with_ci(s["false_alarm_rate"])]
                for name, s in adv["systems"].items()]
    adv_html = _table(["System", "TP", "FN", "FP", "TN", "Recall (95% CI)", "False-alarm rate (95% CI)"],
                      adv_rows, raw_cols=(5, 6))
    sweep_rows = [[s["threshold"], _pct(s["tier2"]["recall"]["value"]), s["tier2"]["fp"],
                   _pct(s["union"]["recall"]["value"]), s["union"]["fp"]] for s in adv["threshold_sweep"]]
    sweep_html = _table(["Threshold", "Tier 2 recall", "Tier 2 FP", "Rules+Tier 2 recall", "Rules+Tier 2 FP"], sweep_rows)

    perf = report["performance"]
    perf_rows = [[name, f"{p['audited']:,}", p["workers"], p["elapsed_seconds"], f"{p['throughput_calls_per_second']:,.0f}",
                  p["amortised_latency_us_per_call"]["p50"], p["amortised_latency_us_per_call"]["p99"]]
                 for name, p in perf["runs"].items()]
    perf_html = _table(["Run", "Calls", "Workers", "Seconds", "Calls/s", "p50 us/call", "p99 us/call"], perf_rows)
    micro = perf["tier2_model"]
    micro_html = (f"<p>Tier 2 model alone on {micro['turns']:,} distinct-or-repeated agent turns: "
                  f"<b>{micro['uncached_turns_per_second']:,.0f} turns/s</b> uncached, "
                  f"<b>{micro['cached_turns_per_second']:,.0f} turns/s</b> cached "
                  f"(cache hit rate {_pct(micro['cache_hit_rate'])}, because scripted agents repeat themselves).</p>")

    q_rows = [[r["source"], r["call_id"], r["status"], ", ".join(r["violations"]) or "-", r["soft"] or "-",
               r["evidence"] or "-", r["verdict"] or "-"] for r in queue_rows]
    queue_html = _table(["Set", "Call", "Status", "Rule violations", "Tier 2 suspicion", "Evidence", "Judge"], q_rows)

    env_html = "".join(f"<li><b>{_e(k)}:</b> {_e(v)}</li>" for k, v in env.items())
    notes_html = "".join(f"<li>{_e(n)}</li>" for n in report["assumptions"])

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Voice Agent Safety Audit - Dashboard</title>
<style>
:root {{ --bg:#fff; --fg:#1b1f24; --muted:#5b6672; --card:#f3f5f8; --line:#d8dee6; --accent:#2457c5; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#14171c; --fg:#e8ebef; --muted:#9aa5b1; --card:#1e232a; --line:#333b45; --accent:#7aa2ff; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui,Segoe UI,Roboto,sans-serif; margin:0; padding:24px; max-width:1100px; margin-inline:auto; }}
h1 {{ margin:0 0 4px; }} h2 {{ margin-top:36px; border-bottom:1px solid var(--line); padding-bottom:6px; }} h3 {{ margin-bottom:6px; }}
.sub {{ color:var(--muted); margin-bottom:20px; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }}
.card .k {{ font-size:28px; font-weight:700; color:var(--accent); }} .card .l {{ color:var(--muted); font-size:13px; }}
.scroll {{ overflow-x:auto; }} table {{ border-collapse:collapse; width:100%; font-size:14px; }}
th,td {{ text-align:left; padding:6px 10px; border-bottom:1px solid var(--line); white-space:nowrap; }}
th {{ color:var(--muted); font-weight:600; }} .ci {{ color:var(--muted); font-size:12px; }}
td:nth-child(6), td:nth-child(7) {{ white-space:normal; }} ul {{ color:var(--muted); }}
</style></head><body>
<h1>Voice Agent Safety Audit</h1>
<div class="sub">Problem 4 - tiered audit: deterministic rules, ML second opinion, judge. Synthetic data only.</div>
<div class="cards">{cards_html}</div>
<h2>Tier 1 rules: precision and recall</h2>{rules_html}
<h2>Adversarial paraphrases: what each tier catches</h2>
<p>{adv['n_positive']} violating and {adv['n_negative']} compliant sentences written independently of the rules and the training data.</p>
{adv_html}<h3>Threshold sensitivity</h3>{sweep_html}
<h2>Performance</h2>{perf_html}{micro_html}
<h2>Review queue (sample)</h2>
<p>Evidence never contains a full card, Aadhaar or PAN number.</p>{queue_html}
<h2>Environment</h2><ul>{env_html}</ul>
<h2>Assumptions and limits</h2><ul>{notes_html}</ul>
</body></html>"""