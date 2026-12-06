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
# ---------------------------------------------------------------- dashboard
TABS = [("overview", "Overview"), ("rules", "Rule accuracy"), ("adversarial", "Hard cases"),
        ("speed", "Speed"), ("queue", "Review queue"), ("method", "Method & limits")]


def _e(x):
    return html.escape(str(x), quote=True)


def _pct(x, digits=0):
    return "n/a" if x is None else f"{x * 100:.{digits}f}%"


_NAMES = {"outside_calling_hours": "Outside calling hours", "missing_ai_disclosure": "Missing AI disclosure",
          "threat_or_abuse": "Threat or abuse", "pii_leak": "PII leak", "opt_out_ignored": "Opt-out ignored",
          "false_promise": "False promise"}


def _pretty(rule):
    return _NAMES.get(rule, rule.replace("_", " ").capitalize())


def _bar(metric, tone="good"):
    """Horizontal bar for a proportion, with its 95% confidence interval as a whisker."""
    if metric is None or metric["value"] is None:
        return "<span class='muted'>n/a</span>"
    v = metric["value"] * 100
    lo, hi = metric["ci"]
    return (f"<div class='barrow'><div class='bar'><div class='fill {tone}' style='width:{v:.1f}%'></div>"
            f"<div class='whisk' style='left:{lo * 100:.1f}%;width:{(hi - lo) * 100:.1f}%'></div></div>"
            f"<div class='val'>{v:.0f}%</div></div>")


def _chip(text, tone="neutral"):
    return f"<span class='chip {tone}'>{_e(text)}</span>"


def _kpi(value, label, hint=""):
    h = f"<div class='hint'>{_e(hint)}</div>" if hint else ""
    return f"<div class='kpi'><div class='num'>{_e(value)}</div><div class='lab'>{_e(label)}</div>{h}</div>"


def _insight(tone, title, body):
    return f"<div class='insight {tone}'><h4>{_e(title)}</h4><p>{_e(body)}</p></div>"


def _rule_table(block):
    rows = ""
    for rule, m in block["rules"].items():
        rows += (f"<tr><td class='name'>{_e(_pretty(rule))}<div class='muted small'>{m['support']} violating calls</div></td>"
                 f"<td>{_bar(m['recall'])}</td><td>{_bar(m['precision'])}</td>"
                 f"<td class='counts'><span title='true positives'>{m['tp']} caught</span> "
                 f"<span class='{'bad' if m['fn'] else 'muted'}' title='false negatives'>{m['fn']} missed</span> "
                 f"<span class='{'bad' if m['fp'] else 'muted'}' title='false positives'>{m['fp']} false alarms</span></td></tr>")
    return ("<div class='scroll'><table><thead><tr><th>Rule</th><th>Recall: violations caught</th>"
            "<th>Precision: flags that were right</th><th>Counts</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>")


def _sweep_chart(sweep):
    """Inline SVG line chart: recall of Tier 2 alone and Rules + Tier 2 across thresholds."""
    w, h, left, right, top, bottom = 560, 250, 46, 56, 18, 40
    pw, ph = w - left - right, h - top - bottom
    xs = [left + pw * i / (len(sweep) - 1) for i in range(len(sweep))]

    def y(v):
        return top + ph * (1 - v)

    grid = "".join(f"<line class='grid' x1='{left}' x2='{w - right}' y1='{y(t):.1f}' y2='{y(t):.1f}'/>"
                   f"<text class='axis' x='{left - 8}' y='{y(t) + 4:.1f}' text-anchor='end'>{int(t * 100)}%</text>"
                   for t in (0, 0.25, 0.5, 0.75, 1))
    xl = "".join(f"<text class='axis' x='{x:.1f}' y='{h - 18}' text-anchor='middle'>{s['threshold']}</text>"
                 for x, s in zip(xs, sweep))
    out = ""
    for key, cls, label in (("tier2", "s2", "Tier 2 alone"), ("union", "s1", "Rules + Tier 2")):
        vals = [s[key]["recall"]["value"] or 0 for s in sweep]
        pts = " ".join(f"{x:.1f},{y(v):.1f}" for x, v in zip(xs, vals))
        dots = "".join(f"<circle class='dot {cls}' cx='{x:.1f}' cy='{y(v):.1f}' r='4'/>" for x, v in zip(xs, vals))
        out += f"<polyline class='line {cls}' points='{pts}'/>{dots}"
    fa = "".join(f"<text class='fa' x='{x:.1f}' y='{h - 4}' text-anchor='middle'>{s['union']['fp']} false alarm"
                 f"{'' if s['union']['fp'] == 1 else 's'}</text>" for x, s in zip(xs, sweep))
    legend = ("<div class='legend'><span><i class='sw s1'></i>Rules + Tier 2</span>"
              "<span><i class='sw s2'></i>Tier 2 alone</span></div>")
    return (f"{legend}<svg viewBox='0 0 {w} {h}' role='img' aria-label='Recall by threshold'>{grid}{out}{xl}{fa}</svg>"
            "<div class='muted small'>Horizontal axis: Tier 2 score threshold. Higher threshold = fewer false alarms, more misses.</div>")


def _speed_bars(runs):
    top = max(p["throughput_calls_per_second"] for p in runs.values()) or 1
    rows = ""
    for name, p in runs.items():
        v = p["throughput_calls_per_second"]
        rows += (f"<tr><td class='name'>{_e(name)}<div class='muted small'>{p['audited']:,} calls, {p['workers']} worker(s), "
                 f"{p['elapsed_seconds']} s</div></td>"
                 f"<td><div class='barrow'><div class='bar'><div class='fill accent' style='width:{v / top * 100:.1f}%'></div></div>"
                 f"<div class='val wide'>{v:,.0f} calls/s</div></div></td></tr>")
    return f"<div class='scroll'><table><tbody>{rows}</tbody></table></div>"


def _queue_table(rows):
    if not rows:
        return "<p class='muted'>Nothing flagged in this sample.</p>"
    body = ""
    for r in rows:
        tone = {"ok": "neutral", "invalid": "bad", "error": "bad", "conflict": "warn"}.get(r["status"], "neutral")
        chips = "".join(_chip(_pretty(v), "bad") for v in r["violations"])
        if r["soft"]:
            chips += _chip("Suspected: " + r["soft"], "warn")
        if not chips:
            chips = _chip(r["status"], tone)
        verdict = {"violation": "bad", "unsure": "warn", "compliant": "good"}.get(r["verdict"], "neutral")
        ev = r["evidence"] or ""
        short = ev if len(ev) <= 80 else ev[:77] + "..."
        body += (f"<tr><td><span class='muted small'>{_e(r['source'])}</span><br>{_e(r['call_id'])}</td><td>{chips}</td>"
                 f"<td class='ev' title='{_e(ev)}'>{_e(short) or '-'}</td>"
                 f"<td>{_chip(r['verdict'], verdict) if r['verdict'] else '<span class=muted>-</span>'}</td></tr>")
    return ("<div class='scroll'><table><thead><tr><th>Call</th><th>Why it is here</th><th>Evidence</th>"
            f"<th>Judge</th></tr></thead><tbody>{body}</tbody></table></div>")


def render_dashboard(report, queue_rows):
    """Self-contained HTML (no scripts, no external assets). Every dynamic value is HTML-escaped."""
    env, hs = report["environment"], report["heldout_run"]
    adv, perf = report["adversarial"], report["performance"]
    held = report["rule_metrics"]["heldout"]
    sysm = adv["systems"]
    r_alone, r_union = sysm["Tier 1 rules alone"], sysm["Rules + Tier 2"]
    runs = perf["runs"]
    t2 = next((p for n, p in runs.items() if "Tier 1 + Tier 2" in n and "Training" in n), next(iter(runs.values())))
    micro = perf["tier2_model"]

    perfect = all(m["fp"] == 0 and m["fn"] == 0 for m in held["rules"].values())
    rule_total = sum(m["support"] for m in held["rules"].values())
    flagged_pct = hs["flagged"] / hs["audited"] if hs["audited"] else 0

    kpis = "".join([
        _kpi(f"{hs['audited']:,}", "calls audited", "held-out wording"),
        _kpi(f"{hs['flagged']:,}", "hard violations", f"{flagged_pct:.0%} of calls, found by deterministic rules"),
        _kpi(f"{hs['suspected']:,}", "suspected by ML", "extra suspicion; never overrides rules"),
        _kpi(f"{hs['needs_review']:,}", "sent to a human", "malformed or conflicting input; never marked safe"),
    ])
    pipeline = (
        "<div class='pipe'>"
        "<div class='stage'><b>Tier 1 - Rules</b><span>Exact checks on six policies. These are the guarantees.</span>"
        f"<em>{'100% precision and recall' if perfect else 'see Rule accuracy'} on {rule_total:,} labelled violations</em></div>"
        "<div class='arrow'>&rarr;</div>"
        "<div class='stage'><b>Tier 2 - ML second opinion</b><span>Spots paraphrases the rules miss. Only adds suspicion.</span>"
        f"<em>{_pct(sysm['Tier 2 classifier alone']['recall']['value'])} of hard paraphrases caught alone</em></div>"
        "<div class='arrow'>&rarr;</div>"
        "<div class='stage'><b>Tier 3 - Judge</b><span>Reviews the most suspicious calls. Never clears a call.</span>"
        f"<em>{report['judge']['judged']} judged, {report['judge']['not_judged']} waiting in queue</em></div></div>")
    insights = "".join([
        _insight("good", "Known policies: exact",
                 f"Every rule matches the labels on {held['calls_evaluated']:,} held-out calls"
                 if perfect else "See the Rule accuracy tab for per-rule results."),
        _insight("warn", "Paraphrases are the hard part",
                 f"Rules alone catch {_pct(r_alone['recall']['value'])} of reworded violations; adding the ML tier "
                 f"raises that to {_pct(r_union['recall']['value'])}. The rest need the judge or a human."),
        _insight("accent", "Fast enough for the daily volume",
                 f"About {t2['throughput_calls_per_second']:,.0f} calls per second on this machine, so the "
                 f"problem's 100,000 calls a day take roughly {100_000 / max(t2['throughput_calls_per_second'], 1):,.0f} seconds."),
    ])

    tab_inputs = "".join(f"<input class='tabin' type='radio' name='tab' id='tab-{k}'{' checked' if i == 0 else ''}>"
                         for i, (k, _) in enumerate(TABS))
    tab_labels = "".join(f"<label for='tab-{k}'>{_e(t)}</label>" for k, t in TABS)

    adv_rows = ""
    for name, s in sysm.items():
        tone = "accent" if name == "Rules + Tier 2" else "good"
        adv_rows += (f"<tr><td class='name'>{_e(name)}</td><td>{_bar(s['recall'], tone)}</td>"
                     f"<td class='counts'>{s['tp']} of {s['tp'] + s['fn']} caught</td>"
                     f"<td class='counts {'bad' if s['fp'] else 'muted'}'>{s['fp']} of {s['fp'] + s['tn']} false alarms</td></tr>")
    adv_html = ("<div class='scroll'><table><thead><tr><th>System</th><th>Violations caught (recall)</th><th></th>"
                f"<th>Compliant lines flagged</th></tr></thead><tbody>{adv_rows}</tbody></table></div>")

    micro_html = (f"<div class='twin'><div class='kpi'><div class='num'>{micro['uncached_turns_per_second']:,.0f}</div>"
                  "<div class='lab'>turns/s, ML tier uncached</div></div>"
                  f"<div class='kpi'><div class='num'>{micro['cached_turns_per_second']:,.0f}</div>"
                  f"<div class='lab'>turns/s, cached ({_pct(micro['cache_hit_rate'])} repeat lines)</div>"
                  "<div class='hint'>Scripted agents repeat themselves; free-form speech would cache less.</div></div></div>")

    env_html = "".join(f"<div><dt>{_e(k)}</dt><dd>{_e(v)}</dd></div>" for k, v in env.items())
    notes_html = "".join(f"<li>{_e(n)}</li>" for n in report["assumptions"])

    css = """
:root{--bg:#f6f7fb;--panel:#fff;--fg:#1a2030;--muted:#667085;--line:#e3e7ee;--accent:#3b63d6;--good:#1f9d63;--warn:#c98a0b;--bad:#d0443e;--soft:#eef2fb}
@media(prefers-color-scheme:dark){:root{--bg:#0f1218;--panel:#171b23;--fg:#e8ebf1;--muted:#98a2b3;--line:#2a313c;--accent:#7c9cff;--good:#3ecf8e;--warn:#e7b341;--bad:#ff7b72;--soft:#1d2433}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1080px;margin:0 auto;padding:28px 20px 60px;position:relative}
header h1{margin:0;font-size:26px}header p{margin:4px 0 14px;color:var(--muted)}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:22px}
.chip{display:inline-block;padding:2px 10px;border-radius:999px;font-size:12.5px;border:1px solid var(--line);background:var(--panel);margin:1px 3px 1px 0}
.chip.bad{color:var(--bad);border-color:var(--bad)}.chip.warn{color:var(--warn);border-color:var(--warn)}.chip.good{color:var(--good);border-color:var(--good)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px 18px}
.kpi .num{font-size:30px;font-weight:700;color:var(--accent);line-height:1.1}.kpi .lab{font-weight:600;margin-top:4px}.kpi .hint,.muted{color:var(--muted)}.hint{font-size:12.5px;margin-top:2px}.small{font-size:12.5px}
.pipe{display:flex;align-items:stretch;gap:10px;margin:24px 0}.stage{flex:1;background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px 16px;display:flex;flex-direction:column;gap:6px}
.stage b{font-size:15px}.stage span{color:var(--muted);font-size:13.5px}.stage em{font-style:normal;color:var(--accent);font-weight:600;font-size:13.5px;margin-top:auto}.arrow{align-self:center;color:var(--muted);font-size:22px}
@media(max-width:760px){.pipe{flex-direction:column}.arrow{transform:rotate(90deg)}}
.insights{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;margin:6px 0 4px}
.insight{background:var(--panel);border:1px solid var(--line);border-left:5px solid var(--accent);border-radius:12px;padding:12px 16px}
.insight.good{border-left-color:var(--good)}.insight.warn{border-left-color:var(--warn)}.insight h4{margin:0 0 4px}.insight p{margin:0;color:var(--muted);font-size:14px}
.tabin{position:absolute;opacity:0;pointer-events:none}
.tabs{display:flex;flex-wrap:wrap;gap:6px;border-bottom:1px solid var(--line);margin:28px 0 20px}
.tabs label{padding:9px 16px;cursor:pointer;border-radius:10px 10px 0 0;color:var(--muted);font-weight:600;border:1px solid transparent;border-bottom:none}
.tabs label:hover{color:var(--fg)}
.panel{display:none}
""" + "".join(f"#tab-{k}:checked~.tabs label[for=tab-{k}]{{color:var(--accent);background:var(--panel);border-color:var(--line)}}"
              f"#tab-{k}:checked~.p-{k}{{display:block}}" for k, _ in TABS) + """
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin-bottom:18px}
.card h3{margin:0 0 4px}.card .lead{color:var(--muted);margin:0 0 14px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%}th{color:var(--muted);font-size:12.5px;text-align:left;text-transform:uppercase;letter-spacing:.04em}
th,td{padding:10px 12px;border-bottom:1px solid var(--line);vertical-align:middle}tr:last-child td{border-bottom:none}.name{font-weight:600;min-width:170px}
.counts{font-size:13px;white-space:nowrap}.counts span{margin-right:10px}.bad{color:var(--bad)}.ev{max-width:340px;color:var(--muted);font-size:13px}
.barrow{display:flex;align-items:center;gap:10px;min-width:220px}.bar{position:relative;flex:1;height:12px;border-radius:99px;background:var(--soft);overflow:visible}
.fill{height:100%;border-radius:99px;background:var(--good)}.fill.accent{background:var(--accent)}.fill.warn{background:var(--warn)}
.whisk{position:absolute;top:50%;height:2px;background:var(--fg);opacity:.55;transform:translateY(-50%)}
.val{width:44px;text-align:right;font-weight:600;font-variant-numeric:tabular-nums}.val.wide{width:110px}
svg{width:100%;max-width:620px;height:auto}.grid{stroke:var(--line)}.axis{fill:var(--muted);font-size:11px}.fa{fill:var(--muted);font-size:10.5px}
.line{fill:none;stroke-width:2.5}.line.s1{stroke:var(--accent)}.line.s2{stroke:var(--warn)}.dot.s1{fill:var(--accent)}.dot.s2{fill:var(--warn)}
.legend{display:flex;gap:18px;margin-bottom:6px;font-size:13px;color:var(--muted)}.sw{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}.sw.s1{background:var(--accent)}.sw.s2{background:var(--warn)}
.twin{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px;margin-top:14px}
dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px 20px;margin:0}dt{color:var(--muted);font-size:12.5px}dd{margin:0;font-weight:600;word-break:break-word}
ul{padding-left:20px}li{margin:6px 0}details{margin-top:10px}summary{cursor:pointer;color:var(--accent);font-weight:600}
@media print{.panel{display:block!important}.tabs{display:none}}
"""
    env_chips = "".join(_chip(x) for x in (f"Python {env['python']}", f"{env['workers']} worker(s)",
                                           f"{env['train_calls']:,} + {env['heldout_calls']:,} calls", "synthetic data"))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Voice Agent Safety Audit</title><style>{css}</style></head><body><main>
<header><h1>Voice Agent Safety Audit</h1>
<p>Is every call policy-compliant? Deterministic rules guarantee the known policies, ML and a judge chase the rest.</p>
<div class="chips">{env_chips}</div></header>
<div class="kpis">{kpis}</div>
{pipeline}
{tab_inputs}
<nav class="tabs">{tab_labels}</nav>

<section class="panel p-overview"><div class="insights">{insights}</div></section>

<section class="panel p-rules"><div class="card"><h3>Held-out wording</h3>
<p class="lead">Calls worded differently from the templates the rules were written against. Whiskers show the 95% confidence interval.</p>
{_rule_table(held)}</div>
<details class="card"><summary>Training wording ({report['rule_metrics']['train']['calls_evaluated']:,} calls)</summary>{_rule_table(report['rule_metrics']['train'])}</details></section>

<section class="panel p-adversarial"><div class="card"><h3>Reworded violations the rules were not written for</h3>
<p class="lead">{adv['n_positive']} violating and {adv['n_negative']} compliant sentences, written independently of the rules and never used for training. The sample is small, so read the whiskers.</p>
{adv_html}</div>
<div class="card"><h3>Choosing the ML threshold</h3><p class="lead">A policy decision: catch more violations or raise fewer false alarms.</p>{_sweep_chart(adv['threshold_sweep'])}</div></section>

<section class="panel p-speed"><div class="card"><h3>Throughput</h3><p class="lead">Calls audited per second on this machine.</p>{_speed_bars(runs)}</div>
<div class="card"><h3>The ML tier on its own</h3>{micro_html}</div></section>

<section class="panel p-queue"><div class="card"><h3>What a reviewer would see</h3>
<p class="lead">Flagged and suspected calls with the evidence behind each. Evidence never contains a full card, Aadhaar or PAN number.</p>{_queue_table(queue_rows)}</div></section>

<section class="panel p-method"><div class="card"><h3>Assumptions and limits</h3><ul>{notes_html}</ul></div>
<div class="card"><h3>Environment</h3><dl>{env_html}</dl></div></section>
</main></body></html>"""