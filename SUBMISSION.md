# Dialoguard

## 1. Problem Definition

Voice-agent systems can violate operational and customer-safety requirements during conversations. Examples include calling outside permitted hours, failing to disclose AI identity, exposing personally identifiable information (PII), ignoring opt-out requests, making false promises, and using threatening or abusive language.

Dialoguard is a multi-layer compliance monitoring system that analyzes conversation transcripts, detects potential violations, and routes suspicious calls for further review.

## 2. Solution Approach

Dialoguard uses a three-tier architecture:

- **Tier 1 — Deterministic rules:** Six rule-based detectors identify outside-calling-hours activity, missing AI disclosure, threats or abuse, PII leakage, ignored opt-outs, and false promises.
- **Tier 2 — ML classifier:** A word- and character-level TF-IDF feature pipeline with Logistic Regression identifies additional suspicious agent turns. Its predictions add soft flags and do not override or clear Tier 1 findings.
- **Tier 3 — Secondary judge:** A separate review stage prioritizes suspicious calls within a configurable budget. It supports a deterministic MockJudge for offline evaluation and an optional Anthropic-based LLM judge.

The system also validates inputs, fails closed to human review on invalid or problematic inputs, and produces machine-readable reports and an HTML dashboard.

## 3. UI Design

The current interface is a generated HTML benchmark and audit dashboard. It presents benchmark metrics and audit results from the pipeline. The JSON report provides structured output for further analysis.

## 4. System Architecture and Technical Approach

The project is implemented in Python using scikit-learn and NumPy, with multiprocessing for parallel audit execution and pytest for automated testing.

The pipeline generates or accepts call data, validates records, applies deterministic rules, runs the ML classifier, and produces audit results. Tier 3 operates as a separate stage and writes its judgments independently.

A bounded per-process cache reduces repeated classifier work. The multiprocessing design preserves result order and uses a single parent-process writer.

## 5. Invariants, Concurrency and Edge Conditions

- Invalid, malformed, oversized, conflicting, or problematic inputs fail closed for human review rather than being marked safe.
- Tier 2 cannot erase deterministic Tier 1 findings.
- Duplicate call IDs are handled, and conflicting records are detected.
- Resume mode skips already completed calls.
- Multiprocessing preserves ordered results and avoids concurrent output writers.
- Tier 3 failures produce an unsure outcome rather than silently clearing a concern.
- Number-like and ID-like strings are redacted before sending content to the optional LLM judge.

## 6. Empirical Benchmarks

The benchmark suite generated 100,000 training-wording calls, 5,000 held-out calls, and 36 adversarial calls.

| Configuration | Throughput | Total runtime |
|---|---:|---:|
| 1 worker | 1,065 calls/s | 206.4 seconds |
| 4 workers | 2,678 calls/s | 95.0 seconds |

The four-worker run achieved approximately 2.51× the throughput of the one-worker run.

On the synthetic held-out wording set, all six Tier 1 rules achieved 1.000 precision and 1.000 recall.

On the adversarial set (20 violating and 16 compliant calls):

| Detection approach | Recall | False alarms |
|---|---:|---:|
| Tier 1 rules | 10% | 0/16 |
| Tier 2 classifier | 30% | 2/16 |
| Rules + Tier 2 | 40% | 2/16 |

The automated test suite passed all 149 tests.

## 7. Trade-offs and Scalability Limits

The benchmark data is synthetic, and the held-out wording is generated using the same overall data-generation approach. Therefore, perfect Tier 1 held-out metrics do not establish real-world accuracy. The adversarial evaluation contains only 36 calls and indicates that paraphrased violations remain challenging.

Throughput depends on input characteristics, hardware, worker count, and caching. The optional live LLM judge was not validated as part of these offline benchmark results. Potential scaling bottlenecks include parent-process coordination, deduplication memory, and classifier feature extraction.

## 8. AI Assistance Audit Log

AI assistance was used for architecture discussion, implementation guidance, code review, debugging, Docker troubleshooting, benchmark interpretation, and documentation refinement. The project was run and checked locally, including automated tests and benchmark executions. Final implementation decisions and verification were reviewed by the developer.