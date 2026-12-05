# Dialoguard — Problem 4: AI Voice Agent Safety & Invariant Verification

## 1. Problem Definition

AI voice agents can violate operational and safety policies through missing disclosures, privacy leaks, ignored opt-outs, threats, false promises, or calls outside permitted hours. Dialoguard detects these violations in conversation transcripts and produces traceable audit results without silently treating uncertain or malformed inputs as safe.

## 2. Solution Approach

Dialoguard uses a three-tier auditing approach:

- **Tier 1 — Deterministic Rules:** Six rule modules detect calling-hour violations, missing AI disclosure, threats or abuse, PII leakage, ignored opt-outs, and false promises.
- **Tier 2 — ML Classification:** A TF-IDF and Logistic Regression classifier analyzes agent turns for paraphrased or less obvious violations. It only adds suspicion and never overrides Tier 1 findings.
- **Tier 3 — Judgment:** A separate review stage evaluates the most suspicious calls within a configurable budget. It supports an offline MockJudge and an optional Anthropic LLMJudge.

Results include violation categories, evidence, turn indices, confidence scores where applicable, and review status.

## 3. UI Design

The system generates an HTML evaluation dashboard (`output/dashboard.html`) alongside a machine-readable JSON report. The dashboard presents benchmark results, performance metrics, and an audit queue containing call IDs, findings, evidence, soft flags, and available judge verdicts.

## 4. System Architecture and Technical Approach

The pipeline is implemented in Python:

1. Synthetic conversation generation creates training, held-out, and adversarial datasets in JSONL format.
2. Input validation checks transcript structure and configured size limits.
3. Tier 1 applies deterministic policy rules.
4. Tier 2 scores agent turns using word- and character-level TF-IDF features with Logistic Regression.
5. Tier 3 separately judges selected suspected calls.
6. Evaluation computes classification metrics and generates JSON and HTML reports.

The implementation uses scikit-learn, NumPy, multiprocessing, pytest, and Docker. The classifier also uses a bounded, per-process cache for repeated turn text.

## 5. Invariants, Concurrency and Edge Conditions

- Tier 2 can add suspicion but cannot clear a Tier 1 violation.
- Invalid, malformed, oversized, conflicting, or crashing inputs are flagged for review.
- Duplicate call IDs are skipped; conflicting content is identified.
- Resume mode skips previously completed calls.
- A single parent process writes output, avoiding concurrent file-write corruption.
- Ordered multiprocessing preserves deterministic output order.
- Judge failures produce an `unsure` verdict rather than silently clearing suspicion.
- The judge receives redacted number-like and ID-like strings.

## 6. Empirical Benchmarks

The sample benchmark generated 20,000 training-wording calls, 5,000 held-out calls, and 36 adversarial examples.

The Docker run completed in approximately **24.5 seconds**, reporting approximately **3,139 calls/second** with Tier 2 enabled. The local run completed in approximately **60.6 seconds**, reporting approximately **910 calls/second**.

On held-out synthetic wording, all six Tier 1 rules achieved 1.000 precision and 1.000 recall. On the adversarial set (20 violating and 16 compliant examples), recall was 10% for Tier 1, 30% for Tier 2, and 40% for their combination. The combined system produced 2 false alarms among 16 compliant examples.

A total of 149 tests passed, including the Docker test run.

## 7. Trade-offs and Scalability Limits

Deterministic rules are explainable and fast but can miss unfamiliar paraphrases. The ML classifier improves coverage but may produce false positives. The mock judge is reproducible but is not a substitute for a real human or LLM reviewer.

The benchmark uses synthetic data, and its held-out wording shares the same generation approach. Adversarial coverage is limited. Cached throughput may be optimistic for free-form conversations. The optional live LLM integration was not exercised in the benchmark. Larger workloads may also be limited by parent-process deduplication memory and feature extraction costs.

## 8. AI Assistance Audit Log

AI assistance was used for architecture discussion, implementation review, debugging guidance, Docker setup troubleshooting, benchmark interpretation, and documentation preparation. The project code, local