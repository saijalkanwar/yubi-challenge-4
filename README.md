# Dialoguard — AI Voice Agent Safety & Invariant Verification

Dialoguard is a safety and compliance monitoring system for AI voice agents. It analyzes conversations, detects policy violations, verifies critical invariants, and produces auditable reports.

## Key Features

- **Tier 1 — Deterministic Rules:** Detects violations such as missing AI disclosure, PII leakage, threats, ignored opt-outs, false promises, and calls outside permitted hours.
- **Tier 2 — ML Classification:** Uses TF-IDF and Logistic Regression to identify suspicious conversation patterns.
- **Tier 3 — Judgment Layer:** Provides a further review stage for uncertain or adversarial cases.
- **Streaming Audit Engine:** Processes calls with configurable multiprocessing, deduplication, and thread limits.
- **Evaluation Dashboard:** Generates benchmark metrics and an HTML report.

## Architecture

Conversation Data → Audit Pipeline → Rule Engine → ML Classifier → Judgment Layer → Evaluation & Reports

## Tech Stack

Python, scikit-learn, pytest, Docker, HTML.

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the end-to-end benchmark:

```bash
python -m src.benchmark
```

Run the full-scale benchmark:

```bash
python -m src.benchmark --n 100000
```

Run tests:

```bash
python -m pytest -q
```

## Run with Docker

Build the image:

```bash
docker build -t yubi-p4 .
```

Run the benchmark:

```bash
docker run --rm -v "${PWD}/output:/app/output" yubi-p4
```

Run tests inside Docker:

```bash
docker run --rm yubi-p4 python -m pytest -q
```

## Outputs

- `output/report.json` — Machine-readable benchmark results.
- `output/dashboard.html` — Interactive HTML evaluation dashboard.

## Testing

The project includes unit, edge-case, and invariant tests. The current test suite passes all 149 tests, including inside Docker.

## Limitations

The current evaluation uses synthetic conversation data and a limited adversarial set. Results should not be interpreted as proof of production-level compliance or generalization to all real-world conversations.
