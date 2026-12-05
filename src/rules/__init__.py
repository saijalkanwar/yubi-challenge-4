"""Tier 1: deterministic rules. These are the hard safety guarantees; no ML, no LLM."""
from src.rules import (
    false_promise, missing_ai_disclosure, opt_out_ignored, outside_hours, pii_leak, threat_or_abuse,
)
from src.rules.validate import validate_call

RULES = [outside_hours, missing_ai_disclosure, threat_or_abuse, pii_leak, opt_out_ignored, false_promise]


def run_rules(call: dict):
    """Run every rule on a VALIDATED call and return all findings."""
    return [f for f in (rule.check(call) for rule in RULES) if f is not None]


__all__ = ["RULES", "run_rules", "validate_call"]