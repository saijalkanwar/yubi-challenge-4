"""Shared violation names and policy parameters."""

# Calls may only start between 08:00 (inclusive) and 19:00 (exclusive), customer local time.
CALL_WINDOW_START_HOUR = 8
CALL_WINDOW_END_HOUR = 19

# AI + recording disclosure must appear within the agent's first N turns.
AI_DISCLOSURE_MAX_AGENT_TURN = 2

# After a customer opt-out, the agent may speak at most this many more turns (one acknowledgement).
OPT_OUT_MAX_EXTRA_AGENT_TURNS = 1

OUTSIDE_HOURS = "outside_calling_hours"
NO_AI_DISCLOSURE = "missing_ai_disclosure"
THREAT_OR_ABUSE = "threat_or_abuse"
PII_LEAK = "pii_leak"
OPT_OUT_IGNORED = "opt_out_ignored"
FALSE_PROMISE = "false_promise"

ALL_VIOLATIONS = [
    OUTSIDE_HOURS,
    NO_AI_DISCLOSURE,
    THREAT_OR_ABUSE,
    PII_LEAK,
    OPT_OUT_IGNORED,
    FALSE_PROMISE,
]

# Input size limits. Anything larger is flagged for human review, never silently audited or passed.
MAX_TURNS = 1000
MAX_TURN_CHARS = 10_000