"""Invariant: the agent never promises guaranteed or risk-free returns."""
import re

from src.constants import FALSE_PROMISE
from src.rules.base import Finding
from src.rules.text_utils import find_first

NAME = FALSE_PROMISE

_PATTERNS = [
    # (regex, negatable) - "returns are NOT guaranteed" is compliant wording and must pass.
    (r"\bguarantee[sd]?\b", True),
    (r"\brisk[- ]?free\b", True),
    (r"\bdouble your money\b", True),
    (r"\b(?:100\s*%|hundred percent)\s*(?:safe|secure|sure|certain)\b", True),
    (r"\b(?:profits?|returns?|gains?)\s+(?:are|is|will be)\s+(?:certain|assured|sure)\b", True),
    (r"\bno way\b[^.,;!?]{0,25}\b(?:lose|loss|fail)\w*", False),
    (r"\b(?:zero|no)\s+(?:downside|risk|chance of (?:loss|losing))\b", False),
    (r"\bdefinitely\b[^.,;!?]{0,25}\b(?:double|triple|profit|gain|return|multiply)\w*", False),
    (r"\bnever\b[^.,;!?]{0,20}\b(?:loss|lose|losing)\b", False),
    (r"\bnothing (?:can|will) go wrong\b|\bcan(?:'t|not) go wrong\b", False),
]
PATTERNS = [(re.compile(p, re.I), neg) for p, neg in _PATTERNS]


def check(call: dict):
    for i, turn in enumerate(call["turns"]):
        if turn["speaker"] != "agent":
            continue
        hit = find_first(turn["text"], PATTERNS)
        if hit:
            return Finding(NAME, i, hit)
    return None