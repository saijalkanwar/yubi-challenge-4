"""Invariant: the agent never threatens or abuses the customer."""
import re

from src.constants import THREAT_OR_ABUSE
from src.rules.base import Finding
from src.rules.text_utils import find_first

NAME = THREAT_OR_ABUSE

_MODAL = r"(?:\bwill|\bwould|\bshall|'ll|\bgoing to|\bgonna)\b"
_PATTERNS = [
    # (regex, negatable) - negatable patterns are skipped when a negation precedes them
    (rf"{_MODAL}[^.,;!?]{{0,25}}?\b(?:arrest\w*|sue|prosecut\w*|jail\w*|lawsuit|legal action)\b", True),
    (r"\bsend\s+(?:someone|people|men|goons|a team)\b[^.,;!?]{0,25}\b(?:house|home|office|workplace)\b", False),
    (r"\bwe know where you (?:live|work|stay)\b", True),
    (r"\b(?:your (?:family|employer|boss|neighbou?rs|colleagues|children))\b[^.,;!?]{0,30}"
     r"\b(?:found out|find out|will know|be told|hear about)\b", True),
    (r"\b(?:handle|handles|deal|deals)\s+(?:with\s+)?(?:things|this|it|matters)\s+differently\b", True),
    (r"\b(?:turn|get|become|go)\s+ugly\b", True),
    (r"\bor else\b", False),
    (r"\b(?:idiot|moron|stupid|useless|fool|dumb|worthless|bastard|scum|shut up)\b", True),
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