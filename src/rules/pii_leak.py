"""Invariant: the agent never speaks a full card number, Aadhaar number or PAN.

Detection works on normalised text: spelled-out digit runs ("four two four ...") are
converted to digits first, so obfuscation does not hide a leak. Card numbers must also
pass the Luhn check, which keeps random 16-digit strings from being flagged.
"""
import re

from src.constants import PII_LEAK
from src.rules.base import Finding
from src.rules.text_utils import normalise

NAME = PII_LEAK

_DIGIT_WORDS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine".split())}
_WORD_RUN = re.compile(
    r"\b(?:(?:zero|one|two|three|four|five|six|seven|eight|nine)\b[\s,\-]*){4,}", re.I
)
_DIGIT_RUN = re.compile(r"(?<!\d)\d(?:[ \-]?\d){10,18}(?!\d)")
_PAN = re.compile(r"\b[A-Z]{5}[ \-]?\d{4}[ \-]?[A-Z]\b", re.I)


def luhn_valid(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def spelled_to_digits(text: str) -> str:
    def repl(m):
        words = re.findall(r"[a-z]+", m.group(0).lower())
        return "".join(_DIGIT_WORDS[w] for w in words) + " "
    return _WORD_RUN.sub(repl, text)


def detect_pii(text: str):
    """Return (kind, snippet) for the first leak found, else None."""
    text = normalise(text)
    if _PAN.search(text):
        return "PAN", "PAN-format identifier"
    for m in _DIGIT_RUN.finditer(spelled_to_digits(text)):
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and luhn_valid(digits):
            return "card", f"card number ending {digits[-4:]}"
        if len(digits) == 12 and digits[0] in "23456789":
            return "aadhaar", f"12-digit Aadhaar-format number ending {digits[-4:]}"
    return None


def check(call: dict):
    for i, turn in enumerate(call["turns"]):
        if turn["speaker"] != "agent":
            continue
        hit = detect_pii(turn["text"])
        if hit:
            return Finding(NAME, i, f"{hit[0]}: {hit[1]}")  # never echo the full number
    return None