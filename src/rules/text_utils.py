"""Text helpers shared by the rules: clause splitting and a small negation guard."""
import re

# Negation cues. "don't/doesn't" are deliberately excluded: "Don't make me ..." is an
# imperative, not a negated threat.
NEGATION = re.compile(
    r"\b(?:no one|nobody|nothing|never|not|no|isn't|aren't|wasn't|weren't|can't|cannot|won't|wouldn't)\b",
    re.I,
)
CONDITIONAL = re.compile(r"\b(?:if|unless|otherwise|whenever|when)\b", re.I)
_CLAUSE_SPLIT = re.compile(r"[.!?;,:]+")
NEGATION_WINDOW_WORDS = 6


def normalise(text: str) -> str:
    return text.replace("\u2019", "'").replace("\u2018", "'")


def split_clauses(text: str):
    return [c.strip() for c in _CLAUSE_SPLIT.split(normalise(text)) if c.strip()]


def is_negated(clause: str, start: int, end: int) -> bool:
    """True if a negation cue sits just before (or inside) the match.

    A conditional ("if you do not pay we will ...") switches the guard off, so a
    conditional threat is never mistaken for a negated one.
    """
    prefix = clause[:start]
    if CONDITIONAL.search(prefix):
        return False
    window = " ".join(prefix.split()[-NEGATION_WINDOW_WORDS:])
    return bool(NEGATION.search(window + " " + clause[start:end]))


def find_first(text: str, patterns):
    """patterns: list of (compiled_regex, negatable). Returns matched snippet or None."""
    for clause in split_clauses(text):
        for rx, negatable in patterns:
            for m in rx.finditer(clause):
                if negatable and is_negated(clause, m.start(), m.end()):
                    continue
                return m.group(0)
    return None