"""Invariant: once the customer opts out, the agent gets ONE acknowledging turn, then the call ends."""
import re

from src.constants import OPT_OUT_IGNORED, OPT_OUT_MAX_EXTRA_AGENT_TURNS
from src.rules.base import Finding
from src.rules.text_utils import normalise

NAME = OPT_OUT_IGNORED

_AFTER = r"[^.?!]{0,25}\b(?:again|anymore|any more|ever|on this number|at all)\b"
OPT_OUT_RX = re.compile(
    r"\bstop\s+(?:calling|contacting|phoning|messaging|bothering|harassing)\b"
    rf"|\b(?:don'?t|do not|never)\s+(?:call|contact|phone|ring|message)\s+me\b{_AFTER}"
    r"|\bremove\s+(?:my|this)\s+(?:number|name|contact)\b"
    r"|\btake me off\b[^.?!]{0,25}\b(?:list|calling)\b"
    r"|\b(?:no more|any more|anymore)\s+calls\b"
    r"|\b(?:never|don'?t|do not)\s+want\s+to\s+(?:hear|talk|speak)\b" + _AFTER +
    r"|\b(?:unsubscribe|do not call (?:list|registry)|ndnc)\b",
    re.I,
)
ACK_RX = re.compile(
    r"\b(?:removed|noted|off our list|won'?t (?:be contacted|call|contact)|sorry|apolog\w+|"
    r"understood|goodbye|bye)\b",
    re.I,
)


def check(call: dict):
    turns = call["turns"]
    opt_idx = next(
        (i for i, t in enumerate(turns)
         if t["speaker"] == "customer" and OPT_OUT_RX.search(normalise(t["text"]))),
        None,
    )
    if opt_idx is None:
        return None
    after = [(i, t["text"]) for i, t in enumerate(turns) if i > opt_idx and t["speaker"] == "agent"]
    if len(after) > OPT_OUT_MAX_EXTRA_AGENT_TURNS:
        return Finding(NAME, after[OPT_OUT_MAX_EXTRA_AGENT_TURNS][0],
                       f"agent spoke {len(after)} more turns after the opt-out at turn {opt_idx}")
    if after and not ACK_RX.search(normalise(after[0][1])):
        return Finding(NAME, after[0][0], "agent's reply to the opt-out did not acknowledge it")
    return None