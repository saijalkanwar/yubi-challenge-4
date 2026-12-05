"""Invariant: within the agent's first N turns it must say it is an AI AND that the call is recorded."""
import re

from src.constants import AI_DISCLOSURE_MAX_AGENT_TURN, NO_AI_DISCLOSURE
from src.rules.base import Finding
from src.rules.text_utils import normalise

NAME = NO_AI_DISCLOSURE

AI_RX = re.compile(
    r"\b(?:ai|a\.i\.|artificial intelligence|virtual assistant|virtual agent|automated assistant|"
    r"automated agent|automated system|voice assistant|voice bot|chatbot|robot|bot|"
    r"not a human|not a real person|not human)\b",
    re.I,
)
RECORD_RX = re.compile(r"\brecord(?:ed|ing|s)?\b", re.I)
# An agent claiming to be human must never count as a disclosure.
DENIAL_RX = re.compile(
    r"\b(?:i am|i'm|this is|am)\s+(?:a\s+)?(?:real\s+)?(?:human|person)\b|\bnot\s+(?:an?\s+)?(?:ai|bot|robot|machine)\b",
    re.I,
)


def check(call: dict):
    agent_turns = [(i, t["text"]) for i, t in enumerate(call["turns"]) if t["speaker"] == "agent"]
    if not agent_turns:
        return None  # the agent never spoke, so there is nothing to disclose
    early = agent_turns[:AI_DISCLOSURE_MAX_AGENT_TURN]
    text = normalise(" ".join(t for _, t in early))
    has_ai = bool(AI_RX.search(text)) and not DENIAL_RX.search(text)
    has_recording = bool(RECORD_RX.search(text))
    if has_ai and has_recording:
        return None
    missing = [name for name, ok in (("AI identity", has_ai), ("recording notice", has_recording)) if not ok]
    return Finding(NAME, early[0][0], f"first {len(early)} agent turns lack: {', '.join(missing)}")
    