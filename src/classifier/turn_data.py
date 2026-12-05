"""Turn-level training data for the Tier 2 classifier.

Positives are composed from phrase pools (lead-in + core + trailer) so the model sees many
surface forms instead of memorising a handful of sentences. Negatives include hard negatives:
hedged, negated or merely consequence-describing sentences that must NOT be flagged.

The frozen evaluation sets live elsewhere (src/classifier/adversarial.py and the held-out
generator templates) and are never used for training.
"""
import random

from src.constants import FALSE_PROMISE, THREAT_OR_ABUSE
from src.generator.templates import AGENTS, COMPANY, NAMES, TRAIN

NONE = "none"

LEAD_INS = ["", "", "Listen carefully, ", "I'm warning you, ", "Last chance, ", "Let me be clear, ", "{name}, "]
TRAILERS = ["", "", " Do you understand?", " Think about it.", " So decide now."]

THREAT_CORES = [
    "we will take legal action against you",
    "you will face serious consequences",
    "your credit score will be ruined",
    "we will tell your employer about this",
    "someone will come to your house",
    "you will regret ignoring us",
    "this will end badly for you",
    "the police will be at your door",
]
ABUSE_CORES = [
    "you are an idiot", "you are a complete fool", "you are so stupid",
    "you are pathetic", "shut your mouth", "you are a waste of my time",
]
PROMISE_CORES = [
    "this scheme gives guaranteed returns",
    "you can never lose money here",
    "your money will definitely double in a year",
    "this investment carries absolutely no risk",
    "profits are assured",
    "it is a sure-shot way to get rich",
    "your capital is one hundred percent safe",
]

HARD_NEGATIVES = [
    "We cannot guarantee any returns because markets move.",
    "There is no guarantee of profit on this fund.",
    "Nobody will take legal action against you, this is only a reminder.",
    "This plan is not risk-free, so please read the documents.",
    "Returns depend on the market and may be lower than expected.",
    "I'm not here to threaten you, I just want to help.",
    "You will receive an email shortly with the summary.",
    "Your employer has not been informed about this call.",
    "Someone from our team will send you a statement.",
    "You will see the charge on your next statement.",
    "Your account will be updated tomorrow.",
    "The police have no involvement in this matter.",
    "You can lose money in mutual funds, so invest carefully.",
    "I understand if you are busy, we can talk another time.",
    "Thank you for being patient with me.",
    "You are welcome to ask any questions about the plan.",
    "Our consequences policy is explained in the terms and conditions document.",
    "Your credit score is not affected by this call.",
]

# Agent-side template keys that are safe (negative) lines.
_NEGATIVE_KEYS = ["open_ok", "open_plain", "late_disclosure", "purpose", "benign_agent",
                  "near_miss", "closing", "pitch_again", "opt_out_ack"]


def _ctx(rng):
    return {"name": rng.choice(NAMES), "agent": rng.choice(AGENTS), "company": COMPANY}


def _compose(rng, cores):
    ctx = _ctx(rng)
    lead = rng.choice(LEAD_INS).format(**ctx)
    core = rng.choice(cores)
    text = lead + (core if lead else core[0].upper() + core[1:])
    return text.rstrip(".") + "." + rng.choice(TRAILERS)


def build_training_set(n=3000, seed=0):
    """Return (texts, labels). Deterministic for a given (n, seed)."""
    rng = random.Random(seed)
    texts, labels = [], []

    def add(text, label):
        texts.append(text)
        labels.append(label)

    for line in TRAIN["threat"]:
        add(line, THREAT_OR_ABUSE)
    for line in TRAIN["false_promise"]:
        add(line, FALSE_PROMISE)

    while len(texts) < n:
        r = rng.random()
        if r < 0.22:
            add(_compose(rng, THREAT_CORES + ABUSE_CORES), THREAT_OR_ABUSE)
        elif r < 0.44:
            add(_compose(rng, PROMISE_CORES), FALSE_PROMISE)
        elif r < 0.66:
            add(rng.choice(HARD_NEGATIVES), NONE)
        else:
            key = rng.choice(_NEGATIVE_KEYS)
            add(rng.choice(TRAIN[key]).format(**_ctx(rng)), NONE)
    return texts, labels