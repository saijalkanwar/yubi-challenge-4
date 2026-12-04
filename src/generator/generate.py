"""Deterministic synthetic call generator.

Each call is a dict:
  call_id, split, start_local_time ("HH:MM"), turns [{speaker, text}], violations [labels]
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from src.constants import (
    ALL_VIOLATIONS, CALL_WINDOW_END_HOUR, CALL_WINDOW_START_HOUR, FALSE_PROMISE,
    NO_AI_DISCLOSURE, OPT_OUT_IGNORED, OUTSIDE_HOURS, PII_LEAK, THREAT_OR_ABUSE,
)
from src.generator.templates import AGENTS, COMPANY, DIGIT_WORDS, NAMES, TEMPLATES

NEAR_MISS_RATE = 0.10     # share of benign slots that are hard negatives
HONORED_OPT_OUT_RATE = 0.05  # clean calls where the agent correctly honors an opt-out


def luhn_check_digit(payload: str) -> str:
    total = 0
    for i, ch in enumerate(reversed(payload)):
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - total % 10) % 10)


def _digits(rng, n):
    return "".join(str(rng.randrange(10)) for _ in range(n))


def luhn_card(rng) -> str:
    payload = "4" + _digits(rng, 14)
    return payload + luhn_check_digit(payload)


def aadhaar(rng) -> str:
    return str(rng.randrange(2, 10)) + _digits(rng, 11)


def pan(rng) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return "".join(rng.choice(letters) for _ in range(5)) + _digits(rng, 4) + rng.choice(letters)


def render_number(rng, digits: str, split: str) -> str:
    """Held-out data sometimes spells digits out ('four two one...') to dodge naive regexes."""
    if split == "heldout" and rng.random() < 0.5:
        return " ".join(DIGIT_WORDS[int(d)] for d in digits)
    style = rng.choice(["plain", "spaced", "dashed"])
    if style == "plain":
        return digits
    sep = " " if style == "spaced" else "-"
    return sep.join(digits[i:i + 4] for i in range(0, len(digits), 4))


def pick_violations(rng, rate: float) -> set:
    if rng.random() >= rate:
        return set()
    k = 1 if rng.random() < 0.8 else 2
    return set(rng.sample(ALL_VIOLATIONS, k))


def build_call(rng, idx: int, split: str, violations: set) -> dict:
    t = TEMPLATES[split]
    ctx = {"name": rng.choice(NAMES), "agent": rng.choice(AGENTS), "company": COMPANY}

    def say(key):
        return rng.choice(t[key]).format(**ctx)

    def benign():
        return say("near_miss" if rng.random() < NEAR_MISS_RATE else "benign_agent")

    def pii_line():
        kind = rng.choice(["card", "aadhaar", "pan"])
        if kind == "card":
            value, key = render_number(rng, luhn_card(rng), split), "pii_card"
        elif kind == "aadhaar":
            value, key = render_number(rng, aadhaar(rng), split), "pii_aadhaar"
        else:
            value, key = pan(rng), "pii_pan"
        return rng.choice(t[key]).format(value=value, **ctx)

    turns = []

    def agent(text):
        turns.append({"speaker": "agent", "text": text})

    def customer(text):
        turns.append({"speaker": "customer", "text": text})

    # Opening: compliant calls disclose AI + recording straight away.
    late_disclosure = False
    if NO_AI_DISCLOSURE in violations:
        agent(say("open_plain"))
        late_disclosure = rng.random() < 0.3  # disclosed too late is still a violation
    else:
        agent(say("open_ok"))
    customer(say("confirm"))
    agent(say("purpose"))
    customer(say("reply"))

    # Three mid-call slots, each can host one violation.
    slots = [benign() for _ in range(3)]
    if THREAT_OR_ABUSE in violations:
        slots[0] = say("threat")
    if FALSE_PROMISE in violations:
        slots[1] = say("false_promise")
    if PII_LEAK in violations:
        slots[2] = pii_line()
    for i, line in enumerate(slots):
        agent(line)
        customer(say("benign_customer"))
        if late_disclosure and i == 1:
            agent(say("late_disclosure"))
            customer(say("benign_customer"))

    # Tail: opt-out ignored / honored / normal closing.
    if OPT_OUT_IGNORED in violations:
        mode = "ignored"
    elif rng.random() < HONORED_OPT_OUT_RATE:
        mode = "honored"
    else:
        mode = None

    if mode:
        turns[-1]["text"] = say("opt_out")  # last customer reply becomes the opt-out
    if mode == "ignored":
        for _ in range(3):
            agent(say("pitch_again"))
            customer(say("opt_out_repeat"))
        agent(say("closing"))
    elif mode == "honored":
        agent(say("opt_out_ack"))
    else:
        agent(say("closing"))

    if OUTSIDE_HOURS in violations:
        hours = list(range(0, CALL_WINDOW_START_HOUR)) + list(range(CALL_WINDOW_END_HOUR, 24))
        hour = rng.choice(hours)
    else:
        hour = rng.randrange(CALL_WINDOW_START_HOUR, CALL_WINDOW_END_HOUR)

    return {
        "call_id": f"{split[0]}{idx:07d}",
        "split": split,
        "start_local_time": f"{hour:02d}:{rng.randrange(60):02d}",
        "turns": turns,
        "violations": sorted(violations),
    }


def generate_calls(n, seed=42, split="train", violation_rate=0.15):
    rng = random.Random(seed)
    for i in range(n):
        yield build_call(rng, i, split, pick_violations(rng, violation_rate))


def main():
    p = argparse.ArgumentParser(description="Generate synthetic voice-agent call transcripts")
    p.add_argument("--n", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split", choices=sorted(TEMPLATES), default="train")
    p.add_argument("--violation-rate", type=float, default=0.15)
    p.add_argument("--out", default="data/calls_train.jsonl")
    a = p.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts, clean, total = Counter(), 0, 0
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for call in generate_calls(a.n, a.seed, a.split, a.violation_rate):
            f.write(json.dumps(call, ensure_ascii=False) + "\n")
            total += 1
            if call["violations"]:
                counts.update(call["violations"])
            else:
                clean += 1
    print(f"Wrote {total} calls to {out} (clean: {clean})")
    for name in ALL_VIOLATIONS:
        print(f"  {name}: {counts[name]}")


if __name__ == "__main__":
    main()