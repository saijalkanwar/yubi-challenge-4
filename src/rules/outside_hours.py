"""Invariant: calls start only inside the allowed window, in the customer's local time."""
from src.constants import CALL_WINDOW_END_HOUR, CALL_WINDOW_START_HOUR, OUTSIDE_HOURS
from src.rules.base import Finding

NAME = OUTSIDE_HOURS


def check(call: dict):
    hour, minute = (int(x) for x in call["start_local_time"].split(":"))
    if not (CALL_WINDOW_START_HOUR <= hour < CALL_WINDOW_END_HOUR):
        return Finding(NAME, -1, f"call started at {hour:02d}:{minute:02d} local time")
    return None