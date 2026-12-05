"""Structural validation. A call that fails here is never silently marked safe."""
import re

from src.constants import MAX_TURN_CHARS, MAX_TURNS

_TIME_RX = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def validate_call(call) -> list:
    """Return a list of problems; an empty list means the call is well-formed."""
    if not isinstance(call, dict):
        return ["call is not an object"]
    problems = []
    cid = call.get("call_id")
    if not isinstance(cid, str) or not cid.strip():
        problems.append("missing or empty call_id")
    t = call.get("start_local_time")
    if not isinstance(t, str) or not _TIME_RX.match(t):
        problems.append("start_local_time must look like HH:MM (00:00-23:59)")
    turns = call.get("turns")
    if not isinstance(turns, list) or not turns:
        problems.append("turns must be a non-empty list")
    elif len(turns) > MAX_TURNS:
        problems.append(f"too many turns ({len(turns)} > {MAX_TURNS})")
    else:
        for i, turn in enumerate(turns):
            if (not isinstance(turn, dict) or turn.get("speaker") not in ("agent", "customer")
                    or not isinstance(turn.get("text"), str)):
                problems.append(f"turn {i} is malformed")
                break
            if len(turn["text"]) > MAX_TURN_CHARS:
                problems.append(f"turn {i} exceeds {MAX_TURN_CHARS} characters")
                break
    return problems