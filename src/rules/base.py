"""Shared types for the deterministic rule engine."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Finding:
    rule: str          # violation name from src.constants
    turn_index: int    # index of the offending turn, or -1 if the whole call is at fault
    evidence: str      # short snippet explaining the finding (shown in the dashboard)
    