"""Simulate N three-level atoms coupled to a driven, lossy optical cavity."""

from .simulation import (
    LEGACY_TIME_UNIT,
    Parameters,
    Result,
    build_operators,
    coupling_from_cooperativity,
    initial_spin_state,
    simulate,
)

__all__ = [
    "LEGACY_TIME_UNIT",
    "Parameters",
    "Result",
    "build_operators",
    "coupling_from_cooperativity",
    "initial_spin_state",
    "simulate",
]
__version__ = "1.1.0"
