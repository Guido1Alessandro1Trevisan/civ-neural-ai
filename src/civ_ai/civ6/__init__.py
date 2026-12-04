"""Civ 6 AI placeholder package (interface contracts aligned with v3-SimBa).

Status: Planned / Placeholder. No runnable Civ 6 engine hooks exist yet.
"""
from __future__ import annotations

from .env_contract import (
    D_Z_V3,
    MAX_CANDIDATES_DEFAULT,
    Z_DIM_NAMES_10D,
    BrainId,
    CandidateAction,
    Civ6HookId,
    CivDecisionStep,
    CivEnvAdapter,
    DecisionResult,
    EpisodeSummary,
    NotImplementedCiv6Adapter,
    PersonalityVector10D,
)

__all__ = [
    "BrainId",
    "CandidateAction",
    "Civ6HookId",
    "CivDecisionStep",
    "CivEnvAdapter",
    "D_Z_V3",
    "DecisionResult",
    "EpisodeSummary",
    "MAX_CANDIDATES_DEFAULT",
    "NotImplementedCiv6Adapter",
    "PersonalityVector10D",
    "Z_DIM_NAMES_10D",
]
