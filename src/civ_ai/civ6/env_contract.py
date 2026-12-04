"""Game-agnostic environment & decision contract for Civilization VI AI.

Status: Planned / Placeholder.

This module defines the typed Python 3.10+ stdlib-only interface contract that
bridges a future Civilization VI runtime adapter (Lua/FireTuner IPC or native
DLL) to the game-agnostic `v3-SimBa` 6-brain neural architecture:

  - Candidate-set residual re-ranking:
        logits = (base_scores - max_base) + clamp(beta[hook], 0.5, 3.0) * delta
  - 10D personality simplex conditioning via FiLM(z)
  - Optional recurrent plan memory vector `m` (D_M)
  - Per-brain hook routing across all 6 brains:
        Major, Tactical, Diplomacy, Civics & Faith, City-States, Barbarians
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

# ---------------------------------------------------------------------------
# Shared v3-SimBa Contract Constants
# ---------------------------------------------------------------------------
D_Z_V3: int = 10
MAX_CANDIDATES_DEFAULT: int = 16

# Exact 10D personality axis ordering shared with Civ 5 `civ_ai.civ5.models.major_v3.Z_DIMS_V3`.
Z_DIM_NAMES_10D: tuple[str, ...] = (
    "aggression",
    "science",
    "naval",
    "wide_expansion",
    "diplomacy_gold",
    "wonder_culture",
    "backstab_opportunism",
    "defensive_fortress",
    "religion_faith",
    "city_state_patronage",
)


class BrainId(str, Enum):
    """The 6 co-evolving neural brains shared between Civ 5 and Civ 6."""

    MAJOR = "major"
    TACTICAL = "tactical"
    DIPLOMACY = "diplomacy"
    CIVICS_FAITH = "civics_faith"
    CITY_STATE = "city_state"
    BARBARIAN = "barbarian"


class Civ6HookId(str, Enum):
    """Planned decision hooks for Civilization VI (Gathering Storm)."""

    # Brain 1: Major Civ (v3-SimBa)
    CITY_PRODUCTION = "major.city_production"
    DISTRICT_PLACEMENT = "major.district_placement"
    TECH_RESEARCH = "major.tech_research"
    CIVIC_RESEARCH = "major.civic_research"
    GOVERNMENT_POLICY_CARDS = "major.government_policy_cards"
    SETTLE_LOCATION = "major.settle_location"
    MILITARY_NAVAL_OP = "major.military_naval_op"
    WAR_DEC_PEACE = "major.war_dec_peace"
    TACTICAL_TEMPO = "major.tactical_tempo"

    # Brain 2: Tactical Micro
    TACTICAL_COMBAT_TARGET = "tactical.combat_target"
    TACTICAL_CORPS_ARMY_MERGE = "tactical.corps_army_merge"
    TACTICAL_SUPPORT_PAIRING = "tactical.support_pairing"

    # Brain 3: Diplomacy
    DIPLO_CASUS_BELLI_DEAL = "diplomacy.casus_belli_deal"
    DIPLO_ALLIANCE_TYPE = "diplomacy.alliance_type"
    DIPLO_EMERGENCY_RESPONSE = "diplomacy.emergency_response"

    # Brain 4: Civics & Faith (Governors, Great People, Religion, World Congress, Ages)
    FAITH_PANTHEON_BELIEF = "civics_faith.pantheon_belief"
    GOVERNOR_ASSIGNMENT = "civics_faith.governor_assignment"
    GREAT_PERSON_ACTION = "civics_faith.great_person_action"
    WORLD_CONGRESS_VOTE = "civics_faith.world_congress_vote"
    ERA_DEDICATION = "civics_faith.era_dedication"

    # Brain 5: Smart City-States & Envoys
    ENVOY_ALLOCATION = "city_state.envoy_allocation"
    CITY_STATE_PROD_DEFENSE = "city_state.prod_defense"

    # Brain 6: Mayhem Barbarians
    BARBARIAN_SCOUT_RAID = "barbarian.scout_raid"
    BARBARIAN_CAMP_DEFENSE = "barbarian.camp_defense"

    @property
    def brain(self) -> BrainId:
        """Return the owning brain for this hook."""
        prefix = self.value.split(".", 1)[0]
        return BrainId(prefix)


@dataclass(frozen=True, slots=True)
class PersonalityVector10D:
    """10D personality vector `z` consumed by `v3-SimBa`'s FiLM(z) layers.

    All entries are non-negative finite floats. Call `.l1_normalized()` to project
    onto the 10D probability simplex expected by `CivNeuralPolicyNetV3`.
    """

    aggression: float = 0.10
    science: float = 0.10
    naval: float = 0.10
    wide_expansion: float = 0.10
    diplomacy_gold: float = 0.10
    wonder_culture: float = 0.10
    backstab_opportunism: float = 0.10
    defensive_fortress: float = 0.10
    religion_faith: float = 0.10
    city_state_patronage: float = 0.10

    def __post_init__(self) -> None:
        for name, value in zip(Z_DIM_NAMES_10D, self.as_tuple()):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"Personality dimension {name!r} must be finite and >= 0.0; got {value!r}"
                )

    def as_tuple(self) -> tuple[float, ...]:
        """Return the 10D vector in canonical `Z_DIM_NAMES_10D` order."""
        return (
            float(self.aggression),
            float(self.science),
            float(self.naval),
            float(self.wide_expansion),
            float(self.diplomacy_gold),
            float(self.wonder_culture),
            float(self.backstab_opportunism),
            float(self.defensive_fortress),
            float(self.religion_faith),
            float(self.city_state_patronage),
        )

    def l1_normalized(self) -> PersonalityVector10D:
        """Return an L1-normalized copy on the 10D simplex."""
        vals = self.as_tuple()
        total = sum(vals)
        if total <= 0.0:
            raise ValueError("Cannot L1-normalize an all-zero PersonalityVector10D.")
        return PersonalityVector10D(*(v / total for v in vals))

    @classmethod
    def from_sequence(cls, values: Sequence[float]) -> PersonalityVector10D:
        """Construct from any length-10 float sequence."""
        if len(values) != D_Z_V3:
            raise ValueError(f"Expected {D_Z_V3} personality dims, got {len(values)}.")
        return cls(*(float(v) for v in values))


@dataclass(frozen=True, slots=True)
class CandidateAction:
    """Single legal (or masked) candidate in a `v3-SimBa` candidate-set decision."""

    candidate_id: int
    label: str
    features: tuple[float, ...]
    base_score: float
    legal: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate(self, expected_feature_dim: int | None = None) -> None:
        if not math.isfinite(self.base_score):
            raise ValueError(
                f"Candidate {self.candidate_id} ({self.label!r}) has non-finite base_score."
            )
        if expected_feature_dim is not None and len(self.features) != expected_feature_dim:
            raise ValueError(
                f"Candidate {self.candidate_id} feature dim {len(self.features)} "
                f"!= expected {expected_feature_dim}."
            )
        if any(not math.isfinite(v) for v in self.features):
            raise ValueError(
                f"Candidate {self.candidate_id} ({self.label!r}) contains non-finite features."
            )


@dataclass(frozen=True, slots=True)
class CivDecisionStep:
    """One decision request emitted by a game engine adapter for neural scoring."""

    game_id: str
    turn: int
    player_id: int
    civ_id: int
    hook: Civ6HookId
    state_features: tuple[float, ...]
    personality: PersonalityVector10D
    candidates: tuple[CandidateAction, ...]
    plan_memory: tuple[float, ...] = ()
    max_candidates: int = MAX_CANDIDATES_DEFAULT

    @property
    def brain(self) -> BrainId:
        return self.hook.brain

    def legal_candidates(self) -> tuple[CandidateAction, ...]:
        return tuple(c for c in self.candidates if c.legal)

    def base_scores(self) -> tuple[float, ...]:
        return tuple(c.base_score for c in self.candidates)

    def validate(self) -> None:
        if self.turn < 0:
            raise ValueError(f"turn must be >= 0; got {self.turn}")
        if not self.candidates:
            raise ValueError(f"Hook {self.hook.value} emitted zero candidates.")
        if len(self.candidates) > self.max_candidates:
            raise ValueError(
                f"Hook {self.hook.value} emitted {len(self.candidates)} candidates "
                f"> max_candidates={self.max_candidates}."
            )
        if not self.legal_candidates():
            raise ValueError(f"Hook {self.hook.value} has no legal candidates.")
        if any(not math.isfinite(v) for v in self.state_features):
            raise ValueError("state_features contains non-finite values.")
        if any(not math.isfinite(v) for v in self.plan_memory):
            raise ValueError("plan_memory contains non-finite values.")
        cand_dim = len(self.candidates[0].features)
        for cand in self.candidates:
            cand.validate(expected_feature_dim=cand_dim)


@dataclass(frozen=True, slots=True)
class DecisionResult:
    """Policy output returned to `CivEnvAdapter.submit_decision`."""

    chosen_candidate_id: int
    chosen_index: int
    logits: tuple[float, ...]
    value_estimate: float | None = None
    next_plan_memory: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class EpisodeSummary:
    """End-of-game telemetry returned after an AutoPlay episode finishes."""

    game_id: str
    turns_played: int
    winner_player_id: int | None
    victory_type: str | None
    score_by_player: Mapping[int, float] = field(default_factory=dict)
    terminated_cleanly: bool = True


@runtime_checkable
class CivEnvAdapter(Protocol):
    """Game-agnostic runtime bridge protocol for Civ 5 / Civ 6 RL & inference."""

    @property
    def game_title(self) -> str:
        """Identifier for the backing engine (e.g., 'civ6_gs_autoplay')."""
        ...

    def reset(
        self,
        *,
        seed: int,
        config: Mapping[str, Any] | None = None,
    ) -> str:
        """Start a new match and return its unique `game_id`."""
        ...

    def next_decision(self) -> CivDecisionStep | None:
        """Advance the game until the next hook fires, or return None on game over."""
        ...

    def submit_decision(self, step: CivDecisionStep, result: DecisionResult) -> None:
        """Apply the policy's chosen candidate back into the game engine."""
        ...

    def episode_summary(self) -> EpisodeSummary:
        """Return final outcome metrics once `next_decision()` returns None."""
        ...

    def close(self) -> None:
        """Release FireTuner sockets, subprocesses, or engine handles."""
        ...


class NotImplementedCiv6Adapter:
    """Placeholder `CivEnvAdapter` stub until Phase 0/1 Civ 6 bridge is built."""

    @property
    def game_title(self) -> str:
        return "civ6_placeholder"

    def _raise_unimplemented(self, method: str) -> Any:
        raise NotImplementedError(
            f"Civ6Adapter.{method}() is a Phase 0/1 roadmap placeholder. "
            "See civ6/README.md and civ6/ARCHITECTURE_PLAN.md for the Lua/FireTuner "
            "AutoPlay bridge plan."
        )

    def reset(self, *, seed: int, config: Mapping[str, Any] | None = None) -> str:
        return self._raise_unimplemented("reset")

    def next_decision(self) -> CivDecisionStep | None:
        return self._raise_unimplemented("next_decision")

    def submit_decision(self, step: CivDecisionStep, result: DecisionResult) -> None:
        self._raise_unimplemented("submit_decision")

    def episode_summary(self) -> EpisodeSummary:
        return self._raise_unimplemented("episode_summary")

    def close(self) -> None:
        return None
