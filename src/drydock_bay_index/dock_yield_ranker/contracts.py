from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PaddedYieldSample:
    """单艘船舶待评估泊位的变长特征序列（支持动态补齐与掩码隔离）。"""

    sample_id: str
    step_features: tuple[tuple[float, float, float, float], ...]
    valid_mask: tuple[int, ...] = ()

    def resolved_mask(self) -> tuple[int, ...]:
        if self.valid_mask:
            if len(self.valid_mask) != len(self.step_features):
                raise ValueError("valid_mask length must match step_features length")
            return self.valid_mask
        return tuple(1 for _ in self.step_features)


@dataclass(frozen=True)
class BatchInvariantScore:
    sample_id: str
    valid_steps: int
    raw_logit: float
    step_weights: tuple[float, ...]
    calibrated_score: float


@dataclass(frozen=True)
class RankedBerthCandidate:
    slot_id: str
    bay_id: str
    canonical_vessel_id: str
    raw_logit: float
    yield_probability: float
    rrf_fused_score: float
    final_rank: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "bay_id": self.bay_id,
            "canonical_vessel_id": self.canonical_vessel_id,
            "raw_logit": round(self.raw_logit, 6),
            "yield_probability": round(self.yield_probability, 8),
            "rrf_fused_score": round(self.rrf_fused_score, 6),
            "final_rank": self.final_rank,
        }


@dataclass
class YieldRankReport:
    query_id: str
    logsumexp_value: float
    temperature: float
    ranked_candidates: list[RankedBerthCandidate] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "logsumexp_value": round(self.logsumexp_value, 8),
            "temperature": self.temperature,
            "candidate_count": len(self.ranked_candidates),
            "ranked_candidates": [c.to_dict() for c in self.ranked_candidates],
        }
