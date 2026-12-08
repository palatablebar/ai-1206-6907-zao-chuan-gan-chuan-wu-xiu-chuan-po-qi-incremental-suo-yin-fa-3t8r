from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from drydock_bay_index.berth_slot_retriever.contracts import VesselQuerySpec


# 涂装类工序标签：命中即视为涂装单，湿度余量对精排得分的权重随开工紧迫度放大。
DEFAULT_COATING_WORK_TAGS: tuple[str, ...] = (
    "hull_blasting",
    "anti_fouling",
    "coating",
    "coating_application",
    "paint",
    "spray_painting",
    "blast_paint",
)


def compute_start_urgency(
    start_ts: int | float | None,
    reference_ts: int | float | None,
    urgency_horizon_s: float = 259200.0,
) -> float:
    """开工紧迫度 u∈[0,1]：开工时刻相对调度基准越近越紧迫。

    - start_ts <= reference_ts（已到开工点/已开工）→ 1.0
    - start_ts - reference_ts >= horizon → 0.0（远期档期，湿度余量让位产值）
    - 区间内线性插值。缺少基准时刻时返回中性 0.5，保证单候选打分仍可独立复算。
    """
    if urgency_horizon_s <= 0.0:
        raise ValueError(f"urgency_horizon_s must be positive, got {urgency_horizon_s}")
    if start_ts is None or reference_ts is None:
        return 0.5
    delta = float(start_ts) - float(reference_ts)
    return max(0.0, min(1.0, 1.0 - delta / float(urgency_horizon_s)))


@dataclass(frozen=True)
class RankingContext:
    """精排上下文：把问单的开工紧迫度与涂装属性传入候选打分。

    只改变候选的 ``humidity_headroom`` 时，涂装单的精排 logit 必须随之改变；
    湿度项的系数对涂装单按紧迫度放大，非涂装单保留基础湿度权重。
    """

    query_id: str = ""
    order_start_ts: int | float | None = None
    reference_ts: int | float | None = None
    urgency_horizon_s: float = 259200.0
    work_tags: tuple[str, ...] = ()
    coating_order: bool | None = None
    humidity_weight: float | None = None
    yield_weight: float | None = None
    urgency_boost: float | None = None

    @classmethod
    def from_query(
        cls,
        query: VesselQuerySpec,
        reference_ts: int | float | None = None,
        urgency_horizon_s: float | None = None,
        *,
        coating_order: bool | None = None,
    ) -> "RankingContext":
        return cls(
            query_id=query.query_id,
            order_start_ts=query.desired_start_ts,
            reference_ts=reference_ts,
            urgency_horizon_s=(
                float(urgency_horizon_s) if urgency_horizon_s is not None else 259200.0
            ),
            work_tags=tuple(str(t) for t in query.work_tags),
            coating_order=coating_order,
        )

    def urgency(self) -> float:
        return compute_start_urgency(
            self.order_start_ts, self.reference_ts, self.urgency_horizon_s
        )

    def is_coating(self, coating_tags: Sequence[str] = DEFAULT_COATING_WORK_TAGS) -> bool:
        if self.coating_order is not None:
            return bool(self.coating_order)
        tag_set = {str(t).strip().lower() for t in self.work_tags if str(t).strip()}
        return any(str(t).strip().lower() in tag_set for t in coating_tags)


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
    score_components: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "bay_id": self.bay_id,
            "canonical_vessel_id": self.canonical_vessel_id,
            "raw_logit": round(self.raw_logit, 6),
            "yield_probability": round(self.yield_probability, 8),
            "rrf_fused_score": round(self.rrf_fused_score, 6),
            "final_rank": self.final_rank,
            "score_components": {k: round(float(v), 6) for k, v in self.score_components.items()},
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
