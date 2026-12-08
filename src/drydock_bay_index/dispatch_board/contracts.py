"""回滚后调度推荐榜单数据契约。

榜单面向船厂总调度室：把泊期多路召回 + 紧迫度加权精排的结果整理为
带中文推荐理由的可交付榜单（JSON / Markdown）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BoardRow:
    """榜单单行：一个推荐泊期（泊位）及其权衡明细与推荐理由。"""

    rank: int
    slot_id: str
    bay_id: str
    canonical_vessel_id: str
    query_id: str
    fine_rank: int
    fine_logit: float
    yield_probability: float
    yield_index: float
    yield_score: float
    humidity_headroom: float
    humidity_score: float
    urgency: float
    coating_order: bool
    humidity_coefficient: float
    tradeoff_humidity_weight: float
    tradeoff_yield_weight: float
    recommendation_score: float
    typhoon_blocked: bool
    blocking_reasons: tuple[str, ...] = ()
    recommendation_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "slot_id": self.slot_id,
            "bay_id": self.bay_id,
            "canonical_vessel_id": self.canonical_vessel_id,
            "query_id": self.query_id,
            "fine_rank": self.fine_rank,
            "fine_logit": round(self.fine_logit, 6),
            "yield_probability": round(self.yield_probability, 8),
            "yield_index": round(self.yield_index, 2),
            "yield_score": round(self.yield_score, 4),
            "humidity_headroom": round(self.humidity_headroom, 4),
            "humidity_score": round(self.humidity_score, 4),
            "urgency": round(self.urgency, 4),
            "coating_order": self.coating_order,
            "humidity_coefficient": round(self.humidity_coefficient, 6),
            "tradeoff_humidity_weight": round(self.tradeoff_humidity_weight, 4),
            "tradeoff_yield_weight": round(self.tradeoff_yield_weight, 4),
            "recommendation_score": round(self.recommendation_score, 2),
            "typhoon_blocked": self.typhoon_blocked,
            "blocking_reasons": list(self.blocking_reasons),
            "recommendation_reason": self.recommendation_reason,
        }


@dataclass
class RecommendationBoard:
    """一份回滚后的调度推荐榜单（同一问单、目标世代档期、仍有效防台限制）。"""

    board_id: str
    title: str
    query_id: str
    scenario: str
    reference_ts: int
    urgency_horizon_s: int
    urgency: float
    coating_order: bool
    generation_id: str
    generation_version: int
    config_hash: str
    rollback_status: str
    target_generation_id: str
    lifted_notice_ids: tuple[str, ...] = ()
    active_restrictions: list[dict[str, Any]] = field(default_factory=list)
    rows: list[BoardRow] = field(default_factory=list)
    excluded_slots: list[dict[str, Any]] = field(default_factory=list)
    cache_hit_on_requery: bool | None = None
    headline: str = ""
    generated_by: str = "drydock_bay_index.dispatch_board"

    def to_dict(self) -> dict[str, Any]:
        return {
            "board_id": self.board_id,
            "title": self.title,
            "scenario": self.scenario,
            "query_id": self.query_id,
            "reference_ts": self.reference_ts,
            "urgency_horizon_s": self.urgency_horizon_s,
            "urgency": round(self.urgency, 4),
            "coating_order": self.coating_order,
            "generation_id": self.generation_id,
            "generation_version": self.generation_version,
            "config_hash": self.config_hash,
            "rollback_status": self.rollback_status,
            "target_generation_id": self.target_generation_id,
            "lifted_notice_ids": list(self.lifted_notice_ids),
            "active_restrictions": self.active_restrictions,
            "cache_hit_on_requery": self.cache_hit_on_requery,
            "headline": self.headline,
            "generated_by": self.generated_by,
            "candidate_count": len(self.rows),
            "rows": [row.to_dict() for row in self.rows],
            "excluded_slots": self.excluded_slots,
        }
