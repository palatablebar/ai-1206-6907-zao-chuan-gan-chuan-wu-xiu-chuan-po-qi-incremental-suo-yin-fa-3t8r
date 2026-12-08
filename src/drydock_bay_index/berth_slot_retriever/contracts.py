from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class VesselQuerySpec:
    query_id: str
    vessel_length_m: float
    vessel_beam_m: float
    draft_m: float
    keel_load_tpm: float
    required_crane_t: float
    required_shore_kv: float
    coating_humidity_limit: float
    tugs_needed: int
    desired_start_ts: int
    desired_end_ts: int
    work_tags: tuple[str, ...] = ()
    top_k: int = 10


@dataclass(frozen=True)
class BerthRecallCandidate:
    slot_id: str
    bay_id: str
    canonical_vessel_id: str
    start_ts: int
    end_ts: int
    rule_raw_score: float
    condition_raw_score: float
    rule_rank: int
    condition_rank: int
    ips_weight: float
    rrf_fused_score: float
    draft_margin_m: float
    keel_margin_tpm: float
    crane_margin_t: float
    humidity_headroom: float
    tag_overlap_ratio: float
    typhoon_blocked: bool = False
    blocking_reasons: tuple[str, ...] = ()
    yield_index: float = 50.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "bay_id": self.bay_id,
            "canonical_vessel_id": self.canonical_vessel_id,
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "rule_raw_score": round(self.rule_raw_score, 6),
            "condition_raw_score": round(self.condition_raw_score, 6),
            "rule_rank": self.rule_rank,
            "condition_rank": self.condition_rank,
            "ips_weight": round(self.ips_weight, 6),
            "rrf_fused_score": round(self.rrf_fused_score, 6),
            "draft_margin_m": round(self.draft_margin_m, 4),
            "keel_margin_tpm": round(self.keel_margin_tpm, 4),
            "crane_margin_t": round(self.crane_margin_t, 4),
            "humidity_headroom": round(self.humidity_headroom, 4),
            "tag_overlap_ratio": round(self.tag_overlap_ratio, 6),
            "yield_index": round(self.yield_index, 2),
            "typhoon_blocked": self.typhoon_blocked,
            "blocking_reasons": list(self.blocking_reasons),
        }


@dataclass
class BerthRecallResult:
    query_id: str
    config_hash: str
    candidates: list[BerthRecallCandidate] = field(default_factory=list)
    blocked_slots: dict[str, list[str]] = field(default_factory=dict)
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "config_hash": self.config_hash,
            "cache_hit": self.cache_hit,
            "candidate_count": len(self.candidates),
            "blocked_count": len(self.blocked_slots),
            "candidates": [c.to_dict() for c in self.candidates],
            "blocked_slots": dict(self.blocked_slots),
        }
