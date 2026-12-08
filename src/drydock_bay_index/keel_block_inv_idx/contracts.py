from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BaySpec:
    bay_id: str
    dock_no: str
    max_length_m: float
    max_beam_m: float
    max_draft_m: float
    keel_capacity_tpm: float
    crane_tonnage: float
    shore_power_kv: float
    coating_humidity_max: float
    tug_slots: int
    default_position: int = 1

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BaySpec:
        return cls(
            bay_id=str(raw["bay_id"]).strip().upper(),
            dock_no=str(raw.get("dock_no", raw["bay_id"])).strip().upper(),
            max_length_m=float(raw["max_length_m"]),
            max_beam_m=float(raw["max_beam_m"]),
            max_draft_m=float(raw["max_draft_m"]),
            keel_capacity_tpm=float(raw["keel_capacity_tpm"]),
            crane_tonnage=float(raw.get("crane_tonnage", 200.0)),
            shore_power_kv=float(raw.get("shore_power_kv", 6.6)),
            coating_humidity_max=float(raw.get("coating_humidity_max", 75.0)),
            tug_slots=int(raw.get("tug_slots", 2)),
            default_position=int(raw.get("default_position", 1)),
        )


@dataclass(frozen=True)
class IndexedBaySlot:
    slot_id: str
    bay_id: str
    canonical_vessel_id: str
    draft_m: float
    vessel_length_m: float
    vessel_beam_m: float
    keel_load_tpm: float
    required_crane_t: float
    required_shore_kv: float
    coating_humidity_limit: float
    tugs_needed: int
    start_ts: int
    end_ts: int
    work_tags: tuple[str, ...]
    exposure_pos: int
    propensity: float
    draft_bucket: str
    bay_spec: BaySpec
    tombstoned: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "bay_id": self.bay_id,
            "canonical_vessel_id": self.canonical_vessel_id,
            "draft_m": self.draft_m,
            "keel_load_tpm": self.keel_load_tpm,
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "draft_bucket": self.draft_bucket,
            "work_tags": list(self.work_tags),
            "tombstoned": self.tombstoned,
        }


@dataclass
class DrydockSegment:
    segment_id: str
    generation_id: str
    config_hash: str
    postings: dict[str, set[str]] = field(default_factory=dict)
    slots: dict[str, IndexedBaySlot] = field(default_factory=dict)
    tombstoned_slots: set[str] = field(default_factory=set)

    def term_count(self) -> int:
        return len(self.postings)

    def live_slot_count(self) -> int:
        return sum(1 for sid in self.slots if sid not in self.tombstoned_slots)


@dataclass
class SegmentMergeReport:
    merged_segment_id: str
    generation_id: str
    config_hash: str
    source_segments: list[str]
    live_slots: int
    purged_tombstones: int
    term_count: int
