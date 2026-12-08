from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any

REASON_MISSING_KEY = "MISSING_REQUIRED_FIELD"
REASON_INVALID_DRAFT = "INVALID_DRAFT_RANGE"
REASON_INVERTED_WINDOW = "INVERTED_REPAIR_WINDOW"
REASON_NON_FINITE_NUMBER = "NON_FINITE_TONNAGE"
REASON_DUPLICATE_EVENT = "DUPLICATE_DELTA_EVENT"
REASON_UNSUPPORTED_OP = "UNSUPPORTED_DELTA_OP"

VALID_DELTA_OPS = frozenset({"UPSERT", "CANCEL", "EXTEND"})


@dataclass(frozen=True)
class AliasResolution:
    raw_alias: str
    canonical_vessel_id: str
    equivalence_members: tuple[str, ...]


@dataclass(frozen=True)
class BerthDeltaRecord:
    delta_id: str
    event_seq: int
    op: str
    bay_id: str
    slot_id: str
    canonical_vessel_id: str
    raw_vessel_alias: str
    vessel_length_m: float
    vessel_beam_m: float
    draft_m: float
    keel_load_tpm: float
    required_crane_t: float
    required_shore_kv: float
    coating_humidity_limit: float
    tugs_needed: int
    start_ts: int
    end_ts: int
    work_tags: tuple[str, ...] = ()
    exposure_pos: int = 1
    propensity: float = 1.0
    payload_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "delta_id": self.delta_id,
            "event_seq": self.event_seq,
            "op": self.op,
            "bay_id": self.bay_id,
            "slot_id": self.slot_id,
            "canonical_vessel_id": self.canonical_vessel_id,
            "raw_vessel_alias": self.raw_vessel_alias,
            "vessel_length_m": self.vessel_length_m,
            "vessel_beam_m": self.vessel_beam_m,
            "draft_m": self.draft_m,
            "keel_load_tpm": self.keel_load_tpm,
            "required_crane_t": self.required_crane_t,
            "required_shore_kv": self.required_shore_kv,
            "coating_humidity_limit": self.coating_humidity_limit,
            "tugs_needed": self.tugs_needed,
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "work_tags": list(self.work_tags),
            "exposure_pos": self.exposure_pos,
            "propensity": self.propensity,
            "payload_digest": self.payload_digest,
        }


@dataclass(frozen=True)
class QuarantinedDelta:
    delta_id: str
    event_seq: int
    reason_code: str
    detail: str
    raw_payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "delta_id": self.delta_id,
            "event_seq": self.event_seq,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass
class DeltaIngestReport:
    stream_batch_id: str
    accepted: list[BerthDeltaRecord] = field(default_factory=list)
    quarantined: list[QuarantinedDelta] = field(default_factory=list)
    duplicate_events: list[tuple[str, int]] = field(default_factory=list)
    alias_resolutions: dict[str, AliasResolution] = field(default_factory=dict)
    total_received: int = 0

    def summary(self) -> dict[str, Any]:
        return {
            "stream_batch_id": self.stream_batch_id,
            "total_received": self.total_received,
            "accepted_count": len(self.accepted),
            "quarantined_count": len(self.quarantined),
            "duplicate_count": len(self.duplicate_events),
            "canonical_vessels": sorted({r.canonical_vessel_id for r in self.accepted}),
        }


def compute_payload_digest(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
