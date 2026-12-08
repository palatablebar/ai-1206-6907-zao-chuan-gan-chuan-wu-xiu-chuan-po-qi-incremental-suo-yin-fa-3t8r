from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

REASON_TYPHOON_BLOCKED = "TYPHOON_WINDOW_BLOCKED"


@dataclass(frozen=True)
class HalfOpenRepairWindow:
    """严格半开修期窗口 [start_ts, end_ts)。"""

    start_ts: int
    end_ts: int

    def __post_init__(self) -> None:
        if self.end_ts <= self.start_ts:
            raise ValueError(
                f"half-open window requires start_ts < end_ts, got [{self.start_ts}, {self.end_ts})"
            )

    def contains_ts(self, ts: int) -> bool:
        return self.start_ts <= ts < self.end_ts

    def overlaps(self, other: HalfOpenRepairWindow) -> bool:
        return max(self.start_ts, other.start_ts) < min(self.end_ts, other.end_ts)

    def duration_seconds(self) -> int:
        return self.end_ts - self.start_ts


@dataclass(frozen=True)
class RevocationTombstone:
    notice_id: str
    batch_id: str
    reason: str
    bay_id: str
    slot_id: str
    window: HalfOpenRepairWindow
    typhoon_name: str = ""
    severity: str = "AMBER"
    active: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "notice_id": self.notice_id,
            "batch_id": self.batch_id,
            "reason": self.reason,
            "bay_id": self.bay_id,
            "slot_id": self.slot_id,
            "start_ts": self.window.start_ts,
            "end_ts": self.window.end_ts,
            "typhoon_name": self.typhoon_name,
            "severity": self.severity,
            "active": self.active,
        }


@dataclass
class RevocationBatchResult:
    batch_id: str
    applied_tombstones: list[RevocationTombstone] = field(default_factory=list)
    rejected_notices: list[dict[str, str]] = field(default_factory=list)


@dataclass
class WindowFilterReport:
    passed_ids: list[str] = field(default_factory=list)
    blocked: dict[str, list[str]] = field(default_factory=dict)
    reason_code: str = ""
