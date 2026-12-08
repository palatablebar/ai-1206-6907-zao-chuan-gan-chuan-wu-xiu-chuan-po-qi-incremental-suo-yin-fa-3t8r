from __future__ import annotations

from typing import Any, Iterable, Sequence

from .contracts import (
    HalfOpenRepairWindow,
    REASON_TYPHOON_BLOCKED,
    RevocationBatchResult,
    RevocationTombstone,
    WindowFilterReport,
)


def windows_overlap(
    start_a: int,
    end_a: int,
    start_b: int,
    end_b: int,
) -> bool:
    """严格半开区间 [start_a, end_a) 与 [start_b, end_b) 重叠判定。"""
    win_a = HalfOpenRepairWindow(start_a, end_a)
    win_b = HalfOpenRepairWindow(start_b, end_b)
    return win_a.overlaps(win_b)


class TyphoonDelayRevoker:
    """台风滞港与坞门检修撤单墓碑管理器。"""

    def __init__(self) -> None:
        self._tombstones: dict[str, RevocationTombstone] = {}
        self._batch_index: dict[str, list[str]] = {}
        # 墓碑状态版本号：任何生效/失效变更都单调递增，供召回缓存键感知防台限制变化。
        self._revision = 0

    @property
    def revision(self) -> int:
        return self._revision

    def apply_revocation_batch(
        self,
        notices: Sequence[dict[str, Any]],
        batch_id: str = "rev-batch-default",
    ) -> RevocationBatchResult:
        result = RevocationBatchResult(batch_id=batch_id)
        for item in notices:
            notice_id = str(item.get("notice_id", "")).strip()
            bay_id = str(item.get("bay_id", "")).strip().upper()
            slot_id = str(item.get("slot_id", "")).strip().upper()
            reason = str(item.get("reason", "typhoon_delay")).strip().lower()
            if not notice_id or not bay_id:
                result.rejected_notices.append(
                    {"notice_id": notice_id or "UNKNOWN", "error": "notice_id and bay_id required"}
                )
                continue
            try:
                start_ts = int(item["start_ts"])
                end_ts = int(item["end_ts"])
                window = HalfOpenRepairWindow(start_ts, end_ts)
            except (KeyError, TypeError, ValueError) as exc:
                result.rejected_notices.append({"notice_id": notice_id, "error": str(exc)})
                continue

            tombstone = RevocationTombstone(
                notice_id=notice_id,
                batch_id=batch_id,
                reason=reason,
                bay_id=bay_id,
                slot_id=slot_id,
                window=window,
                typhoon_name=str(item.get("typhoon_name", "")).strip().upper(),
                severity=str(item.get("severity", "AMBER")).strip().upper(),
                active=True,
            )
            self._tombstones[notice_id] = tombstone
            self._batch_index.setdefault(batch_id, [])
            if notice_id not in self._batch_index[batch_id]:
                self._batch_index[batch_id].append(notice_id)
            result.applied_tombstones.append(tombstone)
        if result.applied_tombstones:
            self._revision += 1
        return result

    def rollback_batch(self, batch_id: str) -> list[str]:
        """撤回指定撤单批次的所有墓碑标记（用于台风改道解除滞港）。"""
        return self.deactivate_notices(self._batch_index.get(batch_id, []))

    def deactivate_notices(self, notice_ids: Sequence[str]) -> list[str]:
        """按 notice_id 选择性失效墓碑；未命中或已失效的通知不计入返回。

        台风改道时可只解除台风滞港通知（如 REV-TYPHOON-01），
        坞门检修等仍有效的防台限制继续以 active 墓碑参与半开窗冲突过滤。
        """
        reverted: list[str] = []
        for raw_id in notice_ids:
            notice_id = str(raw_id).strip()
            stone = self._tombstones.get(notice_id)
            if stone is not None and stone.active:
                self._tombstones[notice_id] = RevocationTombstone(
                    notice_id=stone.notice_id,
                    batch_id=stone.batch_id,
                    reason=stone.reason,
                    bay_id=stone.bay_id,
                    slot_id=stone.slot_id,
                    window=stone.window,
                    typhoon_name=stone.typhoon_name,
                    severity=stone.severity,
                    active=False,
                )
                reverted.append(notice_id)
        if reverted:
            self._revision += 1
        return reverted

    def active_notice_ids(self) -> list[str]:
        """当前仍生效的防台撤单通知 ID（按时间与 ID 确定性排序）。"""
        return [stone.notice_id for stone in self.active_tombstones()]

    def active_tombstones(self) -> list[RevocationTombstone]:
        return [
            stone
            for stone in sorted(self._tombstones.values(), key=lambda s: (s.window.start_ts, s.notice_id))
            if stone.active
        ]

    def check_slot_conflicts(
        self,
        bay_id: str,
        slot_id: str,
        start_ts: int,
        end_ts: int,
    ) -> list[RevocationTombstone]:
        candidate_win = HalfOpenRepairWindow(start_ts, end_ts)
        bay_norm = bay_id.strip().upper()
        slot_norm = slot_id.strip().upper()
        hits: list[RevocationTombstone] = []
        for stone in self.active_tombstones():
            if stone.bay_id != bay_norm:
                continue
            if stone.slot_id and stone.slot_id != slot_norm:
                continue
            if stone.window.overlaps(candidate_win):
                hits.append(stone)
        return hits

    def filter_candidates(
        self,
        candidates: Iterable[dict[str, Any]],
        query_window: tuple[int, int] | None = None,
    ) -> WindowFilterReport:
        report = WindowFilterReport()
        q_win = HalfOpenRepairWindow(query_window[0], query_window[1]) if query_window else None
        for cand in candidates:
            cid = str(cand["slot_id"]).strip().upper()
            bay_id = str(cand["bay_id"]).strip().upper()
            start_ts = int(cand["start_ts"])
            end_ts = int(cand["end_ts"])
            cand_win = HalfOpenRepairWindow(start_ts, end_ts)

            blocking_notices: list[str] = []
            if q_win is not None and not cand_win.overlaps(q_win):
                blocking_notices.append("OUTSIDE_QUERY_WINDOW")

            for stone in self.check_slot_conflicts(bay_id, cid, start_ts, end_ts):
                blocking_notices.append(stone.notice_id)

            if blocking_notices:
                report.blocked[cid] = blocking_notices
                report.reason_code = REASON_TYPHOON_BLOCKED
            else:
                report.passed_ids.append(cid)
        return report

    def partition_timeline_load(
        self,
        intervals: Sequence[tuple[int, int]],
        probe_timestamps: Sequence[int],
    ) -> dict[int, int]:
        """按半开区间 [start, end) 统计每个时刻点落入的在修占用数，绝不在右端点重复计数。"""
        parsed = [HalfOpenRepairWindow(s, e) for s, e in intervals]
        counts: dict[int, int] = {}
        for ts in probe_timestamps:
            counts[ts] = sum(1 for win in parsed if win.contains_ts(ts))
        return counts
