from __future__ import annotations

import unittest

from drydock_bay_index.typhoon_delay_revoker import (
    HalfOpenRepairWindow,
    REASON_TYPHOON_BLOCKED,
    TyphoonDelayRevoker,
    windows_overlap,
)


class TestTyphoonDelayRevoker(unittest.TestCase):
    def test_half_open_adjacent_windows_non_overlapping(self) -> None:
        self.assertFalse(windows_overlap(1000, 2000, 2000, 3000))
        self.assertTrue(windows_overlap(1000, 2001, 2000, 3000))
        win = HalfOpenRepairWindow(1000, 2000)
        self.assertTrue(win.contains_ts(1000))
        self.assertFalse(win.contains_ts(2000))

    def test_invalid_half_open_window_raises(self) -> None:
        with self.assertRaises(ValueError):
            HalfOpenRepairWindow(500, 500)
        with self.assertRaises(ValueError):
            HalfOpenRepairWindow(600, 500)

    def test_typhoon_tombstone_blocks_overlapping_slot(self) -> None:
        revoker = TyphoonDelayRevoker()
        revoker.apply_revocation_batch(
            [
                {
                    "notice_id": "REV-1",
                    "reason": "typhoon_delay",
                    "typhoon_name": "KROSA",
                    "bay_id": "DOCK-1A",
                    "slot_id": "SLOT-1A",
                    "start_ts": 1765040000,
                    "end_ts": 1765126400,
                }
            ],
            batch_id="B-TYPHOON-1",
        )
        candidates = [
            {"slot_id": "SLOT-1A", "bay_id": "DOCK-1A", "start_ts": 1765000000, "end_ts": 1765200000},
            {"slot_id": "SLOT-2A", "bay_id": "DOCK-2A", "start_ts": 1765000000, "end_ts": 1765200000},
        ]
        report = revoker.filter_candidates(candidates)
        self.assertEqual(report.passed_ids, ["SLOT-2A"])
        self.assertEqual(report.blocked["SLOT-1A"], ["REV-1"])
        self.assertEqual(report.reason_code, REASON_TYPHOON_BLOCKED)

    def test_bay_wide_gate_overhaul_adjacent_passes(self) -> None:
        revoker = TyphoonDelayRevoker()
        revoker.apply_revocation_batch(
            [
                {
                    "notice_id": "GATE-MAINT",
                    "reason": "gate_overhaul",
                    "bay_id": "DOCK-2B",
                    "slot_id": "",
                    "start_ts": 1765086400,
                    "end_ts": 1765172800,
                }
            ],
            batch_id="B-GATE",
        )
        adjacent_cand = [
            {"slot_id": "SLOT-2B-NEXT", "bay_id": "DOCK-2B", "start_ts": 1765172800, "end_ts": 1765432000}
        ]
        report = revoker.filter_candidates(adjacent_cand)
        self.assertEqual(report.passed_ids, ["SLOT-2B-NEXT"])
        self.assertEqual(report.blocked, {})

    def test_rollback_batch_reopens_blocked_berth(self) -> None:
        revoker = TyphoonDelayRevoker()
        revoker.apply_revocation_batch(
            [
                {
                    "notice_id": "REV-TEMP",
                    "reason": "typhoon_delay",
                    "bay_id": "DOCK-1A",
                    "slot_id": "SLOT-1A",
                    "start_ts": 1000,
                    "end_ts": 2000,
                }
            ],
            batch_id="B-TEMP",
        )
        self.assertEqual(len(revoker.check_slot_conflicts("DOCK-1A", "SLOT-1A", 1200, 1800)), 1)
        reverted = revoker.rollback_batch("B-TEMP")
        self.assertEqual(reverted, ["REV-TEMP"])
        self.assertEqual(revoker.check_slot_conflicts("DOCK-1A", "SLOT-1A", 1200, 1800), [])

    def test_partition_timeline_no_double_counting_on_boundary(self) -> None:
        revoker = TyphoonDelayRevoker()
        counts = revoker.partition_timeline_load(
            intervals=[(100, 200), (200, 300)],
            probe_timestamps=[100, 199, 200, 299, 300],
        )
        self.assertEqual(counts, {100: 1, 199: 1, 200: 1, 299: 1, 300: 0})

    def test_malformed_notice_rejected_without_crashing(self) -> None:
        revoker = TyphoonDelayRevoker()
        res = revoker.apply_revocation_batch(
            [
                {"notice_id": "BAD-WIN", "bay_id": "DOCK-1A", "start_ts": 500, "end_ts": 400},
                {"notice_id": "", "bay_id": "DOCK-1A", "start_ts": 100, "end_ts": 200},
            ],
            batch_id="B-BAD",
        )
        self.assertEqual(len(res.applied_tombstones), 0)
        self.assertEqual(len(res.rejected_notices), 2)


if __name__ == "__main__":
    unittest.main()
