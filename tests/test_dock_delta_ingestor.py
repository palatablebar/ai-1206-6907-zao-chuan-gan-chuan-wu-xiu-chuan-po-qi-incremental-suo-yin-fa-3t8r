from __future__ import annotations

import random
import unittest

from drydock_bay_index.dock_delta_ingestor import (
    DockDeltaIngestor,
    REASON_DUPLICATE_EVENT,
    REASON_INVALID_DRAFT,
    REASON_INVERTED_WINDOW,
    REASON_MISSING_KEY,
    REASON_NON_FINITE_NUMBER,
    REASON_UNSUPPORTED_OP,
    VesselAliasUnionFind,
)


def _base_delta(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "delta_id": "DLT-100",
        "event_seq": 1,
        "op": "UPSERT",
        "bay_id": "DOCK-1A",
        "slot_id": "SLOT-1A-01",
        "vessel_alias": "MV_COSCO_YANGTZE",
        "vessel_length_m": 285.0,
        "vessel_beam_m": 44.0,
        "draft_m": 11.8,
        "keel_load_tpm": 155.0,
        "required_crane_t": 220.0,
        "required_shore_kv": 10.0,
        "coating_humidity_limit": 70.0,
        "tugs_needed": 3,
        "start_ts": 1765000000,
        "end_ts": 1765200000,
        "work_tags": ["hull_blasting", "rudder_alignment"],
    }
    payload.update(overrides)
    return payload


class TestDockDeltaIngestor(unittest.TestCase):
    def test_union_find_alias_order_invariance(self) -> None:
        links = [
            ("IMO-9412881", "MV_COSCO_YANGTZE"),
            ("MV_COSCO_YANGTZE", "CALL_VRKC8"),
            ("CALL_VRKC8", "长航长江轮"),
            ("IMO-9530174", "MV_PACIFIC_HALCYON"),
            ("CALL_9V7712", "MV_PACIFIC_HALCYON"),
        ]
        uf_forward = VesselAliasUnionFind()
        uf_forward.load_links(links)
        expected = uf_forward.resolve("长航长江轮").canonical_vessel_id
        self.assertEqual(expected, "IMO-9412881")

        rng = random.Random(42)
        for _ in range(5):
            shuffled = list(links)
            rng.shuffle(shuffled)
            flipped = [(b, a) if idx % 2 else (a, b) for idx, (a, b) in enumerate(shuffled)]
            uf_other = VesselAliasUnionFind()
            uf_other.load_links(flipped)
            self.assertEqual(uf_other.resolve("长航长江轮").canonical_vessel_id, expected)
            self.assertEqual(uf_other.resolve("CALL_VRKC8").canonical_vessel_id, expected)
            self.assertEqual(uf_other.resolve("CALL_9V7712").canonical_vessel_id, "IMO-9530174")

    def test_idempotent_duplicate_event_quarantined(self) -> None:
        ingestor = DockDeltaIngestor()
        first = _base_delta(delta_id="DLT-201", event_seq=1)
        dup = _base_delta(delta_id="DLT-201", event_seq=1, vessel_alias="CALL_VRKC8")
        report = ingestor.ingest_batch([first, dup], alias_links=[("IMO-9412881", "CALL_VRKC8")])
        self.assertEqual(len(report.accepted), 1)
        self.assertEqual(len(report.duplicate_events), 1)
        self.assertEqual(report.quarantined[0].reason_code, REASON_DUPLICATE_EVENT)

    def test_invalid_draft_range_quarantined(self) -> None:
        ingestor = DockDeltaIngestor(max_vessel_draft_m=24.0)
        neg_draft = _base_delta(delta_id="DLT-NEG", event_seq=1, draft_m=-1.5)
        over_draft = _base_delta(delta_id="DLT-OVER", event_seq=2, draft_m=26.5)
        report = ingestor.ingest_batch([neg_draft, over_draft])
        self.assertEqual(len(report.accepted), 0)
        self.assertEqual([q.reason_code for q in report.quarantined], [REASON_INVALID_DRAFT, REASON_INVALID_DRAFT])

    def test_inverted_or_zero_length_window_quarantined(self) -> None:
        ingestor = DockDeltaIngestor()
        eq_win = _base_delta(delta_id="DLT-EQ", event_seq=1, start_ts=1000, end_ts=1000)
        rev_win = _base_delta(delta_id="DLT-REV", event_seq=2, start_ts=2000, end_ts=1500)
        report = ingestor.ingest_batch([eq_win, rev_win])
        self.assertEqual(len(report.accepted), 0)
        self.assertEqual([q.reason_code for q in report.quarantined], [REASON_INVERTED_WINDOW, REASON_INVERTED_WINDOW])

    def test_non_finite_tonnage_quarantined(self) -> None:
        ingestor = DockDeltaIngestor()
        nan_item = _base_delta(delta_id="DLT-NAN", event_seq=1, keel_load_tpm="NaN")
        inf_item = _base_delta(delta_id="DLT-INF", event_seq=2, vessel_length_m=float("inf"))
        report = ingestor.ingest_batch([nan_item, inf_item])
        self.assertEqual(len(report.accepted), 0)
        self.assertEqual([q.reason_code for q in report.quarantined], [REASON_NON_FINITE_NUMBER, REASON_NON_FINITE_NUMBER])

    def test_missing_fields_and_unsupported_op_quarantined(self) -> None:
        ingestor = DockDeltaIngestor()
        missing = _base_delta(delta_id="DLT-MISS", event_seq=1, bay_id="")
        bad_op = _base_delta(delta_id="DLT-OP", event_seq=2, op="DROP_TABLE")
        report = ingestor.ingest_batch([missing, bad_op])
        self.assertEqual([q.reason_code for q in report.quarantined], [REASON_MISSING_KEY, REASON_UNSUPPORTED_OP])

    def test_cancel_op_removes_active_slot(self) -> None:
        ingestor = DockDeltaIngestor()
        upsert = _base_delta(delta_id="DLT-U1", event_seq=1, slot_id="SLOT-X")
        cancel = _base_delta(delta_id="DLT-C1", event_seq=2, op="CANCEL", slot_id="SLOT-X")
        report = ingestor.ingest_batch([upsert, cancel])
        self.assertEqual(len(report.accepted), 2)
        self.assertEqual(ingestor.active_records(), [])


if __name__ == "__main__":
    unittest.main()
