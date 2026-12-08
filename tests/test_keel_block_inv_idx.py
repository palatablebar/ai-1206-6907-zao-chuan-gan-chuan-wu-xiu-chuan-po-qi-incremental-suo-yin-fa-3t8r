from __future__ import annotations

import unittest

from drydock_bay_index.dock_delta_ingestor import BerthDeltaRecord
from drydock_bay_index.keel_block_inv_idx import (
    BaySpec,
    KeelBlockInvertedIndex,
    assign_draft_bucket,
)


def _sample_bays() -> list[BaySpec]:
    return [
        BaySpec("DOCK-1A", "DOCK-1", 320.0, 54.0, 13.5, 195.0, 350.0, 10.0, 75.0, 4, 1),
        BaySpec("DOCK-2A", "DOCK-2", 395.0, 66.0, 18.2, 255.0, 600.0, 10.0, 68.0, 6, 2),
        BaySpec("DOCK-3B", "DOCK-3", 210.0, 34.0, 8.2, 110.0, 120.0, 3.3, 80.0, 2, 3),
    ]


def _make_record(
    slot_id: str,
    bay_id: str,
    draft_m: float,
    length_m: float = 260.0,
    beam_m: float = 42.0,
    keel_tpm: float = 150.0,
    op: str = "UPSERT",
    shore_kv: float = 10.0,
    tags: tuple[str, ...] = ("hull_blasting",),
) -> BerthDeltaRecord:
    return BerthDeltaRecord(
        delta_id=f"DLT-{slot_id}",
        event_seq=1,
        op=op,
        bay_id=bay_id,
        slot_id=slot_id,
        canonical_vessel_id=f"IMO-90000{slot_id[-1]}",
        raw_vessel_alias=f"VESSEL-{slot_id}",
        vessel_length_m=length_m,
        vessel_beam_m=beam_m,
        draft_m=draft_m,
        keel_load_tpm=keel_tpm,
        required_crane_t=200.0,
        required_shore_kv=shore_kv,
        coating_humidity_limit=70.0,
        tugs_needed=2,
        start_ts=1765000000,
        end_ts=1765200000,
        work_tags=tags,
    )


class TestKeelBlockInvIdx(unittest.TestCase):
    def test_draft_bucket_assignment(self) -> None:
        bounds = (6.0, 9.5, 13.0, 17.5)
        self.assertEqual(assign_draft_bucket(5.8, bounds), "draft_le_6.0m")
        self.assertEqual(assign_draft_bucket(9.5, bounds), "draft_le_9.5m")
        self.assertEqual(assign_draft_bucket(15.2, bounds), "draft_le_17.5m")
        self.assertEqual(assign_draft_bucket(19.0, bounds), "draft_ultra")

    def test_build_segment_filters_oversized_vessel(self) -> None:
        idx = KeelBlockInvertedIndex(_sample_bays())
        ok_rec = _make_record("S1", "DOCK-1A", draft_m=12.0)
        too_deep = _make_record("S2", "DOCK-3B", draft_m=10.5, length_m=180.0, beam_m=30.0, keel_tpm=95.0)
        seg = idx.build_segment([ok_rec, too_deep], segment_id="seg-1", generation_id="gen-1")
        self.assertIn("S1", seg.slots)
        self.assertNotIn("S2", seg.slots)

    def test_merge_segments_purges_tombstones(self) -> None:
        idx = KeelBlockInvertedIndex(_sample_bays())
        idx.build_segment(
            [_make_record("S1", "DOCK-1A", 11.0), _make_record("S2", "DOCK-2A", 14.0)],
            segment_id="seg-1",
            generation_id="gen-1",
        )
        idx.build_segment(
            [_make_record("S1", "DOCK-1A", 11.0, op="CANCEL")],
            segment_id="seg-2",
            generation_id="gen-2",
        )
        report = idx.merge_segments(generation_id="gen-2")
        self.assertEqual(report.live_slots, 1)
        self.assertEqual(report.purged_tombstones, 1)
        self.assertEqual([s.slot_id for s in idx.active_slots()], ["S2"])

    def test_query_postings_filters_shore_power_and_tags(self) -> None:
        idx = KeelBlockInvertedIndex(_sample_bays())
        idx.build_segment(
            [
                _make_record("S1", "DOCK-1A", 11.0, shore_kv=10.0, tags=("rudder_alignment",)),
                _make_record("S2", "DOCK-3B", 7.0, length_m=180.0, beam_m=28.0, keel_tpm=90.0, shore_kv=3.3, tags=("rudder_alignment",)),
            ],
            segment_id="seg-1",
            generation_id="gen-1",
        )
        idx.merge_segments("gen-1")
        hits = idx.query_postings(
            required_length_m=170.0,
            required_beam_m=26.0,
            required_draft_m=6.5,
            required_keel_tpm=80.0,
            work_tags=["rudder_alignment"],
            shore_kv=10.0,
        )
        self.assertEqual([s.slot_id for s in hits], ["S1"])

    def test_config_hash_invalidation_clears_query_cache(self) -> None:
        idx = KeelBlockInvertedIndex(_sample_bays(), config_hash="cfg-v1")
        idx.build_segment([_make_record("S1", "DOCK-1A", 11.0)], segment_id="seg-1", generation_id="gen-1")
        idx.merge_segments("gen-1")
        res1 = idx.query_postings(200.0, 35.0, 10.0, 120.0)
        self.assertEqual(len(res1), 1)
        self.assertTrue(idx.cache_valid)

        changed = idx.invalidate_by_config_hash("cfg-v2", new_draft_buckets_m=[7.0, 14.0])
        self.assertTrue(changed)
        self.assertFalse(idx.cache_valid)
        self.assertEqual(idx.config_hash, "cfg-v2")

    def test_unknown_bay_skipped_gracefully(self) -> None:
        idx = KeelBlockInvertedIndex(_sample_bays())
        unknown = _make_record("S9", "DOCK-UNKNOWN", 10.0)
        seg = idx.build_segment([unknown], segment_id="seg-u", generation_id="gen-1")
        self.assertEqual(seg.live_slot_count(), 0)


if __name__ == "__main__":
    unittest.main()
