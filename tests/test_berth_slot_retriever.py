from __future__ import annotations

import unittest

from drydock_bay_index.berth_slot_retriever import (
    BerthSlotRetriever,
    VesselQuerySpec,
    fuse_rrf_with_ips,
)
from drydock_bay_index.dock_delta_ingestor import BerthDeltaRecord
from drydock_bay_index.keel_block_inv_idx import BaySpec, KeelBlockInvertedIndex
from drydock_bay_index.typhoon_delay_revoker import TyphoonDelayRevoker


def _build_fixture() -> tuple[KeelBlockInvertedIndex, TyphoonDelayRevoker, BerthSlotRetriever]:
    bays = [
        BaySpec("DOCK-1A", "DOCK-1", 320.0, 54.0, 13.5, 195.0, 350.0, 10.0, 75.0, 4, 1),
        BaySpec("DOCK-2A", "DOCK-2", 395.0, 66.0, 18.2, 255.0, 600.0, 10.0, 68.0, 6, 2),
        BaySpec("DOCK-3A", "DOCK-3", 350.0, 58.0, 15.6, 225.0, 450.0, 10.0, 72.0, 5, 3),
    ]
    records = [
        BerthDeltaRecord(
            delta_id="D1",
            event_seq=1,
            op="UPSERT",
            bay_id="DOCK-1A",
            slot_id="SLOT-1A",
            canonical_vessel_id="IMO-1",
            raw_vessel_alias="V1",
            vessel_length_m=290.0,
            vessel_beam_m=45.0,
            draft_m=12.0,
            keel_load_tpm=165.0,
            required_crane_t=250.0,
            required_shore_kv=10.0,
            coating_humidity_limit=70.0,
            tugs_needed=3,
            start_ts=1765000000,
            end_ts=1765259200,
            work_tags=("hull_blasting", "rudder_alignment"),
            exposure_pos=1,
            propensity=0.95,
        ),
        BerthDeltaRecord(
            delta_id="D2",
            event_seq=2,
            op="UPSERT",
            bay_id="DOCK-2A",
            slot_id="SLOT-2A",
            canonical_vessel_id="IMO-2",
            raw_vessel_alias="V2",
            vessel_length_m=340.0,
            vessel_beam_m=56.0,
            draft_m=16.0,
            keel_load_tpm=220.0,
            required_crane_t=480.0,
            required_shore_kv=10.0,
            coating_humidity_limit=65.0,
            tugs_needed=5,
            start_ts=1765000000,
            end_ts=1765300000,
            work_tags=("hull_blasting", "scrubber_retrofit"),
            exposure_pos=4,
            propensity=0.25,
        ),
        BerthDeltaRecord(
            delta_id="D3",
            event_seq=3,
            op="UPSERT",
            bay_id="DOCK-3A",
            slot_id="SLOT-3A",
            canonical_vessel_id="IMO-3",
            raw_vessel_alias="V3",
            vessel_length_m=310.0,
            vessel_beam_m=50.0,
            draft_m=14.0,
            keel_load_tpm=185.0,
            required_crane_t=320.0,
            required_shore_kv=10.0,
            coating_humidity_limit=70.0,
            tugs_needed=4,
            start_ts=1765000000,
            end_ts=1765300000,
            work_tags=("hull_blasting", "stern_seal"),
            exposure_pos=2,
            propensity=0.70,
        ),
    ]
    index = KeelBlockInvertedIndex(bays, config_hash="cfg-r1")
    index.build_segment(records, segment_id="seg-main", generation_id="gen-1")
    index.merge_segments("gen-1")
    revoker = TyphoonDelayRevoker()
    retriever = BerthSlotRetriever(index=index, revoker=revoker, config_hash="cfg-r1")
    return index, revoker, retriever


def _sample_query() -> VesselQuerySpec:
    return VesselQuerySpec(
        query_id="Q-1",
        vessel_length_m=285.0,
        vessel_beam_m=44.0,
        draft_m=11.5,
        keel_load_tpm=160.0,
        required_crane_t=240.0,
        required_shore_kv=10.0,
        coating_humidity_limit=66.0,
        tugs_needed=3,
        desired_start_ts=1765050000,
        desired_end_ts=1765150000,
        work_tags=("hull_blasting", "scrubber_retrofit"),
        top_k=5,
    )


class TestBerthSlotRetriever(unittest.TestCase):
    def test_rrf_scale_invariance_over_raw_scores(self) -> None:
        rule_base = {"SLOT-A": 12.0, "SLOT-B": 10.0, "SLOT-C": 7.5}
        cond_base = {"SLOT-A": 0.41, "SLOT-B": 0.92, "SLOT-C": 0.77}
        fused_base = fuse_rrf_with_ips(rule_base, cond_base)
        order_base = sorted(fused_base, key=lambda k: (-fused_base[k][0], k))

        rule_scaled = {k: v * 1000.0 for k, v in rule_base.items()}
        fused_scaled = fuse_rrf_with_ips(rule_scaled, cond_base)
        order_scaled = sorted(fused_scaled, key=lambda k: (-fused_scaled[k][0], k))

        self.assertEqual(order_base, order_scaled)

    def test_ips_debiasing_lifts_low_propensity_tail_slot(self) -> None:
        rule_scores = {"SLOT-TOP": 10.0, "SLOT-TAIL": 10.0}
        cond_scores = {"SLOT-TOP": 0.8, "SLOT-TAIL": 0.8}
        fused = fuse_rrf_with_ips(
            rule_scores,
            cond_scores,
            propensities={"SLOT-TOP": 0.95, "SLOT-TAIL": 0.20},
        )
        self.assertGreater(fused["SLOT-TAIL"][0], fused["SLOT-TOP"][0])

    def test_typhoon_revocation_blocks_affected_slot(self) -> None:
        _, revoker, retriever = _build_fixture()
        revoker.apply_revocation_batch(
            [
                {
                    "notice_id": "REV-1A",
                    "reason": "typhoon_delay",
                    "bay_id": "DOCK-1A",
                    "slot_id": "SLOT-1A",
                    "start_ts": 1765040000,
                    "end_ts": 1765120000,
                }
            ],
            batch_id="B-TY-1",
        )
        res = retriever.retrieve(_sample_query())
        returned_ids = [c.slot_id for c in res.candidates]
        self.assertNotIn("SLOT-1A", returned_ids)
        self.assertIn("SLOT-1A", res.blocked_slots)
        self.assertIn("SLOT-2A", returned_ids)

    def test_include_blocked_surfaces_diagnostic_reasons(self) -> None:
        _, revoker, retriever = _build_fixture()
        revoker.apply_revocation_batch(
            [
                {
                    "notice_id": "REV-3A",
                    "reason": "gate_overhaul",
                    "bay_id": "DOCK-3A",
                    "slot_id": "",
                    "start_ts": 1765000000,
                    "end_ts": 1765200000,
                }
            ],
            batch_id="B-GATE-3A",
        )
        res = retriever.retrieve(_sample_query(), include_blocked=True)
        slot_3a = next(c for c in res.candidates if c.slot_id == "SLOT-3A")
        self.assertTrue(slot_3a.typhoon_blocked)
        self.assertTrue(any("REV-3A" in r for r in slot_3a.blocking_reasons))

    def test_recall_cache_hit_and_config_hash_invalidation(self) -> None:
        _, _, retriever = _build_fixture()
        q = _sample_query()
        first = retriever.retrieve(q)
        second = retriever.retrieve(q)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)

        invalidated = retriever.invalidate_by_config_hash("cfg-r2", rrf_k=30.0)
        self.assertTrue(invalidated)
        self.assertFalse(retriever.cache_valid)
        third = retriever.retrieve(q)
        self.assertFalse(third.cache_hit)
        self.assertEqual(third.config_hash, "cfg-r2")

    def test_physical_constraint_blocks_undersized_bay_and_crane(self) -> None:
        _, _, retriever = _build_fixture()
        huge_query = VesselQuerySpec(
            query_id="Q-ULCC",
            vessel_length_m=360.0,
            vessel_beam_m=60.0,
            draft_m=17.0,
            keel_load_tpm=230.0,
            required_crane_t=500.0,
            required_shore_kv=10.0,
            coating_humidity_limit=60.0,
            tugs_needed=5,
            desired_start_ts=1765050000,
            desired_end_ts=1765150000,
            work_tags=("hull_blasting",),
        )
        res = retriever.retrieve(huge_query)
        self.assertEqual([c.slot_id for c in res.candidates], ["SLOT-2A"])

        heavy_crane_query = VesselQuerySpec(
            query_id="Q-HEAVY-CRANE",
            vessel_length_m=280.0,
            vessel_beam_m=44.0,
            draft_m=12.0,
            keel_load_tpm=160.0,
            required_crane_t=500.0,
            required_shore_kv=10.0,
            coating_humidity_limit=60.0,
            tugs_needed=3,
            desired_start_ts=1765050000,
            desired_end_ts=1765150000,
            work_tags=("hull_blasting",),
        )
        crane_res = retriever.retrieve(heavy_crane_query)
        self.assertEqual([c.slot_id for c in crane_res.candidates], ["SLOT-2A"])
        self.assertIn("SLOT-1A", crane_res.blocked_slots)
        self.assertIn("CRANE_CAPACITY_INSUFFICIENT", crane_res.blocked_slots["SLOT-1A"])


if __name__ == "__main__":
    unittest.main()
