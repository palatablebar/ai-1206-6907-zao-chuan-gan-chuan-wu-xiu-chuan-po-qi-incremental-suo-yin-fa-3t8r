from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from drydock_bay_index.berth_slot_retriever import BerthSlotRetriever
from drydock_bay_index.dock_gen_controller import (
    DockGenController,
    REASON_GENERATION_NOT_FOUND,
    REASON_STALE_VERSION,
)
from drydock_bay_index.drydock_audit_store import DrydockAuditStore
from drydock_bay_index.keel_block_inv_idx import BaySpec, KeelBlockInvertedIndex
from drydock_bay_index.sqlite_store import SQLiteGenerationStore
from drydock_bay_index.typhoon_delay_revoker import TyphoonDelayRevoker


def _setup_controller(tmpdir: Path) -> tuple[SQLiteGenerationStore, KeelBlockInvertedIndex, BerthSlotRetriever, DrydockAuditStore, DockGenController]:
    policy = {
        "policy_id": "test-policy",
        "initial_generation": "gen-0001",
        "rrf_k": 60.0,
        "route_weights": {"rule_inv_idx": 0.6, "condition_match": 0.4},
        "draft_buckets_m": [6.0, 12.0, 18.0],
        "softmax_temperature": 1.2,
    }
    bays = [BaySpec("DOCK-1A", "DOCK-1", 320.0, 54.0, 13.5, 195.0, 350.0, 10.0, 75.0, 4, 1)]
    store = SQLiteGenerationStore(tmpdir / "drydock.sqlite")
    index = KeelBlockInvertedIndex(bays)
    revoker = TyphoonDelayRevoker()
    retriever = BerthSlotRetriever(index=index, revoker=revoker)
    audit = DrydockAuditStore(ledger_path=tmpdir / "ledger.json")
    controller = DockGenController(
        store=store,
        index_service=index,
        retriever_service=retriever,
        audit_store=audit,
        initial_policy=policy,
        seed_bays=[{"bay_id": "DOCK-1A", "max_draft_m": 13.5}],
    )
    index.invalidate_by_config_hash(controller.config_hash)
    retriever.invalidate_by_config_hash(controller.config_hash)
    return store, index, retriever, audit, controller


class TestDockGenController(unittest.TestCase):
    def test_sqlite_wal_mode_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store, _, _, _, controller = _setup_controller(Path(td))
            try:
                mode = store._conn.execute("PRAGMA journal_mode;").fetchone()[0]
                self.assertEqual(str(mode).lower(), "wal")
                self.assertEqual(controller.current_pointer()["version"], 1)
            finally:
                store.close()

    def test_optimistic_lock_publish_increments_version(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store, _, _, _, controller = _setup_controller(Path(td))
            try:
                res = controller.switch_generation(
                    new_gen_id="gen-0002",
                    expected_version=1,
                    affected_slots=["SLOT-1A"],
                    slot_snapshot=[{"slot_id": "SLOT-1A"}],
                )
                self.assertTrue(res.ok)
                self.assertEqual(res.version, 2)
                self.assertEqual(controller.current_pointer()["active_gen_id"], "gen-0002")
            finally:
                store.close()

    def test_stale_generation_rejected_under_optimistic_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store, _, _, _, controller = _setup_controller(Path(td))
            try:
                ok_res = controller.switch_generation("gen-0002", expected_version=1)
                self.assertTrue(ok_res.ok)

                stale_res = controller.switch_generation("gen-stale", expected_version=1)
                self.assertFalse(stale_res.ok)
                self.assertEqual(stale_res.status_code, REASON_STALE_VERSION)
                self.assertEqual(stale_res.version, 2)
                self.assertEqual(controller.current_pointer()["active_gen_id"], "gen-0002")
            finally:
                store.close()

    def test_config_hash_propagation_invalidates_three_downstream_modules(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store, index, retriever, audit, controller = _setup_controller(Path(td))
            try:
                index.merge_segments("gen-0001")
                self.assertTrue(index.cache_valid)
                retriever.retrieve(
                    __import__("drydock_bay_index.berth_slot_retriever", fromlist=["VesselQuerySpec"]).VesselQuerySpec(
                        "Q-CFG", 250.0, 40.0, 10.0, 140.0, 200.0, 6.6, 70.0, 2, 100, 200
                    )
                )
                self.assertTrue(retriever.cache_valid)
                audit.ledger_summary()
                self.assertTrue(audit.cache_valid)

                new_hash, invalidated = controller.propagate_config_update({"rrf_k": 35.0})
                self.assertNotEqual(new_hash, "")
                self.assertEqual(
                    set(invalidated),
                    {"keel_block_inv_idx", "berth_slot_retriever", "drydock_audit_store"},
                )
                self.assertFalse(index.cache_valid)
                self.assertFalse(retriever.cache_valid)
                self.assertEqual(index.config_hash, new_hash)
                self.assertEqual(retriever.config_hash, new_hash)
                self.assertEqual(audit.active_config_hash, new_hash)
            finally:
                store.close()

    def test_rollback_restores_target_generation_and_records_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store, _, _, audit, controller = _setup_controller(Path(td))
            try:
                controller.switch_generation("gen-0002", expected_version=1, slot_snapshot=[{"slot_id": "S2"}])
                controller.switch_generation("gen-0003", expected_version=2, slot_snapshot=[{"slot_id": "S3"}])
                rb = controller.rollback_generation("gen-0002", expected_version=3, affected_slots=["S2"])
                self.assertTrue(rb.ok)
                self.assertEqual(rb.version, 4)
                self.assertEqual(controller.current_pointer()["active_gen_id"], "gen-0002")
                self.assertEqual(audit.snapshot().vouchers[-1].action, "ROLLBACK")
            finally:
                store.close()

    def test_rollback_unknown_generation_returns_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store, _, _, _, controller = _setup_controller(Path(td))
            try:
                rb = controller.rollback_generation("gen-does-not-exist", expected_version=1)
                self.assertFalse(rb.ok)
                self.assertEqual(rb.status_code, REASON_GENERATION_NOT_FOUND)
            finally:
                store.close()

    def test_unwritable_sqlite_path_falls_back_to_memory_degraded_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            blocker = Path(td) / "not_a_dir"
            blocker.write_text("blocker", encoding="utf-8")
            store = SQLiteGenerationStore(blocker / "drydock.sqlite")
            try:
                self.assertTrue(store.degraded_mode)
                ptr = store.ensure_initialized("gen-mem", "cfg-mem")
                self.assertEqual(ptr["active_gen_id"], "gen-mem")
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
