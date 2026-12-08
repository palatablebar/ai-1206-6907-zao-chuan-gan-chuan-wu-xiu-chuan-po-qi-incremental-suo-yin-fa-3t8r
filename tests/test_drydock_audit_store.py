from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from drydock_bay_index.drydock_audit_store import (
    AuditVoucher,
    DrydockAuditStore,
    REASON_LEDGER_DEGRADED,
)


class TestDrydockAuditStore(unittest.TestCase):
    def test_record_voucher_builds_verified_hash_chain(self) -> None:
        store = DrydockAuditStore(config_hash="cfg-1")
        v1 = store.record_voucher("PUBLISH", "gen-1", 1, "cfg-1", affected_slots=["SLOT-1A"])
        v2 = store.record_voucher("REVOKE", "gen-1", 1, "cfg-1", affected_slots=["SLOT-1A"])
        self.assertEqual(v2.prev_hash, v1.voucher_hash)
        ok, errors = store.verify_chain()
        self.assertTrue(ok)
        self.assertEqual(errors, [])

    def test_tampered_voucher_hash_detected_by_verify_chain(self) -> None:
        store = DrydockAuditStore(config_hash="cfg-1")
        store.record_voucher("PUBLISH", "gen-1", 1, "cfg-1", affected_slots=["SLOT-1A"])
        orig = store._vouchers[0]
        store._vouchers[0] = AuditVoucher(
            seq_no=orig.seq_no,
            action=orig.action,
            generation_id=orig.generation_id,
            version=orig.version,
            config_hash=orig.config_hash,
            affected_slots=orig.affected_slots,
            operator=orig.operator,
            reason="tampered-reason",
            prev_hash=orig.prev_hash,
            voucher_hash=orig.voucher_hash,
        )
        ok, errors = store.verify_chain()
        self.assertFalse(ok)
        self.assertTrue(any("tampered" in err for err in errors))

    def test_config_hash_invalidation_marks_prior_vouchers_stale(self) -> None:
        store = DrydockAuditStore(config_hash="cfg-1")
        store.record_voucher("PUBLISH", "gen-1", 1, "cfg-1")
        changed = store.invalidate_by_config_hash("cfg-2", generation_id="gen-1", version=2)
        self.assertTrue(changed)
        snap = store.snapshot()
        self.assertTrue(snap.vouchers[0].stale_after_config_change)
        self.assertEqual(snap.vouchers[-1].action, "CONFIG_INVALIDATE")
        self.assertEqual(snap.active_config_hash, "cfg-2")

    def test_atomic_persist_and_reload_roundtrip_leaves_no_tmp_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ledger_file = Path(td) / "audit_ledger.json"
            store = DrydockAuditStore(ledger_path=ledger_file, config_hash="cfg-1")
            store.record_voucher("PUBLISH", "gen-1", 1, "cfg-1", affected_slots=["SLOT-2A"])
            persist = store.persist_atomic()
            self.assertTrue(persist.ok)
            self.assertTrue(ledger_file.is_file())
            leftover_tmps = [p for p in Path(td).iterdir() if p.name.endswith(".tmp")]
            self.assertEqual(leftover_tmps, [])

            reloaded = DrydockAuditStore(ledger_path=ledger_file)
            snap = reloaded.load_from_disk()
            self.assertEqual(len(snap.vouchers), 1)
            self.assertEqual(snap.vouchers[0].generation_id, "gen-1")
            ok, _ = reloaded.verify_chain()
            self.assertTrue(ok)

    def test_unwritable_parent_path_returns_degraded_status(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            blocker = Path(td) / "file_blocker"
            blocker.write_text("occupied", encoding="utf-8")
            store = DrydockAuditStore(config_hash="cfg-1")
            store.record_voucher("PUBLISH", "gen-1", 1, "cfg-1")
            res = store.persist_atomic(blocker / "ledger.json")
            self.assertFalse(res.ok)
            self.assertEqual(res.status_code, REASON_LEDGER_DEGRADED)

    def test_unsupported_audit_action_raises_value_error(self) -> None:
        store = DrydockAuditStore()
        with self.assertRaises(ValueError):
            store.record_voucher("DELETE_LEDGER", "gen-1", 1, "cfg-1")


if __name__ == "__main__":
    unittest.main()
