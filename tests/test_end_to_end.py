from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from drydock_bay_index.api_gateway import DrydockAPIServer
from drydock_bay_index.cli import main as cli_main
from drydock_bay_index.dispatcher import DrydockDispatcher


class TestEndToEndDrydock(unittest.TestCase):
    def test_full_demo_pipeline_with_sample_data(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            disp = DrydockDispatcher(
                db_path=Path(td) / "drydock.sqlite",
                ledger_path=Path(td) / "ledger.json",
            )
            try:
                out = disp.run_demo()
                self.assertEqual(out["mode"], "demo")
                self.assertEqual(out["ingest"]["accepted_count"], 5)
                self.assertEqual(out["ingest"]["duplicate_count"], 1)
                self.assertEqual(out["ingest"]["quarantined_count"], 4)
                self.assertTrue(out["publish"]["ok"])
                self.assertIn("SLOT-1A-W49", out["search_and_rank"]["recall"]["blocked_slots"])
                self.assertGreater(len(out["search_and_rank"]["ranking"]["ranked_candidates"]), 0)
                self.assertEqual(out["eval"]["empty_pool_queries"], 1)
                self.assertEqual(out["eval"]["zero_relevant_queries"], 1)
                self.assertTrue(out["audit_ledger"]["chain_verified"])
            finally:
                disp.close()

    def test_degraded_pipeline_optimistic_lock_rollback_and_batch_invariance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            disp = DrydockDispatcher(
                db_path=Path(td) / "drydock.sqlite",
                ledger_path=Path(td) / "ledger.json",
            )
            try:
                out = disp.run_degraded_demo()
                self.assertFalse(out["stale_lock_rejection"]["ok"])
                self.assertEqual(out["stale_lock_rejection"]["status_code"], "STALE_GENERATION_VERSION")
                self.assertEqual(
                    set(out["config_invalidation"]["invalidated_modules"]),
                    {"keel_block_inv_idx", "berth_slot_retriever", "drydock_audit_store"},
                )
                self.assertTrue(out["rollback"]["ok"])
                self.assertLess(out["batch_invariance_max_diff"], 1e-12)
                self.assertFalse(out["unwritable_ledger_fallback"]["ok"])
                self.assertEqual(out["unwritable_ledger_fallback"]["status_code"], "LEDGER_WRITE_DEGRADED")
            finally:
                disp.close()

    def test_cli_demo_and_degraded_exit_zero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = str(Path(td) / "cli.sqlite")
            ledger = str(Path(td) / "cli_ledger.json")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_demo = cli_main(["--db-path", db, "--ledger-path", ledger, "demo"])
                rc_deg = cli_main(["--db-path", db, "--ledger-path", ledger, "degraded"])
            self.assertEqual(rc_demo, 0)
            self.assertEqual(rc_deg, 0)

    def test_http_api_gateway_roundtrip_and_conflict_status(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            disp = DrydockDispatcher(
                db_path=Path(td) / "http.sqlite",
                ledger_path=Path(td) / "http_ledger.json",
            )
            server = DrydockAPIServer(("127.0.0.1", 0), disp)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(health["status"], "ok")

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/routes", timeout=3) as resp:
                    routes = json.loads(resp.read().decode("utf-8"))
                    self.assertGreaterEqual(len(routes["routes"]), 10)

                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/v1/pipeline/demo",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    demo_body = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(demo_body["mode"], "demo")

                stale_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/v1/generations/switch",
                    data=json.dumps({"new_gen_id": "gen-stale", "expected_version": 1}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(stale_req, timeout=3)
                self.assertEqual(ctx.exception.code, 409)
            finally:
                server.shutdown()
                server.server_close()
                disp.close()

    def test_cli_eval_subcommand(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(__file__).resolve().parents[1]
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "--db-path",
                        str(Path(td) / "ev.sqlite"),
                        "--ledger-path",
                        str(Path(td) / "ev.json"),
                        "eval",
                        "--input",
                        str(root / "sample_data" / "repair_eval_queries.json"),
                        "--k",
                        "3",
                    ]
                )
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["empty_pool_queries"], 1)

    def test_typhoon_rollback_restores_blocked_berth_in_search(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            disp = DrydockDispatcher(
                db_path=Path(td) / "rb.sqlite",
                ledger_path=Path(td) / "rb_ledger.json",
            )
            try:
                disp.run_demo()
                before = disp.search_and_rank(
                    {
                        "query_id": "Q-CHK",
                        "vessel_length_m": 290.0,
                        "vessel_beam_m": 44.0,
                        "draft_m": 12.0,
                        "keel_load_tpm": 165.0,
                        "required_crane_t": 260.0,
                        "required_shore_kv": 10.0,
                        "coating_humidity_limit": 65.0,
                        "tugs_needed": 3,
                        "desired_start_ts": 1765060000,
                        "desired_end_ts": 1765200000,
                        "work_tags": ["hull_blasting"],
                    }
                )
                self.assertIn("SLOT-1A-W49", before["recall"]["blocked_slots"])

                ptr = disp.gen_controller.current_pointer()
                rb = disp.rollback_generation(
                    target_gen_id="gen-20261206-0002",
                    expected_version=int(ptr["version"]),
                    typhoon_batch_id="TYPHOON-MANGKHUT-REV-20261206",
                )
                self.assertTrue(rb["ok"])
                after = disp.search_and_rank(
                    {
                        "query_id": "Q-CHK-AFTER",
                        "vessel_length_m": 290.0,
                        "vessel_beam_m": 44.0,
                        "draft_m": 12.0,
                        "keel_load_tpm": 165.0,
                        "required_crane_t": 260.0,
                        "required_shore_kv": 10.0,
                        "coating_humidity_limit": 65.0,
                        "tugs_needed": 3,
                        "desired_start_ts": 1765060000,
                        "desired_end_ts": 1765200000,
                        "work_tags": ["hull_blasting"],
                    }
                )
                self.assertNotIn("SLOT-1A-W49", after["recall"]["blocked_slots"])
            finally:
                disp.close()


if __name__ == "__main__":
    unittest.main()
