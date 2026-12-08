from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

from drydock_bay_index.berth_slot_retriever import BerthSlotRetriever, VesselQuerySpec
from drydock_bay_index.dock_delta_ingestor import DockDeltaIngestor
from drydock_bay_index.dock_eval_harness import DockEvalHarness
from drydock_bay_index.dock_gen_controller import DockGenController, compute_config_hash
from drydock_bay_index.dock_yield_ranker import (
    DockYieldRanker,
    PaddedYieldSample,
    compute_batch_yield_scores,
    compute_single_yield_score,
)
from drydock_bay_index.drydock_audit_store import DrydockAuditStore
from drydock_bay_index.keel_block_inv_idx import BaySpec, KeelBlockInvertedIndex
from drydock_bay_index.typhoon_delay_revoker import TyphoonDelayRevoker

from .sqlite_store import SQLiteGenerationStore


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


class DrydockDispatcher:
    """干船坞修船泊期检索与世代回滚顶层编排器，串联八个独立业务子包。"""

    def __init__(
        self,
        policy_path: str | Path | None = None,
        seed_path: str | Path | None = None,
        db_path: str | Path | None = None,
        ledger_path: str | Path | None = None,
    ) -> None:
        root = _default_project_root()
        resolved_policy = Path(policy_path) if policy_path else Path(
            os.environ.get("DRYDOCK_POLICY_PATH", str(root / "configs" / "drydock_policy.json"))
        )
        resolved_seed = Path(seed_path) if seed_path else Path(
            os.environ.get("DRYDOCK_SEED_PATH", str(root / "configs" / "dock_seed.json"))
        )
        resolved_db = Path(db_path) if db_path else Path(
            os.environ.get("DRYDOCK_DB_PATH", "/tmp/drydock_bay_index.sqlite")
        )
        resolved_ledger = Path(ledger_path) if ledger_path else Path(
            os.environ.get("DRYDOCK_LEDGER_PATH", "/tmp/drydock_audit_ledger.json")
        )

        self.root = root
        self.policy = json.loads(resolved_policy.read_text(encoding="utf-8"))
        self.seed = json.loads(resolved_seed.read_text(encoding="utf-8"))
        self.bay_specs = [BaySpec.from_dict(b) for b in self.seed.get("bays", [])]
        initial_cfg_hash = compute_config_hash(self.policy, self.seed.get("bays", []))

        self.store = SQLiteGenerationStore(resolved_db)
        self.ingestor = DockDeltaIngestor(
            max_vessel_draft_m=float(self.policy.get("max_vessel_draft_m", 24.0)),
            max_keel_load_tpm=float(self.policy.get("max_keel_load_ton_per_m", 280.0)),
        )
        self.index = KeelBlockInvertedIndex(
            bay_specs=self.bay_specs,
            draft_buckets_m=self.policy.get("draft_buckets_m", [6.0, 9.5, 13.0, 17.5, 22.0]),
            config_hash=initial_cfg_hash,
        )
        self.revoker = TyphoonDelayRevoker()
        weights = self.policy.get("route_weights", {})
        self.retriever = BerthSlotRetriever(
            index=self.index,
            revoker=self.revoker,
            rrf_k=float(self.policy.get("rrf_k", 60.0)),
            w_rule=float(weights.get("rule_inv_idx", 0.62)),
            w_condition=float(weights.get("condition_match", 0.38)),
            min_propensity=float(self.policy.get("ips_min_propensity", 0.15)),
            config_hash=initial_cfg_hash,
        )
        self.ranker = DockYieldRanker(
            temperature=float(self.policy.get("softmax_temperature", 1.25)),
            typhoon_risk_penalty=float(self.policy.get("typhoon_risk_penalty", 0.35)),
        )
        self.audit_store = DrydockAuditStore(
            ledger_path=resolved_ledger,
            config_hash=initial_cfg_hash,
        )
        self.gen_controller = DockGenController(
            store=self.store,
            index_service=self.index,
            retriever_service=self.retriever,
            audit_store=self.audit_store,
            initial_policy={**self.policy, "initial_generation": self.seed.get("initial_generation", "gen-init")},
            seed_bays=self.seed.get("bays", []),
        )
        self.evaluator = DockEvalHarness(default_k=int(self.policy.get("eval_top_k", 5)))

    def close(self) -> None:
        self.store.close()

    def ingest_deltas(
        self,
        raw_deltas: Sequence[dict[str, Any]],
        alias_links: Sequence[Sequence[str]] = (),
        stream_batch_id: str = "stream-batch",
    ) -> dict[str, Any]:
        report = self.ingestor.ingest_batch(
            raw_deltas=raw_deltas,
            alias_links=alias_links,
            stream_batch_id=stream_batch_id,
        )
        return {
            "summary": report.summary(),
            "accepted": [r.to_dict() for r in report.accepted],
            "quarantined": [q.to_dict() for q in report.quarantined],
            "duplicate_events": [list(ev) for ev in report.duplicate_events],
        }

    def build_and_merge_index(self, generation_id: str, segment_id: str = "seg-main") -> dict[str, Any]:
        active = self.ingestor.active_records()
        segment = self.index.build_segment(active, segment_id=segment_id, generation_id=generation_id)
        merge_report = self.index.merge_segments(generation_id=generation_id)
        return {
            "segment_id": segment.segment_id,
            "generation_id": generation_id,
            "config_hash": self.index.config_hash,
            "live_slots": merge_report.live_slots,
            "purged_tombstones": merge_report.purged_tombstones,
            "term_count": merge_report.term_count,
        }

    def apply_typhoon_revocation(
        self,
        notices: Sequence[dict[str, Any]],
        batch_id: str = "rev-batch",
    ) -> dict[str, Any]:
        res = self.revoker.apply_revocation_batch(notices=notices, batch_id=batch_id)
        ptr = self.gen_controller.current_pointer()
        affected = [t.slot_id or t.bay_id for t in res.applied_tombstones]
        voucher = self.audit_store.record_voucher(
            action="REVOKE",
            generation_id=str(ptr["active_gen_id"]),
            version=int(ptr["version"]),
            config_hash=self.gen_controller.config_hash,
            affected_slots=affected,
            operator="typhoon-watch",
            reason=f"revocation batch {batch_id}",
        )
        persist = self.audit_store.persist_atomic()
        return {
            "batch_id": batch_id,
            "applied_count": len(res.applied_tombstones),
            "rejected_count": len(res.rejected_notices),
            "applied_tombstones": [t.to_dict() for t in res.applied_tombstones],
            "voucher_hash": voucher.voucher_hash,
            "persist_status": persist.status_code,
        }

    def search_and_rank(self, query_payload: Mapping[str, Any], include_blocked: bool = False) -> dict[str, Any]:
        q = VesselQuerySpec(
            query_id=str(query_payload.get("query_id", "Q-SEARCH")),
            vessel_length_m=float(query_payload.get("vessel_length_m", 280.0)),
            vessel_beam_m=float(query_payload.get("vessel_beam_m", 44.0)),
            draft_m=float(query_payload.get("draft_m", 11.5)),
            keel_load_tpm=float(query_payload.get("keel_load_tpm", 150.0)),
            required_crane_t=float(query_payload.get("required_crane_t", 200.0)),
            required_shore_kv=float(query_payload.get("required_shore_kv", 6.6)),
            coating_humidity_limit=float(query_payload.get("coating_humidity_limit", 72.0)),
            tugs_needed=int(query_payload.get("tugs_needed", 3)),
            desired_start_ts=int(query_payload.get("desired_start_ts", 1765000000)),
            desired_end_ts=int(query_payload.get("desired_end_ts", 1765300000)),
            work_tags=tuple(str(t) for t in query_payload.get("work_tags", [])),
            top_k=int(query_payload.get("top_k", 5)),
        )
        recall_res = self.retriever.retrieve(q, include_blocked=include_blocked)
        rank_report = self.ranker.rank_candidates(q.query_id, recall_res.candidates)
        return {
            "recall": recall_res.to_dict(),
            "ranking": rank_report.to_dict(),
        }

    def publish_generation(
        self,
        new_gen_id: str,
        expected_version: int,
        operator: str = "dock-scheduler",
        reason: str = "scheduled generation publish",
        updated_policy: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        snapshot = [slot.to_dict() for slot in self.index.active_slots()]
        affected = [slot.slot_id for slot in self.index.active_slots()]
        res = self.gen_controller.switch_generation(
            new_gen_id=new_gen_id,
            expected_version=expected_version,
            affected_slots=affected,
            slot_snapshot=snapshot,
            operator=operator,
            reason=reason,
            updated_policy=updated_policy,
        )
        return res.to_dict()

    def rollback_generation(
        self,
        target_gen_id: str,
        expected_version: int,
        typhoon_batch_id: str | None = None,
        operator: str = "typhoon-duty-officer",
        reason: str = "typhoon delay rollback",
    ) -> dict[str, Any]:
        reverted_tombstones = self.revoker.rollback_batch(typhoon_batch_id) if typhoon_batch_id else []
        res = self.gen_controller.rollback_generation(
            target_gen_id=target_gen_id,
            expected_version=expected_version,
            affected_slots=reverted_tombstones,
            operator=operator,
            reason=reason,
        )
        payload = res.to_dict()
        payload["reverted_tombstones"] = reverted_tombstones
        return payload

    def run_eval_suite(self, queries: Sequence[dict[str, Any]], k: int = 3, suite_name: str = "offline-eval") -> dict[str, Any]:
        report = self.evaluator.evaluate_suite(queries, k=k, eval_suite=suite_name)
        return report.to_dict()

    def run_demo(self) -> dict[str, Any]:
        """加载本地真实样本，跑通增量清洗、建段、台风撤单、召回精排、世代发布/回滚与评测。"""
        delta_doc = json.loads((self.root / "sample_data" / "berth_delta_stream.json").read_text(encoding="utf-8"))
        typhoon_doc = json.loads((self.root / "sample_data" / "typhoon_gate_notices.json").read_text(encoding="utf-8"))
        eval_doc = json.loads((self.root / "sample_data" / "repair_eval_queries.json").read_text(encoding="utf-8"))

        ingest_out = self.ingest_deltas(
            raw_deltas=delta_doc["deltas"],
            alias_links=delta_doc["alias_links"],
            stream_batch_id=delta_doc["stream_batch_id"],
        )
        index_out = self.build_and_merge_index(generation_id="gen-20261206-0002", segment_id="seg-w49")

        ptr_before = self.gen_controller.current_pointer()
        publish_out = self.publish_generation(
            new_gen_id="gen-20261206-0002",
            expected_version=int(ptr_before["version"]),
            reason="week-49 berth incremental publish",
        )

        revoke_out = self.apply_typhoon_revocation(
            notices=typhoon_doc["notices"],
            batch_id=typhoon_doc["revocation_batch_id"],
        )

        search_out = self.search_and_rank(
            {
                "query_id": "Q-DEMO-VESSEL",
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
                "work_tags": ["hull_blasting", "rudder_alignment"],
                "top_k": 5,
            }
        )

        eval_out = self.run_eval_suite(
            queries=eval_doc["queries"],
            k=int(eval_doc.get("k", 3)),
            suite_name=str(eval_doc.get("eval_suite", "drydock-demo")),
        )
        ledger_out = self.audit_store.ledger_summary()
        return {
            "mode": "demo",
            "ingest": ingest_out["summary"],
            "quarantined_reasons": [q["reason_code"] for q in ingest_out["quarantined"]],
            "index": index_out,
            "publish": publish_out,
            "typhoon_revocation": revoke_out,
            "search_and_rank": search_out,
            "eval": eval_out,
            "audit_ledger": ledger_out,
            "degraded_sqlite": self.store.degraded_mode,
        }

    def run_degraded_demo(self) -> dict[str, Any]:
        """演示陈旧乐观锁拦截、配置变更级联失效、批不变性精排验证与不可写路径降级。"""
        base = self.run_demo()
        ptr = self.gen_controller.current_pointer()
        stale_attempt = self.publish_generation(
            new_gen_id="gen-stale-attempt",
            expected_version=max(1, int(ptr["version"]) - 1),
            reason="stale concurrent submission",
        )
        new_hash, invalidated = self.gen_controller.propagate_config_update(
            {"rrf_k": 45.0, "softmax_temperature": 1.1},
            operator="typhoon-control",
        )
        rollback_out = self.rollback_generation(
            target_gen_id="gen-20261206-0002",
            expected_version=int(self.gen_controller.current_pointer()["version"]),
            typhoon_batch_id="TYPHOON-MANGKHUT-REV-20261206",
            reason="typhoon track shifted east, reopen dock-1a",
        )

        s1 = PaddedYieldSample("V-SHORT", ((0.9, 0.8, 0.7, 0.6), (0.85, 0.75, 0.65, 0.55)))
        s2 = PaddedYieldSample(
            "V-LONG",
            (
                (0.7, 0.6, 0.5, 0.4),
                (0.8, 0.7, 0.6, 0.5),
                (0.9, 0.85, 0.75, 0.65),
                (0.95, 0.9, 0.8, 0.7),
            ),
        )
        single_s1 = compute_single_yield_score(s1, temperature=1.1)
        batched = compute_batch_yield_scores([s1, s2], temperature=1.1)
        batch_diff = abs(single_s1.calibrated_score - batched[0].calibrated_score)

        with tempfile.TemporaryDirectory() as tmp_dir:
            blocker = Path(tmp_dir) / "readonly_blocker"
            blocker.write_text("file-blocker", encoding="utf-8")
            degraded_persist = self.audit_store.persist_atomic(blocker / "ledger.json")

        return {
            "mode": "degraded",
            "baseline_ingest": base["ingest"],
            "stale_lock_rejection": stale_attempt,
            "config_invalidation": {"new_config_hash": new_hash, "invalidated_modules": invalidated},
            "rollback": rollback_out,
            "batch_invariance_max_diff": batch_diff,
            "unwritable_ledger_fallback": {
                "ok": degraded_persist.ok,
                "status_code": degraded_persist.status_code,
            },
        }
