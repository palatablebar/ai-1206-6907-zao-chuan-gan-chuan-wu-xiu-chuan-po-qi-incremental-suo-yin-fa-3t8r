from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

from drydock_bay_index.berth_slot_retriever import BerthSlotRetriever, VesselQuerySpec
from drydock_bay_index.dispatch_board import (
    RecommendationBoard,
    build_recommendation_board,
    render_board_markdown,
    write_board_artifacts,
)
from drydock_bay_index.dock_delta_ingestor import DockDeltaIngestor
from drydock_bay_index.dock_eval_harness import DockEvalHarness
from drydock_bay_index.dock_gen_controller import DockGenController, compute_config_hash
from drydock_bay_index.dock_yield_ranker import (
    DEFAULT_COATING_WORK_TAGS,
    DockYieldRanker,
    PaddedYieldSample,
    RankingContext,
    compute_batch_yield_scores,
    compute_single_yield_score,
)
from drydock_bay_index.drydock_audit_store import DrydockAuditStore
from drydock_bay_index.keel_block_inv_idx import BaySpec, KeelBlockInvertedIndex
from drydock_bay_index.typhoon_delay_revoker import TyphoonDelayRevoker

from .sqlite_store import SQLiteGenerationStore

DEFAULT_BOARD_QUERY: dict[str, Any] = {
    "query_id": "Q-TYPHOON-REROUTE-BOARD",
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
    "top_k": 10,
}
# 台风改道回滚榜单的调度基准时刻（W49 增量流首个泊期开工锚点）。
DEFAULT_BOARD_REFERENCE_TS = 1765000000
DEFAULT_BOARD_URGENCY_HORIZON_S = 3 * 24 * 3600
DEFAULT_REVOCATION_BATCH_ID = "TYPHOON-MANGKHUT-REV-20261206"
# 台风改道只解除台风滞港通知；坞门检修限制仍有效。
DEFAULT_LIFT_NOTICE_IDS = ("REV-TYPHOON-01",)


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
            humidity_weight=float(self.policy.get("humidity_margin_weight", 0.35)),
            yield_weight=float(self.policy.get("yield_index_weight", 1.2)),
            urgency_boost=float(self.policy.get("urgency_boost", 2.5)),
            reference_ts=self.policy.get("board_reference_ts", DEFAULT_BOARD_REFERENCE_TS),
            urgency_horizon_s=float(
                self.policy.get("urgency_horizon_seconds", DEFAULT_BOARD_URGENCY_HORIZON_S)
            ),
            coating_tags=tuple(
                self.policy.get("coating_work_tags", DEFAULT_COATING_WORK_TAGS)
            ),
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

    @staticmethod
    def build_query_spec(query_payload: Mapping[str, Any]) -> VesselQuerySpec:
        return VesselQuerySpec(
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

    def build_ranking_context(
        self,
        query: VesselQuerySpec,
        reference_ts: int | float | None = None,
        urgency_horizon_s: float | None = None,
        coating_order: bool | None = None,
    ) -> RankingContext:
        ref = self.ranker.reference_ts if reference_ts is None else reference_ts
        horizon = (
            self.ranker.urgency_horizon_s if urgency_horizon_s is None else float(urgency_horizon_s)
        )
        return RankingContext.from_query(
            query,
            reference_ts=ref,
            urgency_horizon_s=horizon,
            coating_order=coating_order,
        )

    def search_and_rank(self, query_payload: Mapping[str, Any], include_blocked: bool = False) -> dict[str, Any]:
        q = self.build_query_spec(query_payload)
        reference_ts = query_payload.get("reference_ts")
        horizon = query_payload.get("urgency_horizon_s")
        context = self.build_ranking_context(
            q,
            reference_ts=reference_ts if reference_ts is not None else None,
            urgency_horizon_s=float(horizon) if horizon is not None else None,
            coating_order=query_payload.get("coating_order"),
        )
        recall_res = self.retriever.retrieve(q, include_blocked=include_blocked)
        rank_report = self.ranker.rank_candidates(q.query_id, recall_res.candidates, context=context)
        return {
            "query_context": {
                "reference_ts": context.reference_ts,
                "urgency_horizon_s": context.urgency_horizon_s,
                "urgency": round(context.urgency(), 6),
                "coating_order": context.is_coating(self.ranker.coating_tags),
            },
            "recall": recall_res.to_dict(),
            "ranking": rank_report.to_dict(),
        }

    def recommend_board(
        self,
        query_payload: Mapping[str, Any] | None = None,
        *,
        reference_ts: int | float | None = None,
        urgency_horizon_s: float | None = None,
        board_id: str = "BOARD-TYPHOON-REROUTE-20261206",
        scenario: str = "typhoon-track-shifted-post-rollback",
        rollback_status: str = "ROLLBACK_SUCCEEDED",
        target_generation_id: str | None = None,
        lifted_notice_ids: Sequence[str] = (),
        opened_slot_ids: Sequence[str] = (),
        cache_hit_on_requery: bool | None = None,
        include_blocked: bool = False,
    ) -> RecommendationBoard:
        """从泊期检索 + 紧迫度加权精排装配一份带回滚理由的调度推荐榜单。"""
        payload = dict(DEFAULT_BOARD_QUERY if query_payload is None else query_payload)
        if reference_ts is not None:
            payload["reference_ts"] = reference_ts
        if urgency_horizon_s is not None:
            payload["urgency_horizon_s"] = urgency_horizon_s
        q = self.build_query_spec(payload)
        context = self.build_ranking_context(
            q,
            reference_ts=payload.get("reference_ts"),
            urgency_horizon_s=(
                float(payload["urgency_horizon_s"])
                if payload.get("urgency_horizon_s") is not None
                else None
            ),
            coating_order=payload.get("coating_order"),
        )
        recall_res = self.retriever.retrieve(q, include_blocked=include_blocked)
        rank_report = self.ranker.rank_candidates(q.query_id, recall_res.candidates, context=context)
        ptr = self.gen_controller.current_pointer()
        active_restrictions = [t.to_dict() for t in self.revoker.active_tombstones()]
        return build_recommendation_board(
            board_id=board_id,
            query=q,
            recall_result=recall_res,
            rank_report=rank_report,
            ranker=self.ranker,
            context=context,
            generation_id=str(ptr["active_gen_id"]),
            generation_version=int(ptr["version"]),
            config_hash=str(ptr["config_hash"]),
            rollback_status=rollback_status,
            target_generation_id=target_generation_id,
            lifted_notice_ids=lifted_notice_ids,
            active_restrictions=active_restrictions,
            reference_ts=context.reference_ts,
            urgency_horizon_s=context.urgency_horizon_s,
            scenario=scenario,
            cache_hit_on_requery=cache_hit_on_requery,
            opened_slot_ids=opened_slot_ids,
        )

    # 语义化别名：调度侧“生成回滚后推荐榜单”的入口。
    def build_recommendation_board(self, *args: Any, **kwargs: Any) -> RecommendationBoard:
        return self.recommend_board(*args, **kwargs)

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
        lift_notice_ids: Sequence[str] | None = None,
        operator: str = "typhoon-duty-officer",
        reason: str = "typhoon delay rollback",
    ) -> dict[str, Any]:
        """回滚目标世代，并在世代回滚成功后解除相应防台撤单墓碑。

        顺序保证（关键一致性）：先执行 SQLite WAL 乐观锁世代回滚；若并发回滚/发布
        已推进版本导致本次回滚被拒（STALE_GENERATION_VERSION），则**不触碰**撤单
        墓碑——防台撤单限制继续生效，避免出现“世代回滚被拒、滞港限制却已解除”的
        半完成状态。世代回滚成功后，才按 ``lift_notice_ids``（选择性解除台风通知）
        或 ``typhoon_batch_id``（整批撤回）失效墓碑。
        """
        res = self.gen_controller.rollback_generation(
            target_gen_id=target_gen_id,
            expected_version=expected_version,
            affected_slots=(),
            operator=operator,
            reason=reason,
        )
        payload = res.to_dict()

        if not res.ok:
            payload["reverted_tombstones"] = []
            payload["typhoon_batch_rollback_applied"] = False
            payload["typhoon_revocation_preserved"] = True
            payload["active_typhoon_notice_ids"] = self.revoker.active_notice_ids()
            payload["note"] = (
                "generation rollback rejected under optimistic lock; "
                "typhoon revocation tombstones remain active"
            )
            return payload

        reverted_tombstones: list[str] = []
        if lift_notice_ids:
            reverted_tombstones = self.revoker.deactivate_notices(lift_notice_ids)
        elif typhoon_batch_id:
            reverted_tombstones = self.revoker.rollback_batch(typhoon_batch_id)

        if reverted_tombstones:
            ptr = self.gen_controller.current_pointer()
            voucher = self.audit_store.record_voucher(
                action="REVOKE",
                generation_id=str(ptr["active_gen_id"]),
                version=int(ptr["version"]),
                config_hash=self.gen_controller.config_hash,
                affected_slots=reverted_tombstones,
                operator=operator,
                reason=f"typhoon reroute lifts revocation notices: {','.join(reverted_tombstones)}",
            )
            persist = self.audit_store.persist_atomic()
            payload["revocation_lift_voucher_hash"] = voucher.voucher_hash
            payload["revocation_lift_persist_status"] = persist.status_code

        payload["reverted_tombstones"] = reverted_tombstones
        payload["typhoon_batch_rollback_applied"] = bool(reverted_tombstones)
        payload["typhoon_revocation_preserved"] = False
        payload["active_typhoon_notice_ids"] = self.revoker.active_notice_ids()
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

    def run_board_scenario(
        self,
        query_payload: Mapping[str, Any] | None = None,
        *,
        output_dir: str | Path | None = None,
        include_concurrency_drill: bool = True,
        reference_ts: int | float = DEFAULT_BOARD_REFERENCE_TS,
        urgency_horizon_s: float = DEFAULT_BOARD_URGENCY_HORIZON_S,
        target_generation_id: str = "gen-20261206-0002",
        revocation_batch_id: str = DEFAULT_REVOCATION_BATCH_ID,
        lift_notice_ids: Sequence[str] = DEFAULT_LIFT_NOTICE_IDS,
        write_artifacts: bool = True,
    ) -> dict[str, Any]:
        """完整复现“台风改道 → 并发回滚被拒但防台撤单仍生效 → 成功回滚 →
        旧召回失效 → 同一问单按目标世代档期与仍有效限制重排 → 输出推荐榜单”。

        供 CLI ``board`` 与 HTTP ``POST /api/v1/dispatch/board`` 调用；
        给定 ``output_dir`` 时额外原子写出 JSON/Markdown 榜单。
        """
        delta_doc = json.loads(
            (self.root / "sample_data" / "berth_delta_stream.json").read_text(encoding="utf-8")
        )
        typhoon_doc = json.loads(
            (self.root / "sample_data" / "typhoon_gate_notices.json").read_text(encoding="utf-8")
        )
        query = dict(DEFAULT_BOARD_QUERY if query_payload is None else query_payload)
        query.setdefault("query_id", "Q-TYPHOON-REROUTE-BOARD")
        query["reference_ts"] = reference_ts
        query["urgency_horizon_s"] = urgency_horizon_s

        # 1) 增量清洗、别名归一、建段合并并发布目标世代（W49 泊期档期）。
        ingest_out = self.ingest_deltas(
            raw_deltas=delta_doc["deltas"],
            alias_links=delta_doc["alias_links"],
            stream_batch_id=delta_doc["stream_batch_id"],
        )
        index_out = self.build_and_merge_index(
            generation_id=target_generation_id, segment_id="seg-w49-board"
        )
        ptr = self.gen_controller.current_pointer()
        publish_out = self.publish_generation(
            new_gen_id=target_generation_id,
            expected_version=int(ptr["version"]),
            reason="week-49 berth incremental publish for reroute board",
        )

        # 2) 台风/坞门检修撤单批次生效（DOCK-1A 台风滞港 + DOCK-3B/DOCK-2B 坞门检修）。
        revoke_out = self.apply_typhoon_revocation(
            notices=typhoon_doc["notices"],
            batch_id=str(typhoon_doc.get("revocation_batch_id", revocation_batch_id)),
        )

        # 3) 回滚前同一问单检索（预热召回缓存）：SLOT-1A-W49 被台风墓碑阻断。
        before = self.search_and_rank(query)
        before_blocked = dict(before["recall"]["blocked_slots"])
        before_order = [r["slot_id"] for r in before["ranking"]["ranked_candidates"]]

        drill: dict[str, Any] = {"performed": False}
        stale_rollback_out: dict[str, Any] | None = None
        if include_concurrency_drill:
            # 4a) 模拟并发的另一次世代回滚先拿到乐观锁，把版本推进一格。
            drill_ptr = self.gen_controller.current_pointer()
            drill_base_version = int(drill_ptr["version"])
            concurrent_win = self.gen_controller.rollback_generation(
                target_gen_id="gen-20261206-0001",
                expected_version=drill_base_version,
                operator="concurrent-duty-officer",
                reason="concurrent generation rollback wins optimistic lock",
            )
            # 4b) 调度侧携带旧版本号发起“回滚 + 整批撤单回滚”，并发回滚被拒。
            stale_rollback_out = self.rollback_generation(
                target_gen_id=target_generation_id,
                expected_version=drill_base_version,
                typhoon_batch_id=str(typhoon_doc.get("revocation_batch_id", revocation_batch_id)),
                operator="typhoon-duty-officer",
                reason="stale concurrent reroute rollback attempt",
            )
            # 被拒后同一问单重检索：防台撤单墓碑仍生效，SLOT-1A 依旧阻断。
            rejected_recheck = self.search_and_rank({**query, "query_id": query["query_id"]})
            drill = {
                "performed": True,
                "concurrent_winning_rollback_ok": bool(concurrent_win.ok),
                "concurrent_winning_version": int(concurrent_win.version),
                "rejected_rollback": {
                    "ok": stale_rollback_out["ok"],
                    "status_code": stale_rollback_out.get("status_code"),
                    "actual_version": stale_rollback_out.get("version"),
                    "typhoon_revocation_preserved": stale_rollback_out.get(
                        "typhoon_revocation_preserved"
                    ),
                    "reverted_tombstones": stale_rollback_out.get("reverted_tombstones"),
                    "active_typhoon_notice_ids": stale_rollback_out.get(
                        "active_typhoon_notice_ids"
                    ),
                },
                "slot_1a_still_blocked_after_rejection": (
                    "SLOT-1A-W49" in rejected_recheck["recall"]["blocked_slots"]
                ),
                "recheck_blocked_slots": dict(rejected_recheck["recall"]["blocked_slots"]),
            }

        # 5) 基于最新版本执行成功回滚：世代指针回到目标世代，仅解除台风改道通知，
        #    坞门检修等仍有效防台限制保留；控制器已强制清空旧召回/倒排缓存。
        current_ptr = self.gen_controller.current_pointer()
        success_rollback = self.rollback_generation(
            target_gen_id=target_generation_id,
            expected_version=int(current_ptr["version"]),
            lift_notice_ids=list(lift_notice_ids),
            operator="typhoon-duty-officer",
            reason="typhoon track shifted east; lift KROSA DOCK-1A notice; gate overhaul stays",
        )

        # 6) 同一问单重排：第一次检索必须 cache_hit=False（旧召回已失效），
        #    第二次命中新缓存；榜单只依据目标世代档期与仍 active 的防台限制。
        q = self.build_query_spec(query)
        context = self.build_ranking_context(
            q,
            reference_ts=reference_ts,
            urgency_horizon_s=urgency_horizon_s,
        )
        requery_first = self.retriever.retrieve(q)
        rank_report = self.ranker.rank_candidates(q.query_id, requery_first.candidates, context=context)
        requery_second = self.retriever.retrieve(q)
        ptr_after = self.gen_controller.current_pointer()
        active_restrictions = [t.to_dict() for t in self.revoker.active_tombstones()]
        board = build_recommendation_board(
            board_id="BOARD-TYPHOON-REROUTE-20261206",
            query=q,
            recall_result=requery_first,
            rank_report=rank_report,
            ranker=self.ranker,
            context=context,
            generation_id=str(ptr_after["active_gen_id"]),
            generation_version=int(ptr_after["version"]),
            config_hash=str(ptr_after["config_hash"]),
            rollback_status="GENERATION_ROLLED_BACK",
            target_generation_id=target_generation_id,
            lifted_notice_ids=tuple(lift_notice_ids),
            active_restrictions=active_restrictions,
            reference_ts=reference_ts,
            urgency_horizon_s=urgency_horizon_s,
            scenario="typhoon-track-shifted-post-rollback",
            cache_hit_on_requery=bool(requery_first.cache_hit),
            opened_slot_ids=("SLOT-1A-W49",),
        )

        artifacts: dict[str, str] = {}
        markdown = render_board_markdown(board)
        if write_artifacts and output_dir is not None:
            artifacts = write_board_artifacts(board, output_dir)

        result = {
            "mode": "board",
            "ingest_summary": ingest_out["summary"],
            "index": index_out,
            "publish": {
                "ok": publish_out["ok"],
                "generation_id": publish_out["generation_id"],
                "version": publish_out["version"],
                "config_hash": publish_out["config_hash"],
            },
            "typhoon_revocation": {
                "batch_id": revoke_out["batch_id"],
                "applied_count": revoke_out["applied_count"],
                "applied_notice_ids": [t["notice_id"] for t in revoke_out["applied_tombstones"]],
            },
            "before_rollback": {
                "order": before_order,
                "blocked_slots": before_blocked,
                "query_context": before.get("query_context"),
            },
            "concurrency_drill": drill,
            "successful_rollback": success_rollback,
            "cache_proof": {
                "first_post_rollback_cache_hit": bool(requery_first.cache_hit),
                "second_same_query_cache_hit": bool(requery_second.cache_hit),
                "retriever_epoch": self.retriever.generation_epoch,
            },
            "active_restrictions": active_restrictions,
            "board": board.to_dict(),
            "board_markdown": markdown,
            "artifacts": artifacts,
            "audit_ledger": self.audit_store.ledger_summary(),
            "sqlite_degraded": self.store.degraded_mode,
        }

        if write_artifacts and output_dir is not None:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            scenario_path = out_dir / "dispatch_recommendation_board_scenario.json"
            scenario_tmp = scenario_path.with_name(f".{scenario_path.name}.tmp")
            scenario_tmp.write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            scenario_tmp.replace(scenario_path)
            result["scenario_artifact"] = str(scenario_path)

        return result
