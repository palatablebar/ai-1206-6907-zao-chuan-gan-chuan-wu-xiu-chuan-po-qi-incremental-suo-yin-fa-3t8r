"""台风改道回滚推荐榜单、湿度敏感度、并发回滚冲突与缓存失效的回归测试。

对应任务约定：
- 只改变湿度余量也必须改变涂装单的精排得分；
- 按开工紧迫程度权衡高收益泊位产值与湿度余量，榜单写明理由；
- 并发回滚被乐观锁拒绝时，防台撤单墓碑仍须生效；
- 回滚成功后旧召回缓存失效，同一问单只按目标世代档期与仍有效限制重排。
"""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

from drydock_bay_index.berth_slot_retriever import (
    BerthRecallCandidate,
    BerthSlotRetriever,
    VesselQuerySpec,
)
from drydock_bay_index.cli import main as cli_main
from drydock_bay_index.dispatch_board import (
    normalize_humidity_score,
    recommendation_composite_score,
    tradeoff_weights,
)
from drydock_bay_index.dispatcher import DrydockDispatcher
from drydock_bay_index.dock_gen_controller import DockGenController
from drydock_bay_index.dock_yield_ranker import (
    DockYieldRanker,
    RankingContext,
)
from drydock_bay_index.drydock_audit_store import DrydockAuditStore
from drydock_bay_index.keel_block_inv_idx import BaySpec, KeelBlockInvertedIndex
from drydock_bay_index.sqlite_store import SQLiteGenerationStore
from drydock_bay_index.typhoon_delay_revoker import TyphoonDelayRevoker

SAMPLE_BATCH = "TYPHOON-MANGKHUT-REV-20261206"


def _candidate(
    slot_id: str,
    *,
    humidity_headroom: float = 5.0,
    yield_index: float = 75.0,
    typhoon_blocked: bool = False,
    rrf: float = 0.02,
    tag_ratio: float = 0.5,
) -> BerthRecallCandidate:
    """构造除显式字段外全部相同的候选，便于隔离湿度余量的单变量影响。"""
    return BerthRecallCandidate(
        slot_id,
        "DOCK-1A",
        "IMO-1",
        1000,
        2000,
        8.0,
        0.8,
        1,
        1,
        1.0,
        rrf,
        2.0,
        20.0,
        50.0,
        humidity_headroom,
        tag_ratio,
        typhoon_blocked=typhoon_blocked,
        yield_index=yield_index,
    )


def _coating_context(urgency: float | None = None, *, start: int = 1000, ref: int = 1000,
                     horizon: float = 10000.0) -> RankingContext:
    if urgency is not None:
        # 通过 start/ref/horizon 反推紧迫度：u = 1 - (start-ref)/horizon
        start = int(ref + (1.0 - urgency) * horizon)
    return RankingContext(
        query_id="Q-COAT",
        order_start_ts=start,
        reference_ts=ref,
        urgency_horizon_s=horizon,
        work_tags=("hull_blasting",),
    )


class TestHumiditySensitivity(unittest.TestCase):
    def test_humidity_headroom_alone_changes_logit_without_context(self) -> None:
        ranker = DockYieldRanker()
        low = _candidate("SLOT-LOW", humidity_headroom=2.0)
        high = _candidate("SLOT-HIGH", humidity_headroom=9.0)
        score_low = ranker.candidate_logit(low)
        score_high = ranker.candidate_logit(high)
        self.assertGreater(score_high, score_low)
        # 无上下文时基础湿度系数 0.35 / RH 百分点。
        self.assertAlmostEqual(score_high - score_low, 0.35 * 7.0, places=9)

    def test_humidity_alone_changes_rank_order_for_coating_query(self) -> None:
        ranker = DockYieldRanker()
        ctx = _coating_context(urgency=1.0)
        low = _candidate("SLOT-LOW-HUM", humidity_headroom=2.0)
        high = _candidate("SLOT-HIGH-HUM", humidity_headroom=8.0)
        report = ranker.rank_candidates("Q-COAT", [low, high], context=ctx)
        self.assertEqual([r.slot_id for r in report.ranked_candidates], ["SLOT-HIGH-HUM", "SLOT-LOW-HUM"])
        self.assertGreater(
            report.ranked_candidates[0].raw_logit,
            report.ranked_candidates[1].raw_logit,
        )
        # 组件明细中必须能看到湿度项。
        comp = report.ranked_candidates[0].score_components
        self.assertGreater(comp["humidity_margin_term"], 0.0)
        self.assertGreater(comp["humidity_coefficient"], ranker.humidity_weight)

    def test_urgency_amplifies_humidity_sensitivity_for_coating(self) -> None:
        ranker = DockYieldRanker()
        cand_low = _candidate("S", humidity_headroom=0.0)
        cand_high = _candidate("S", humidity_headroom=10.0)

        def gap(ctx: RankingContext | None) -> float:
            return ranker.candidate_logit(cand_high, ctx) - ranker.candidate_logit(cand_low, ctx)

        bare_gap = gap(None)
        far_gap = gap(_coating_context(urgency=0.0))
        urgent_gap = gap(_coating_context(urgency=1.0))
        self.assertGreater(urgent_gap, far_gap)
        self.assertGreater(far_gap, 0.0)
        self.assertGreater(bare_gap, 0.0)
        # u=1 涂装系数 = 基础 * (1 + boost) = 0.35*3.5 = 1.225。
        self.assertAlmostEqual(urgent_gap, 1.225 * 10.0, places=9)

    def test_non_coating_order_uses_smaller_humidity_coefficient(self) -> None:
        ranker = DockYieldRanker()
        coating_ctx = RankingContext(
            query_id="Q1", order_start_ts=1000, reference_ts=1000,
            work_tags=("hull_blasting",),
        )
        plain_ctx = RankingContext(
            query_id="Q2", order_start_ts=1000, reference_ts=1000,
            work_tags=("bow_thruster", "ballast_valve"),
        )
        self.assertGreater(
            ranker.effective_humidity_coefficient(coating_ctx),
            ranker.effective_humidity_coefficient(plain_ctx),
        )

    def test_board_tradeoff_weights_shift_with_urgency(self) -> None:
        w_h_urgent, w_y_urgent = tradeoff_weights(0.77, True)
        w_h_far, w_y_far = tradeoff_weights(0.0, True)
        self.assertGreater(w_h_urgent, w_h_far)
        self.assertAlmostEqual(w_h_urgent + w_y_urgent, 1.0, places=9)
        self.assertAlmostEqual(w_h_far, 0.15, places=9)
        self.assertEqual(tradeoff_weights(0.9, False), (0.10, 0.90))

        # 样本对比：DOCK-1A 湿度余量 +10/产值 74.9；DOCK-3A +7/产值 85.6。
        y_hum_rich = 74.89 / 100.0
        y_high_yield = 85.61 / 100.0
        h_hum_rich = normalize_humidity_score(10.0)
        h_high_yield = normalize_humidity_score(7.0)
        score_urgent_a, _, _ = recommendation_composite_score(y_hum_rich, h_hum_rich, 0.768, True)
        score_urgent_b, _, _ = recommendation_composite_score(y_high_yield, h_high_yield, 0.768, True)
        score_far_a, _, _ = recommendation_composite_score(y_hum_rich, h_hum_rich, 0.0, True)
        score_far_b, _, _ = recommendation_composite_score(y_high_yield, h_high_yield, 0.0, True)
        self.assertGreater(score_urgent_a, score_urgent_b)
        self.assertGreater(score_far_b, score_far_a)


class TestConcurrentRollbackConflictPreservesRevocation(unittest.TestCase):
    def _dispatcher(self, td: Path) -> DrydockDispatcher:
        return DrydockDispatcher(
            db_path=td / "conflict.sqlite",
            ledger_path=td / "conflict-ledger.json",
        )

    def test_stale_coupled_rollback_rejected_but_typhoon_tombstones_stay_active(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            disp = self._dispatcher(Path(td))
            try:
                disp.run_demo()
                version_after_demo = int(disp.gen_controller.current_pointer()["version"])
                self.assertEqual(version_after_demo, 2)
                self.assertEqual(
                    sorted(disp.revoker.active_notice_ids()),
                    ["REV-GATE-02", "REV-GATE-ADJACENT", "REV-TYPHOON-01"],
                )

                # 并发的另一次世代回滚先抢到乐观锁，版本 2 -> 3。
                concurrent = disp.gen_controller.rollback_generation(
                    target_gen_id="gen-20261206-0001",
                    expected_version=version_after_demo,
                    operator="concurrent-officer",
                    reason="concurrent rollback wins",
                )
                self.assertTrue(concurrent.ok)
                self.assertEqual(concurrent.version, version_after_demo + 1)

                # 调度侧用旧版本发起“世代回滚 + 整批防台撤单回滚”，必须被拒。
                rejected = disp.rollback_generation(
                    target_gen_id="gen-20261206-0002",
                    expected_version=version_after_demo,
                    typhoon_batch_id=SAMPLE_BATCH,
                    reason="stale reroute rollback",
                )
                self.assertFalse(rejected["ok"])
                self.assertEqual(rejected["status_code"], "STALE_GENERATION_VERSION")
                self.assertEqual(rejected["version"], version_after_demo + 1)
                self.assertTrue(rejected["typhoon_revocation_preserved"])
                self.assertEqual(rejected["reverted_tombstones"], [])

                # 防台撤单仍须生效：三块墓碑全部 active，DOCK-1A 仍被阻断。
                self.assertEqual(
                    sorted(disp.revoker.active_notice_ids()),
                    ["REV-GATE-02", "REV-GATE-ADJACENT", "REV-TYPHOON-01"],
                )
                check = disp.search_and_rank(
                    {
                        "query_id": "Q-AFTER-REJECTED",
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
                self.assertIn("SLOT-1A-W49", check["recall"]["blocked_slots"])
                self.assertIn(
                    "REV-TYPHOON-01",
                    check["recall"]["blocked_slots"]["SLOT-1A-W49"][0],
                )
            finally:
                disp.close()


class TestRollbackInvalidatesRecallAndReRanksByActiveRestrictions(unittest.TestCase):
    def _build_controller_fixture(self, td: Path):
        bays = [
            BaySpec("DOCK-1A", "DOCK-1", 320.0, 54.0, 13.5, 195.0, 350.0, 10.0, 75.0, 4, 1),
            BaySpec("DOCK-2A", "DOCK-2", 395.0, 66.0, 18.2, 255.0, 600.0, 10.0, 68.0, 6, 2),
        ]
        store = SQLiteGenerationStore(td / "gen.sqlite")
        index = KeelBlockInvertedIndex(bays)
        revoker = TyphoonDelayRevoker()
        retriever = BerthSlotRetriever(index=index, revoker=revoker)
        audit = DrydockAuditStore(ledger_path=td / "audit.json")
        policy = {
            "policy_id": "board-test-policy",
            "initial_generation": "gen-0001",
            "rrf_k": 60.0,
            "route_weights": {"rule_inv_idx": 0.62, "condition_match": 0.38},
            "draft_buckets_m": [6.0, 9.5, 13.0, 17.5, 22.0],
            "softmax_temperature": 1.25,
        }
        controller = DockGenController(
            store=store,
            index_service=index,
            retriever_service=retriever,
            audit_store=audit,
            initial_policy=policy,
            seed_bays=[{"bay_id": "DOCK-1A"}, {"bay_id": "DOCK-2A"}],
        )
        index.invalidate_by_config_hash(controller.config_hash)
        retriever.invalidate_by_config_hash(controller.config_hash)

        from drydock_bay_index.dock_delta_ingestor import BerthDeltaRecord

        records = [
            BerthDeltaRecord(
                delta_id="D1", event_seq=1, op="UPSERT", bay_id="DOCK-1A", slot_id="SLOT-1A",
                canonical_vessel_id="IMO-1", raw_vessel_alias="V1",
                vessel_length_m=290.0, vessel_beam_m=44.0, draft_m=12.0, keel_load_tpm=165.0,
                required_crane_t=260.0, required_shore_kv=10.0, coating_humidity_limit=65.0,
                tugs_needed=3, start_ts=1000, end_ts=3000,
                work_tags=("hull_blasting",), exposure_pos=1, propensity=0.9,
            ),
            BerthDeltaRecord(
                delta_id="D2", event_seq=2, op="UPSERT", bay_id="DOCK-2A", slot_id="SLOT-2A",
                canonical_vessel_id="IMO-2", raw_vessel_alias="V2",
                vessel_length_m=340.0, vessel_beam_m=56.0, draft_m=16.0, keel_load_tpm=220.0,
                required_crane_t=480.0, required_shore_kv=10.0, coating_humidity_limit=65.0,
                tugs_needed=5, start_ts=1000, end_ts=3000,
                work_tags=("hull_blasting",), exposure_pos=2, propensity=0.7,
            ),
        ]
        index.build_segment(records, segment_id="seg-1", generation_id="gen-0002")
        index.merge_segments("gen-0002")
        controller.switch_generation(
            "gen-0002", expected_version=1, slot_snapshot=[{"slot_id": "SLOT-1A"}],
            reason="publish target generation",
        )
        return store, index, revoker, retriever, controller

    def test_same_query_cache_invalidated_on_rollback_and_only_active_restrictions_apply(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store, _, revoker, retriever, controller = self._build_controller_fixture(Path(td))
            q = VesselQuerySpec(
                query_id="Q-SAME", vessel_length_m=290.0, vessel_beam_m=44.0, draft_m=12.0,
                keel_load_tpm=165.0, required_crane_t=260.0, required_shore_kv=10.0,
                coating_humidity_limit=65.0, tugs_needed=3,
                desired_start_ts=1200, desired_end_ts=2800,
                work_tags=("hull_blasting",), top_k=10,
            )
            # 两路防台限制：台风挡 DOCK-1A/SLOT-1A；坞门检修 bay-wide 挡 DOCK-2A。
            revoker.apply_revocation_batch(
                [
                    {"notice_id": "TY-1A", "reason": "typhoon_delay", "bay_id": "DOCK-1A",
                     "slot_id": "SLOT-1A", "start_ts": 1100, "end_ts": 2000},
                ],
                batch_id="B-TYPHOON",
            )
            revoker.apply_revocation_batch(
                [
                    {"notice_id": "GATE-2A", "reason": "gate_overhaul", "bay_id": "DOCK-2A",
                     "slot_id": "", "start_ts": 1500, "end_ts": 2500},
                ],
                batch_id="B-GATE",
            )

            first = retriever.retrieve(q)
            self.assertFalse(first.cache_hit)
            second = retriever.retrieve(q)
            self.assertTrue(second.cache_hit)
            self.assertIn("SLOT-1A", second.blocked_slots)
            self.assertIn("SLOT-2A", second.blocked_slots)
            self.assertEqual([c.slot_id for c in second.candidates], [])

            # 成功回滚到初始世代（config_hash 相同，模拟同指纹世代回指）。
            rb = controller.rollback_generation(
                "gen-0001", expected_version=2, affected_slots=(),
                reason="typhoon reroute generation rollback",
            )
            self.assertTrue(rb.ok)
            self.assertEqual(rb.status_code, "GENERATION_ROLLED_BACK")
            self.assertIn("berth_slot_retriever", rb.invalidated_modules)
            self.assertEqual(retriever.generation_epoch, "gen-0001@3")

            # 回滚后同一问单必须 cache miss（旧召回已失效）。
            after_rb = retriever.retrieve(q)
            self.assertFalse(after_rb.cache_hit)

            # 台风改道：只解除 B-TYPHOON；坞门检修 B-GATE 仍有效。
            lifted = revoker.rollback_batch("B-TYPHOON")
            self.assertEqual(lifted, ["TY-1A"])
            self.assertEqual(revoker.active_notice_ids(), ["GATE-2A"])

            re_ranked = retriever.retrieve(q)
            self.assertFalse(re_ranked.cache_hit)  # 墓碑变化后首次重算
            candidate_ids = [c.slot_id for c in re_ranked.candidates]
            self.assertIn("SLOT-1A", candidate_ids)
            self.assertNotIn("SLOT-2A", candidate_ids)
            self.assertIn("SLOT-2A", re_ranked.blocked_slots)
            self.assertTrue(any("GATE-2A" in r for r in re_ranked.blocked_slots["SLOT-2A"]))

            cached_again = retriever.retrieve(q)
            self.assertTrue(cached_again.cache_hit)
            store.close()


class TestBoardScenarioEndToEnd(unittest.TestCase):
    def test_board_scenario_produces_reasons_and_correct_choice(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            disp = DrydockDispatcher(
                db_path=td_path / "board.sqlite",
                ledger_path=td_path / "board-ledger.json",
            )
            try:
                out = disp.run_board_scenario(output_dir=td_path / "reports")
                self.assertEqual(out["mode"], "board")

                drill = out["concurrency_drill"]
                self.assertTrue(drill["performed"])
                self.assertFalse(drill["rejected_rollback"]["ok"])
                self.assertEqual(
                    drill["rejected_rollback"]["status_code"], "STALE_GENERATION_VERSION"
                )
                self.assertTrue(drill["rejected_rollback"]["typhoon_revocation_preserved"])
                self.assertTrue(drill["slot_1a_still_blocked_after_rejection"])

                rb = out["successful_rollback"]
                self.assertTrue(rb["ok"])
                self.assertEqual(rb["reverted_tombstones"], ["REV-TYPHOON-01"])
                active_ids = [t["notice_id"] for t in out["active_restrictions"]]
                self.assertIn("REV-GATE-02", active_ids)
                self.assertIn("REV-GATE-ADJACENT", active_ids)
                self.assertNotIn("REV-TYPHOON-01", active_ids)

                self.assertFalse(out["cache_proof"]["first_post_rollback_cache_hit"])
                self.assertTrue(out["cache_proof"]["second_same_query_cache_hit"])

                board = out["board"]
                self.assertEqual(board["query_id"], "Q-TYPHOON-REROUTE-BOARD")
                self.assertTrue(board["coating_order"])
                self.assertGreater(board["urgency"], 0.7)
                self.assertEqual(board["rows"][0]["slot_id"], "SLOT-1A-W49")
                self.assertEqual(board["rows"][0]["bay_id"], "DOCK-1A")
                self.assertGreater(board["rows"][0]["humidity_headroom"],
                                   board["rows"][1]["humidity_headroom"])
                self.assertLess(board["rows"][0]["yield_index"],
                                board["rows"][1]["yield_index"])
                reason = board["rows"][0]["recommendation_reason"]
                for keyword in ("湿度", "产值", "紧迫", "推荐"):
                    self.assertIn(keyword, reason)
                self.assertIn("REV-TYPHOON-01", reason + board["headline"] + json.dumps(
                    board["lifted_notice_ids"], ensure_ascii=False))

                artifacts = out["artifacts"]
                markdown_text = Path(artifacts["markdown"]).read_text(encoding="utf-8")
                self.assertIn("推荐理由", markdown_text)
                self.assertIn("SLOT-1A-W49", markdown_text)
                self.assertIn("湿度余量", markdown_text)

                self.assertTrue(Path(artifacts["json"]).is_file())
                self.assertTrue(Path(artifacts["markdown"]).is_file())
                saved = json.loads(Path(artifacts["json"]).read_text(encoding="utf-8"))
                self.assertEqual(saved["rows"][0]["slot_id"], "SLOT-1A-W49")
                scenario_path = td_path / "reports" / "dispatch_recommendation_board_scenario.json"
                self.assertTrue(scenario_path.is_file())
                self.assertTrue(out["audit_ledger"]["chain_verified"])
            finally:
                disp.close()

    def test_cli_board_subcommand_writes_artifacts_and_exits_zero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "--db-path", str(td_path / "cli-board.sqlite"),
                        "--ledger-path", str(td_path / "cli-board-ledger.json"),
                        "board",
                        "--output-dir", str(td_path / "cli-reports"),
                    ]
                )
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["mode"], "board")
            self.assertEqual(parsed["board"]["rows"][0]["slot_id"], "SLOT-1A-W49")
            self.assertTrue((td_path / "cli-reports" / "dispatch_recommendation_board.md").is_file())


if __name__ == "__main__":
    unittest.main()
