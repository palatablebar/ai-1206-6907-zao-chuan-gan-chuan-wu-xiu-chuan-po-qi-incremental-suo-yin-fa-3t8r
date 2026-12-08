from __future__ import annotations

import math
import unittest

from drydock_bay_index.dock_eval_harness import (
    DockEvalHarness,
    EvalQueryCase,
    STATUS_EMPTY_POOL,
    STATUS_NO_RELEVANT,
    STATUS_OK,
)


class TestDockEvalHarness(unittest.TestCase):
    def test_exact_mrr_ndcg_recall_matches_reference(self) -> None:
        harness = DockEvalHarness(default_k=3)
        case = EvalQueryCase(
            query_id="Q-EXACT",
            ranked_slot_ids=("S3", "S1", "S2"),
            relevance={"S1": 3, "S2": 1},
        )
        res = harness.evaluate_query(case, k=3)
        self.assertEqual(res.status_code, STATUS_OK)
        self.assertAlmostEqual(res.reciprocal_rank, 0.5, places=6)
        self.assertAlmostEqual(res.recall_at_k, 1.0, places=6)

        dcg = (2 ** 3 - 1) / math.log2(3) + (2 ** 1 - 1) / math.log2(4)
        idcg = (2 ** 3 - 1) / math.log2(2) + (2 ** 1 - 1) / math.log2(3)
        self.assertAlmostEqual(res.ndcg_at_k, dcg / idcg, places=6)

    def test_empty_pool_and_zero_relevant_safe_return(self) -> None:
        harness = DockEvalHarness(default_k=3)
        empty_pool = EvalQueryCase("Q-EMPTY", (), {"S1": 2})
        zero_rel = EvalQueryCase("Q-ZEROREL", ("S1", "S2"), {})

        r_empty = harness.evaluate_query(empty_pool)
        r_zero = harness.evaluate_query(zero_rel)

        self.assertEqual(r_empty.status_code, STATUS_EMPTY_POOL)
        self.assertEqual(r_empty.reciprocal_rank, 0.0)
        self.assertEqual(r_empty.ndcg_at_k, 0.0)
        self.assertEqual(r_empty.recall_at_k, 0.0)

        self.assertEqual(r_zero.status_code, STATUS_NO_RELEVANT)
        self.assertEqual(r_zero.reciprocal_rank, 0.0)
        self.assertEqual(r_zero.ndcg_at_k, 0.0)
        self.assertEqual(r_zero.recall_at_k, 0.0)

    def test_suite_aggregation_separates_all_and_valid_queries(self) -> None:
        harness = DockEvalHarness(default_k=3)
        report = harness.evaluate_suite(
            [
                {"query_id": "Q1", "ranked_slot_ids": ["S1", "S2"], "relevance": {"S1": 2}},
                {"query_id": "Q2", "ranked_slot_ids": [], "relevance": {"S1": 2}},
                {"query_id": "Q3", "ranked_slot_ids": ["S1"], "relevance": {}},
                {"query_id": "Q4", "ranked_slot_ids": ["S2", "S1"], "relevance": {"S2": 0}},
            ],
            k=3,
        )
        self.assertEqual(report.total_queries, 4)
        self.assertEqual(report.valid_queries, 1)
        self.assertEqual(report.empty_pool_queries, 1)
        self.assertEqual(report.zero_relevant_queries, 2)
        self.assertAlmostEqual(report.mean_mrr_valid, 1.0, places=6)
        self.assertAlmostEqual(report.mean_mrr_all, 0.25, places=6)

    def test_duplicate_slot_ids_in_ranked_pool_deduplicated(self) -> None:
        harness = DockEvalHarness(default_k=3)
        case = EvalQueryCase("Q-DUP", ("S_MISS", "S_HIT", "S_HIT"), {"S_HIT": 2, "S_OTHER": 2})
        res = harness.evaluate_query(case, k=3)
        self.assertAlmostEqual(res.recall_at_k, 0.5, places=6)
        self.assertAlmostEqual(res.reciprocal_rank, 0.5, places=6)

    def test_empty_query_suite_returns_zero_metrics(self) -> None:
        harness = DockEvalHarness(default_k=5)
        report = harness.evaluate_suite([])
        self.assertEqual(report.total_queries, 0)
        self.assertEqual(report.mean_mrr_all, 0.0)
        self.assertEqual(report.mean_ndcg_valid, 0.0)

    def test_non_positive_k_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            DockEvalHarness(default_k=0)
        harness = DockEvalHarness(default_k=3)
        with self.assertRaises(ValueError):
            harness.evaluate_query(EvalQueryCase("Q", ("S1",), {"S1": 1}), k=0)


if __name__ == "__main__":
    unittest.main()
