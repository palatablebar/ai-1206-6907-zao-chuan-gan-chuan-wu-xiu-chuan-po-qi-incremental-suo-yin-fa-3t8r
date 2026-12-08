from __future__ import annotations

from decimal import Decimal
import math
import unittest

from drydock_bay_index.berth_slot_retriever import BerthRecallCandidate
from drydock_bay_index.dock_yield_ranker import (
    DockYieldRanker,
    PaddedYieldSample,
    compute_batch_yield_scores,
    compute_single_yield_score,
    stable_logsumexp,
    stable_softmax,
)


class TestDockYieldRanker(unittest.TestCase):
    def test_extreme_logits_shifted_softmax_no_nan(self) -> None:
        logits = [-500.0, 498.0, 500.0, 499.0]
        lse = stable_logsumexp(logits)
        probs = stable_softmax(logits)
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        self.assertTrue(all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in probs))

        # High-precision Decimal reference check after shifting by max
        m_max = Decimal("500.0")
        dec_sum = sum((Decimal(str(x)) - m_max).exp() for x in logits)
        ref_lse = float(m_max + dec_sum.ln())
        self.assertLess(abs(lse - ref_lse), 1e-9)

    def test_negative_extreme_logits_no_underflow_zero_div(self) -> None:
        logits = [-800.0, -802.0, -799.0]
        probs = stable_softmax(logits)
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        self.assertGreater(probs[2], probs[0])
        self.assertGreater(probs[0], probs[1])

    def test_batch_invariance_single_vs_dynamic_padded_batch(self) -> None:
        samples = [
            PaddedYieldSample("V-1", ((0.9, 0.8, 0.7, 0.6),)),
            PaddedYieldSample("V-2", ((0.5, 0.4, 0.3, 0.2), (0.8, 0.7, 0.6, 0.5), (0.9, 0.85, 0.7, 0.6))),
            PaddedYieldSample("V-3", ((0.7, 0.7, 0.7, 0.7), (0.6, 0.6, 0.6, 0.6))),
            PaddedYieldSample(
                "V-4",
                (
                    (0.95, 0.9, 0.85, 0.8),
                    (0.85, 0.8, 0.75, 0.7),
                    (0.75, 0.7, 0.65, 0.6),
                    (0.65, 0.6, 0.55, 0.5),
                    (0.55, 0.5, 0.45, 0.4),
                    (0.45, 0.4, 0.35, 0.3),
                ),
            ),
            PaddedYieldSample("V-5", ((0.3, 0.2, 0.1, 0.05), (0.4, 0.3, 0.2, 0.1))),
            PaddedYieldSample("V-6", ((0.88, 0.77, 0.66, 0.55), (0.77, 0.66, 0.55, 0.44), (0.66, 0.55, 0.44, 0.33))),
            PaddedYieldSample("V-7", ((0.12, 0.34, 0.56, 0.78),)),
            PaddedYieldSample("V-8", ((0.99, 0.11, 0.22, 0.33), (0.5, 0.5, 0.5, 0.5), (0.6, 0.7, 0.8, 0.9), (0.2, 0.3, 0.4, 0.5))),
        ]
        batched = compute_batch_yield_scores(samples, temperature=1.25)
        for sample, b_score in zip(samples, batched):
            single = compute_single_yield_score(sample, temperature=1.25)
            self.assertLess(abs(single.raw_logit - b_score.raw_logit), 1e-12)
            self.assertLess(abs(single.calibrated_score - b_score.calibrated_score), 1e-12)
            self.assertEqual(single.valid_steps, b_score.valid_steps)

    def test_empty_or_all_masked_sample_returns_neutral_score(self) -> None:
        empty_mask = PaddedYieldSample("V-MASKED", ((1.0, 2.0, 3.0, 4.0), (5.0, 6.0, 7.0, 8.0)), valid_mask=(0, 0))
        score = compute_single_yield_score(empty_mask)
        self.assertEqual(score.valid_steps, 0)
        self.assertEqual(score.calibrated_score, 0.5)

    def test_rank_candidates_applies_typhoon_penalty_and_orders_deterministically(self) -> None:
        c1 = BerthRecallCandidate(
            "SLOT-A", "DOCK-1A", "IMO-1", 100, 200, 8.0, 0.8, 1, 1, 1.0, 0.032, 2.0, 20.0, 50.0, 5.0, 0.8, typhoon_blocked=False
        )
        c2 = BerthRecallCandidate(
            "SLOT-B", "DOCK-2A", "IMO-2", 100, 200, 8.0, 0.8, 1, 1, 1.0, 0.032, 2.0, 20.0, 50.0, 5.0, 0.8, typhoon_blocked=True
        )
        ranker = DockYieldRanker(temperature=1.25, typhoon_risk_penalty=0.5)
        report = ranker.rank_candidates("Q-TEST", [c2, c1])
        self.assertEqual([r.slot_id for r in report.ranked_candidates], ["SLOT-A", "SLOT-B"])
        self.assertAlmostEqual(sum(r.yield_probability for r in report.ranked_candidates), 1.0, places=8)

    def test_empty_candidate_list_returns_empty_report(self) -> None:
        ranker = DockYieldRanker()
        report = ranker.rank_candidates("Q-EMPTY", [])
        self.assertEqual(report.ranked_candidates, [])
        self.assertEqual(report.logsumexp_value, float("-inf"))


if __name__ == "__main__":
    unittest.main()
