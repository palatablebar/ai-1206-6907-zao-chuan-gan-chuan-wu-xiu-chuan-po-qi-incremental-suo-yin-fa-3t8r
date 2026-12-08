from __future__ import annotations

import math
from typing import Any, Sequence

from .contracts import (
    EvalQueryCase,
    EvalSuiteReport,
    QueryMetricResult,
    STATUS_EMPTY_POOL,
    STATUS_NO_RELEVANT,
    STATUS_OK,
)


def _dcg_at_k(gains: Sequence[float], k: int) -> float:
    total = 0.0
    for idx, rel in enumerate(gains[:k], 1):
        if rel > 0.0:
            total += ((2.0 ** rel) - 1.0) / math.log2(idx + 1.0)
    return total


class DockEvalHarness:
    """离线检索评测器：计算 MRR、NDCG@K、Recall@K 并防御空池及零相关集除零。"""

    def __init__(self, default_k: int = 5) -> None:
        if default_k <= 0:
            raise ValueError(f"default_k must be positive, got {default_k}")
        self.default_k = int(default_k)

    def evaluate_query(self, case: EvalQueryCase, k: int | None = None) -> QueryMetricResult:
        top_k = self.default_k if k is None else int(k)
        if top_k <= 0:
            raise ValueError(f"k must be positive, got {top_k}")

        positive_rel = {
            str(slot_id).strip().upper(): int(grade)
            for slot_id, grade in case.relevance.items()
            if int(grade) > 0
        }
        pool = [str(s).strip().upper() for s in case.ranked_slot_ids if str(s).strip()]
        dedup_pool: list[str] = []
        seen: set[str] = set()
        for sid in pool:
            if sid not in seen:
                seen.add(sid)
                dedup_pool.append(sid)

        if not dedup_pool:
            return QueryMetricResult(
                query_id=case.query_id,
                status_code=STATUS_EMPTY_POOL,
                reciprocal_rank=0.0,
                ndcg_at_k=0.0,
                recall_at_k=0.0,
                precision_at_k=0.0,
                pool_size=0,
                relevant_count=len(positive_rel),
            )

        if not positive_rel:
            return QueryMetricResult(
                query_id=case.query_id,
                status_code=STATUS_NO_RELEVANT,
                reciprocal_rank=0.0,
                ndcg_at_k=0.0,
                recall_at_k=0.0,
                precision_at_k=0.0,
                pool_size=len(dedup_pool),
                relevant_count=0,
            )

        rr = 0.0
        for rank_idx, slot_id in enumerate(dedup_pool, 1):
            if slot_id in positive_rel:
                rr = 1.0 / float(rank_idx)
                break

        top_slice = dedup_pool[:top_k]
        gains = [float(positive_rel.get(slot_id, 0)) for slot_id in top_slice]
        ideal_gains = sorted((float(g) for g in positive_rel.values()), reverse=True)
        dcg = _dcg_at_k(gains, top_k)
        idcg = _dcg_at_k(ideal_gains, top_k)
        ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

        hits = sum(1 for slot_id in top_slice if slot_id in positive_rel)
        recall = float(hits) / float(len(positive_rel))
        precision = float(hits) / float(len(top_slice))

        return QueryMetricResult(
            query_id=case.query_id,
            status_code=STATUS_OK,
            reciprocal_rank=rr,
            ndcg_at_k=ndcg,
            recall_at_k=recall,
            precision_at_k=precision,
            pool_size=len(dedup_pool),
            relevant_count=len(positive_rel),
        )

    def evaluate_suite(
        self,
        raw_queries: Sequence[dict[str, Any] | EvalQueryCase],
        k: int | None = None,
        eval_suite: str = "drydock-eval-suite",
    ) -> EvalSuiteReport:
        top_k = self.default_k if k is None else int(k)
        results: list[QueryMetricResult] = []
        for idx, item in enumerate(raw_queries, 1):
            if isinstance(item, EvalQueryCase):
                case = item
            else:
                case = EvalQueryCase(
                    query_id=str(item.get("query_id", f"Q-{idx}")),
                    ranked_slot_ids=tuple(str(x) for x in item.get("ranked_slot_ids", [])),
                    relevance={str(key): int(val) for key, val in item.get("relevance", {}).items()},
                )
            results.append(self.evaluate_query(case, k=top_k))

        total = len(results)
        if total == 0:
            return EvalSuiteReport(
                eval_suite=eval_suite,
                top_k=top_k,
                total_queries=0,
                valid_queries=0,
                empty_pool_queries=0,
                zero_relevant_queries=0,
                mean_mrr_all=0.0,
                mean_ndcg_all=0.0,
                mean_recall_all=0.0,
                mean_mrr_valid=0.0,
                mean_ndcg_valid=0.0,
                mean_recall_valid=0.0,
                per_query=[],
            )

        empty_cnt = sum(1 for r in results if r.status_code == STATUS_EMPTY_POOL)
        zero_rel_cnt = sum(1 for r in results if r.status_code == STATUS_NO_RELEVANT)
        valid_rows = [r for r in results if r.status_code == STATUS_OK]

        mean_mrr_all = sum(r.reciprocal_rank for r in results) / float(total)
        mean_ndcg_all = sum(r.ndcg_at_k for r in results) / float(total)
        mean_recall_all = sum(r.recall_at_k for r in results) / float(total)

        if valid_rows:
            denom = float(len(valid_rows))
            mean_mrr_valid = sum(r.reciprocal_rank for r in valid_rows) / denom
            mean_ndcg_valid = sum(r.ndcg_at_k for r in valid_rows) / denom
            mean_recall_valid = sum(r.recall_at_k for r in valid_rows) / denom
        else:
            mean_mrr_valid = 0.0
            mean_ndcg_valid = 0.0
            mean_recall_valid = 0.0

        return EvalSuiteReport(
            eval_suite=eval_suite,
            top_k=top_k,
            total_queries=total,
            valid_queries=len(valid_rows),
            empty_pool_queries=empty_cnt,
            zero_relevant_queries=zero_rel_cnt,
            mean_mrr_all=mean_mrr_all,
            mean_ndcg_all=mean_ndcg_all,
            mean_recall_all=mean_recall_all,
            mean_mrr_valid=mean_mrr_valid,
            mean_ndcg_valid=mean_ndcg_valid,
            mean_recall_valid=mean_recall_valid,
            per_query=results,
        )
