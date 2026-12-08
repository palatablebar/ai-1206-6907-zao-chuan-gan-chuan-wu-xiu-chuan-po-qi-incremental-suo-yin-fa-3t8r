from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

STATUS_OK = "OK"
STATUS_EMPTY_POOL = "EMPTY_POOL"
STATUS_NO_RELEVANT = "NO_RELEVANT_DOCS"


@dataclass(frozen=True)
class EvalQueryCase:
    query_id: str
    ranked_slot_ids: tuple[str, ...]
    relevance: dict[str, int]


@dataclass(frozen=True)
class QueryMetricResult:
    query_id: str
    status_code: str
    reciprocal_rank: float
    ndcg_at_k: float
    recall_at_k: float
    precision_at_k: float
    pool_size: int
    relevant_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "status_code": self.status_code,
            "reciprocal_rank": round(self.reciprocal_rank, 6),
            "ndcg_at_k": round(self.ndcg_at_k, 6),
            "recall_at_k": round(self.recall_at_k, 6),
            "precision_at_k": round(self.precision_at_k, 6),
            "pool_size": self.pool_size,
            "relevant_count": self.relevant_count,
        }


@dataclass
class EvalSuiteReport:
    eval_suite: str
    top_k: int
    total_queries: int
    valid_queries: int
    empty_pool_queries: int
    zero_relevant_queries: int
    mean_mrr_all: float
    mean_ndcg_all: float
    mean_recall_all: float
    mean_mrr_valid: float
    mean_ndcg_valid: float
    mean_recall_valid: float
    per_query: list[QueryMetricResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "eval_suite": self.eval_suite,
            "top_k": self.top_k,
            "total_queries": self.total_queries,
            "valid_queries": self.valid_queries,
            "empty_pool_queries": self.empty_pool_queries,
            "zero_relevant_queries": self.zero_relevant_queries,
            "mean_mrr_all": round(self.mean_mrr_all, 6),
            "mean_ndcg_all": round(self.mean_ndcg_all, 6),
            "mean_recall_all": round(self.mean_recall_all, 6),
            "mean_mrr_valid": round(self.mean_mrr_valid, 6),
            "mean_ndcg_valid": round(self.mean_ndcg_valid, 6),
            "mean_recall_valid": round(self.mean_recall_valid, 6),
            "per_query": [q.to_dict() for q in self.per_query],
        }
