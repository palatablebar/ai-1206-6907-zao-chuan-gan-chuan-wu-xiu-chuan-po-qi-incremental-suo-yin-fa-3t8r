"""MRR / NDCG@K / Recall@K 离线评测及空池与零相关安全防护模块。"""

from __future__ import annotations

from .contracts import (
    EvalQueryCase,
    EvalSuiteReport,
    QueryMetricResult,
    STATUS_EMPTY_POOL,
    STATUS_NO_RELEVANT,
    STATUS_OK,
)
from .service import DockEvalHarness

__all__ = [
    "DockEvalHarness",
    "EvalQueryCase",
    "EvalSuiteReport",
    "QueryMetricResult",
    "STATUS_EMPTY_POOL",
    "STATUS_NO_RELEVANT",
    "STATUS_OK",
]
