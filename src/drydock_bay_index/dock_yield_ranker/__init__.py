"""数值稳定 LogSumExp/Softmax 精排打分与批不变性推理模块。"""

from __future__ import annotations

from .contracts import (
    BatchInvariantScore,
    PaddedYieldSample,
    RankedBerthCandidate,
    YieldRankReport,
)
from .service import (
    DockYieldRanker,
    compute_batch_yield_scores,
    compute_single_yield_score,
    stable_logsumexp,
    stable_softmax,
)

__all__ = [
    "BatchInvariantScore",
    "DockYieldRanker",
    "PaddedYieldSample",
    "RankedBerthCandidate",
    "YieldRankReport",
    "compute_batch_yield_scores",
    "compute_single_yield_score",
    "stable_logsumexp",
    "stable_softmax",
]
