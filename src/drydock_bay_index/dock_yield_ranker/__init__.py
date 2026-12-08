"""数值稳定 LogSumExp/Softmax 精排打分与批不变性推理模块。"""

from __future__ import annotations

from .contracts import (
    DEFAULT_COATING_WORK_TAGS,
    BatchInvariantScore,
    PaddedYieldSample,
    RankingContext,
    RankedBerthCandidate,
    YieldRankReport,
    compute_start_urgency,
)
from .service import (
    DEFAULT_HUMIDITY_LOGIT_WEIGHT,
    DEFAULT_URGENCY_BOOST,
    DEFAULT_YIELD_LOGIT_WEIGHT,
    DockYieldRanker,
    compute_batch_yield_scores,
    compute_single_yield_score,
    stable_logsumexp,
    stable_softmax,
)

__all__ = [
    "BatchInvariantScore",
    "DEFAULT_COATING_WORK_TAGS",
    "DEFAULT_HUMIDITY_LOGIT_WEIGHT",
    "DEFAULT_URGENCY_BOOST",
    "DEFAULT_YIELD_LOGIT_WEIGHT",
    "DockYieldRanker",
    "PaddedYieldSample",
    "RankingContext",
    "RankedBerthCandidate",
    "YieldRankReport",
    "compute_batch_yield_scores",
    "compute_single_yield_score",
    "compute_start_urgency",
    "stable_logsumexp",
    "stable_softmax",
]
