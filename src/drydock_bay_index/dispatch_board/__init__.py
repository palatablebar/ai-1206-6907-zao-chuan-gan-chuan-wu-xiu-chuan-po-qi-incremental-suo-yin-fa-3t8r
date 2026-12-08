"""回滚后调度推荐榜单子系统：紧迫度加权的产值/湿度权衡与中文榜单渲染。"""

from __future__ import annotations

from drydock_bay_index.dock_yield_ranker.contracts import compute_start_urgency

from .contracts import BoardRow, RecommendationBoard
from .service import (
    HUM_W_BASE_COATING,
    HUM_W_URGENCY_COATING,
    NON_COATING_HUM_WEIGHT,
    build_recommendation_board,
    normalize_humidity_score,
    recommendation_composite_score,
    render_board_markdown,
    tradeoff_weights,
    write_board_artifacts,
)

__all__ = [
    "BoardRow",
    "HUM_W_BASE_COATING",
    "HUM_W_URGENCY_COATING",
    "NON_COATING_HUM_WEIGHT",
    "RecommendationBoard",
    "build_recommendation_board",
    "compute_start_urgency",
    "normalize_humidity_score",
    "recommendation_composite_score",
    "render_board_markdown",
    "tradeoff_weights",
    "write_board_artifacts",
]
