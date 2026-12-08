"""船坞世代指针切换/回滚、SQLite WAL 乐观锁及 config_hash 级联失效控制模块。"""

from __future__ import annotations

from .contracts import (
    GenerationSwitchResult,
    PolicyConfigState,
    REASON_CONFIG_MISMATCH,
    REASON_GENERATION_NOT_FOUND,
    REASON_STALE_VERSION,
)
from .service import DockGenController, compute_config_hash

__all__ = [
    "DockGenController",
    "GenerationSwitchResult",
    "PolicyConfigState",
    "REASON_CONFIG_MISMATCH",
    "REASON_GENERATION_NOT_FOUND",
    "REASON_STALE_VERSION",
    "compute_config_hash",
]
