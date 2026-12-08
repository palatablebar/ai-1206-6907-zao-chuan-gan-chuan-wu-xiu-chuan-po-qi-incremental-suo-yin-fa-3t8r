from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

REASON_STALE_VERSION = "STALE_GENERATION_VERSION"
REASON_GENERATION_NOT_FOUND = "GENERATION_NOT_FOUND"
REASON_CONFIG_MISMATCH = "CONFIG_HASH_MISMATCH"


@dataclass(frozen=True)
class PolicyConfigState:
    policy_id: str
    config_hash: str
    rrf_k: float
    route_weights: dict[str, float]
    draft_buckets_m: tuple[float, ...]
    softmax_temperature: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "config_hash": self.config_hash,
            "rrf_k": self.rrf_k,
            "route_weights": dict(self.route_weights),
            "draft_buckets_m": list(self.draft_buckets_m),
            "softmax_temperature": self.softmax_temperature,
        }


@dataclass
class GenerationSwitchResult:
    ok: bool
    action: str
    generation_id: str
    previous_generation_id: str
    version: int
    config_hash: str
    status_code: str
    invalidated_modules: list[str] = field(default_factory=list)
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "action": self.action,
            "generation_id": self.generation_id,
            "previous_generation_id": self.previous_generation_id,
            "version": self.version,
            "config_hash": self.config_hash,
            "status_code": self.status_code,
            "invalidated_modules": list(self.invalidated_modules),
            "detail": self.detail,
        }
