from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any

REASON_LEDGER_DEGRADED = "LEDGER_WRITE_DEGRADED"
VALID_AUDIT_ACTIONS = frozenset({"PUBLISH", "REVOKE", "ROLLBACK", "CONFIG_INVALIDATE"})


@dataclass(frozen=True)
class AuditVoucher:
    seq_no: int
    action: str
    generation_id: str
    version: int
    config_hash: str
    affected_slots: tuple[str, ...]
    operator: str
    reason: str
    prev_hash: str
    voucher_hash: str
    stale_after_config_change: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_no": self.seq_no,
            "action": self.action,
            "generation_id": self.generation_id,
            "version": self.version,
            "config_hash": self.config_hash,
            "affected_slots": list(self.affected_slots),
            "operator": self.operator,
            "reason": self.reason,
            "prev_hash": self.prev_hash,
            "voucher_hash": self.voucher_hash,
            "stale_after_config_change": self.stale_after_config_change,
        }


@dataclass
class AuditLedgerSnapshot:
    active_config_hash: str
    cache_valid: bool
    vouchers: list[AuditVoucher] = field(default_factory=list)
    invalidated_config_hashes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_config_hash": self.active_config_hash,
            "cache_valid": self.cache_valid,
            "voucher_count": len(self.vouchers),
            "invalidated_config_hashes": list(self.invalidated_config_hashes),
            "vouchers": [v.to_dict() for v in self.vouchers],
        }


@dataclass(frozen=True)
class LedgerPersistResult:
    ok: bool
    target_path: str
    status_code: str
    voucher_count: int
    error_detail: str = ""


def compute_voucher_hash(
    seq_no: int,
    action: str,
    generation_id: str,
    version: int,
    config_hash: str,
    affected_slots: tuple[str, ...],
    operator: str,
    reason: str,
    prev_hash: str,
) -> str:
    payload = {
        "seq_no": seq_no,
        "action": action,
        "generation_id": generation_id,
        "version": version,
        "config_hash": config_hash,
        "affected_slots": list(affected_slots),
        "operator": operator,
        "reason": reason,
        "prev_hash": prev_hash,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
