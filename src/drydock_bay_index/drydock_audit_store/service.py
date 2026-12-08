from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence

from .contracts import (
    AuditLedgerSnapshot,
    AuditVoucher,
    LedgerPersistResult,
    REASON_LEDGER_DEGRADED,
    VALID_AUDIT_ACTIONS,
    compute_voucher_hash,
)

GENESIS_HASH = "0" * 64


class DrydockAuditStore:
    """干船坞发布/撤单/回滚审计凭证账本与原子 JSON 落盘管理器。"""

    def __init__(
        self,
        ledger_path: str | Path | None = None,
        config_hash: str = "init-cfg",
    ) -> None:
        self.ledger_path = Path(ledger_path) if ledger_path else None
        self._active_config_hash = config_hash
        self._cache_valid = True
        self._vouchers: list[AuditVoucher] = []
        self._invalidated_hashes: list[str] = []
        self._cached_summary: dict[str, Any] | None = None

    @property
    def active_config_hash(self) -> str:
        return self._active_config_hash

    @property
    def cache_valid(self) -> bool:
        return self._cache_valid

    def record_voucher(
        self,
        action: str,
        generation_id: str,
        version: int,
        config_hash: str,
        affected_slots: Sequence[str] = (),
        operator: str = "dock-scheduler",
        reason: str = "",
    ) -> AuditVoucher:
        norm_action = action.strip().upper()
        if norm_action not in VALID_AUDIT_ACTIONS:
            raise ValueError(f"unsupported audit action: {action!r}")

        seq_no = len(self._vouchers) + 1
        prev_hash = self._vouchers[-1].voucher_hash if self._vouchers else GENESIS_HASH
        slots_tuple = tuple(sorted({str(s).strip().upper() for s in affected_slots if str(s).strip()}))
        v_hash = compute_voucher_hash(
            seq_no=seq_no,
            action=norm_action,
            generation_id=generation_id,
            version=version,
            config_hash=config_hash,
            affected_slots=slots_tuple,
            operator=operator,
            reason=reason,
            prev_hash=prev_hash,
        )
        voucher = AuditVoucher(
            seq_no=seq_no,
            action=norm_action,
            generation_id=generation_id,
            version=version,
            config_hash=config_hash,
            affected_slots=slots_tuple,
            operator=operator,
            reason=reason,
            prev_hash=prev_hash,
            voucher_hash=v_hash,
            stale_after_config_change=False,
        )
        self._vouchers.append(voucher)
        self._active_config_hash = config_hash
        self._cache_valid = True
        self._cached_summary = None
        return voucher

    def invalidate_by_config_hash(self, new_config_hash: str, generation_id: str = "config-sync", version: int = 0) -> bool:
        """配置指纹变更时使旧审计视图缓存失效并标记历史凭证。"""
        if new_config_hash == self._active_config_hash:
            return False
        if self._active_config_hash and self._active_config_hash not in self._invalidated_hashes:
            self._invalidated_hashes.append(self._active_config_hash)
        updated: list[AuditVoucher] = []
        for item in self._vouchers:
            updated.append(
                AuditVoucher(
                    seq_no=item.seq_no,
                    action=item.action,
                    generation_id=item.generation_id,
                    version=item.version,
                    config_hash=item.config_hash,
                    affected_slots=item.affected_slots,
                    operator=item.operator,
                    reason=item.reason,
                    prev_hash=item.prev_hash,
                    voucher_hash=item.voucher_hash,
                    stale_after_config_change=True,
                )
            )
        self._vouchers = updated
        self._active_config_hash = new_config_hash
        self._cache_valid = False
        self._cached_summary = None
        self.record_voucher(
            action="CONFIG_INVALIDATE",
            generation_id=generation_id,
            version=version,
            config_hash=new_config_hash,
            affected_slots=(),
            operator="dock-gen-controller",
            reason=f"config_hash rotated to {new_config_hash}",
        )
        return True

    def verify_chain(self) -> tuple[bool, list[str]]:
        errors: list[str] = []
        expected_prev = GENESIS_HASH
        for idx, voucher in enumerate(self._vouchers, 1):
            if voucher.seq_no != idx:
                errors.append(f"seq_no mismatch at index {idx}: got {voucher.seq_no}")
            if voucher.prev_hash != expected_prev:
                errors.append(f"prev_hash broken at seq {voucher.seq_no}")
            recomputed = compute_voucher_hash(
                seq_no=voucher.seq_no,
                action=voucher.action,
                generation_id=voucher.generation_id,
                version=voucher.version,
                config_hash=voucher.config_hash,
                affected_slots=voucher.affected_slots,
                operator=voucher.operator,
                reason=voucher.reason,
                prev_hash=voucher.prev_hash,
            )
            if recomputed != voucher.voucher_hash:
                errors.append(f"voucher_hash tampered at seq {voucher.seq_no}")
            expected_prev = voucher.voucher_hash
        return (len(errors) == 0, errors)

    def snapshot(self) -> AuditLedgerSnapshot:
        return AuditLedgerSnapshot(
            active_config_hash=self._active_config_hash,
            cache_valid=self._cache_valid,
            vouchers=list(self._vouchers),
            invalidated_config_hashes=list(self._invalidated_hashes),
        )

    def ledger_summary(self) -> dict[str, Any]:
        if self._cached_summary is not None and self._cache_valid:
            return dict(self._cached_summary)
        chain_ok, errors = self.verify_chain()
        summary = {
            "active_config_hash": self._active_config_hash,
            "cache_valid": self._cache_valid,
            "voucher_count": len(self._vouchers),
            "chain_verified": chain_ok,
            "chain_errors": errors,
            "invalidated_config_hashes": list(self._invalidated_hashes),
            "latest_voucher": self._vouchers[-1].to_dict() if self._vouchers else None,
        }
        self._cached_summary = summary
        self._cache_valid = True
        return dict(summary)

    def persist_atomic(self, target_path: str | Path | None = None) -> LedgerPersistResult:
        """先写入同目录临时文件并 fsync，再以 os.replace 原子替换目标 JSON。"""
        dest = Path(target_path) if target_path else self.ledger_path
        if dest is None:
            return LedgerPersistResult(
                ok=False,
                target_path="",
                status_code=REASON_LEDGER_DEGRADED,
                voucher_count=len(self._vouchers),
                error_detail="ledger target_path not configured",
            )
        payload = self.snapshot().to_dict()
        encoded = json.dumps(payload, indent=2, ensure_ascii=False)
        tmp_path: Path | None = None
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(dest.parent),
                prefix=f".{dest.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, dest)
            self.ledger_path = dest
            return LedgerPersistResult(
                ok=True,
                target_path=str(dest),
                status_code="PERSISTED_ATOMIC",
                voucher_count=len(self._vouchers),
            )
        except OSError as exc:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            return LedgerPersistResult(
                ok=False,
                target_path=str(dest),
                status_code=REASON_LEDGER_DEGRADED,
                voucher_count=len(self._vouchers),
                error_detail=f"{type(exc).__name__}: {exc}",
            )

    def load_from_disk(self, source_path: str | Path | None = None) -> AuditLedgerSnapshot:
        src = Path(source_path) if source_path else self.ledger_path
        if src is None or not src.is_file():
            return self.snapshot()
        raw = json.loads(src.read_text(encoding="utf-8"))
        self._active_config_hash = str(raw.get("active_config_hash", self._active_config_hash))
        self._cache_valid = bool(raw.get("cache_valid", True))
        self._invalidated_hashes = [str(x) for x in raw.get("invalidated_config_hashes", [])]
        loaded: list[AuditVoucher] = []
        for item in raw.get("vouchers", []):
            loaded.append(
                AuditVoucher(
                    seq_no=int(item["seq_no"]),
                    action=str(item["action"]),
                    generation_id=str(item["generation_id"]),
                    version=int(item["version"]),
                    config_hash=str(item["config_hash"]),
                    affected_slots=tuple(str(s) for s in item.get("affected_slots", [])),
                    operator=str(item.get("operator", "dock-scheduler")),
                    reason=str(item.get("reason", "")),
                    prev_hash=str(item["prev_hash"]),
                    voucher_hash=str(item["voucher_hash"]),
                    stale_after_config_change=bool(item.get("stale_after_config_change", False)),
                )
            )
        self._vouchers = loaded
        self._cached_summary = None
        return self.snapshot()
