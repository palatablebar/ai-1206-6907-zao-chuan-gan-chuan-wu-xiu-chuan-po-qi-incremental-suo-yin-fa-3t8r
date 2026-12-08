from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from drydock_bay_index.berth_slot_retriever.service import BerthSlotRetriever
from drydock_bay_index.drydock_audit_store.service import DrydockAuditStore
from drydock_bay_index.keel_block_inv_idx.service import KeelBlockInvertedIndex
from drydock_bay_index.sqlite_store import SQLiteGenerationStore, StaleVersionError

from .contracts import (
    GenerationSwitchResult,
    PolicyConfigState,
    REASON_GENERATION_NOT_FOUND,
    REASON_STALE_VERSION,
)


def compute_config_hash(policy: Mapping[str, Any], seed_bays: Sequence[Mapping[str, Any]] = ()) -> str:
    payload = {
        "policy": dict(policy),
        "bays": [dict(b) for b in seed_bays],
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class DockGenController:
    """船坞世代指针切换/回滚控制器，负责 WAL 乐观锁并发保护与 config_hash 级联失效。"""

    def __init__(
        self,
        store: SQLiteGenerationStore,
        index_service: KeelBlockInvertedIndex,
        retriever_service: BerthSlotRetriever,
        audit_store: DrydockAuditStore,
        initial_policy: Mapping[str, Any],
        seed_bays: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        self.store = store
        self.index_service = index_service
        self.retriever_service = retriever_service
        self.audit_store = audit_store
        self._policy = dict(initial_policy)
        self._seed_bays = [dict(b) for b in seed_bays]
        self._config_hash = compute_config_hash(self._policy, self._seed_bays)
        self.store.ensure_initialized(
            initial_gen_id=str(self._policy.get("initial_generation", "gen-init-0001")),
            config_hash=self._config_hash,
        )

    @property
    def config_hash(self) -> str:
        return self._config_hash

    def current_pointer(self) -> dict[str, Any]:
        return self.store.get_current_pointer()

    def policy_state(self) -> PolicyConfigState:
        weights = dict(self._policy.get("route_weights", {"rule_inv_idx": 0.62, "condition_match": 0.38}))
        buckets = tuple(float(x) for x in self._policy.get("draft_buckets_m", [6.0, 9.5, 13.0, 17.5, 22.0]))
        return PolicyConfigState(
            policy_id=str(self._policy.get("policy_id", "default-policy")),
            config_hash=self._config_hash,
            rrf_k=float(self._policy.get("rrf_k", 60.0)),
            route_weights={str(k): float(v) for k, v in weights.items()},
            draft_buckets_m=buckets,
            softmax_temperature=float(self._policy.get("softmax_temperature", 1.25)),
        )

    def propagate_config_update(
        self,
        updated_policy: Mapping[str, Any],
        operator: str = "policy-operator",
    ) -> tuple[str, list[str]]:
        """更新策略并计算新 config_hash，广播失效索引段、召回缓存与审计视图。"""
        merged_policy = dict(self._policy)
        merged_policy.update(dict(updated_policy))
        new_hash = compute_config_hash(merged_policy, self._seed_bays)
        self._policy = merged_policy
        if new_hash == self._config_hash:
            return new_hash, []

        self._config_hash = new_hash
        invalidated: list[str] = []

        buckets = tuple(float(x) for x in merged_policy.get("draft_buckets_m", [6.0, 9.5, 13.0, 17.5, 22.0]))
        if self.index_service.invalidate_by_config_hash(new_hash, new_draft_buckets_m=buckets):
            invalidated.append("keel_block_inv_idx")

        weights = merged_policy.get("route_weights", {})
        if self.retriever_service.invalidate_by_config_hash(
            new_hash,
            rrf_k=float(merged_policy.get("rrf_k", self.retriever_service.rrf_k)),
            w_rule=float(weights.get("rule_inv_idx", self.retriever_service.w_rule)),
            w_condition=float(weights.get("condition_match", self.retriever_service.w_condition)),
        ):
            invalidated.append("berth_slot_retriever")

        ptr = self.store.get_current_pointer()
        if self.audit_store.invalidate_by_config_hash(
            new_hash,
            generation_id=str(ptr["active_gen_id"]),
            version=int(ptr["version"]),
        ):
            invalidated.append("drydock_audit_store")

        self.store.save_policy_snapshot(new_hash, merged_policy, operator=operator)
        return new_hash, invalidated

    def switch_generation(
        self,
        new_gen_id: str,
        expected_version: int,
        affected_slots: Sequence[str] = (),
        slot_snapshot: Sequence[dict[str, Any]] = (),
        operator: str = "dock-scheduler",
        reason: str = "incremental publish",
        updated_policy: Mapping[str, Any] | None = None,
    ) -> GenerationSwitchResult:
        prev_ptr = self.store.get_current_pointer()
        prev_gen = str(prev_ptr["active_gen_id"])

        try:
            new_ptr = self.store.switch_generation_optimistic(
                new_gen_id=new_gen_id,
                expected_version=expected_version,
                config_hash=self._config_hash,
                slot_snapshot=list(slot_snapshot),
                operator=operator,
                reason=reason,
            )
        except StaleVersionError as exc:
            return GenerationSwitchResult(
                ok=False,
                action="PUBLISH",
                generation_id=new_gen_id,
                previous_generation_id=prev_gen,
                version=exc.actual_version,
                config_hash=self._config_hash,
                status_code=REASON_STALE_VERSION,
                invalidated_modules=[],
                detail=str(exc),
            )

        invalidated: list[str] = []
        target_hash = self._config_hash
        if updated_policy:
            target_hash, invalidated = self.propagate_config_update(updated_policy, operator=operator)
            self.store.update_active_config_hash(target_hash)

        # 世代指针已在 WAL 事务中切换：无论 config_hash 是否变化，目标世代档期刻度
        # 都可能与旧召回不同，必须强制清空倒排查询缓存与多路召回缓存并登记新世代刻度，
        # 保证同一问单只会按目标世代档期重排，而不会命中旧召回。
        if (
            "keel_block_inv_idx" not in invalidated
            and self.index_service.invalidate_by_config_hash(target_hash, force=True)
        ):
            invalidated.append("keel_block_inv_idx")
        if (
            "berth_slot_retriever" not in invalidated
            and self.retriever_service.invalidate_by_config_hash(target_hash, force=True)
        ):
            invalidated.append("berth_slot_retriever")
        self.retriever_service.mark_generation_epoch(new_gen_id, int(new_ptr["version"]))

        self.audit_store.record_voucher(
            action="PUBLISH",
            generation_id=new_gen_id,
            version=int(new_ptr["version"]),
            config_hash=target_hash,
            affected_slots=affected_slots,
            operator=operator,
            reason=reason,
        )
        self.audit_store.persist_atomic()

        return GenerationSwitchResult(
            ok=True,
            action="PUBLISH",
            generation_id=new_gen_id,
            previous_generation_id=prev_gen,
            version=int(new_ptr["version"]),
            config_hash=target_hash,
            status_code="GENERATION_PUBLISHED",
            invalidated_modules=invalidated,
            detail=reason,
        )

    def rollback_generation(
        self,
        target_gen_id: str,
        expected_version: int,
        affected_slots: Sequence[str] = (),
        operator: str = "typhoon-duty-officer",
        reason: str = "typhoon delay revocation rollback",
    ) -> GenerationSwitchResult:
        prev_ptr = self.store.get_current_pointer()
        prev_gen = str(prev_ptr["active_gen_id"])

        target_record = self.store.get_generation_record(target_gen_id)
        if target_record is None:
            return GenerationSwitchResult(
                ok=False,
                action="ROLLBACK",
                generation_id=target_gen_id,
                previous_generation_id=prev_gen,
                version=int(prev_ptr["version"]),
                config_hash=self._config_hash,
                status_code=REASON_GENERATION_NOT_FOUND,
                detail=f"target generation {target_gen_id!r} not found in history",
            )

        try:
            new_ptr = self.store.switch_generation_optimistic(
                new_gen_id=target_gen_id,
                expected_version=expected_version,
                config_hash=str(target_record["config_hash"]),
                slot_snapshot=list(target_record["slot_snapshot"]),
                operator=operator,
                reason=reason,
                is_rollback=True,
            )
        except StaleVersionError as exc:
            return GenerationSwitchResult(
                ok=False,
                action="ROLLBACK",
                generation_id=target_gen_id,
                previous_generation_id=prev_gen,
                version=exc.actual_version,
                config_hash=self._config_hash,
                status_code=REASON_STALE_VERSION,
                detail=str(exc),
            )

        restored_hash = str(target_record["config_hash"])
        invalidated: list[str] = []
        # 回滚成功即把控制器指纹对齐到目标世代；即使 hash 与当前相同（同档重指），
        # 也必须强制失效索引段查询缓存与召回缓存，让旧召回全部作废。
        self._config_hash = restored_hash
        if self.index_service.invalidate_by_config_hash(restored_hash, force=True):
            invalidated.append("keel_block_inv_idx")
        if self.retriever_service.invalidate_by_config_hash(restored_hash, force=True):
            invalidated.append("berth_slot_retriever")
        self.retriever_service.mark_generation_epoch(target_gen_id, int(new_ptr["version"]))
        if self.audit_store.invalidate_by_config_hash(
            restored_hash,
            generation_id=target_gen_id,
            version=int(new_ptr["version"]),
        ):
            invalidated.append("drydock_audit_store")

        self.audit_store.record_voucher(
            action="ROLLBACK",
            generation_id=target_gen_id,
            version=int(new_ptr["version"]),
            config_hash=restored_hash,
            affected_slots=affected_slots,
            operator=operator,
            reason=reason,
        )
        self.audit_store.persist_atomic()

        return GenerationSwitchResult(
            ok=True,
            action="ROLLBACK",
            generation_id=target_gen_id,
            previous_generation_id=prev_gen,
            version=int(new_ptr["version"]),
            config_hash=restored_hash,
            status_code="GENERATION_ROLLED_BACK",
            invalidated_modules=invalidated,
            detail=reason,
        )
