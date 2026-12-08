from __future__ import annotations

import math
from typing import Mapping, Sequence

from drydock_bay_index.keel_block_inv_idx.contracts import BaySpec, IndexedBaySlot
from drydock_bay_index.keel_block_inv_idx.service import KeelBlockInvertedIndex
from drydock_bay_index.typhoon_delay_revoker.service import TyphoonDelayRevoker

from .contracts import (
    BerthRecallCandidate,
    BerthRecallResult,
    VesselQuerySpec,
)


# 泊位产值能力（高收益泊位）归一化模型：以船队物理上限为分母，输出 0..100 产值指数。
# 高尺度/大吊机/大墩位泊位可承接高产值大船工程，回滚榜单用它与湿度余量做紧迫度权衡。
YIELD_CAPACITY_REFERENCE: dict[str, tuple[float, float]] = {
    "max_length_m": (395.0, 0.22),
    "max_beam_m": (66.0, 0.12),
    "max_draft_m": (18.2, 0.22),
    "keel_capacity_tpm": (255.0, 0.18),
    "crane_tonnage": (600.0, 0.18),
    "shore_power_kv": (10.0, 0.04),
    "tug_slots": (6.0, 0.04),
}


def compute_berth_yield_index(bay: BaySpec) -> float:
    """根据坞室/吃水/龙骨载荷/吊机/岸电/拖轮能力计算确定性泊位产值指数（0..100）。"""
    total = 0.0
    for field_name, (reference, weight) in YIELD_CAPACITY_REFERENCE.items():
        value = float(getattr(bay, field_name))
        ratio = max(0.0, min(1.0, value / reference)) if reference > 0 else 0.0
        total += weight * ratio
    return round(100.0 * total, 4)


def _query_fingerprint(query: VesselQuerySpec) -> str:
    tags = ",".join(sorted(str(t).strip().lower() for t in query.work_tags if str(t).strip()))
    return "|".join(
        [
            f"L{query.vessel_length_m:.3f}",
            f"B{query.vessel_beam_m:.3f}",
            f"D{query.draft_m:.3f}",
            f"K{query.keel_load_tpm:.3f}",
            f"C{query.required_crane_t:.3f}",
            f"S{query.required_shore_kv:.3f}",
            f"H{query.coating_humidity_limit:.3f}",
            f"T{query.tugs_needed}",
            f"w{query.desired_start_ts}",
            f"e{query.desired_end_ts}",
            f"k{query.top_k}",
            f"tags={tags}",
        ]
    )


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return dot / (norm_a * norm_b)


def fuse_rrf_with_ips(
    rule_scores: Mapping[str, float],
    condition_scores: Mapping[str, float],
    propensities: Mapping[str, float] | None = None,
    rrf_k: float = 60.0,
    w_rule: float = 0.62,
    w_condition: float = 0.38,
    min_propensity: float = 0.15,
) -> dict[str, tuple[float, int, int, float]]:
    """对异构召回分数执行 RRF 秩融合与 IPS 逆倾向纠偏，放大单路常数倍不改变排序。"""
    all_ids = sorted(set(rule_scores) | set(condition_scores))
    rule_ranked = sorted(all_ids, key=lambda sid: (-rule_scores.get(sid, float("-inf")), sid))
    cond_ranked = sorted(all_ids, key=lambda sid: (-condition_scores.get(sid, float("-inf")), sid))

    rule_rank_map = {sid: idx for idx, sid in enumerate(rule_ranked, 1)}
    cond_rank_map = {sid: idx for idx, sid in enumerate(cond_ranked, 1)}

    fused: dict[str, tuple[float, int, int, float]] = {}
    for sid in all_ids:
        r_rank = rule_rank_map[sid]
        c_rank = cond_rank_map[sid]
        raw_prop = propensities.get(sid, 1.0) if propensities else 1.0
        ips_w = 1.0 / max(float(raw_prop), float(min_propensity))
        rrf_base = (w_rule / (rrf_k + float(r_rank))) + (w_condition / (rrf_k + float(c_rank)))
        fused_score = rrf_base * (0.75 + 0.25 * min(ips_w, 4.0))
        fused[sid] = (fused_score, r_rank, c_rank, ips_w)
    return fused


class BerthSlotRetriever:
    """干船坞泊位多路召回、RRF 秩融合与台风/修期冲突阻断器。"""

    def __init__(
        self,
        index: KeelBlockInvertedIndex,
        revoker: TyphoonDelayRevoker,
        rrf_k: float = 60.0,
        w_rule: float = 0.62,
        w_condition: float = 0.38,
        min_propensity: float = 0.15,
        config_hash: str = "init-cfg",
    ) -> None:
        self._index = index
        self._revoker = revoker
        self.rrf_k = float(rrf_k)
        self.w_rule = float(w_rule)
        self.w_condition = float(w_condition)
        self.min_propensity = float(min_propensity)
        self._config_hash = config_hash
        self._generation_epoch = "generation:init"
        self._cache_valid = True
        self._recall_cache: dict[str, BerthRecallResult] = {}

    @property
    def config_hash(self) -> str:
        return self._config_hash

    @property
    def cache_valid(self) -> bool:
        return self._cache_valid

    @property
    def generation_epoch(self) -> str:
        return self._generation_epoch

    def clear_recall_cache(self) -> int:
        """无条件清空旧召回缓存（世代回滚/切换后保证旧召回不得继续服务同一问单）。"""
        cleared = len(self._recall_cache)
        self._recall_cache.clear()
        self._cache_valid = False
        return cleared

    def mark_generation_epoch(self, generation_id: str, version: int) -> None:
        """登记当前生效世代刻度并使该刻度之前的全部召回缓存失效。"""
        self._generation_epoch = f"{generation_id}@{int(version)}"
        self.clear_recall_cache()

    def invalidate_by_config_hash(
        self,
        new_config_hash: str,
        rrf_k: float | None = None,
        w_rule: float | None = None,
        w_condition: float | None = None,
        *,
        force: bool = False,
    ) -> bool:
        if (
            not force
            and new_config_hash == self._config_hash
            and rrf_k is None
            and w_rule is None
            and w_condition is None
        ):
            return False
        self._config_hash = new_config_hash
        if rrf_k is not None:
            self.rrf_k = float(rrf_k)
        if w_rule is not None:
            self.w_rule = float(w_rule)
        if w_condition is not None:
            self.w_condition = float(w_condition)
        self._cache_valid = False
        self._recall_cache.clear()
        return True

    def _compute_rule_score(self, query: VesselQuerySpec, slot: IndexedBaySlot) -> float:
        bay = slot.bay_spec
        draft_margin = max(0.0, bay.max_draft_m - query.draft_m)
        keel_margin = max(0.0, bay.keel_capacity_tpm - query.keel_load_tpm)
        len_margin = max(0.0, bay.max_length_m - query.vessel_length_m)
        q_tags = {t.strip().lower() for t in query.work_tags if t.strip()}
        s_tags = set(slot.work_tags)
        tag_hits = len(q_tags & s_tags)
        return (
            2.2 * float(tag_hits)
            + 0.45 * min(draft_margin, 8.0)
            + 0.03 * min(keel_margin, 120.0)
            + 0.015 * min(len_margin, 120.0)
        )

    def _compute_condition_score(self, query: VesselQuerySpec, slot: IndexedBaySlot) -> float:
        bay = slot.bay_spec
        q_vec = [
            query.required_crane_t / 600.0,
            query.required_shore_kv / 10.0,
            query.coating_humidity_limit / 100.0,
            query.tugs_needed / 6.0,
            query.draft_m / 24.0,
        ]
        s_vec = [
            bay.crane_tonnage / 600.0,
            bay.shore_power_kv / 10.0,
            bay.coating_humidity_max / 100.0,
            bay.tug_slots / 6.0,
            bay.max_draft_m / 24.0,
        ]
        cos_sim = _cosine_similarity(q_vec, s_vec)
        q_tags = {t.strip().lower() for t in query.work_tags if t.strip()}
        s_tags = set(slot.work_tags)
        union_tags = q_tags | s_tags
        jaccard = (len(q_tags & s_tags) / len(union_tags)) if union_tags else 0.5
        return 0.65 * cos_sim + 0.35 * jaccard

    def retrieve(self, query: VesselQuerySpec, include_blocked: bool = False) -> BerthRecallResult:
        cache_key = (
            f"{self._config_hash}|{self._generation_epoch}|rev{self._revoker.revision}|"
            f"{query.query_id}|{include_blocked}|{_query_fingerprint(query)}"
        )
        if self._cache_valid and cache_key in self._recall_cache:
            cached = self._recall_cache[cache_key]
            return BerthRecallResult(
                query_id=cached.query_id,
                config_hash=cached.config_hash,
                candidates=list(cached.candidates),
                blocked_slots=dict(cached.blocked_slots),
                cache_hit=True,
            )

        postings = self._index.query_postings(
            required_length_m=query.vessel_length_m,
            required_beam_m=query.vessel_beam_m,
            required_draft_m=query.draft_m,
            required_keel_tpm=query.keel_load_tpm,
            work_tags=query.work_tags,
            shore_kv=query.required_shore_kv,
        )
        if not postings:
            postings = self._index.active_slots()

        eligible_slots: list[IndexedBaySlot] = []
        blocked_slots: dict[str, list[str]] = {}

        for slot in postings:
            bay = slot.bay_spec
            reasons: list[str] = []
            if (
                query.vessel_length_m > bay.max_length_m
                or query.vessel_beam_m > bay.max_beam_m
                or query.draft_m > bay.max_draft_m
                or query.keel_load_tpm > bay.keel_capacity_tpm
            ):
                reasons.append("PHYSICAL_CAPACITY_EXCEEDED")
            if query.required_crane_t > bay.crane_tonnage:
                reasons.append("CRANE_CAPACITY_INSUFFICIENT")
            if query.tugs_needed > bay.tug_slots:
                reasons.append("TUG_SLOTS_INSUFFICIENT")

            tombstones = self._revoker.check_slot_conflicts(
                bay_id=slot.bay_id,
                slot_id=slot.slot_id,
                start_ts=query.desired_start_ts,
                end_ts=query.desired_end_ts,
            )
            for stone in tombstones:
                reasons.append(f"REVOKED:{stone.notice_id}:{stone.reason}")

            if reasons:
                blocked_slots[slot.slot_id] = reasons
                if include_blocked:
                    eligible_slots.append(slot)
            else:
                eligible_slots.append(slot)

        rule_scores = {slot.slot_id: self._compute_rule_score(query, slot) for slot in eligible_slots}
        cond_scores = {slot.slot_id: self._compute_condition_score(query, slot) for slot in eligible_slots}
        propensities = {slot.slot_id: slot.propensity for slot in eligible_slots}

        fused_map = fuse_rrf_with_ips(
            rule_scores=rule_scores,
            condition_scores=cond_scores,
            propensities=propensities,
            rrf_k=self.rrf_k,
            w_rule=self.w_rule,
            w_condition=self.w_condition,
            min_propensity=self.min_propensity,
        )

        candidates: list[BerthRecallCandidate] = []
        q_tags = {t.strip().lower() for t in query.work_tags if t.strip()}
        for slot in eligible_slots:
            bay = slot.bay_spec
            rrf_score, r_rank, c_rank, ips_w = fused_map[slot.slot_id]
            s_tags = set(slot.work_tags)
            union_tags = q_tags | s_tags
            tag_ratio = (len(q_tags & s_tags) / len(union_tags)) if union_tags else 0.0
            reasons = tuple(blocked_slots.get(slot.slot_id, ()))
            candidates.append(
                BerthRecallCandidate(
                    slot_id=slot.slot_id,
                    bay_id=slot.bay_id,
                    canonical_vessel_id=slot.canonical_vessel_id,
                    start_ts=slot.start_ts,
                    end_ts=slot.end_ts,
                    rule_raw_score=rule_scores[slot.slot_id],
                    condition_raw_score=cond_scores[slot.slot_id],
                    rule_rank=r_rank,
                    condition_rank=c_rank,
                    ips_weight=ips_w,
                    rrf_fused_score=rrf_score,
                    draft_margin_m=bay.max_draft_m - query.draft_m,
                    keel_margin_tpm=bay.keel_capacity_tpm - query.keel_load_tpm,
                    crane_margin_t=bay.crane_tonnage - query.required_crane_t,
                    humidity_headroom=bay.coating_humidity_max - query.coating_humidity_limit,
                    tag_overlap_ratio=tag_ratio,
                    typhoon_blocked=bool(reasons),
                    blocking_reasons=reasons,
                    yield_index=compute_berth_yield_index(bay),
                )
            )

        candidates.sort(key=lambda c: (-c.rrf_fused_score, c.slot_id))
        limited = candidates[: max(1, query.top_k)]
        result = BerthRecallResult(
            query_id=query.query_id,
            config_hash=self._config_hash,
            candidates=limited,
            blocked_slots=blocked_slots,
            cache_hit=False,
        )
        self._recall_cache[cache_key] = result
        self._cache_valid = True
        return result
