from __future__ import annotations

from typing import Iterable, Sequence

from drydock_bay_index.dock_delta_ingestor.contracts import BerthDeltaRecord

from .contracts import (
    BaySpec,
    DrydockSegment,
    IndexedBaySlot,
    SegmentMergeReport,
)


def assign_draft_bucket(draft_m: float, boundaries: Sequence[float]) -> str:
    """将船舶吃水深度映射到升序分桶键，保证物理越界可被倒排段快速定位。"""
    sorted_bounds = sorted(float(b) for b in boundaries)
    for upper in sorted_bounds:
        if draft_m <= upper:
            return f"draft_le_{upper:.1f}m"
    return "draft_ultra"


class KeelBlockInvertedIndex:
    """吃水深度、船坞尺度与龙骨墩位承载倒排索引段构建与合并引擎。"""

    def __init__(
        self,
        bay_specs: Sequence[BaySpec],
        draft_buckets_m: Sequence[float] = (6.0, 9.5, 13.0, 17.5, 22.0),
        config_hash: str = "init-cfg",
    ) -> None:
        self._bays: dict[str, BaySpec] = {spec.bay_id: spec for spec in bay_specs}
        self._draft_buckets = tuple(sorted(float(b) for b in draft_buckets_m))
        self._config_hash = config_hash
        self._segments: dict[str, DrydockSegment] = {}
        self._merged_segment: DrydockSegment | None = None
        self._cache_valid: bool = False
        self._query_cache: dict[str, list[IndexedBaySlot]] = {}

    @property
    def config_hash(self) -> str:
        return self._config_hash

    @property
    def cache_valid(self) -> bool:
        return self._cache_valid

    def get_bay_spec(self, bay_id: str) -> BaySpec | None:
        return self._bays.get(bay_id.strip().upper())

    def invalidate_by_config_hash(
        self,
        new_config_hash: str,
        new_draft_buckets_m: Sequence[float] | None = None,
        *,
        force: bool = False,
    ) -> bool:
        """当上游配置指纹变动时清空分段查询缓存并标记段状态失效。

        ``force=True`` 用于世代回滚/切换：即使 config_hash 与目标世代相同，
        世代档期刻度变化也必须让旧倒排查询缓存失效。
        """
        if not force and new_config_hash == self._config_hash and new_draft_buckets_m is None:
            return False
        self._config_hash = new_config_hash
        if new_draft_buckets_m is not None:
            self._draft_buckets = tuple(sorted(float(b) for b in new_draft_buckets_m))
        self._cache_valid = False
        self._query_cache.clear()
        self._merged_segment = None
        return True

    def clear_query_cache(self) -> int:
        """无条件清空倒排查询缓存（保留已构建段）。"""
        cleared = len(self._query_cache)
        self._query_cache.clear()
        self._cache_valid = False
        return cleared

    def _build_terms_for_slot(self, slot: IndexedBaySlot) -> list[str]:
        bay = slot.bay_spec
        terms = [
            f"bay:{slot.bay_id}",
            f"dock:{bay.dock_no}",
            f"draft:{slot.draft_bucket}",
            f"shore:{slot.required_shore_kv:.1f}kv",
            f"vessel:{slot.canonical_vessel_id}",
        ]
        for upper in self._draft_buckets:
            if slot.draft_m <= upper <= bay.max_draft_m:
                terms.append(f"cap_draft_le:{upper:.1f}")
        keel_ratio = slot.keel_load_tpm / max(bay.keel_capacity_tpm, 1.0)
        if keel_ratio <= 0.75:
            terms.append("keel_margin:high")
        elif keel_ratio <= 0.95:
            terms.append("keel_margin:medium")
        else:
            terms.append("keel_margin:tight")
        for tag in slot.work_tags:
            terms.append(f"tag:{tag}")
        return terms

    def build_segment(
        self,
        records: Iterable[BerthDeltaRecord],
        segment_id: str,
        generation_id: str,
    ) -> DrydockSegment:
        segment = DrydockSegment(
            segment_id=segment_id,
            generation_id=generation_id,
            config_hash=self._config_hash,
        )
        for rec in records:
            bay = self._bays.get(rec.bay_id)
            if bay is None:
                continue
            if rec.op == "CANCEL":
                segment.tombstoned_slots.add(rec.slot_id)
                continue
            fits_hull = (
                rec.vessel_length_m <= bay.max_length_m
                and rec.vessel_beam_m <= bay.max_beam_m
                and rec.draft_m <= bay.max_draft_m
                and rec.keel_load_tpm <= bay.keel_capacity_tpm
            )
            if not fits_hull:
                continue
            bucket = assign_draft_bucket(rec.draft_m, self._draft_buckets)
            slot = IndexedBaySlot(
                slot_id=rec.slot_id,
                bay_id=rec.bay_id,
                canonical_vessel_id=rec.canonical_vessel_id,
                draft_m=rec.draft_m,
                vessel_length_m=rec.vessel_length_m,
                vessel_beam_m=rec.vessel_beam_m,
                keel_load_tpm=rec.keel_load_tpm,
                required_crane_t=rec.required_crane_t,
                required_shore_kv=rec.required_shore_kv,
                coating_humidity_limit=rec.coating_humidity_limit,
                tugs_needed=rec.tugs_needed,
                start_ts=rec.start_ts,
                end_ts=rec.end_ts,
                work_tags=rec.work_tags,
                exposure_pos=rec.exposure_pos,
                propensity=rec.propensity,
                draft_bucket=bucket,
                bay_spec=bay,
                tombstoned=False,
            )
            segment.slots[slot.slot_id] = slot
            segment.tombstoned_slots.discard(slot.slot_id)
            for term in self._build_terms_for_slot(slot):
                segment.postings.setdefault(term, set()).add(slot.slot_id)
        self._segments[segment_id] = segment
        self._cache_valid = False
        self._query_cache.clear()
        return segment

    def merge_segments(
        self,
        generation_id: str,
        merged_segment_id: str = "merged-active",
        segment_ids: Sequence[str] | None = None,
    ) -> SegmentMergeReport:
        chosen_ids = list(segment_ids) if segment_ids is not None else sorted(self._segments)
        merged = DrydockSegment(
            segment_id=merged_segment_id,
            generation_id=generation_id,
            config_hash=self._config_hash,
        )
        purged = 0
        for sid in chosen_ids:
            seg = self._segments.get(sid)
            if seg is None:
                continue
            for dead_slot in seg.tombstoned_slots:
                if dead_slot in merged.slots:
                    del merged.slots[dead_slot]
                    purged += 1
                merged.tombstoned_slots.add(dead_slot)
            for slot_id, slot_obj in seg.slots.items():
                if slot_id in seg.tombstoned_slots:
                    continue
                merged.tombstoned_slots.discard(slot_id)
                merged.slots[slot_id] = slot_obj
        for slot_id, slot_obj in merged.slots.items():
            for term in self._build_terms_for_slot(slot_obj):
                merged.postings.setdefault(term, set()).add(slot_id)
        self._merged_segment = merged
        self._cache_valid = True
        self._query_cache.clear()
        return SegmentMergeReport(
            merged_segment_id=merged_segment_id,
            generation_id=generation_id,
            config_hash=self._config_hash,
            source_segments=chosen_ids,
            live_slots=len(merged.slots),
            purged_tombstones=purged,
            term_count=merged.term_count(),
        )

    def active_slots(self) -> list[IndexedBaySlot]:
        if self._merged_segment is None:
            self.merge_segments(generation_id="auto-merge")
        assert self._merged_segment is not None
        return [
            self._merged_segment.slots[sid]
            for sid in sorted(self._merged_segment.slots)
            if sid not in self._merged_segment.tombstoned_slots
        ]

    def query_postings(
        self,
        required_length_m: float,
        required_beam_m: float,
        required_draft_m: float,
        required_keel_tpm: float,
        work_tags: Sequence[str] = (),
        shore_kv: float | None = None,
    ) -> list[IndexedBaySlot]:
        cache_key = (
            f"{self._config_hash}|{required_length_m:.2f}|{required_beam_m:.2f}|"
            f"{required_draft_m:.2f}|{required_keel_tpm:.2f}|{shore_kv}|"
            f"{','.join(sorted(t.lower() for t in work_tags))}"
        )
        if self._cache_valid and cache_key in self._query_cache:
            return list(self._query_cache[cache_key])

        if self._merged_segment is None:
            self.merge_segments(generation_id="auto-merge")
        assert self._merged_segment is not None

        candidate_ids = set(self._merged_segment.slots.keys())
        if work_tags:
            tag_union: set[str] = set()
            for tag in work_tags:
                tag_union |= self._merged_segment.postings.get(f"tag:{tag.strip().lower()}", set())
            if tag_union:
                candidate_ids &= tag_union

        matched: list[IndexedBaySlot] = []
        for sid in sorted(candidate_ids):
            slot = self._merged_segment.slots[sid]
            bay = slot.bay_spec
            if (
                required_length_m <= bay.max_length_m
                and required_beam_m <= bay.max_beam_m
                and required_draft_m <= bay.max_draft_m
                and required_keel_tpm <= bay.keel_capacity_tpm
            ):
                if shore_kv is not None and bay.shore_power_kv + 1e-6 < shore_kv:
                    continue
                matched.append(slot)

        self._query_cache[cache_key] = matched
        self._cache_valid = True
        return list(matched)
