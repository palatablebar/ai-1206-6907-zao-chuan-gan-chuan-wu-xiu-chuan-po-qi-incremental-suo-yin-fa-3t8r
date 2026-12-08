from __future__ import annotations

import math
import re
from typing import Any, Iterable, Sequence

from .contracts import (
    AliasResolution,
    BerthDeltaRecord,
    DeltaIngestReport,
    QuarantinedDelta,
    REASON_DUPLICATE_EVENT,
    REASON_INVALID_DRAFT,
    REASON_INVERTED_WINDOW,
    REASON_MISSING_KEY,
    REASON_NON_FINITE_NUMBER,
    REASON_UNSUPPORTED_OP,
    VALID_DELTA_OPS,
    compute_payload_digest,
)

_IMO_PATTERN = re.compile(r"^IMO-\d{7}$")
_CALL_PATTERN = re.compile(r"^CALL_[A-Z0-9]+$")


def normalize_alias_token(raw_alias: str) -> str:
    cleaned = re.sub(r"\s+", "_", str(raw_alias).strip())
    return cleaned.upper() if cleaned.isascii() else cleaned


def _representative_sort_key(alias: str) -> tuple[int, str]:
    """优先选取规范 IMO 编号，其次呼号，再按字典序保证输入顺序无关。"""
    if _IMO_PATTERN.match(alias):
        return (0, alias)
    if _CALL_PATTERN.match(alias):
        return (1, alias)
    if alias.isascii():
        return (2, alias)
    return (3, alias)


class VesselAliasUnionFind:
    """船舶别名并查集：对 IMO、呼号与船名构建确定性等价类代表元。"""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}
        self._members: dict[str, set[str]] = {}

    def add(self, alias: str) -> str:
        token = normalize_alias_token(alias)
        if not token:
            raise ValueError("vessel alias must not be empty")
        if token not in self._parent:
            self._parent[token] = token
            self._members[token] = {token}
        return self.find(token)

    def find(self, alias: str) -> str:
        token = normalize_alias_token(alias)
        if token not in self._parent:
            self._parent[token] = token
            self._members[token] = {token}
            return token
        root = token
        while self._parent[root] != root:
            root = self._parent[root]
        curr = token
        while self._parent[curr] != root:
            nxt = self._parent[curr]
            self._parent[curr] = root
            curr = nxt
        return root

    def union(self, alias_a: str, alias_b: str) -> str:
        ra = self.find(alias_a)
        rb = self.find(alias_b)
        if ra == rb:
            return ra
        merged_members = self._members[ra] | self._members[rb]
        winner = min(merged_members, key=_representative_sort_key)
        loser = rb if winner == ra else ra
        self._members[winner] = merged_members
        if loser in self._members and loser != winner:
            del self._members[loser]
        for member in merged_members:
            self._parent[member] = winner
        return winner

    def load_links(self, links: Iterable[Sequence[str]]) -> None:
        for pair in links:
            if len(pair) != 2:
                continue
            left, right = str(pair[0]).strip(), str(pair[1]).strip()
            if left and right:
                self.union(left, right)

    def resolve(self, alias: str) -> AliasResolution:
        token = normalize_alias_token(alias)
        root = self.find(token)
        members = tuple(sorted(self._members.get(root, {root}), key=_representative_sort_key))
        return AliasResolution(
            raw_alias=alias,
            canonical_vessel_id=root,
            equivalence_members=members,
        )


def _parse_finite_float(raw_value: Any, field_name: str) -> float:
    if isinstance(raw_value, bool) or raw_value is None:
        raise ValueError(f"{field_name} is missing or boolean")
    try:
        parsed = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} cannot be parsed as float: {raw_value!r}") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{field_name} must be finite, got {raw_value!r}")
    return parsed


def _parse_int_field(raw_value: Any, field_name: str) -> int:
    if isinstance(raw_value, bool) or raw_value is None:
        raise ValueError(f"{field_name} is missing")
    try:
        return int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be integer, got {raw_value!r}") from exc


class DockDeltaIngestor:
    """干船坞修船泊期增量流清洗、幂等去重与异常隔离服务。"""

    def __init__(
        self,
        max_vessel_draft_m: float = 24.0,
        max_keel_load_tpm: float = 280.0,
    ) -> None:
        self.max_vessel_draft_m = float(max_vessel_draft_m)
        self.max_keel_load_tpm = float(max_keel_load_tpm)
        self.alias_uf = VesselAliasUnionFind()
        self._seen_events: dict[tuple[str, int], str] = {}
        self._records_by_slot: dict[str, BerthDeltaRecord] = {}

    def register_alias_links(self, links: Iterable[Sequence[str]]) -> None:
        self.alias_uf.load_links(links)

    def _quarantine(
        self,
        delta_id: str,
        event_seq: int,
        reason_code: str,
        detail: str,
        raw: dict[str, Any],
    ) -> QuarantinedDelta:
        return QuarantinedDelta(
            delta_id=delta_id or "UNKNOWN",
            event_seq=event_seq,
            reason_code=reason_code,
            detail=detail,
            raw_payload=dict(raw),
        )

    def ingest_batch(
        self,
        raw_deltas: Sequence[dict[str, Any]],
        alias_links: Iterable[Sequence[str]] = (),
        stream_batch_id: str = "batch-default",
    ) -> DeltaIngestReport:
        self.alias_uf.load_links(alias_links)
        report = DeltaIngestReport(
            stream_batch_id=stream_batch_id,
            total_received=len(raw_deltas),
        )
        for item in raw_deltas:
            delta_id = str(item.get("delta_id", "")).strip()
            try:
                event_seq = _parse_int_field(item.get("event_seq"), "event_seq")
            except ValueError as exc:
                report.quarantined.append(
                    self._quarantine(delta_id, -1, REASON_MISSING_KEY, str(exc), item)
                )
                continue

            if not delta_id:
                report.quarantined.append(
                    self._quarantine(delta_id, event_seq, REASON_MISSING_KEY, "empty delta_id", item)
                )
                continue

            bay_id = str(item.get("bay_id", "")).strip().upper()
            slot_id = str(item.get("slot_id", "")).strip().upper()
            raw_alias = str(item.get("vessel_alias", "")).strip()
            op = str(item.get("op", "UPSERT")).strip().upper()

            if not bay_id or not slot_id or not raw_alias:
                report.quarantined.append(
                    self._quarantine(
                        delta_id,
                        event_seq,
                        REASON_MISSING_KEY,
                        "bay_id, slot_id, and vessel_alias are required",
                        item,
                    )
                )
                continue

            if op not in VALID_DELTA_OPS:
                report.quarantined.append(
                    self._quarantine(
                        delta_id,
                        event_seq,
                        REASON_UNSUPPORTED_OP,
                        f"unsupported delta op: {op}",
                        item,
                    )
                )
                continue

            event_key = (delta_id, event_seq)
            digest = compute_payload_digest(item)
            if event_key in self._seen_events:
                report.duplicate_events.append(event_key)
                report.quarantined.append(
                    self._quarantine(
                        delta_id,
                        event_seq,
                        REASON_DUPLICATE_EVENT,
                        f"duplicate event {delta_id}#{event_seq}",
                        item,
                    )
                )
                continue

            try:
                start_ts = _parse_int_field(item.get("start_ts"), "start_ts")
                end_ts = _parse_int_field(item.get("end_ts"), "end_ts")
            except ValueError as exc:
                report.quarantined.append(
                    self._quarantine(delta_id, event_seq, REASON_INVERTED_WINDOW, str(exc), item)
                )
                continue

            if end_ts <= start_ts:
                report.quarantined.append(
                    self._quarantine(
                        delta_id,
                        event_seq,
                        REASON_INVERTED_WINDOW,
                        f"repair window must satisfy start_ts < end_ts, got [{start_ts}, {end_ts})",
                        item,
                    )
                )
                continue

            try:
                vessel_length = _parse_finite_float(item.get("vessel_length_m"), "vessel_length_m")
                vessel_beam = _parse_finite_float(item.get("vessel_beam_m"), "vessel_beam_m")
                draft_m = _parse_finite_float(item.get("draft_m"), "draft_m")
                keel_load_tpm = _parse_finite_float(item.get("keel_load_tpm"), "keel_load_tpm")
                crane_t = _parse_finite_float(item.get("required_crane_t", 0.0), "required_crane_t")
                shore_kv = _parse_finite_float(item.get("required_shore_kv", 6.6), "required_shore_kv")
                humidity = _parse_finite_float(item.get("coating_humidity_limit", 75.0), "coating_humidity_limit")
                propensity = _parse_finite_float(item.get("propensity", 1.0), "propensity")
                tugs_needed = _parse_int_field(item.get("tugs_needed", 2), "tugs_needed")
                exposure_pos = _parse_int_field(item.get("exposure_pos", 1), "exposure_pos")
            except ValueError as exc:
                report.quarantined.append(
                    self._quarantine(delta_id, event_seq, REASON_NON_FINITE_NUMBER, str(exc), item)
                )
                continue

            if draft_m <= 0.0 or draft_m > self.max_vessel_draft_m:
                report.quarantined.append(
                    self._quarantine(
                        delta_id,
                        event_seq,
                        REASON_INVALID_DRAFT,
                        f"draft_m={draft_m} out of (0, {self.max_vessel_draft_m}]",
                        item,
                    )
                )
                continue

            if vessel_length <= 0.0 or vessel_beam <= 0.0 or keel_load_tpm <= 0.0 or keel_load_tpm > self.max_keel_load_tpm:
                report.quarantined.append(
                    self._quarantine(
                        delta_id,
                        event_seq,
                        REASON_NON_FINITE_NUMBER,
                        f"invalid hull dimensions or keel_load_tpm={keel_load_tpm}",
                        item,
                    )
                )
                continue

            resolution = self.alias_uf.resolve(raw_alias)
            report.alias_resolutions[raw_alias] = resolution
            work_tags = tuple(
                sorted({str(tag).strip().lower() for tag in item.get("work_tags", []) if str(tag).strip()})
            )
            record = BerthDeltaRecord(
                delta_id=delta_id,
                event_seq=event_seq,
                op=op,
                bay_id=bay_id,
                slot_id=slot_id,
                canonical_vessel_id=resolution.canonical_vessel_id,
                raw_vessel_alias=raw_alias,
                vessel_length_m=vessel_length,
                vessel_beam_m=vessel_beam,
                draft_m=draft_m,
                keel_load_tpm=keel_load_tpm,
                required_crane_t=crane_t,
                required_shore_kv=shore_kv,
                coating_humidity_limit=humidity,
                tugs_needed=max(1, tugs_needed),
                start_ts=start_ts,
                end_ts=end_ts,
                work_tags=work_tags,
                exposure_pos=max(1, exposure_pos),
                propensity=max(0.01, min(1.0, propensity)),
                payload_digest=digest,
            )
            self._seen_events[event_key] = digest
            if op == "CANCEL":
                self._records_by_slot.pop(slot_id, None)
            else:
                self._records_by_slot[slot_id] = record
            report.accepted.append(record)
        return report

    def active_records(self) -> list[BerthDeltaRecord]:
        return sorted(self._records_by_slot.values(), key=lambda r: (r.start_ts, r.bay_id, r.slot_id))
