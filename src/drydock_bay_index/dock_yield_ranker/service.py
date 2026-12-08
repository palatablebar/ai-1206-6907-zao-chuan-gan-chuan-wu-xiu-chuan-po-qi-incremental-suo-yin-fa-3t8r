from __future__ import annotations

import math
from typing import Sequence

from drydock_bay_index.berth_slot_retriever.contracts import BerthRecallCandidate, VesselQuerySpec

from .contracts import (
    DEFAULT_COATING_WORK_TAGS,
    BatchInvariantScore,
    PaddedYieldSample,
    RankingContext,
    RankedBerthCandidate,
    YieldRankReport,
    compute_start_urgency,
)

_STEP_WEIGHTS = (0.42, 0.28, 0.18, 0.12)

# 湿度余量在精排 logit 中的截断区间（RH 百分点），避免极端配置压垮其他特征域。
HUMIDITY_HEADROOM_CLIP_LOW = -10.0
HUMIDITY_HEADROOM_CLIP_HIGH_DEFAULT = 15.0

# 精排新增权衡项的默认系数（logit 单位）。
DEFAULT_HUMIDITY_LOGIT_WEIGHT = 0.35
DEFAULT_YIELD_LOGIT_WEIGHT = 1.2
DEFAULT_URGENCY_BOOST = 2.5
# 非涂装单保留的基础湿度权重比例（湿度仍是泊位工况特征，但不随开工紧迫度放大）。
NON_COATING_HUMIDITY_FACTOR = 0.5


def stable_logsumexp(logits: Sequence[float]) -> float:
    """平移 LogSumExp（FP64）：先减去最大值 m*，防止极端 Logit 触发 exp 上溢或下溢。"""
    if not logits:
        return float("-inf")
    vals = [float(x) for x in logits]
    for val in vals:
        if not math.isfinite(val):
            raise ValueError(f"logits must be finite, got {val!r}")
    max_val = max(vals)
    shifted_sum = sum(math.exp(x - max_val) for x in vals)
    return max_val + math.log(shifted_sum)


def stable_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """平移 Softmax（FP64）：支持温度缩放，在 ±500 极端输入下保持零 NaN 且和为 1。"""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if not logits:
        return []
    scaled = [float(x) / float(temperature) for x in logits]
    lse = stable_logsumexp(scaled)
    probs = [math.exp(val - lse) for val in scaled]
    total = sum(probs)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / float(len(logits))
        return [uniform for _ in logits]
    return [p / total for p in probs]


def compute_single_yield_score(sample: PaddedYieldSample, temperature: float = 1.0) -> BatchInvariantScore:
    """单条船舶特征序列打分：严格按 valid_mask 隔离有效步，不依赖任何批内统计量。"""
    mask = sample.resolved_mask()
    valid_indices = [idx for idx, flag in enumerate(mask) if flag == 1]
    if not valid_indices:
        return BatchInvariantScore(
            sample_id=sample.sample_id,
            valid_steps=0,
            raw_logit=0.0,
            step_weights=(),
            calibrated_score=0.5,
        )

    step_logits: list[float] = []
    for idx in valid_indices:
        vec = sample.step_features[idx]
        if len(vec) != 4:
            raise ValueError(f"expected 4-dim step feature, got {len(vec)}")
        dot = sum(float(v) * w for v, w in zip(vec, _STEP_WEIGHTS))
        step_logits.append(dot)

    step_probs = stable_softmax(step_logits, temperature=temperature)
    weighted_logit = sum(p * lgt for p, lgt in zip(step_probs, step_logits))

    # 单样本内基于有效步做中心化稳定性校正（与批内其余样本完全隔离）
    mean_l = sum(step_logits) / float(len(step_logits))
    var_l = sum((lgt - mean_l) ** 2 for lgt in step_logits) / float(len(step_logits))
    norm_factor = math.sqrt(var_l + 1e-6)
    calibrated = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, weighted_logit / (1.0 + 0.1 * norm_factor)))))
    return BatchInvariantScore(
        sample_id=sample.sample_id,
        valid_steps=len(valid_indices),
        raw_logit=weighted_logit,
        step_weights=tuple(step_probs),
        calibrated_score=calibrated,
    )


def pad_yield_batch(samples: Sequence[PaddedYieldSample]) -> list[PaddedYieldSample]:
    """将不同长度的船舶工序特征序列动态右补齐到同一批次长度（补齐位置 mask=0）。"""
    if not samples:
        return []
    max_len = max(len(s.step_features) for s in samples)
    padded: list[PaddedYieldSample] = []
    zero_step = (0.0, 0.0, 0.0, 0.0)
    for sample in samples:
        orig_mask = sample.resolved_mask()
        pad_count = max_len - len(sample.step_features)
        if pad_count == 0:
            padded.append(sample)
        else:
            padded.append(
                PaddedYieldSample(
                    sample_id=sample.sample_id,
                    step_features=sample.step_features + (zero_step,) * pad_count,
                    valid_mask=orig_mask + (0,) * pad_count,
                )
            )
    return padded


def compute_batch_yield_scores(
    samples: Sequence[PaddedYieldSample],
    temperature: float = 1.0,
) -> list[BatchInvariantScore]:
    """动态拼批推理入口：动态补齐后逐条在有效掩码内独立计算，确保与单条推理逐位一致。"""
    padded_batch = pad_yield_batch(samples)
    return [compute_single_yield_score(item, temperature=temperature) for item in padded_batch]


class DockYieldRanker:
    """船坞泊位精排打分器：融合数值稳定 Softmax 校准、批不变性特征归约，

    以及“产值能力 × 涂装湿度余量 × 开工紧迫度”的调度权衡。

    湿度余量 ``humidity_headroom`` 以正系数进入候选 logit：即使只改变湿度余量，
    涂装单的精排得分也必然变化；涂装单的湿度系数随开工紧迫度 u∈[0,1] 放大。
    """

    def __init__(
        self,
        temperature: float = 1.25,
        typhoon_risk_penalty: float = 0.35,
        *,
        humidity_weight: float = DEFAULT_HUMIDITY_LOGIT_WEIGHT,
        yield_weight: float = DEFAULT_YIELD_LOGIT_WEIGHT,
        urgency_boost: float = DEFAULT_URGENCY_BOOST,
        reference_ts: int | float | None = None,
        urgency_horizon_s: float = 259200.0,
        coating_tags: Sequence[str] = DEFAULT_COATING_WORK_TAGS,
        humidity_headroom_clip: float = HUMIDITY_HEADROOM_CLIP_HIGH_DEFAULT,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if humidity_weight < 0.0 or yield_weight < 0.0 or urgency_boost < 0.0:
            raise ValueError("weights and urgency_boost must be non-negative")
        if urgency_horizon_s <= 0.0:
            raise ValueError("urgency_horizon_s must be positive")
        self.temperature = float(temperature)
        self.typhoon_risk_penalty = float(typhoon_risk_penalty)
        self.humidity_weight = float(humidity_weight)
        self.yield_weight = float(yield_weight)
        self.urgency_boost = float(urgency_boost)
        self.reference_ts = reference_ts
        self.urgency_horizon_s = float(urgency_horizon_s)
        self.coating_tags = tuple(str(t) for t in coating_tags)
        self.humidity_headroom_clip = float(humidity_headroom_clip)

    def build_context(
        self,
        query: VesselQuerySpec | None = None,
        context: RankingContext | VesselQuerySpec | None = None,
        reference_ts: int | float | None = None,
    ) -> RankingContext:
        """构造本轮打分上下文：显式 RankingContext 优先；传入 VesselQuerySpec 时自动归一。"""
        if isinstance(context, RankingContext):
            return context
        if isinstance(context, VesselQuerySpec):
            return RankingContext.from_query(
                context,
                reference_ts=self.reference_ts if reference_ts is None else reference_ts,
                urgency_horizon_s=self.urgency_horizon_s,
            )
        ref = self.reference_ts if reference_ts is None else reference_ts
        if query is not None:
            return RankingContext.from_query(
                query,
                reference_ts=ref,
                urgency_horizon_s=self.urgency_horizon_s,
            )
        return RankingContext(
            reference_ts=ref,
            urgency_horizon_s=self.urgency_horizon_s,
            coating_order=None,
        )

    def _coerce_context(
        self, context: RankingContext | VesselQuerySpec | None
    ) -> RankingContext | None:
        if context is None or isinstance(context, RankingContext):
            return context
        if isinstance(context, VesselQuerySpec):
            return self.build_context(query=context)
        return context  # type: ignore[return-value]

    def urgency_for(self, context: RankingContext | None) -> float:
        if context is None:
            return compute_start_urgency(None, None, self.urgency_horizon_s)
        return context.urgency()

    def effective_humidity_coefficient(
        self, context: RankingContext | VesselQuerySpec | None
    ) -> float:
        """湿度余量进入 logit 的有效系数：涂装单按紧迫度放大，非涂装单保留基础权重。"""
        context = self._coerce_context(context)
        base_w = self.humidity_weight
        if context is not None and context.humidity_weight is not None:
            base_w = float(context.humidity_weight)
        if context is None:
            # 无问单上下文的单候选打分（如单元级不变量检验）：基础湿度项始终生效。
            return base_w
        boost = self.urgency_boost
        if context.urgency_boost is not None:
            boost = float(context.urgency_boost)
        urgency = context.urgency()
        if context.is_coating(self.coating_tags):
            return base_w * (1.0 + boost * urgency)
        return base_w * NON_COATING_HUMIDITY_FACTOR

    def clipped_humidity_headroom(self, cand: BerthRecallCandidate) -> float:
        return max(
            HUMIDITY_HEADROOM_CLIP_LOW,
            min(float(cand.humidity_headroom), self.humidity_headroom_clip),
        )

    def score_components(
        self,
        cand: BerthRecallCandidate,
        context: RankingContext | VesselQuerySpec | None = None,
    ) -> dict[str, float]:
        """返回 logit 各组成项，供榜单写明推荐理由与回归核对。"""
        context = self._coerce_context(context)
        base = (
            18.0 * cand.rrf_fused_score
            + 0.35 * min(max(cand.draft_margin_m, 0.0), 10.0)
            + 0.02 * min(max(cand.keel_margin_tpm, 0.0), 100.0)
            + 0.008 * min(max(cand.crane_margin_t, 0.0), 250.0)
            + 0.40 * cand.tag_overlap_ratio
        )
        yield_w = self.yield_weight
        if context is not None and context.yield_weight is not None:
            yield_w = float(context.yield_weight)
        yield_term = yield_w * (float(cand.yield_index) / 100.0)
        humidity_value = self.clipped_humidity_headroom(cand)
        humidity_coef = self.effective_humidity_coefficient(context)
        humidity_term = humidity_coef * humidity_value
        typhoon_term = -10.0 * self.typhoon_risk_penalty if cand.typhoon_blocked else 0.0
        return {
            "rrf_and_capacity_base": base,
            "yield_value_term": yield_term,
            "yield_index": float(cand.yield_index),
            "humidity_headroom_clipped": humidity_value,
            "humidity_coefficient": humidity_coef,
            "humidity_margin_term": humidity_term,
            "typhoon_penalty_term": typhoon_term,
            "urgency": self.urgency_for(context),
            "final_logit": base + yield_term + humidity_term + typhoon_term,
        }

    def candidate_logit(
        self,
        cand: BerthRecallCandidate,
        context: RankingContext | VesselQuerySpec | None = None,
    ) -> float:
        components = self.score_components(cand, context)
        return float(components["final_logit"])

    def rank_candidates(
        self,
        query_id: str,
        candidates: Sequence[BerthRecallCandidate],
        query: VesselQuerySpec | None = None,
        context: RankingContext | VesselQuerySpec | None = None,
        reference_ts: int | float | None = None,
    ) -> YieldRankReport:
        if not candidates:
            return YieldRankReport(
                query_id=query_id,
                logsumexp_value=float("-inf"),
                temperature=self.temperature,
                ranked_candidates=[],
            )
        effective_context = self.build_context(query=query, context=context, reference_ts=reference_ts)
        logits = [self.candidate_logit(c, effective_context) for c in candidates]
        scaled_logits = [x / self.temperature for x in logits]
        lse_val = stable_logsumexp(scaled_logits)
        probs = stable_softmax(logits, temperature=self.temperature)

        paired = sorted(
            zip(candidates, logits, probs),
            key=lambda item: (-item[2], -item[0].rrf_fused_score, item[0].slot_id),
        )
        ranked: list[RankedBerthCandidate] = []
        for idx, (cand, raw_lgt, prob) in enumerate(paired, 1):
            ranked.append(
                RankedBerthCandidate(
                    slot_id=cand.slot_id,
                    bay_id=cand.bay_id,
                    canonical_vessel_id=cand.canonical_vessel_id,
                    raw_logit=raw_lgt,
                    yield_probability=prob,
                    rrf_fused_score=cand.rrf_fused_score,
                    final_rank=idx,
                    score_components=self.score_components(cand, effective_context),
                )
            )
        return YieldRankReport(
            query_id=query_id,
            logsumexp_value=lse_val,
            temperature=self.temperature,
            ranked_candidates=ranked,
        )
