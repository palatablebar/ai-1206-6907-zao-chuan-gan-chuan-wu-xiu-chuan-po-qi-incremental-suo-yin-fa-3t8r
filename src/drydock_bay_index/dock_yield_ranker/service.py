from __future__ import annotations

import math
from typing import Sequence

from drydock_bay_index.berth_slot_retriever.contracts import BerthRecallCandidate

from .contracts import (
    BatchInvariantScore,
    PaddedYieldSample,
    RankedBerthCandidate,
    YieldRankReport,
)

_STEP_WEIGHTS = (0.42, 0.28, 0.18, 0.12)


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
    """船坞泊位精排打分器：融合数值稳定 Softmax 校准与批不变性特征归约。"""

    def __init__(self, temperature: float = 1.25, typhoon_risk_penalty: float = 0.35) -> None:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        self.temperature = float(temperature)
        self.typhoon_risk_penalty = float(typhoon_risk_penalty)

    def candidate_logit(self, cand: BerthRecallCandidate) -> float:
        base = (
            18.0 * cand.rrf_fused_score
            + 0.35 * min(max(cand.draft_margin_m, 0.0), 10.0)
            + 0.02 * min(max(cand.keel_margin_tpm, 0.0), 100.0)
            + 0.008 * min(max(cand.crane_margin_t, 0.0), 250.0)
            + 0.40 * cand.tag_overlap_ratio
        )
        if cand.typhoon_blocked:
            base -= 10.0 * self.typhoon_risk_penalty
        return base

    def rank_candidates(
        self,
        query_id: str,
        candidates: Sequence[BerthRecallCandidate],
    ) -> YieldRankReport:
        if not candidates:
            return YieldRankReport(
                query_id=query_id,
                logsumexp_value=float("-inf"),
                temperature=self.temperature,
                ranked_candidates=[],
            )
        logits = [self.candidate_logit(c) for c in candidates]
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
                )
            )
        return YieldRankReport(
            query_id=query_id,
            logsumexp_value=lse_val,
            temperature=self.temperature,
            ranked_candidates=ranked,
        )
