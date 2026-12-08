"""回滚后调度推荐榜单构建器。

权衡模型（按开工紧迫程度在“高收益泊位保产值”与“涂装单湿度余量”之间加权）：

- ``yield_score``      泊位产值指数 / 100（高收益泊位能力，0..1）；
- ``humidity_score``   湿度余量相对满量程的归一化（0..1，余量为负记 0）；
- 涂装单紧迫度 ``u∈[0,1]``：湿度权衡权重 ``w_h = HUM_W_BASE + HUM_W_URGENCY * u``，
  产值权重 ``w_y = 1 - w_h``；非涂装单固定以产值为主（``w_h = NON_COATING_HUM_W``）。

精排得分（``DockYieldRanker`` 的 logit）同样包含随紧迫度放大的湿度项，
因此只改变湿度余量即可改变涂装单精排名次；榜单行顺序以精排报告为准，
``recommendation_score`` 是同一权衡的 0..100 透明展示分。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from drydock_bay_index.berth_slot_retriever.contracts import (
    BerthRecallCandidate,
    BerthRecallResult,
    VesselQuerySpec,
)
from drydock_bay_index.dock_yield_ranker.contracts import (
    RankingContext,
    compute_start_urgency,
)
from drydock_bay_index.dock_yield_ranker.service import DockYieldRanker

from .contracts import BoardRow, RecommendationBoard

# 湿度余量归一化满量程（RH 百分点）：+10 个百分点余量视为满分。
HUMIDITY_HEADROOM_FULL_SCALE = 10.0
# 涂装单湿度权衡权重随紧迫度从 0.15 上升到 0.80。
HUM_W_BASE_COATING = 0.15
HUM_W_URGENCY_COATING = 0.65
# 非涂装单：湿度仅作小幅工况修正，产值/召回主导。
NON_COATING_HUM_WEIGHT = 0.10


def normalize_humidity_score(
    humidity_headroom: float,
    full_scale: float = HUMIDITY_HEADROOM_FULL_SCALE,
) -> float:
    """把湿度余量（RH 百分点）归一化到 [0,1]；余量为负（超涂装限值）记 0。"""
    if full_scale <= 0.0:
        raise ValueError("full_scale must be positive")
    return max(0.0, min(1.0, float(humidity_headroom) / float(full_scale)))


def tradeoff_weights(urgency: float, coating_order: bool) -> tuple[float, float]:
    """返回 ``(humidity_weight, yield_weight)``，二者和为 1。"""
    u = max(0.0, min(1.0, float(urgency)))
    if coating_order:
        w_h = HUM_W_BASE_COATING + HUM_W_URGENCY_COATING * u
    else:
        w_h = NON_COATING_HUM_WEIGHT
    w_h = max(0.0, min(0.95, w_h))
    return w_h, 1.0 - w_h


def recommendation_composite_score(
    yield_score: float,
    humidity_score: float,
    urgency: float,
    coating_order: bool,
) -> tuple[float, float, float]:
    """返回 ``(score_0_100, w_humidity, w_yield)``。"""
    w_h, w_y = tradeoff_weights(urgency, coating_order)
    composite = w_y * max(0.0, min(1.0, yield_score)) + w_h * max(
        0.0, min(1.0, humidity_score)
    )
    return round(100.0 * composite, 2), w_h, w_y


def _fmt_ts(ts: int | float | None) -> str:
    if ts is None:
        return "—"
    return str(int(ts))


def _build_reason(
    *,
    row_rank: int,
    cand: BerthRecallCandidate,
    components: Mapping[str, float],
    ctx: RankingContext,
    urgency: float,
    coating: bool,
    w_h: float,
    w_y: float,
    opened_by_rollback: bool,
) -> str:
    """生成单行中文推荐理由，显式说明产值/湿度权衡与紧迫度。"""
    hum = float(cand.humidity_headroom)
    yi = float(cand.yield_index)
    hum_coef = float(components.get("humidity_coefficient", 0.0))
    hum_term = float(components.get("humidity_margin_term", 0.0))
    fine_logit = float(components.get("final_logit", 0.0))
    urgency_pct = int(round(urgency * 100))

    if coating:
        urgency_clause = (
            f"该问单命中涂装工序标签，属临近开工的涂装单，开工时刻 {_fmt_ts(ctx.order_start_ts)} "
            f"相对调度基准 {_fmt_ts(ctx.reference_ts)} 的开工紧迫度 u={urgency:.2f}（约 {urgency_pct}%）"
        )
        weight_clause = (
            f"按紧迫度权衡后榜单权重为湿度 {w_h:.2f} / 产值 {w_y:.2f}；"
            f"精排湿度项有效系数升至 {hum_coef:.3f}（每 1 个 RH 百分点余量），"
            f"本泊湿度余量 {hum:+.1f} 个百分点贡献精排 logit {hum_term:+.3f}"
        )
        humidity_clause = (
            f"泊位涂装湿度上限与订单限值之差为 {hum:+.1f} 个百分点"
            + ("，湿度余量充足，可压低喷砂后涂装窗口的返锈/流挂风险" if hum >= 5.0
               else "，余量偏紧，需结合实时湿度预报与除湿措施" if hum >= 0.0
               else "，湿度上限低于订单限值，存在涂装合规风险")
        )
    else:
        urgency_clause = (
            f"该问单未命中涂装工序标签，开工紧迫度 u={urgency:.2f}，"
            "湿度不作为主导权衡项"
        )
        weight_clause = (
            f"榜单权重为湿度 {w_h:.2f} / 产值 {w_y:.2f}，以高收益泊位产值能力为主"
        )
        humidity_clause = f"湿度余量 {hum:+.1f} 个百分点仅作工况修正"

    yield_clause = (
        f"泊位产值指数 {yi:.1f}/100（由坞室尺度、吃水、龙骨载荷、吊机与拖轮能力归一），"
        + ("属高收益泊位，优先承接高产值工程可保住产值" if yi >= 80.0
           else "产值能力居中" if yi >= 65.0
           else "产值能力相对有限")
    )

    rollback_clause = ""
    if opened_by_rollback:
        rollback_clause = (
            " 该泊期正是台风改道回滚后解除防台滞港墓碑的档期，"
            "半开窗口与本问单重叠且当前无仍有效防台限制命中。"
        )
    blocked_clause = ""
    if cand.typhoon_blocked:
        blocked_clause = (
            " 注意：该候选仍带有效阻断原因 "
            + "、".join(cand.blocking_reasons)
            + "，不应进入可执行推荐。"
        )

    return (
        f"第{row_rank}推荐 {cand.slot_id}（{cand.bay_id}，船舶 {cand.canonical_vessel_id}）："
        f"{urgency_clause}。{yield_clause}；{humidity_clause}。{weight_clause}。"
        f"综合精排 logit={fine_logit:.3f}。{rollback_clause}{blocked_clause}"
    )


def build_recommendation_board(
    *,
    board_id: str,
    query: VesselQuerySpec,
    recall_result: BerthRecallResult,
    rank_report: Any,
    ranker: DockYieldRanker,
    context: RankingContext,
    generation_id: str,
    generation_version: int,
    config_hash: str,
    rollback_status: str = "ROLLBACK_SUCCEEDED",
    target_generation_id: str | None = None,
    lifted_notice_ids: Sequence[str] = (),
    active_restrictions: Sequence[Mapping[str, Any]] = (),
    reference_ts: int | float | None = None,
    urgency_horizon_s: float | None = None,
    scenario: str = "typhoon-track-shifted-post-rollback",
    title: str = "台风改道回滚后干船坞泊期调度推荐榜单",
    cache_hit_on_requery: bool | None = None,
    opened_slot_ids: Sequence[str] = (),
) -> RecommendationBoard:
    """把召回/精排结果装配为带理由的榜单。

    行顺序严格采用精排报告顺序（湿度余量已进入精排 logit）；
    被阻断但因 ``include_blocked`` 进入候选的泊位会在理由中标注且排在可执行项之后。
    """
    ref_ts = context.reference_ts if context.reference_ts is not None else reference_ts
    horizon = (
        context.urgency_horizon_s
        if urgency_horizon_s is None
        else float(urgency_horizon_s)
    )
    urgency = context.urgency()
    coating = context.is_coating(ranker.coating_tags)
    opened = {str(s).strip().upper() for s in opened_slot_ids}

    cand_by_slot = {c.slot_id: c for c in recall_result.candidates}
    rows: list[BoardRow] = []
    display_rank = 0
    for ranked in rank_report.ranked_candidates:
        cand = cand_by_slot.get(ranked.slot_id)
        if cand is None:
            # 精排候选与召回候选理论上同源；防御性跳过缺失项。
            continue
        display_rank += 1
        components = dict(ranked.score_components or ranker.score_components(cand, context))
        y_score = max(0.0, min(1.0, float(cand.yield_index) / 100.0))
        h_score = normalize_humidity_score(cand.humidity_headroom)
        rec_score, w_h, w_y = recommendation_composite_score(y_score, h_score, urgency, coating)
        reason = _build_reason(
            row_rank=display_rank,
            cand=cand,
            components=components,
            ctx=context,
            urgency=urgency,
            coating=coating,
            w_h=w_h,
            w_y=w_y,
            opened_by_rollback=cand.slot_id.upper() in opened,
        )
        rows.append(
            BoardRow(
                rank=display_rank,
                slot_id=cand.slot_id,
                bay_id=cand.bay_id,
                canonical_vessel_id=cand.canonical_vessel_id,
                query_id=query.query_id,
                fine_rank=ranked.final_rank,
                fine_logit=ranked.raw_logit,
                yield_probability=ranked.yield_probability,
                yield_index=float(cand.yield_index),
                yield_score=y_score,
                humidity_headroom=float(cand.humidity_headroom),
                humidity_score=h_score,
                urgency=urgency,
                coating_order=coating,
                humidity_coefficient=float(
                    components.get("humidity_coefficient",
                                     ranker.effective_humidity_coefficient(context))
                ),
                tradeoff_humidity_weight=w_h,
                tradeoff_yield_weight=w_y,
                recommendation_score=rec_score,
                typhoon_blocked=bool(cand.typhoon_blocked),
                blocking_reasons=tuple(cand.blocking_reasons),
                recommendation_reason=reason,
            )
        )

    excluded: list[dict[str, Any]] = []
    for slot_id, reasons in recall_result.blocked_slots.items():
        if slot_id in cand_by_slot:
            continue  # include_blocked 时已作为候选行展示
        excluded.append({"slot_id": slot_id, "blocking_reasons": list(reasons)})
    excluded.sort(key=lambda item: item["slot_id"])

    top = rows[0] if rows else None
    if top is not None:
        if coating:
            high_yield = max(rows, key=lambda r: r.yield_index)
            if high_yield.slot_id != top.slot_id:
                headline = (
                    f"首选 {top.slot_id}（{top.bay_id}）：涂装单开工紧迫度 u={urgency:.2f}，"
                    f"本泊湿度余量 {top.humidity_headroom:+.1f}pct（产值指数 {top.yield_index:.1f}）；"
                    f"高收益泊位 {high_yield.slot_id}（{high_yield.bay_id}，产值指数 "
                    f"{high_yield.yield_index:.1f}）湿度余量仅 {high_yield.humidity_headroom:+.1f}pct。"
                    f"按紧迫度加权后湿度/产值权重为 {top.tradeoff_humidity_weight:.2f}/"
                    f"{top.tradeoff_yield_weight:.2f}，湿度余量优势压过产值能力差距，"
                    f"精排第 {top.fine_rank}、榜单推荐分 {top.recommendation_score:.1f}。"
                )
            else:
                headline = (
                    f"首选 {top.slot_id}（{top.bay_id}）：既是产值指数最高的高收益泊位，"
                    f"又具备 {top.humidity_headroom:+.1f}pct 湿度余量；涂装单紧迫度 "
                    f"u={urgency:.2f}，精排第 {top.fine_rank}，推荐分 {top.recommendation_score:.1f}。"
                )
        else:
            headline = (
                f"首选 {top.slot_id}（{top.bay_id}）：按产值能力与工况匹配排序，"
                f"精排第 {top.fine_rank}，推荐分 {top.recommendation_score:.1f}。"
            )
    else:
        headline = "回滚后当前问单无零冲突可推荐泊期，需调度人工介入或保留防台限制。"

    return RecommendationBoard(
        board_id=board_id,
        title=title,
        query_id=query.query_id,
        scenario=scenario,
        reference_ts=int(ref_ts) if ref_ts is not None else 0,
        urgency_horizon_s=int(horizon),
        urgency=urgency,
        coating_order=coating,
        generation_id=generation_id,
        generation_version=int(generation_version),
        config_hash=config_hash,
        rollback_status=rollback_status,
        target_generation_id=str(target_generation_id or generation_id),
        lifted_notice_ids=tuple(lifted_notice_ids),
        active_restrictions=list(active_restrictions),
        rows=rows,
        excluded_slots=excluded,
        cache_hit_on_requery=cache_hit_on_requery,
        headline=headline,
    )


def render_board_markdown(board: RecommendationBoard) -> str:
    """渲染调度室可读的中文 Markdown 榜单（含权衡说明与逐行推荐理由）。"""
    lines: list[str] = []
    lines.append(f"# {board.title}")
    lines.append("")
    lines.append(f"- 榜单编号：`{board.board_id}`")
    lines.append(f"- 场景：{board.scenario}")
    lines.append(f"- 问单：`{board.query_id}`")
    lines.append(
        f"- 目标世代：`{board.target_generation_id}`"
        f"（生效指针 `{board.generation_id}` v{board.generation_version}，config_hash `{board.config_hash}`）"
    )
    lines.append(f"- 回滚状态：{board.rollback_status}")
    lines.append(
        f"- 开工紧迫度：u={board.urgency:.2f}（基准时刻 {board.reference_ts}，"
        f"紧迫窗口 {board.urgency_horizon_s}s）；涂装单：{'是' if board.coating_order else '否'}"
    )
    if board.lifted_notice_ids:
        lines.append(f"- 本次随回滚解除的防台通知：{', '.join(f'`{x}`' for x in board.lifted_notice_ids)}")
    if board.active_restrictions:
        rest = "；".join(
            f"{r.get('notice_id', '?')}@{r.get('bay_id', '?')}"
            f"[{r.get('start_ts')},{r.get('end_ts')})/{r.get('reason', '')}"
            for r in board.active_restrictions
        )
        lines.append(f"- 仍有效的防台限制：{rest}")
    if board.cache_hit_on_requery is not None:
        lines.append(
            "- 回滚后同一问单重检索缓存命中："
            f"{'是（异常：旧召回未失效）' if board.cache_hit_on_requery else '否（旧召回已失效，按目标世代与现行限制重排）'}"
        )
    lines.append("")
    lines.append(f"> 调度结论：{board.headline}")
    lines.append("")
    lines.append("## 推荐榜单")
    lines.append("")
    lines.append(
        "| 榜单名次 | 泊期 | 泊位 | 船舶 | 精排名次 | 精排 logit | 产值指数 | 湿度余量(pct) | 紧迫度 | 湿度/产值权重 | 推荐分 |"
    )
    lines.append(
        "|---:|---|---|---|---:|---:|---:|---:|---:|---|---:|"
    )
    for row in board.rows:
        lines.append(
            f"| {row.rank} | `{row.slot_id}` | {row.bay_id} | {row.canonical_vessel_id} "
            f"| {row.fine_rank} | {row.fine_logit:.3f} | {row.yield_index:.1f} "
            f"| {row.humidity_headroom:+.1f} | {row.urgency:.2f} "
            f"| {row.tradeoff_humidity_weight:.2f}/{row.tradeoff_yield_weight:.2f} "
            f"| {row.recommendation_score:.1f} |"
        )
    lines.append("")
    lines.append("## 逐行推荐理由")
    lines.append("")
    for row in board.rows:
        flag = " ⚠️仍被阻断" if row.typhoon_blocked else ""
        lines.append(f"### {row.rank}. `{row.slot_id}`（{row.bay_id}）{flag}")
        lines.append("")
        lines.append(row.recommendation_reason)
        lines.append("")
    if board.excluded_slots:
        lines.append("## 已排除泊期（零冲突检索之外）")
        lines.append("")
        for item in board.excluded_slots:
            lines.append(
                f"- `{item['slot_id']}`：{'；'.join(item['blocking_reasons'])}"
            )
        lines.append("")
    lines.append("## 权衡规则说明")
    lines.append("")
    lines.append(
        "1. 产值指数由坞室长宽包络、最大吃水、龙骨墩位载荷、门座吊机、岸电与拖轮能力"
        "按固定权重归一到 0..100，代表高收益泊位保住产值的能力。"
    )
    lines.append(
        "2. 湿度余量 = 泊位涂装湿度上限 − 问单涂装湿度限值（RH 百分点）；"
        "精排 logit 以正系数纳入该项，仅改变湿度余量即可改变涂装单精排得分。"
    )
    lines.append(
        "3. 涂装单的湿度系数随开工紧迫度 u 线性放大（基础系数 ×(1+2.5u)）；"
        "榜单展示权重为 w_humidity=0.15+0.65u、w_yield=1−w_humidity，"
        "越临近开工越优先湿度余量，远期档期则让高收益泊位的产值能力主导。"
    )
    lines.append(
        "4. 回滚成功后索引/召回缓存按世代刻度强制失效，同一问单只按目标世代档期与"
        "仍处于 active 的台风/坞门检修半开窗口限制重排。"
    )
    lines.append("")
    return "\n".join(lines)


def write_board_artifacts(
    board: RecommendationBoard,
    output_dir: str | Path,
    basename: str = "dispatch_recommendation_board",
) -> dict[str, str]:
    """原子写出榜单 JSON 与 Markdown，返回路径字典。"""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{basename}.json"
    md_path = out_dir / f"{basename}.md"
    json_tmp = json_path.with_name(f".{json_path.name}.tmp")
    json_tmp.write_text(
        json.dumps(board.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    json_tmp.replace(json_path)
    md_tmp = md_path.with_name(f".{md_path.name}.tmp")
    md_tmp.write_text(render_board_markdown(board), encoding="utf-8")
    md_tmp.replace(md_path)
    return {"json": str(json_path), "markdown": str(md_path)}
