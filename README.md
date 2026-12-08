> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# drydock_bay_index — 造船厂干船坞修船泊期增量索引发布与台风延误撤单回滚系统

面向船东机务、船厂总调度室与坞修工程部的纯 Python 3.11 标准库干船坞泊期检索与世代发布引擎。系统接收干船坞墩位修船档期增量流，完成船舶别名归一与异常隔离、吃水与龙骨载荷倒排索引段构建、台风滞港/坞门检修半开窗口撤单过滤、多路 RRF 秩融合召回、批不变性数值稳定精排、SQLite WAL 乐观锁世代切换与回滚、原子 JSON 审计账本落盘及离线 MRR/NDCG/Recall 评测。

## 核心能力

- **增量流清洗与船舶别名归一**：基于并查集对 IMO 编号、呼号与船东俗称进行等价类合并并输出确定性代表元，同时对超界吃水、倒置时间窗、非有限吨位实施隔离与原因码归因。
- **吃水龙骨倒排索引段**：按吃水深度分桶、坞室长宽包络、龙骨墩位线载荷（ton/m）与门座吊机覆盖构建可合并倒排段，并在配置指纹变化时自动失效旧段缓存。
- **台风滞港撤单与半开修期窗**：以墓碑表记录台风滞港与坞门检修撤单批次，严格采用 `[start, end)` 半开时间窗判定档期冲突与边界归属，支持撤单批回滚。
- **多路召回与批不变性精排**：将规则倒排召回与工况特征匹配经 RRF 秩融合与位置纠偏后送入精排打分器；采用平移 LogSumExp/Softmax 避免极端 Logit 溢出，并保证单条打分与动态拼批打分完全一致。
- **船坞世代切换与审计账本**：通过 SQLite WAL `BEGIN IMMEDIATE` 事务执行单调版本号乐观锁切换与世代回滚，配合 `config_hash` 级联失效下游索引、召回缓存与审计视图，并以 `os.replace` 原子写盘留存凭证链。

## 目录结构

```text
├── configs/
│   ├── dock_seed.json
│   └── drydock_policy.json
├── docs/
│   ├── DESIGN.md
│   └── SPEC.md
├── sample_data/
│   ├── berth_delta_stream.json
│   ├── repair_eval_queries.json
│   └── typhoon_gate_notices.json
├── src/drydock_bay_index/
│   ├── __init__.py
│   ├── api_gateway.py
│   ├── cli.py
│   ├── dispatcher.py
│   ├── sqlite_store.py
│   ├── dock_delta_ingestor/
│   ├── keel_block_inv_idx/
│   ├── typhoon_delay_revoker/
│   ├── berth_slot_retriever/
│   ├── dock_yield_ranker/
│   ├── dispatch_board/
│   ├── dock_gen_controller/
│   ├── drydock_audit_store/
│   └── dock_eval_harness/
└── tests/
```

## 快速运行（Python 3.11 纯标准库）

```bash
# 运行全部单元测试（50+ 用例）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行端到端常规样例流程
PYTHONPATH=src python3 -m drydock_bay_index.cli demo

# 运行脏数据、台风撤单、乐观锁冲突与只读降级演示
PYTHONPATH=src python3 -m drydock_bay_index.cli degraded

# 台风改道后：复现并发回滚被拒（防台撤单仍生效）→ 成功回滚 → 旧召回失效 →
# 同一问单按目标世代档期与仍有效防台限制重排，输出带中文推荐理由的榜单
PYTHONPATH=src python3 -m drydock_bay_index.cli board
# 产物：reports/dispatch_recommendation_board.{json,md} 与
#       reports/dispatch_recommendation_board_scenario.json（含并发演练与缓存证据）
# 可选：--output-dir DIR、--reference-ts TS、--urgency-horizon-seconds S、--no-drill、--stdout-only

# 启动 HTTP JSON API 服务（默认监听 0.0.0.0:8000）
PYTHONPATH=src python3 -m drydock_bay_index.cli serve --host 0.0.0.0 --port 8000
```

## 回滚后调度推荐榜单（产值 × 湿度余量 × 开工紧迫度）

`cli board` / `POST /api/v1/dispatch/board` 串联完整故事线并产出榜单：

1. 清洗 W49 泊期增量、别名归一、构建吃水/龙骨倒排段并发布目标世代 `gen-20261206-0002`；
2. 应用台风 KROSA 滞港（`REV-TYPHOON-01` @ DOCK-1A/SLOT-1A-W49）与坞门检修墓碑；
3. 同一涂装问单预热召回缓存，回滚前 `SLOT-1A-W49` 被半开窗墓碑阻断；
4. **并发回滚演练**：另一路世代回滚先赢得 `BEGIN IMMEDIATE` 乐观锁（版本 +1），调度侧携带旧版本的“世代回滚 + 整批撤单回滚”被拒（`STALE_GENERATION_VERSION`）。此时编排器先做锁校验、后动墓碑，因此三块防台撤单墓碑全部保持 active，`SLOT-1A-W49` 仍被阻断——**并发回滚被拒时防台撤单仍须生效**；
5. 以最新版本成功回滚到目标世代，仅选择性解除 `REV-TYPHOON-01`（台风改道重开 DOCK-1A），`REV-GATE-02` / `REV-GATE-ADJACENT` 坞门检修限制继续有效；
6. 控制器对索引/召回缓存执行世代刻度强制失效，召回缓存键额外包含 `config_hash + generation_epoch + 撤单修订号 + 问单指纹`；同一问单首次重检索 `cache_hit=false`，只按目标世代档期与仍 active 的防台限制重排。

精排权衡（`dock_yield_ranker` + `dispatch_board`）：

- **产值项**：`yield_index` 由坞室长宽包络、最大吃水、龙骨载荷、吊机、岸电与拖轮能力归一到 0..100，高收益泊位保住产值；
- **湿度项**：`humidity_headroom = 泊位涂装湿度上限 − 问单涂装湿度限值`（RH 百分点）以正系数进入精排 logit——**只改变湿度余量也必然改变涂装单精排得分/名次**；
- **紧迫度加权**：`u = clip(1 − (start_ts − reference_ts)/horizon, 0, 1)`；涂装单（命中 `hull_blasting`/`anti_fouling` 等标签或显式标记）的湿度系数按 `基础系数 ×(1 + urgency_boost·u)` 放大，榜单展示权重 `w_humidity = 0.15 + 0.65u`、`w_yield = 1 − w_humidity`；越临近开工越偏向湿度余量，远期档期由高收益泊位产值主导。

样例榜单结论（基准时刻 `1765000000`、问单开工 `1765060000`，u≈0.77）：首选回滚重开的 `SLOT-1A-W49`（DOCK-1A，湿度余量 +10.0pct，产值指数 74.9，精排第 1，推荐分 91.2），次选高收益泊位 `SLOT-3A-W49`（DOCK-3A，产值指数 85.6，湿度余量 +7.0pct，推荐分 75.5）；每行均在 Markdown/JSON 榜单中写明中文推荐理由与权衡明细。

## 容器启动

```bash
docker compose up --build -d
curl -s http://127.0.0.1:19407/healthz
curl -s http://127.0.0.1:19407/routes
docker compose down --remove-orphans
```
