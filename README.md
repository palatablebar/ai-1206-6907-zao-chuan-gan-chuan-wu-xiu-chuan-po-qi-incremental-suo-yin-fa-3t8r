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

# 启动 HTTP JSON API 服务（默认监听 0.0.0.0:8000）
PYTHONPATH=src python3 -m drydock_bay_index.cli serve --host 0.0.0.0 --port 8000
```

## 容器启动

```bash
docker compose up --build -d
curl -s http://127.0.0.1:19407/healthz
curl -s http://127.0.0.1:19407/routes
docker compose down --remove-orphans
```
