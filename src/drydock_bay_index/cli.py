from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .api_gateway import run_http_server
from .dispatcher import DrydockDispatcher


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drydock-bay-index",
        description="造船厂干船坞修船泊期增量索引发布与台风延误撤单回滚命令行工具",
    )
    parser.add_argument("--db-path", default=None, help="SQLite WAL 文件路径")
    parser.add_argument("--ledger-path", default=None, help="审计账本 JSON 路径")
    parser.add_argument("--policy-path", default=None, help="策略配置文件路径")
    parser.add_argument("--seed-path", default=None, help="船坞基础配置路径")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="运行标准样例端到端流程")
    sub.add_parser("degraded", help="运行脏数据、乐观锁冲突、级联失效与降级演练")

    ingest_p = sub.add_parser("ingest", help="清洗并归一泊期增量流 JSON")
    ingest_p.add_argument("--input", required=True, help="增量流 JSON 文件路径")

    revoke_p = sub.add_parser("revoke", help="应用台风/坞门检修撤单通知")
    revoke_p.add_argument("--input", required=True, help="撤单通知 JSON 文件路径")

    search_p = sub.add_parser("search", help="执行多路召回与精排查询")
    search_p.add_argument("--length", type=float, default=280.0)
    search_p.add_argument("--beam", type=float, default=44.0)
    search_p.add_argument("--draft", type=float, default=12.0)
    search_p.add_argument("--keel-load", type=float, default=160.0)
    search_p.add_argument("--start-ts", type=int, default=1765060000)
    search_p.add_argument("--end-ts", type=int, default=1765200000)
    search_p.add_argument("--tags", default="hull_blasting")

    pub_p = sub.add_parser("publish", help="以乐观锁发布新船坞世代")
    pub_p.add_argument("--gen-id", required=True)
    pub_p.add_argument("--expected-version", type=int, required=True)
    pub_p.add_argument("--reason", default="cli publish")

    rb_p = sub.add_parser("rollback", help="回滚到历史船坞世代")
    rb_p.add_argument("--target-gen-id", required=True)
    rb_p.add_argument("--expected-version", type=int, required=True)
    rb_p.add_argument("--typhoon-batch-id", default=None)
    rb_p.add_argument(
        "--lift-notice",
        action="append",
        default=None,
        help="回滚成功后选择性解除的防台通知 ID（可多次传入）",
    )

    board_p = sub.add_parser(
        "board",
        help="复现台风改道回滚场景并输出带推荐理由的调度榜单（JSON+Markdown）",
    )
    board_p.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parents[2] / "reports"),
        help="榜单 JSON/Markdown 输出目录（默认仓库 reports/）",
    )
    board_p.add_argument("--reference-ts", type=int, default=1765000000)
    board_p.add_argument("--urgency-horizon-seconds", type=int, default=3 * 24 * 3600)
    board_p.add_argument("--target-gen-id", default="gen-20261206-0002")
    board_p.add_argument("--no-drill", action="store_true", help="跳过并发回滚被拒演练")
    board_p.add_argument("--stdout-only", action="store_true", help="只打印 JSON，不落盘榜单文件")

    eval_p = sub.add_parser("eval", help="运行离线检索评测套件")
    eval_p.add_argument("--input", required=True, help="评测查询 JSON 文件路径")
    eval_p.add_argument("--k", type=int, default=3)

    serve_p = sub.add_parser("serve", help="启动 HTTP JSON API 服务")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    dispatcher = DrydockDispatcher(
        policy_path=args.policy_path,
        seed_path=args.seed_path,
        db_path=args.db_path,
        ledger_path=args.ledger_path,
    )
    try:
        if args.command == "demo":
            result = dispatcher.run_demo()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "degraded":
            result = dispatcher.run_degraded_demo()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "ingest":
            payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
            result = dispatcher.ingest_deltas(
                raw_deltas=payload.get("deltas", []),
                alias_links=payload.get("alias_links", []),
                stream_batch_id=str(payload.get("stream_batch_id", "cli-ingest")),
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "revoke":
            payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
            result = dispatcher.apply_typhoon_revocation(
                notices=payload.get("notices", []),
                batch_id=str(payload.get("revocation_batch_id", "cli-revoke")),
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "search":
            dispatcher.run_demo()
            tags = [t.strip() for t in args.tags.split(",") if t.strip()]
            result = dispatcher.search_and_rank(
                {
                    "query_id": "CLI-QUERY",
                    "vessel_length_m": args.length,
                    "vessel_beam_m": args.beam,
                    "draft_m": args.draft,
                    "keel_load_tpm": args.keel_load,
                    "desired_start_ts": args.start_ts,
                    "desired_end_ts": args.end_ts,
                    "work_tags": tags,
                }
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "publish":
            result = dispatcher.publish_generation(
                new_gen_id=args.gen_id,
                expected_version=args.expected_version,
                reason=args.reason,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["ok"] else 2

        if args.command == "rollback":
            result = dispatcher.rollback_generation(
                target_gen_id=args.target_gen_id,
                expected_version=args.expected_version,
                typhoon_batch_id=args.typhoon_batch_id,
                lift_notice_ids=args.lift_notice,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["ok"] else 2

        if args.command == "board":
            result = dispatcher.run_board_scenario(
                output_dir=None if args.stdout_only else args.output_dir,
                include_concurrency_drill=not args.no_drill,
                reference_ts=args.reference_ts,
                urgency_horizon_s=float(args.urgency_horizon_seconds),
                target_generation_id=args.target_gen_id,
                write_artifacts=not args.stdout_only,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "eval":
            payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
            result = dispatcher.run_eval_suite(
                queries=payload.get("queries", []),
                k=args.k,
                suite_name=str(payload.get("eval_suite", "cli-eval")),
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "serve":
            run_http_server(host=args.host, port=args.port, dispatcher=dispatcher)
            return 0

        return 1
    finally:
        dispatcher.close()


if __name__ == "__main__":
    sys.exit(main())
