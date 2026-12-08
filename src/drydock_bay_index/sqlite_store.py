from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import time
from typing import Any


class StaleVersionError(RuntimeError):
    """乐观锁版本号不匹配异常：阻止陈旧世代提交覆盖新状态。"""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"stale generation version: expected={expected_version}, actual={actual_version}"
        )


class SQLiteGenerationStore:
    """SQLite WAL 事务账本：使用 BEGIN IMMEDIATE 执行世代指针单调递增与乐观锁。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.degraded_mode = False
        self.degraded_reason = ""
        self._conn = self._open_connection()
        self._init_schema()

    def _open_connection(self) -> sqlite3.Connection:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=5.0,
                isolation_level=None,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            return conn
        except (OSError, sqlite3.Error) as exc:
            self.degraded_mode = True
            self.degraded_reason = f"{type(exc).__name__}: {exc}"
            conn = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            return conn

    def _init_schema(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS generation_pointer (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    active_gen_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS generation_history (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    generation_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    slot_snapshot_json TEXT NOT NULL,
                    operator TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    is_rollback INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_snapshots (
                    config_hash TEXT PRIMARY KEY,
                    policy_json TEXT NOT NULL,
                    operator TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def close(self) -> None:
        self._conn.close()

    def ensure_initialized(self, initial_gen_id: str, config_hash: str) -> dict[str, Any]:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            row = self._conn.execute(
                "SELECT active_gen_id, version, config_hash, updated_at FROM generation_pointer WHERE id = 1;"
            ).fetchone()
            if row is None:
                now = time.time()
                self._conn.execute(
                    """
                    INSERT INTO generation_pointer (id, active_gen_id, version, config_hash, updated_at)
                    VALUES (1, ?, 1, ?, ?);
                    """,
                    (initial_gen_id, config_hash, now),
                )
                self._conn.execute(
                    """
                    INSERT INTO generation_history
                        (generation_id, version, config_hash, slot_snapshot_json, operator, reason, is_rollback, created_at)
                    VALUES (?, 1, ?, '[]', 'bootstrap', 'initial generation', 0, ?);
                    """,
                    (initial_gen_id, config_hash, now),
                )
                self._conn.execute("COMMIT;")
                return {
                    "active_gen_id": initial_gen_id,
                    "version": 1,
                    "config_hash": config_hash,
                    "updated_at": now,
                }
            self._conn.execute("COMMIT;")
            return dict(row)
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def get_current_pointer(self) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT active_gen_id, version, config_hash, updated_at FROM generation_pointer WHERE id = 1;"
        ).fetchone()
        if row is None:
            raise RuntimeError("generation_pointer is not initialized")
        return dict(row)

    def switch_generation_optimistic(
        self,
        new_gen_id: str,
        expected_version: int,
        config_hash: str,
        slot_snapshot: list[dict[str, Any]],
        operator: str = "dock-scheduler",
        reason: str = "",
        is_rollback: bool = False,
    ) -> dict[str, Any]:
        """在 SQLite BEGIN IMMEDIATE 排他写锁下验证 expected_version 并原子递增版本号。"""
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            row = self._conn.execute(
                "SELECT active_gen_id, version FROM generation_pointer WHERE id = 1;"
            ).fetchone()
            if row is None:
                raise RuntimeError("generation_pointer is not initialized")
            actual_version = int(row["version"])
            if actual_version != int(expected_version):
                self._conn.execute("ROLLBACK;")
                raise StaleVersionError(expected_version=int(expected_version), actual_version=actual_version)

            next_version = actual_version + 1
            now = time.time()
            cur = self._conn.execute(
                """
                UPDATE generation_pointer
                SET active_gen_id = ?, version = ?, config_hash = ?, updated_at = ?
                WHERE id = 1 AND version = ?;
                """,
                (new_gen_id, next_version, config_hash, now, actual_version),
            )
            if cur.rowcount != 1:
                self._conn.execute("ROLLBACK;")
                raise StaleVersionError(expected_version=int(expected_version), actual_version=actual_version)

            self._conn.execute(
                """
                INSERT INTO generation_history
                    (generation_id, version, config_hash, slot_snapshot_json, operator, reason, is_rollback, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    new_gen_id,
                    next_version,
                    config_hash,
                    json.dumps(slot_snapshot, sort_keys=True, ensure_ascii=False),
                    operator,
                    reason,
                    1 if is_rollback else 0,
                    now,
                ),
            )
            self._conn.execute("COMMIT;")
            return {
                "active_gen_id": new_gen_id,
                "version": next_version,
                "config_hash": config_hash,
                "updated_at": now,
            }
        except StaleVersionError:
            raise
        except Exception:
            try:
                self._conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise

    def update_active_config_hash(self, config_hash: str) -> None:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            self._conn.execute(
                "UPDATE generation_pointer SET config_hash = ?, updated_at = ? WHERE id = 1;",
                (config_hash, time.time()),
            )
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def get_generation_record(self, generation_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            """
            SELECT generation_id, version, config_hash, slot_snapshot_json, operator, reason, is_rollback, created_at
            FROM generation_history
            WHERE generation_id = ?
            ORDER BY seq_id DESC
            LIMIT 1;
            """,
            (generation_id,),
        ).fetchone()
        if row is None:
            return None
        record = dict(row)
        record["slot_snapshot"] = json.loads(record.pop("slot_snapshot_json"))
        return record

    def save_policy_snapshot(self, config_hash: str, policy: dict[str, Any], operator: str = "system") -> None:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO policy_snapshots (config_hash, policy_json, operator, created_at)
                VALUES (?, ?, ?, ?);
                """,
                (config_hash, json.dumps(policy, sort_keys=True, ensure_ascii=False), operator, time.time()),
            )
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def list_history(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT seq_id, generation_id, version, config_hash, operator, reason, is_rollback, created_at
            FROM generation_history
            ORDER BY seq_id DESC
            LIMIT ?;
            """,
            (int(limit),),
        ).fetchall()
        return [dict(r) for r in rows]
