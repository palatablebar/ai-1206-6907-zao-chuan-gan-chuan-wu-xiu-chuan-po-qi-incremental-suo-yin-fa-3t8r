from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from typing import Any
from urllib.parse import urlparse

from .dispatcher import DrydockDispatcher

ROUTE_CATALOG = [
    {"method": "GET", "path": "/healthz", "description": "Service liveness and SQLite WAL status"},
    {"method": "GET", "path": "/routes", "description": "List available JSON API endpoints"},
    {"method": "POST", "path": "/api/v1/deltas/ingest", "description": "Ingest berth deltas and normalize vessel aliases"},
    {"method": "POST", "path": "/api/v1/index/build", "description": "Build and merge keel-block inverted index segments"},
    {"method": "POST", "path": "/api/v1/typhoon/revoke", "description": "Apply typhoon/gate half-open window revocations"},
    {"method": "POST", "path": "/api/v1/berths/search", "description": "Multi-route RRF berth recall and yield ranking"},
    {"method": "POST", "path": "/api/v1/dispatch/board", "description": "Post-typhoon-reroute rollback dispatch recommendation board with reasons"},
    {"method": "POST", "path": "/api/v1/generations/switch", "description": "Optimistic-locked generation pointer switch"},
    {"method": "POST", "path": "/api/v1/generations/rollback", "description": "Rollback to an earlier clean dock generation"},
    {"method": "GET", "path": "/api/v1/audit/ledger", "description": "Inspect hash-chained audit ledger summary"},
    {"method": "POST", "path": "/api/v1/eval/run", "description": "Run offline MRR/NDCG@K/Recall@K evaluation"},
    {"method": "POST", "path": "/api/v1/pipeline/demo", "description": "Run full sample dataset pipeline"},
]


class DrydockAPIServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], dispatcher: DrydockDispatcher) -> None:
        self.dispatcher = dispatcher
        super().__init__(server_address, DrydockRequestHandler)


class DrydockRequestHandler(BaseHTTPRequestHandler):
    server: DrydockAPIServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw:
            return {}
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/healthz":
            ptr = self.server.dispatcher.gen_controller.current_pointer()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "drydock_bay_index",
                    "active_generation": ptr["active_gen_id"],
                    "version": ptr["version"],
                    "config_hash": ptr["config_hash"],
                    "sqlite_degraded": self.server.dispatcher.store.degraded_mode,
                },
            )
            return
        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": ROUTE_CATALOG})
            return
        if path == "/api/v1/audit/ledger":
            self._send_json(HTTPStatus.OK, self.server.dispatcher.audit_store.ledger_summary())
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)})
            return

        disp = self.server.dispatcher
        try:
            if path == "/api/v1/deltas/ingest":
                result = disp.ingest_deltas(
                    raw_deltas=body.get("deltas", []),
                    alias_links=body.get("alias_links", []),
                    stream_batch_id=str(body.get("stream_batch_id", "api-batch")),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/v1/index/build":
                ptr = disp.gen_controller.current_pointer()
                gen_id = str(body.get("generation_id", ptr["active_gen_id"]))
                seg_id = str(body.get("segment_id", "seg-api"))
                self._send_json(HTTPStatus.OK, disp.build_and_merge_index(generation_id=gen_id, segment_id=seg_id))
                return

            if path == "/api/v1/typhoon/revoke":
                result = disp.apply_typhoon_revocation(
                    notices=body.get("notices", []),
                    batch_id=str(body.get("batch_id", "api-rev-batch")),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/v1/berths/search":
                include_blocked = bool(body.get("include_blocked", False))
                self._send_json(HTTPStatus.OK, disp.search_and_rank(body, include_blocked=include_blocked))
                return

            if path == "/api/v1/dispatch/board":
                result = disp.run_board_scenario(
                    query_payload=body.get("query"),
                    output_dir=body.get("output_dir"),
                    include_concurrency_drill=bool(body.get("include_concurrency_drill", True)),
                    reference_ts=body.get("reference_ts", 1765000000),
                    urgency_horizon_s=float(body.get("urgency_horizon_seconds", 259200)),
                    target_generation_id=str(body.get("target_generation_id", "gen-20261206-0002")),
                    write_artifacts=bool(body.get("write_artifacts", bool(body.get("output_dir")))),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/v1/generations/switch":
                ptr = disp.gen_controller.current_pointer()
                result = disp.publish_generation(
                    new_gen_id=str(body["new_gen_id"]),
                    expected_version=int(body.get("expected_version", ptr["version"])),
                    operator=str(body.get("operator", "api-operator")),
                    reason=str(body.get("reason", "api publish")),
                    updated_policy=body.get("updated_policy"),
                )
                status = HTTPStatus.OK if result["ok"] else HTTPStatus.CONFLICT
                self._send_json(status, result)
                return

            if path == "/api/v1/generations/rollback":
                ptr = disp.gen_controller.current_pointer()
                result = disp.rollback_generation(
                    target_gen_id=str(body["target_gen_id"]),
                    expected_version=int(body.get("expected_version", ptr["version"])),
                    typhoon_batch_id=body.get("typhoon_batch_id"),
                    operator=str(body.get("operator", "api-duty-officer")),
                    reason=str(body.get("reason", "api rollback")),
                )
                status = HTTPStatus.OK if result["ok"] else HTTPStatus.CONFLICT
                self._send_json(status, result)
                return

            if path == "/api/v1/eval/run":
                result = disp.run_eval_suite(
                    queries=body.get("queries", []),
                    k=int(body.get("k", 5)),
                    suite_name=str(body.get("eval_suite", "api-eval")),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/v1/pipeline/demo":
                self._send_json(HTTPStatus.OK, disp.run_demo())
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path})
        except (KeyError, TypeError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "bad_request", "detail": str(exc)})


def run_http_server(
    host: str | None = None,
    port: int | None = None,
    dispatcher: DrydockDispatcher | None = None,
) -> None:
    bind_host = host or os.environ.get("DRYDOCK_HOST", "0.0.0.0")
    bind_port = int(port if port is not None else os.environ.get("DRYDOCK_PORT", "8000"))
    owned_dispatcher = dispatcher is None
    active_dispatcher = dispatcher or DrydockDispatcher()
    server = DrydockAPIServer((bind_host, bind_port), active_dispatcher)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if owned_dispatcher:
            active_dispatcher.close()
