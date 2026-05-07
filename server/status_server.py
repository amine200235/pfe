from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class _ServerState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._current_round = 0
        self._total_rounds = 0
        self._connected_clients = 0
        self._last_aggregation_ts: Optional[float] = None
        self._experiment_id = "main_fedprox_noniid"
        self._strategy = "fedprox"

    def update(self, **kwargs) -> None:
        with self._lock:
            for k, v in kwargs.items():
                attr = f"_{k}"
                if hasattr(self, attr):
                    setattr(self, attr, v)

    def snapshot(self) -> Dict[str, object]:
        with self._lock:
            uptime_s = time.time() - self._started_at
            return {
                "experiment_id": self._experiment_id,
                "strategy": self._strategy,
                "current_round": self._current_round,
                "total_rounds": self._total_rounds,
                "connected_clients": self._connected_clients,
                "uptime_seconds": round(uptime_s, 1),
                "last_aggregation": (
                    datetime.fromtimestamp(self._last_aggregation_ts, tz=timezone.utc).isoformat()
                    if self._last_aggregation_ts else None
                ),
                "server_time": datetime.now(timezone.utc).isoformat(),
            }


SERVER_STATE = _ServerState()


class _StatusHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/status":
            self.send_error(404, "Only /status is supported.")
            return
        payload = json.dumps(SERVER_STATE.snapshot()).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args) -> None:
        return


def start_status_server(port: int = 8081) -> threading.Thread:
    httpd = HTTPServer(("0.0.0.0", port), _StatusHandler)
    thread = threading.Thread(target=httpd.serve_forever, name="status-http", daemon=True)
    thread.start()
    logger.info("Status HTTP server listening on :%d/status", port)
    return thread