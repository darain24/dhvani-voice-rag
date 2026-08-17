from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class TraceStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = threading.Lock()
        with self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, node TEXT NOT NULL,
                started_at TEXT NOT NULL, latency_ms REAL NOT NULL, success INTEGER NOT NULL,
                retry_count INTEGER NOT NULL, input_json TEXT NOT NULL, output_json TEXT NOT NULL,
                error TEXT)"""
            )

    def write(
        self,
        run_id: str,
        node: str,
        latency_ms: float,
        success: bool,
        retry_count: int,
        input_data: Any,
        output_data: Any,
        error: str | None = None,
    ) -> None:
        values = (
            run_id,
            node,
            datetime.now(UTC).isoformat(),
            latency_ms,
            int(success),
            retry_count,
            _json(input_data),
            _json(output_data),
            error,
        )
        with self.lock, self._connect() as connection:
            connection.execute(
                "INSERT INTO events (run_id,node,started_at,latency_ms,success,retry_count,input_json,output_json,error) VALUES (?,?,?,?,?,?,?,?,?)",
                values,
            )

    def get_run(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT * FROM events WHERE run_id=? ORDER BY id", (run_id,)
            ).fetchall()
        return [
            {
                **dict(row),
                "input": json.loads(row["input_json"]),
                "output": json.loads(row["output_json"]),
            }
            for row in rows
        ]

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=5)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)
