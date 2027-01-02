"""Local SQLite prediction history, scoped to an anonymous browser token.

Privacy design
--------------
* No names, phone numbers, emails, IP addresses or user-agent strings are stored.
* Each browser receives a random anonymous token (kept in a signed session
  cookie); records are only readable/deletable with that token.
* The database is a local SQLite file (default instance/history.sqlite3) and is
  not encrypted at rest, so the app is intended for local / trusted use.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from config import HISTORY_DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    client_token TEXT NOT NULL,
    created_at TEXT NOT NULL,
    pathway TEXT NOT NULL,
    model_name TEXT,
    risk_category TEXT,
    probability REAL,
    threshold REAL,
    record_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_assessments_token ON assessments(client_token, id);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_client_token() -> str:
    return uuid.uuid4().hex


class HistoryStore:
    def __init__(self, db_path: Path | str | None = None):
        self.db_path = Path(db_path) if db_path else Path(HISTORY_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    def add(self, client_token: str, record: dict) -> int:
        created = record.get("created_at") or utc_now_iso()
        record["created_at"] = created
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO assessments (client_token, created_at, pathway, model_name, risk_category, "
                "probability, threshold, record_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    client_token, created, record.get("pathway", ""), record.get("model_name"),
                    record.get("risk_category"), record.get("probability"), record.get("threshold"),
                    json.dumps(record, ensure_ascii=False),
                ),
            )
            record_id = int(cur.lastrowid)
            conn.execute(
                "UPDATE assessments SET record_json = ? WHERE id = ?",
                (json.dumps(record, ensure_ascii=False), record_id),
            )
            return record_id

    def _row_to_record(self, row: sqlite3.Row) -> dict:
        record = json.loads(row["record_json"])
        record["id"] = int(row["id"])
        record["created_at"] = row["created_at"]
        return record

    def get(self, client_token: str, record_id: int) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM assessments WHERE id = ? AND client_token = ?",
                (int(record_id), client_token),
            ).fetchone()
        return self._row_to_record(row) if row else None

    def list(self, client_token: str, limit: int = 100) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM assessments WHERE client_token = ? ORDER BY id DESC LIMIT ?",
                (client_token, int(limit)),
            ).fetchall()
        summaries = []
        for row in rows:
            rec = self._row_to_record(row)
            summaries.append({
                "id": rec["id"],
                "created_at": rec["created_at"],
                "pathway": rec["pathway"],
                "pathway_label": rec.get("pathway_short", rec["pathway"]),
                "model_name": rec.get("model_name"),
                "risk_category": rec.get("risk_category"),
                "risk_label": rec.get("risk_label"),
                "probability": rec.get("probability"),
                "threshold": rec.get("threshold"),
                "age": rec.get("summary_age"),
                "sex": rec.get("summary_sex"),
            })
        return summaries

    def delete(self, client_token: str, record_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM assessments WHERE id = ? AND client_token = ?",
                (int(record_id), client_token),
            )
            return cur.rowcount > 0

    def clear(self, client_token: str) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM assessments WHERE client_token = ?", (client_token,))
            return int(cur.rowcount)

    def count(self, client_token: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM assessments WHERE client_token = ?", (client_token,)
            ).fetchone()
        return int(row["n"])
