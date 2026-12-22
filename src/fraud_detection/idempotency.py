"""Persistent, concurrency-safe SQLite idempotency store.

Guarantees that each unique (Idempotency-Key, endpoint, payload) executes at most
once even across retries, concurrent duplicate requests, or process restarts.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal


def compute_request_hash(endpoint: str, payload: Any) -> str:
    """Deterministic SHA-256 fingerprint of an endpoint and canonical JSON payload."""
    canonical = json.dumps(
        {"endpoint": endpoint, "payload": payload},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class IdempotencyDecision:
    action: Literal["execute", "replay", "conflict", "in_progress"]
    status_code: int | None = None
    response_body: dict[str, Any] | None = None
    detail: str | None = None


class IdempotencyStore:
    """SQLite (WAL) backed store for HTTP Idempotency-Key semantics."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=30000;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS idempotency_records (
                    idempotency_key TEXT PRIMARY KEY,
                    endpoint        TEXT NOT NULL,
                    request_hash    TEXT NOT NULL,
                    state           TEXT NOT NULL CHECK (state IN ('in_progress', 'completed')),
                    status_code     INTEGER,
                    response_json   TEXT,
                    created_at      TEXT NOT NULL,
                    updated_at      TEXT NOT NULL
                )
                """
            )

    def ping(self) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT 1").fetchone()
            return row is not None

    def begin(self, key: str, endpoint: str, request_hash: str) -> IdempotencyDecision:
        """Atomically reserve an idempotency key or return replay/conflict decision."""
        now = datetime.now(UTC).isoformat()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT endpoint, request_hash, state, status_code, response_json
                FROM idempotency_records
                WHERE idempotency_key = ?
                """,
                (key,),
            ).fetchone()

            if row is None:
                conn.execute(
                    """
                    INSERT INTO idempotency_records (
                        idempotency_key, endpoint, request_hash, state,
                        status_code, response_json, created_at, updated_at
                    )
                    VALUES (?, ?, ?, 'in_progress', NULL, NULL, ?, ?)
                    """,
                    (key, endpoint, request_hash, now, now),
                )
                conn.execute("COMMIT")
                return IdempotencyDecision(action="execute")

            conn.execute("COMMIT")

            if row["endpoint"] != endpoint or row["request_hash"] != request_hash:
                return IdempotencyDecision(
                    action="conflict",
                    detail=(
                        "Idempotency-Key was already used for a different endpoint or request payload."
                    ),
                )

            if row["state"] == "in_progress":
                return IdempotencyDecision(
                    action="in_progress",
                    detail="A request with this Idempotency-Key is currently in progress.",
                )

            body = json.loads(row["response_json"]) if row["response_json"] else {}
            return IdempotencyDecision(
                action="replay",
                status_code=int(row["status_code"] or 200),
                response_body=body,
            )
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def complete(self, key: str, status_code: int, response_body: dict[str, Any]) -> None:
        """Persist final response and mark the idempotency record completed."""
        now = datetime.now(UTC).isoformat()
        payload = json.dumps(response_body, ensure_ascii=False)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                UPDATE idempotency_records
                SET state = 'completed',
                    status_code = ?,
                    response_json = ?,
                    updated_at = ?
                WHERE idempotency_key = ?
                """,
                (status_code, payload, now, key),
            )
            conn.execute("COMMIT")
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def abort(self, key: str) -> None:
        """Release an in-progress reservation after an unexpected failure so retries can proceed."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                DELETE FROM idempotency_records
                WHERE idempotency_key = ? AND state = 'in_progress'
                """,
                (key,),
            )
            conn.execute("COMMIT")
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def get(self, key: str) -> dict[str, Any] | None:
        """Fetch a stored idempotency record for inspection."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT idempotency_key, endpoint, request_hash, state,
                       status_code, response_json, created_at, updated_at
                FROM idempotency_records
                WHERE idempotency_key = ?
                """,
                (key,),
            ).fetchone()
            if row is None:
                return None
            return {
                "idempotency_key": row["idempotency_key"],
                "endpoint": row["endpoint"],
                "request_hash": row["request_hash"],
                "state": row["state"],
                "status_code": row["status_code"],
                "response": json.loads(row["response_json"]) if row["response_json"] else None,
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }

    def recover_stale_in_progress(self, stale_after_seconds: int = 1800) -> int:
        """Clear orphaned in_progress locks older than stale_after_seconds (multi-worker safe)."""
        cutoff = (datetime.now(UTC) - timedelta(seconds=stale_after_seconds)).isoformat()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                "DELETE FROM idempotency_records WHERE state = 'in_progress' AND updated_at < ?",
                (cutoff,),
            )
            deleted = cur.rowcount or 0
            conn.execute("COMMIT")
            return deleted
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def close(self) -> None:
        """Flush SQLite WAL checkpoint cleanly during FastAPI lifespan shutdown."""
        with self._connect() as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
