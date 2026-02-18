"""
SQLite database utilities for logging recognition results.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, Iterable, List, Tuple

from . import config


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Create tables if they do not exist."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            source TEXT NOT NULL,  -- e.g. 'canvas', 'upload', 'web', 'webcam'
            predicted_digit INTEGER NOT NULL,
            confidence REAL NOT NULL,
            probabilities TEXT NOT NULL,  -- JSON-encoded list
            true_label INTEGER,
            notes TEXT
        )
        """
    )
    conn.commit()


@contextmanager
def get_connection() -> Iterable[sqlite3.Connection]:
    """Context manager that yields a SQLite connection with ensured schema."""
    conn = sqlite3.connect(config.DB_PATH)
    try:
        _ensure_schema(conn)
        yield conn
    finally:
        conn.close()


def log_prediction(
    source: str,
    predicted_digit: int,
    confidence: float,
    probabilities: List[float],
    true_label: int | None = None,
    notes: str | None = None,
) -> None:
    """Insert a prediction record into the database."""
    import json

    ts = datetime.utcnow().isoformat()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO predictions (timestamp, source, predicted_digit, confidence, probabilities, true_label, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                source,
                int(predicted_digit),
                float(confidence),
                json.dumps([float(p) for p in probabilities]),
                int(true_label) if true_label is not None else None,
                notes,
            ),
        )
        conn.commit()


def fetch_recent_predictions(limit: int = 50) -> List[Dict[str, Any]]:
    """Return the most recent prediction logs."""
    with get_connection() as conn:
        cur = conn.execute(
            "SELECT id, timestamp, source, predicted_digit, confidence, probabilities, true_label, notes "
            "FROM predictions ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        rows: List[Tuple[Any, ...]] = cur.fetchall()

    columns = [
        "id",
        "timestamp",
        "source",
        "predicted_digit",
        "confidence",
        "probabilities",
        "true_label",
        "notes",
    ]
    result: List[Dict[str, Any]] = []
    for row in rows:
        record = {col: row[i] for i, col in enumerate(columns)}
        result.append(record)
    return result

