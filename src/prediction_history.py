from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HISTORY_PATH = PROJECT_ROOT / "results" / "prediction_history.sqlite3"


def initialize_history(path: Path = HISTORY_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    audio_filename TEXT NOT NULL,
                    predicted_emotion TEXT NOT NULL,
                    confidence REAL,
                    predicted_at TEXT NOT NULL
                )
                """
            )
            columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(prediction_history)"
                )
            }
            if "confidence_label" not in columns:
                connection.execute(
                    """
                    ALTER TABLE prediction_history
                    ADD COLUMN confidence_label TEXT NOT NULL DEFAULT 'Not available'
                    """
                )


def record_prediction(
    audio_filename: str,
    predicted_emotion: str,
    confidence: float | None,
    path: Path = HISTORY_PATH,
    confidence_label: str = "Not available",
) -> None:
    initialize_history(path)
    timestamp = datetime.now(timezone.utc).isoformat()
    with closing(sqlite3.connect(path)) as connection:
        with connection:
            connection.execute(
                """
                INSERT INTO prediction_history (
                    audio_filename, predicted_emotion, confidence,
                    confidence_label, predicted_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    Path(audio_filename).name,
                    predicted_emotion,
                    confidence,
                    confidence_label,
                    timestamp,
                ),
            )


def read_history(path: Path = HISTORY_PATH) -> list[dict[str, object]]:
    initialize_history(path)
    with closing(sqlite3.connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT id, audio_filename, predicted_emotion, confidence,
                   confidence_label, predicted_at
            FROM prediction_history
            ORDER BY id DESC
            LIMIT 500
            """
        ).fetchall()
    return [dict(row) for row in rows]
