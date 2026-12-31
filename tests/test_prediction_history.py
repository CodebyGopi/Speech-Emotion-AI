import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from src.prediction_history import read_history, record_prediction


class PredictionHistoryTests(unittest.TestCase):
    def test_migrates_existing_history_and_keeps_confidence_label(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "history.sqlite3"
            with closing(sqlite3.connect(database)) as connection:
                with connection:
                    connection.execute(
                        """
                        CREATE TABLE prediction_history (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            audio_filename TEXT NOT NULL,
                            predicted_emotion TEXT NOT NULL,
                            confidence REAL,
                            predicted_at TEXT NOT NULL
                        )
                        """
                    )
                    connection.execute(
                        """
                        INSERT INTO prediction_history (
                            audio_filename, predicted_emotion, confidence, predicted_at
                        ) VALUES (?, ?, ?, ?)
                        """,
                        ("old.wav", "Calm", None, "2026-01-01T00:00:00+00:00"),
                    )

            record_prediction(
                "new.wav",
                "Happy",
                0.74,
                database,
                confidence_label="Uncalibrated model score",
            )
            history = read_history(database)

            self.assertEqual(len(history), 2)
            self.assertEqual(history[0]["audio_filename"], "new.wav")
            self.assertEqual(
                history[0]["confidence_label"],
                "Uncalibrated model score",
            )
            self.assertEqual(history[1]["confidence_label"], "Not available")


if __name__ == "__main__":
    unittest.main()
