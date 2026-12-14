"""Feedback and monitoring store (SQLite). Images are written to disk only with the user's consent."""
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    model_version TEXT NOT NULL,
    municipality TEXT NOT NULL,
    predicted_class TEXT NOT NULL,
    confidence REAL NOT NULL,
    unsure INTEGER NOT NULL,
    inference_ms REAL NOT NULL,
    probabilities TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback (
    prediction_id TEXT PRIMARY KEY REFERENCES predictions(id),
    created_at TEXT NOT NULL,
    correct_class TEXT NOT NULL,
    is_correct INTEGER NOT NULL,
    consent INTEGER NOT NULL,
    image_path TEXT
);
"""


class Store:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.images_dir = self.data_dir / "consented_images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.data_dir / "trashsort.db", check_same_thread=False)
        self._db.executescript(SCHEMA)

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def log_prediction(self, model_version, municipality, result, unsure) -> str:
        pid = uuid.uuid4().hex
        top = result["top"][0]
        with self._lock:
            self._db.execute(
                "INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?)",
                (pid, self._now(), model_version, municipality, top["class"], top["probability"],
                 int(unsure), result["inference_ms"], json.dumps(result["probabilities"])))
            self._db.commit()
        return pid

    def prediction_exists(self, pid) -> bool:
        return self._db.execute("SELECT 1 FROM predictions WHERE id=?", (pid,)).fetchone() is not None

    def predicted_class(self, pid):
        row = self._db.execute("SELECT predicted_class FROM predictions WHERE id=?", (pid,)).fetchone()
        return row[0] if row else None

    def log_feedback(self, pid, correct_class, consent, image_bytes=None, ext="jpg"):
        is_correct = int(self.predicted_class(pid) == correct_class)
        image_path = None
        if consent and image_bytes:
            folder = self.images_dir / correct_class
            folder.mkdir(exist_ok=True)
            image_path = str(folder / f"{pid}.{ext}")
            Path(image_path).write_bytes(image_bytes)
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO feedback VALUES (?,?,?,?,?,?)",
                             (pid, self._now(), correct_class, is_correct, int(consent), image_path))
            self._db.commit()
        return is_correct

    def stats(self) -> dict:
        q = lambda sql: self._db.execute(sql).fetchall()
        n = q("SELECT COUNT(*) FROM predictions")[0][0]
        n_unsure = q("SELECT COUNT(*) FROM predictions WHERE unsure=1")[0][0]
        n_fb = q("SELECT COUNT(*) FROM feedback")[0][0]
        n_corrected = q("SELECT COUNT(*) FROM feedback WHERE is_correct=0")[0][0]
        n_consent = q("SELECT COUNT(*) FROM feedback WHERE consent=1")[0][0]
        dist = dict(q("SELECT predicted_class, COUNT(*) FROM predictions GROUP BY predicted_class"))
        lat = q("SELECT AVG(inference_ms), MAX(inference_ms) FROM predictions")[0]
        versions = dict(q("SELECT model_version, COUNT(*) FROM predictions GROUP BY model_version"))
        return {
            "requests": n,
            "class_distribution": dist,
            "low_confidence_share": round(n_unsure / n, 3) if n else 0.0,
            "feedback_received": n_fb,
            "user_corrected_share": round(n_corrected / n_fb, 3) if n_fb else 0.0,
            "images_stored_with_consent": n_consent,
            "inference_ms_avg": round(lat[0], 1) if lat[0] is not None else None,
            "inference_ms_max": round(lat[1], 1) if lat[1] is not None else None,
            "predictions_by_model_version": versions,
        }
