"""API tests for TrashSort. Run with: pytest -q"""
import os
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
os.environ["DATA_DIR"] = tempfile.mkdtemp()
os.environ["ADMIN_TOKEN"] = "test-token"

from fastapi.testclient import TestClient  # noqa: E402
from app import main  # noqa: E402

client = TestClient(main.app)
SAMPLES = sorted((ROOT / "samples").glob("*.jpg"))
ADMIN = {"X-Admin-Token": "test-token"}


def predict(path, **form):
    with open(path, "rb") as f:
        return client.post("/api/predict", files={"image": (path.name, f, "image/jpeg")}, data=form)


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


@pytest.mark.parametrize("path", SAMPLES, ids=[p.stem for p in SAMPLES])
def test_predict_sample_images(path):                      # FR1, FR2, FR3, NFR2
    r = predict(path)
    assert r.status_code == 200
    d = r.json()
    assert d["predicted_class"] == path.stem
    assert d["container"]["container"] and d["container"]["explanation"]
    assert abs(sum(d["probabilities"].values()) - 1) < 1e-3
    assert d["inference_ms"] < 200


def test_unsure_shows_two_alternatives(monkeypatch):        # FR4
    monkeypatch.setattr(main, "THRESHOLD", 1.01)
    d = predict(SAMPLES[0]).json()
    assert d["unsure"] is True and len(d["alternatives"]) == 2


def test_rejects_non_images():
    r = client.post("/api/predict", files={"image": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_unknown_municipality():
    assert predict(SAMPLES[0], municipality="Atlantis").status_code == 400


def test_feedback_without_consent_stores_no_image():         # FR5, NFR5
    pid = predict(SAMPLES[0]).json()["prediction_id"]
    r = client.post("/api/feedback", data={"prediction_id": pid, "correct_class": "glass", "consent": "false"},
                    files={"image": ("x.jpg", SAMPLES[0].read_bytes(), "image/jpeg")})
    assert r.status_code == 200 and r.json()["image_stored"] is False


def test_feedback_with_consent_stores_image():
    pid = predict(SAMPLES[1]).json()["prediction_id"]
    r = client.post("/api/feedback", data={"prediction_id": pid, "correct_class": SAMPLES[1].stem, "consent": "true"},
                    files={"image": ("x.jpg", SAMPLES[1].read_bytes(), "image/jpeg")})
    d = r.json()
    assert d["image_stored"] is True and d["prediction_was_correct"] is True


def test_admin_requires_token():                            # FR6, FR7
    assert client.get("/api/admin/stats").status_code == 401
    assert client.get("/api/admin/stats", headers={"X-Admin-Token": "wrong"}).status_code == 401


def test_admin_stats():
    s = client.get("/api/admin/stats", headers=ADMIN).json()
    assert s["requests"] >= len(SAMPLES) and "class_distribution" in s and "1.0" in s["predictions_by_model_version"]


def test_admin_edits_mapping():
    m = client.get("/api/admin/mapping", headers=ADMIN).json()
    m["municipalities"]["Madrid"]["glass"]["container"] = "Green igloo (edited)"
    assert client.put("/api/admin/mapping", json=m, headers=ADMIN).status_code == 200
    glass = next(p for p in SAMPLES if p.stem == "glass")
    assert predict(glass).json()["container"]["container"] == "Green igloo (edited)"
    del m["municipalities"]["Madrid"]["trash"]
    assert client.put("/api/admin/mapping", json=m, headers=ADMIN).status_code == 400


def test_service_unavailable_without_model(monkeypatch):     # NFR4
    monkeypatch.setattr(main, "classifier", None)
    assert predict(SAMPLES[0]).status_code == 503
    assert client.get("/api/health").json()["status"] == "degraded"


def test_samples_listed_and_served():
    urls = client.get("/api/samples").json()["samples"]
    assert len(urls) == 6 and client.get(urls[0]).status_code == 200
