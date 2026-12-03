from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from alzheimer_ml.api import create_app
from alzheimer_ml.inference import DEFAULT_CLASS_LABELS, PROJECT_ROOT


class MockKerasModel:
    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        assert batch.shape == (1, 224, 224, 3)
        return np.array([[0.86, 0.04, 0.05, 0.05]], dtype=np.float32)


def test_health_and_model_info() -> None:
    app = create_app(custom_model=MockKerasModel(), custom_labels=DEFAULT_CLASS_LABELS)
    with TestClient(app) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["status"] == "ok"
        assert health_res.json()["model_loaded"] is True

        info_res = client.get("/model/info")
        assert info_res.status_code == 200
        body = info_res.json()
        assert body["classes"] == DEFAULT_CLASS_LABELS
        assert body["input_size"] == [224, 224]


def test_predict_endpoint_with_demo_mri_and_metrics() -> None:
    app = create_app(custom_model=MockKerasModel(), custom_labels=DEFAULT_CLASS_LABELS)
    demo_img = PROJECT_ROOT / "assets" / "demo" / "mild-demented.jpg"

    with TestClient(app) as client:
        with demo_img.open("rb") as fh:
            res = client.post("/predict", files={"file": ("mild-demented.jpg", fh, "image/jpeg")})
        assert res.status_code == 200
        data = res.json()
        assert data["predicted_class"] == "MildDemented"
        assert data["confidence"] > 0.80
        assert len(data["ranked_probabilities"]) == 4
        assert data["low_confidence_alert"] is False

        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        assert metrics_res.json()["total_predictions"] == 1


def test_predict_rejects_empty_and_invalid_files() -> None:
    app = create_app(custom_model=MockKerasModel(), custom_labels=DEFAULT_CLASS_LABELS)
    with TestClient(app) as client:
        empty_res = client.post("/predict", files={"file": ("empty.jpg", b"", "image/jpeg")})
        assert empty_res.status_code == 400

        bad_res = client.post("/predict", files={"file": ("bad.jpg", b"invalid", "image/jpeg")})
        assert bad_res.status_code == 400


def test_predict_returns_503_when_model_missing() -> None:
    app = create_app(custom_model=None, custom_labels=DEFAULT_CLASS_LABELS)
    app.state.ml["model_path"] = PROJECT_ROOT / "models" / "nonexistent_model.keras"
    with TestClient(app) as client:
        res = client.post("/predict", files={"file": ("x.jpg", b"123", "image/jpeg")})
        assert res.status_code == 503
