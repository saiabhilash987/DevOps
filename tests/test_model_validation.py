from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from alzheimer_ml.evaluate import evaluate_model
from alzheimer_ml.inference import (
    DEFAULT_CLASS_LABELS,
    PROJECT_ROOT,
    load_model_and_labels,
    load_tensorflow,
    predict_image,
)
from tests.validate_model import validate_metrics

DEMO_MAP = {
    "MildDemented": "mild-demented.jpg",
    "ModerateDemented": "moderate-demented.jpg",
    "NonDemented": "non-demented.jpg",
    "VeryMildDemented": "very-mild-demented.jpg",
}


def _build_smoke_model(target_path: Path) -> None:
    tf, err = load_tensorflow()
    if tf is None:
        pytest.skip(f"TensorFlow unavailable in test environment: {err}")
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(224, 224, 3)),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(4, activation="softmax"),
        ]
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(target_path)


def test_keras_smoke_model_inference_and_evaluate_pipeline(tmp_path: Path) -> None:
    """Validate real Keras model save/load, 4-class inference, and evaluation report generation."""
    model_path = tmp_path / "smoke_model.keras"
    _build_smoke_model(model_path)

    model, labels, err = load_model_and_labels(model_path)
    assert err is None
    assert model is not None
    assert labels == DEFAULT_CLASS_LABELS

    val_dir = tmp_path / "val"
    for cls_name, filename in DEMO_MAP.items():
        cls_dir = val_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        src_img = PROJECT_ROOT / "assets" / "demo" / filename
        shutil.copy(src_img, cls_dir / filename)

        res = predict_image(model=model, source=src_img, labels=labels)
        assert res["predicted_class"] in DEFAULT_CLASS_LABELS
        probs = [item["probability"] for item in res["ranked_probabilities"]]
        assert not np.any(np.isnan(probs))
        assert pytest.approx(sum(probs), abs=1e-4) == 1.0
        assert res["latency_ms"] >= 0.0

    metrics_file = tmp_path / "metrics.json"
    plot_file = tmp_path / "cm.png"
    summary = evaluate_model(
        val_dir=val_dir,
        model_path=model_path,
        output_metrics=metrics_file,
        output_plot=plot_file,
    )
    assert metrics_file.exists()
    assert plot_file.exists()
    assert summary["num_samples"] == 4
    assert 0.0 <= summary["val_accuracy"] <= 1.0

    passed, failures = validate_metrics(metrics_file, min_acc_override=0.0, min_f1_override=0.0)
    assert passed is True
    assert failures == []
