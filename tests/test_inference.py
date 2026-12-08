from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from alzheimer_ml.inference import (
    DEFAULT_CLASS_LABELS,
    PROJECT_ROOT,
    PredictionTracker,
    discover_class_labels,
    ensure_model_file,
    get_feature_flag,
    predict_image,
    preprocess_image,
    softmax_topk,
)


class DummyModel:
    """Lightweight stand-in for a Keras model during CI unit tests."""

    def __init__(self, probs: list[float] | None = None) -> None:
        self._probs = probs or [0.78, 0.05, 0.12, 0.05]

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        assert batch.shape == (1, 224, 224, 3)
        return np.array([self._probs], dtype=np.float32)


def _image_bytes(mode: str = "RGB", size: tuple[int, int] = (128, 128)) -> io.BytesIO:
    buf = io.BytesIO()
    Image.new(mode, size, color=128 if mode == "L" else (120, 140, 160)).save(buf, format="PNG")
    buf.seek(0)
    return buf


@pytest.mark.parametrize("mode", ["RGB", "L", "RGBA"])
def test_preprocess_image_normalizes_and_resizes(mode: str) -> None:
    pil_img, batch = preprocess_image(_image_bytes(mode=mode))
    assert pil_img.size == (224, 224)
    assert batch.shape == (1, 224, 224, 3)
    assert batch.dtype == np.float32
    assert 0.0 <= float(batch.min()) <= float(batch.max()) <= 1.0


def test_preprocess_image_rejects_corrupt_bytes() -> None:
    with pytest.raises(ValueError, match="Invalid image input"):
        preprocess_image(io.BytesIO(b"not-a-valid-image"))


def test_demo_images_preprocess_cleanly() -> None:
    demo_dir = PROJECT_ROOT / "assets" / "demo"
    images = list(demo_dir.glob("*.jpg"))
    assert len(images) == 4
    for img_path in images:
        _, batch = preprocess_image(img_path)
        assert batch.shape == (1, 224, 224, 3)


def test_softmax_topk_orders_descending() -> None:
    ranked = softmax_topk(np.array([0.1, 0.65, 0.2, 0.05]), DEFAULT_CLASS_LABELS)
    assert ranked[0][0] == "ModerateDemented"
    assert pytest.approx(sum(score for _, score in ranked), rel=1e-6) == 1.0


def test_softmax_topk_rejects_nan_and_mismatch() -> None:
    with pytest.raises(ValueError, match="NaN"):
        softmax_topk(np.array([0.5, np.nan, 0.2, 0.3]), DEFAULT_CLASS_LABELS)
    with pytest.raises(ValueError, match="does not match"):
        softmax_topk(np.array([0.5, 0.5]), DEFAULT_CLASS_LABELS)


def test_discover_class_labels_fallback(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    labels = discover_class_labels(dataset_root=missing_dir)
    assert labels == DEFAULT_CLASS_LABELS


def test_feature_flag_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FEATURE_CLINICAL_RISK_BANNER", "false")
    assert get_feature_flag("clinical_risk_banner", True) is False
    monkeypatch.setenv("FEATURE_CLINICAL_RISK_BANNER", "true")
    assert get_feature_flag("clinical_risk_banner", False) is True


def test_predict_image_and_tracker() -> None:
    tracker = PredictionTracker(low_conf_threshold=0.60)
    model = DummyModel(probs=[0.10, 0.15, 0.50, 0.25])
    demo_img = PROJECT_ROOT / "assets" / "demo" / "non-demented.jpg"

    result = predict_image(
        model=model,
        source=demo_img,
        labels=DEFAULT_CLASS_LABELS,
        tracker=tracker,
    )
    assert result["predicted_class"] == "NonDemented"
    assert result["low_confidence_alert"] is True

    snap = tracker.snapshot()
    assert snap["total_predictions"] == 1
    assert snap["low_confidence_count"] == 1
    assert snap["class_counts"]["NonDemented"] == 1


def test_ensure_model_file_downloads_and_validates_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "models" / "alzheimer_final_99.keras"

    def fake_retrieve(url: str, dest: Path) -> tuple[Path, None]:
        assert url == "https://example.com/model.keras"
        Path(dest).write_bytes(b"k" * 16)
        return dest, None

    monkeypatch.setattr("alzheimer_ml.inference.urlretrieve", fake_retrieve)
    result = ensure_model_file(
        target,
        download_url="https://example.com/model.keras",
        min_bytes=10,
    )
    assert result == target
    assert target.exists()

    bad_target = tmp_path / "models" / "too_small.keras"
    with pytest.raises(FileNotFoundError, match="smaller than expected"):
        ensure_model_file(
            bad_target,
            download_url="https://example.com/model.keras",
            min_bytes=1024,
        )
    assert not bad_target.exists()
